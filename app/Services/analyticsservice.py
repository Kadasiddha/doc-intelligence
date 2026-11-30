from datetime import datetime, timedelta
from uuid import UUID

from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session

from app.Configuration.DBSession import SessionLocal
from app.DBModels.document import Document
from app.DBModels.page import Page
from app.DBModels.pagetable import PageTable
from app.Services.ollamaservice import OllamaService

RECENT_WINDOW_DAYS = 30


def _row_key(row) -> tuple:
    return (
        row.document_id,
        row.page_number,
        getattr(row, "table_index", None),
        getattr(row, "record_index", None),
    )


def _row_text(row) -> str:
    return row.page_markdown if hasattr(row, "page_markdown") else row.table_text


class AnalyticsService:

    def get_summary(self) -> dict:
        session: Session = SessionLocal()
        try:
            total_documents = session.scalar(select(func.count(Document.document_id))) or 0

            by_stage = dict(session.execute(
                select(Document.process_stage, func.count(Document.document_id))
                .group_by(Document.process_stage)
            ).all())

            average_pages = session.scalar(select(func.avg(Document.total_page_number))) or 0

            markdown_extracted = by_stage.get("MARKDOWN_EXTRACTED", 0)
            extraction_success_rate = (
                markdown_extracted / total_documents if total_documents else 0
            )

            recent_cutoff = datetime.utcnow() - timedelta(days=RECENT_WINDOW_DAYS)
            recent_documents = session.scalar(
                select(func.count(Document.document_id))
                .where(Document.create_date >= recent_cutoff)
            ) or 0

            return {
                "total_documents": total_documents,
                "documents_by_stage": by_stage,
                "average_pages_per_document": round(float(average_pages), 2),
                "extraction_success_rate": round(extraction_success_rate, 4),
                "documents_last_30_days": recent_documents,
            }
        finally:
            session.close()

    def _reciprocal_rank_fusion(
        self, ranked_lists: list[list], key=_row_key, k: int = 60
    ) -> dict:
        scores: dict = {}
        for ranked in ranked_lists:
            for rank_index, row in enumerate(ranked, start=1):
                row_key = key(row)
                scores[row_key] = scores.get(row_key, 0.0) + 1.0 / (k + rank_index)
        return scores

    def ask_grounded(
        self,
        question: str,
        document_ids: list[UUID],
        history: list[dict[str, str]] | None = None,
        top_k: int = 8,
    ) -> dict:
        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")
        if not document_ids:
            raise ValueError("Select at least one source document.")

        session: Session = SessionLocal()
        try:
            fulltext_rank = func.ts_rank_cd(
                func.to_tsvector("english", Page.page_markdown),
                func.plainto_tsquery("english", question),
            ).label("rank")
            fulltext_query = (
                select(
                    Page.document_id,
                    Page.page_number,
                    Page.page_markdown,
                    Document.document_name,
                )
                .join(Document, Document.document_id == Page.document_id)
                .where(Page.document_id.in_(document_ids))
                .where(
                    func.to_tsvector("english", Page.page_markdown).op("@@")(
                        func.plainto_tsquery("english", question)
                    )
                )
                .order_by(desc(fulltext_rank))
                .limit(top_k * 2)
            )
            fulltext_rows = session.execute(fulltext_query).all()

            ollama_service = OllamaService()
            query_embedding = ollama_service.embed_text(question)
            vector_query = (
                select(
                    Page.document_id,
                    Page.page_number,
                    Page.page_markdown,
                    Document.document_name,
                )
                .join(Document, Document.document_id == Page.document_id)
                .where(Page.document_id.in_(document_ids))
                .where(Page.embedding.is_not(None))
                .order_by(Page.embedding.cosine_distance(query_embedding))
                .limit(top_k * 2)
            )
            vector_rows = session.execute(vector_query).all()

            table_fulltext_rank = func.ts_rank_cd(
                func.to_tsvector("english", PageTable.table_text),
                func.plainto_tsquery("english", question),
            ).label("rank")
            table_fulltext_query = (
                select(
                    PageTable.document_id,
                    PageTable.page_number,
                    PageTable.table_index,
                    PageTable.record_index,
                    PageTable.table_text,
                    Document.document_name,
                )
                .join(Document, Document.document_id == PageTable.document_id)
                .where(PageTable.document_id.in_(document_ids))
                .where(
                    func.to_tsvector("english", PageTable.table_text).op("@@")(
                        func.plainto_tsquery("english", question)
                    )
                )
                .order_by(desc(table_fulltext_rank))
                .limit(top_k * 2)
            )
            table_fulltext_rows = session.execute(table_fulltext_query).all()

            table_vector_query = (
                select(
                    PageTable.document_id,
                    PageTable.page_number,
                    PageTable.table_index,
                    PageTable.record_index,
                    PageTable.table_text,
                    Document.document_name,
                )
                .join(Document, Document.document_id == PageTable.document_id)
                .where(PageTable.document_id.in_(document_ids))
                .where(PageTable.embedding.is_not(None))
                .order_by(PageTable.embedding.cosine_distance(query_embedding))
                .limit(top_k * 2)
            )
            table_vector_rows = session.execute(table_vector_query).all()

            ranked_lists = [fulltext_rows, vector_rows, table_fulltext_rows, table_vector_rows]
            if not any(ranked_lists):
                return {
                    "answer": "Nothing in the selected sources matches this question.",
                    "citations": [],
                }

            fused_scores = self._reciprocal_rank_fusion(ranked_lists)
            candidates = {
                _row_key(row): row
                for row in [*fulltext_rows, *vector_rows, *table_fulltext_rows, *table_vector_rows]
            }
            ranked_keys = sorted(fused_scores, key=fused_scores.get, reverse=True)[:top_k]
            rows = [candidates[row_key] for row_key in ranked_keys]

            snippets = []
            for i, row in enumerate(rows):
                snippet = {
                    "citation_number": i + 1,
                    "document_id": str(row.document_id),
                    "document_name": row.document_name,
                    "page_number": row.page_number,
                    "source": "page" if hasattr(row, "page_markdown") else "table",
                    "text": _row_text(row),
                }
                if snippet["source"] == "table":
                    snippet["table_index"] = getattr(row, "table_index", None)
                    snippet["record_index"] = getattr(row, "record_index", None)
                snippets.append(snippet)

            answer = ollama_service.answer_grounded_question(question, snippets, history)

            return {
                "answer": answer,
                "citations": [
                    {k: v for k, v in s.items() if k != "text"} for s in snippets
                ],
            }
        finally:
            session.close()

    def search(
        self,
        query: str,
        document_type: str | None = None,
        top_k: int = 20,
    ) -> list[dict]:
        """Corpus-wide hybrid search (no pre-selected document_ids) -- returns ranked
        pages/tables with snippets, not an LLM-generated answer. Distinct from
        ask_grounded's cited Q&A over hand-picked sources."""
        if not query or not query.strip():
            raise ValueError("Search query cannot be empty.")

        session: Session = SessionLocal()
        try:
            def type_filter(stmt):
                return stmt.where(Document.document_type == document_type) if document_type else stmt

            fulltext_rank = func.ts_rank_cd(
                func.to_tsvector("english", Page.page_markdown),
                func.plainto_tsquery("english", query),
            ).label("rank")
            fulltext_query = type_filter(
                select(
                    Page.document_id, Page.page_number, Document.document_name, Page.page_markdown,
                )
                .join(Document, Document.document_id == Page.document_id)
                .where(
                    func.to_tsvector("english", Page.page_markdown).op("@@")(
                        func.plainto_tsquery("english", query)
                    )
                )
            ).order_by(desc(fulltext_rank)).limit(top_k * 2)
            fulltext_rows = session.execute(fulltext_query).all()

            ollama_service = OllamaService()
            query_embedding = ollama_service.embed_text(query)
            vector_query = type_filter(
                select(
                    Page.document_id, Page.page_number, Document.document_name, Page.page_markdown,
                )
                .join(Document, Document.document_id == Page.document_id)
                .where(Page.embedding.is_not(None))
            ).order_by(Page.embedding.cosine_distance(query_embedding)).limit(top_k * 2)
            vector_rows = session.execute(vector_query).all()

            table_fulltext_rank = func.ts_rank_cd(
                func.to_tsvector("english", PageTable.table_text),
                func.plainto_tsquery("english", query),
            ).label("rank")
            table_fulltext_query = type_filter(
                select(
                    PageTable.document_id, PageTable.page_number, PageTable.table_index,
                    PageTable.record_index, Document.document_name, PageTable.table_text,
                )
                .join(Document, Document.document_id == PageTable.document_id)
                .where(
                    func.to_tsvector("english", PageTable.table_text).op("@@")(
                        func.plainto_tsquery("english", query)
                    )
                )
            ).order_by(desc(table_fulltext_rank)).limit(top_k * 2)
            table_fulltext_rows = session.execute(table_fulltext_query).all()

            table_vector_query = type_filter(
                select(
                    PageTable.document_id, PageTable.page_number, PageTable.table_index,
                    PageTable.record_index, Document.document_name, PageTable.table_text,
                )
                .join(Document, Document.document_id == PageTable.document_id)
                .where(PageTable.embedding.is_not(None))
            ).order_by(PageTable.embedding.cosine_distance(query_embedding)).limit(top_k * 2)
            table_vector_rows = session.execute(table_vector_query).all()

            ranked_lists = [fulltext_rows, vector_rows, table_fulltext_rows, table_vector_rows]
            fused_scores = self._reciprocal_rank_fusion(ranked_lists)
            candidates = {
                _row_key(row): row
                for row in [*fulltext_rows, *vector_rows, *table_fulltext_rows, *table_vector_rows]
            }
            ranked_keys = sorted(fused_scores, key=fused_scores.get, reverse=True)[:top_k]

            return [
                {
                    "document_id": str(candidates[row_key].document_id),
                    "document_name": candidates[row_key].document_name,
                    "page_number": candidates[row_key].page_number,
                    "table_index": getattr(candidates[row_key], "table_index", None),
                    "record_index": getattr(candidates[row_key], "record_index", None),
                    "snippet": _row_text(candidates[row_key])[:500],
                }
                for row_key in ranked_keys
            ]
        finally:
            session.close()
