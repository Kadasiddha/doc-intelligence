from datetime import datetime, timedelta
from uuid import UUID

from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session

from app.Configuration.DBSession import SessionLocal
from app.DBModels.document import Document
from app.DBModels.page import Page
from app.Services.ollamaservice import OllamaService

RECENT_WINDOW_DAYS = 30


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
        self, ranked_lists: list[list], key=lambda row: (row.document_id, row.page_number), k: int = 60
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

            if not fulltext_rows and not vector_rows:
                return {
                    "answer": "Nothing in the selected sources matches this question.",
                    "citations": [],
                }

            fused_scores = self._reciprocal_rank_fusion([fulltext_rows, vector_rows])
            candidates = {
                (row.document_id, row.page_number): row
                for row in [*fulltext_rows, *vector_rows]
            }
            ranked_keys = sorted(fused_scores, key=fused_scores.get, reverse=True)[:top_k]
            rows = [candidates[row_key] for row_key in ranked_keys]

            snippets = [
                {
                    "citation_number": i + 1,
                    "document_id": str(row.document_id),
                    "document_name": row.document_name,
                    "page_number": row.page_number,
                    "text": row.page_markdown,
                }
                for i, row in enumerate(rows)
            ]

            answer = ollama_service.answer_grounded_question(question, snippets, history)

            return {
                "answer": answer,
                "citations": [
                    {k: v for k, v in s.items() if k != "text"} for s in snippets
                ],
            }
        finally:
            session.close()
