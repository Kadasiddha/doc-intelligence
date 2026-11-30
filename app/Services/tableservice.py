import logging
from typing import Optional

import pandas as pd
from img2table.document import Image as ImgTableImage
from img2table.ocr import PaddleOCR as ImgTablePaddleOCR

from app.Services.imageutil import PADDLE_INFERENCE_LOCK, downscale_for_paddle, temp_png_file
from app.Services.ollamaservice import OllamaService
from app.Services.ruled_text_tables import detect_ruled_text_tables

logger = logging.getLogger(__name__)


def _looks_like_table(df: pd.DataFrame, min_rows: int, min_cols: int, min_fill: float) -> tuple:
    df = df.replace("", pd.NA)
    n_rows, n_cols = df.shape
    fill = float(df.notna().values.mean()) if df.size else 0.0
    ok = n_rows >= min_rows and n_cols >= min_cols and fill >= min_fill
    return ok, n_rows, n_cols, fill


def _digit_fraction(df: pd.DataFrame) -> float:
    cells = [str(v) for v in df.values.flatten() if v is not None and not pd.isna(v) and str(v).strip()]
    return sum(any(ch.isdigit() for ch in c) for c in cells) / len(cells) if cells else 0.0


def _snake(label: str) -> str:
    return "_".join("".join(ch.lower() if ch.isalnum() else " " for ch in label).split())


class TableService:
    """Detects and structures tables on a rendered page image (PaddleOCR + img2table),
    ported from ocr_pipeline.backup_20260923.ipynb. OCR engine init is heavy -- create
    one TableService per extraction run, not per page."""

    def __init__(self):
        # Construction touches PaddlePaddle global state too -- same lock as inference.
        with PADDLE_INFERENCE_LOCK:
            self.table_ocr = ImgTablePaddleOCR(lang="en")
        self.ollama_service = OllamaService()

    def detect_tables(
        self,
        page_png: bytes,
        min_rows: int = 2,
        min_cols: int = 2,
        min_fill: float = 0.5,
        ocr_min_confidence: int = 50,
        borderless_min_rows: int = 3,
        borderless_min_digits: float = 0.2,
    ) -> list:
        page_png = downscale_for_paddle(page_png)
        with temp_png_file(page_png) as img_path:
            doc = ImgTableImage(img_path)

            with PADDLE_INFERENCE_LOCK:
                # Pass 1: bordered tables (ruling lines) -- reliable, few false positives.
                tables = doc.extract_tables(
                    ocr=self.table_ocr, borderless_tables=False,
                    implicit_rows=False, min_confidence=ocr_min_confidence,
                )
                kept = self._filter_candidates(
                    tables, "bordered", min_rows, min_cols, min_fill,
                    borderless_min_rows, borderless_min_digits,
                )
                # Pass 2: borderless only as a fallback -- gated on whether
                # anything from pass 1 actually survived filtering, not just
                # whether img2table returned candidates. A pass can return a
                # candidate that gets filtered out entirely (e.g. a false
                # positive), and that must still fall through to the next
                # pass rather than stop here with nothing kept.
                if not kept:
                    tables = doc.extract_tables(
                        ocr=self.table_ocr, borderless_tables=True,
                        implicit_rows=True, min_confidence=ocr_min_confidence,
                    )
                    kept = self._filter_candidates(
                        tables, "borderless", min_rows, min_cols, min_fill,
                        borderless_min_rows, borderless_min_digits,
                    )
                # Pass 3: ruled text-block tables -- thin horizontal rules only
                # (no vertical grid lines), long wrapped multi-line prose per
                # cell (booktabs-style academic tables). Passes 1-2 both need
                # a line grid or short whitespace-aligned values, so they
                # structurally cannot see this layout at all (confirmed: zero
                # candidates, not just filtered ones) -- but the borderless
                # pass commonly produces an unrelated false-positive instead
                # (e.g. misreading wrapped prose as a garbled multi-row
                # candidate), which pass 2's own filter correctly rejects.
                # Gating on `kept` rather than raw `tables` is what lets this
                # pass still run in that case -- see app/Services/ruled_text_tables.py.
                if not kept:
                    tables = detect_ruled_text_tables(
                        img_path, self.table_ocr, min_confidence=ocr_min_confidence,
                        min_cols=min_cols, min_rows=min_rows,
                    )
                    kept = self._filter_candidates(
                        tables, "ruled_text", min_rows, min_cols, min_fill,
                        borderless_min_rows, borderless_min_digits,
                    )
            del doc

        return kept

    def _filter_candidates(
        self, tables: list, mode: str, min_rows: int, min_cols: int, min_fill: float,
        borderless_min_rows: int, borderless_min_digits: float,
    ) -> list:
        kept = []
        for t in tables:
            ok, n_rows, n_cols, fill = _looks_like_table(t.df, min_rows, min_cols, min_fill)
            digits = _digit_fraction(t.df)
            # Borderless candidates are often signature/address blocks: demand more
            # rows and some numeric content (amounts, dates, reference numbers).
            if ok and mode == "borderless":
                ok = n_rows >= borderless_min_rows and digits >= borderless_min_digits
            if ok:
                kept.append(t)
            else:
                logger.info(
                    "Dropped %s table candidate %dx%d, fill=%.0f%%, digits=%.0f%%",
                    mode, n_rows, n_cols, fill * 100, digits * 100,
                )
        return kept

    def clean_table_for_llm(self, df: pd.DataFrame) -> pd.DataFrame:
        """Merges split header rows and forward-fills gaps left by OCR/table-detection
        artifacts. Deterministic, no LLM."""
        header_rows = df.iloc[:2]
        combined_headers = header_rows.apply(lambda col: " ".join(col.dropna().astype(str)), axis=0)
        data = df.iloc[2:].reset_index(drop=True)
        data.columns = combined_headers.values
        data = data.ffill(axis=0)
        return data

    def key_value_table_to_record(self, df: pd.DataFrame) -> Optional[dict]:
        """2-column label|value tables (e.g. a deal confirmation) -> one flat dict, no
        LLM. Returns None if the table doesn't look like key/value."""
        if df.shape[1] != 2:
            return None
        labels = df.iloc[:, 0].dropna()
        if len(labels) < 2 or labels.astype(str).str.contains(r"\d").mean() > 0.3:
            return None

        record, last_key = {}, None
        for key, value in zip(df.iloc[:, 0], df.iloc[:, 1]):
            value = "" if pd.isna(value) else " ".join(str(value).split())
            if pd.isna(key):  # continuation of a merged label cell
                if last_key:
                    record[last_key] = f"{record[last_key]} {value}".strip()
                continue
            last_key = _snake(str(key))
            record[last_key] = value
        return record

    def validate_no_data_loss(self, original_df: pd.DataFrame, llm_output: list) -> bool:
        """Confirms every original cell value appears somewhere in the LLM output
        (substring match, since the LLM is supposed to merge split rows)."""
        original_values = {
            v.strip() for v in original_df.astype(str).values.flatten()
            if v.strip() and v.strip().lower() not in ("nan", "none", "<na>")
        }
        output_parts = []
        for record in llm_output:
            if not isinstance(record, dict):
                return False
            output_parts.extend(str(v) for v in record.values())
        output_text = " | ".join(output_parts)

        missing = {v for v in original_values if v not in output_text}
        if missing:
            logger.info("LLM dropped values: %s", missing)
            return False
        return True

    def process_table(self, df: pd.DataFrame) -> tuple[list[dict], str, bool]:
        """Returns (records, extraction_method, validated)."""
        kv = self.key_value_table_to_record(df)
        if kv is not None:
            return [kv], "key_value", True

        cleaned = self.clean_table_for_llm(df)
        llm_result = self.ollama_service.structure_table(cleaned.to_string(index=False))
        if llm_result is not None and self.validate_no_data_loss(cleaned, llm_result):
            return llm_result, "llm_structured", True

        return cleaned.to_dict(orient="records"), "raw_fallback", False
