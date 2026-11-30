"""Pass 3 table detection: "ruled text-block" tables.

Targets tables that use only thin horizontal rules (no vertical grid lines)
with long, wrapped, multi-line prose per cell -- the booktabs style common
in academic/LaTeX PDFs (columns like "Tool | Best fit | Strengths |
Watch-outs", each cell 2-4 lines of prose). img2table's bordered pass needs
a horizontal+vertical line grid to form cells, so it finds nothing here
(confirmed: zero candidates, not just filtered ones). Its borderless pass
assumes short, roughly single-line values aligned by whitespace gaps, which
also breaks down on long wrapped prose (confirmed: on the test fixture it
geometrically found one candidate, but with the wrong column count after
whitespace-based column merging, before TableService's own digit/row
filters even run).

This module is only ever invoked as a last-resort third pass, after both
existing img2table passes have already returned nothing KEPT for the page
(see TableService.detect_tables) -- so it cannot change behavior for any
page where the existing passes already succeed.

Approach:
  1. Reuse img2table's own (tested) line-detection pipeline to find long
     horizontal rules spanning most of the page width, and group them into
     candidate table regions. Require >= 2 such rules framing a region --
     a booktabs table always has >= 2 (\\toprule/\\bottomrule at minimum).
     Ordinary prose pages essentially never have 2+ long horizontal rules
     closely framing a text-dense region, so this is a cheap, strong
     false-positive gate that does not depend on digit density -- which
     matters since prose-heavy content is exactly what we must accept here.
  2. Reuse the already-constructed PaddleOCR engine to get every text box's
     (x1, y1, x2, y2, text, confidence) between the outer rules.
  3. Columns: cluster all text boxes' left edges (x1) in the region. Real
     tables are overwhelmingly left-aligned per column, so pooling every
     row (not just a header row) gives many samples per column and a clean,
     robust multi-modal split.
  4. Rows: table layout engines (reportlab, LaTeX tabular, HTML) lay out
     rows sequentially -- a row's height is the max over its cells, and the
     next row only starts once every column in the current row has
     finished. So pooling ALL boxes in the region (regardless of column)
     and sorting by y reveals row breaks directly: gaps between wrapped
     lines *within* one cell are small (normal leading); the gap between
     one row's last line and the next row's first line is noticeably
     larger (row padding). A gap threshold derived from the region's own
     median gap separates the two.
  5. A single OCR text box occasionally spans two adjacent columns on one
     line (confirmed on the test fixture: tight column gutters let the
     text detector merge two cells' text into one box). When a box
     overlaps the next column's start by more than a small margin, split
     its text proportionally by x-position and snap to the nearest space --
     an approximation, not exact, and logged when it happens.

Known limitations:
  - Column/row inference assumes left-aligned columns and top-aligned,
    sequentially-laid-out rows. Centered columns or tables with no extra
    row padding (row gap == intra-cell line gap) will not segment cleanly.
  - The cross-column box-splitting heuristic is approximate (proportional
    character-offset estimate), not a real layout reconstruction.
  - Tuned and validated against one constructed fixture family, not a
    broad real-world corpus.
"""
import logging
from bisect import bisect_right
from collections import OrderedDict
from dataclasses import dataclass

import cv2
import numpy as np
from img2table.tables.image import TableImage
from img2table.tables.objects.extraction import BBox, ExtractedTable, TableCell

logger = logging.getLogger(__name__)


@dataclass
class _TextBox:
    x1: float
    y1: float
    x2: float
    y2: float
    text: str

    @property
    def height(self) -> float:
        return self.y2 - self.y1


@dataclass
class _RuleRegion:
    y_top: float
    y_bottom: float


def _long_horizontal_rules(table_image: TableImage, min_width_fraction: float) -> list:
    """Horizontal lines spanning at least `min_width_fraction` of the widest
    detected horizontal line on the page -- plausible full-width table
    rules, as opposed to short incidental strokes (e.g. parts of glyphs)."""
    h_lines = [l for l in table_image.lines if l.horizontal]
    if not h_lines:
        return []
    max_width = max(l.x2 - l.x1 for l in h_lines)
    if max_width <= 0:
        return []
    threshold = min_width_fraction * max_width
    return sorted((l for l in h_lines if (l.x2 - l.x1) >= threshold), key=lambda l: l.y1)


def _group_rule_regions(rules: list, max_gap: float) -> list[_RuleRegion]:
    """Groups long rules into candidate table regions: consecutive rules
    within `max_gap` of each other belong to the same region. A region
    needs >= 2 rules (top + bottom at minimum)."""
    if not rules:
        return []
    groups, current = [], [rules[0]]
    for r in rules[1:]:
        if r.y1 - current[-1].y1 <= max_gap:
            current.append(r)
        else:
            groups.append(current)
            current = [r]
    groups.append(current)
    return [_RuleRegion(y_top=g[0].y1, y_bottom=g[-1].y1) for g in groups if len(g) >= 2]


def _ocr_text_boxes(ocr, img: np.ndarray, min_confidence: int) -> list[_TextBox]:
    """Calls the already-constructed img2table PaddleOCR wrapper's own public
    `content()` method directly -- the same call img2table makes internally
    to fill in table content -- so this reuses the one loaded OCR engine
    rather than constructing a second one, and stays within its documented
    per-backend interface rather than reaching past it."""
    # A plain object exposing `.images` is all `content()` needs (see
    # img2table.ocr.paddle.PaddleOCR3.content) -- avoids depending on
    # img2table's own MockDocument helper, which isn't part of its public API.
    document = _ImagesDocument(images=[img])
    content = ocr.content(document=document)
    if not content:
        return []
    page0 = content[0]
    boxes = []
    for text, score, bbox in zip(page0["rec_texts"], page0["rec_scores"], page0["rec_boxes"]):
        text = text.strip()
        if not text or 100 * score < min_confidence:
            continue
        boxes.append(_TextBox(x1=float(bbox[0]), y1=float(bbox[1]), x2=float(bbox[2]), y2=float(bbox[3]), text=text))
    return boxes


@dataclass
class _ImagesDocument:
    images: list


def _cluster_columns(boxes: list[_TextBox], tol: float) -> list[float]:
    """Column left-edges from every box's x1 in the region (not just a
    header row) -- real tables are overwhelmingly left-aligned per column,
    so pooling every row gives many samples per column and a clean split."""
    xs = sorted(b.x1 for b in boxes)
    clusters: list[list[float]] = []
    for x in xs:
        if clusters and x - clusters[-1][-1] <= tol:
            clusters[-1].append(x)
        else:
            clusters.append([x])
    return [sum(c) / len(c) for c in clusters]


def _split_cross_column_box(box: _TextBox, col_edges: list[float], margin: float) -> list[tuple[_TextBox, int]]:
    """Handles a text box whose line was detected spanning two adjacent
    columns (confirmed to happen with tight column gutters). Returns a list
    of (sub_box, column_index) pairs -- usually just one, unless the box's
    x-range crosses into the next column's territory by more than `margin`,
    in which case the text is split proportionally by x-position and
    reassigned, with the split snapped to the nearest space. This is an
    approximation (assumes roughly uniform character width), not a real
    layout reconstruction -- logged whenever it fires so it stays visible."""
    # Nearest column to the box's left edge.
    col_i = min(range(len(col_edges)), key=lambda i: abs(box.x1 - col_edges[i]))

    next_i = col_i + 1
    if next_i >= len(col_edges) or box.x2 <= col_edges[next_i] + margin:
        return [(box, col_i)]

    split_x = col_edges[next_i]
    width = box.x2 - box.x1
    if width <= 0 or " " not in box.text:
        return [(box, col_i)]

    frac = max(0.0, min(1.0, (split_x - box.x1) / width))
    target_char = round(frac * len(box.text))
    space_positions = [i for i, ch in enumerate(box.text) if ch == " "]
    split_at = min(space_positions, key=lambda i: abs(i - target_char))

    left_text, right_text = box.text[:split_at].strip(), box.text[split_at:].strip()
    if not left_text or not right_text:
        return [(box, col_i)]

    logger.info("ruled_text: splitting cross-column OCR box %r at char %d -> %r | %r",
                box.text, split_at, left_text, right_text)
    left_box = _TextBox(x1=box.x1, y1=box.y1, x2=split_x, y2=box.y2, text=left_text)
    right_box = _TextBox(x1=split_x, y1=box.y1, x2=box.x2, y2=box.y2, text=right_text)
    return [(left_box, col_i), (right_box, next_i)]


def _row_bands(boxes: list[_TextBox]) -> list[tuple[float, float]]:
    """Whitespace-gap row segmentation, pooling every column's boxes
    together. Table layout engines lay out rows sequentially (a row's
    height is the max over its cells, and the next row starts only once
    every column in the current row has finished), so a genuine row
    boundary is a y-gap that holds across the *whole* region width -- not
    just within one column. The threshold is derived from the region's own
    gaps: within-cell line gaps (normal leading) cluster near the low end;
    the few true row gaps (extra row padding) sit well above the median."""
    if not boxes:
        return []
    ordered = sorted(boxes, key=lambda b: b.y1)
    gaps = [max(0.0, b.y1 - prev.y2) for prev, b in zip(ordered, ordered[1:])]
    if gaps:
        sorted_gaps = sorted(gaps)
        median_gap = sorted_gaps[len(sorted_gaps) // 2]
        threshold = max(2.2 * median_gap, 0.4 * (sum(b.height for b in ordered) / len(ordered)))
    else:
        threshold = 0.0

    rows = [[ordered[0]]]
    row_bottom = ordered[0].y2
    for b in ordered[1:]:
        if b.y1 - row_bottom > threshold:
            rows.append([])
        rows[-1].append(b)
        row_bottom = max(row_bottom, b.y2)
    return [(min(x.y1 for x in r), max(x.y2 for x in r)) for r in rows]


def detect_ruled_text_tables(
    img_path: str,
    ocr,
    min_confidence: int = 50,
    min_rule_width_fraction: float = 0.5,
    min_cols: int = 2,
    min_rows: int = 2,
) -> list[ExtractedTable]:
    """Detects booktabs-style tables (thin horizontal rules, no vertical
    lines, wrapped multi-line prose per cell) directly from PaddleOCR text
    boxes. Returns img2table ExtractedTable objects -- same shape the
    bordered/borderless passes already return -- so downstream code
    (TableService.process_table) needs no changes to consume them.

    `img_path` is the same temp PNG path img2table itself is given (see
    TableService.detect_tables) -- loaded the same way img2table's own
    Image document loads it (BGR->RGB), so coordinates match exactly.

    Intended to run only when img2table's own bordered and borderless
    passes have both already returned nothing KEPT for this page.
    """
    img = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
    table_image = TableImage(img=img, min_confidence=min_confidence)
    if table_image.char_length is None:
        return []
    # Reuses img2table's own tested line-detection; harmless that it also
    # tries (and fails, by design, since there are no vertical lines) to
    # form bordered tables -- we only read .lines afterwards.
    table_image.extract_bordered_tables(implicit_rows=False, implicit_columns=False)

    long_rules = _long_horizontal_rules(table_image, min_rule_width_fraction)
    if len(long_rules) < 2:
        return []

    max_rule_gap = max(200.0, 20 * (table_image.median_line_sep or 20))
    regions = _group_rule_regions(long_rules, max_gap=max_rule_gap)
    if not regions:
        return []

    all_boxes = _ocr_text_boxes(ocr, img, min_confidence)
    if not all_boxes:
        return []

    col_tol = 3 * table_image.char_length
    split_margin = 1.5 * table_image.char_length

    tables = []
    for region in regions:
        region_boxes = [b for b in all_boxes
                        if region.y_top < (b.y1 + b.y2) / 2 < region.y_bottom]
        if len(region_boxes) < min_cols * min_rows:
            continue

        col_edges = _cluster_columns(region_boxes, tol=col_tol)
        if len(col_edges) < min_cols:
            continue

        # Resolve any single OCR box that spans two adjacent columns before
        # building the grid.
        resolved: list[tuple[_TextBox, int]] = []
        for b in region_boxes:
            resolved.extend(_split_cross_column_box(b, col_edges, margin=split_margin))

        row_bands = _row_bands([b for b, _ in resolved])
        if len(row_bands) < min_rows:
            continue

        row_starts = [band[0] for band in row_bands]
        n_rows, n_cols = len(row_bands), len(col_edges)
        grid: list[list[list[_TextBox]]] = [[[] for _ in range(n_cols)] for _ in range(n_rows)]

        for b, col_i in resolved:
            row_i = bisect_right(row_starts, b.y1 + 0.25 * b.height) - 1
            row_i = max(0, min(n_rows - 1, row_i))
            grid[row_i][col_i].append(b)

        # Each cell gets its own bbox (union of its OCR boxes, or a thin
        # placeholder sliver at its grid position if empty) rather than
        # sharing one bbox across the whole table -- ExtractedTable.html /
        # _to_worksheet group cells by hash(bbox, value), so two distinct
        # but identically-valued empty cells must not collide.
        values = [[None] * n_cols for _ in range(n_rows)]
        cell_bboxes = [[None] * n_cols for _ in range(n_rows)]
        for r in range(n_rows):
            for c in range(n_cols):
                cell_boxes = sorted(grid[r][c], key=lambda b: (b.y1, b.x1))
                if cell_boxes:
                    values[r][c] = " ".join(b.text for b in cell_boxes)
                    cell_bboxes[r][c] = BBox(
                        x1=int(min(b.x1 for b in cell_boxes)), y1=int(min(b.y1 for b in cell_boxes)),
                        x2=int(max(b.x2 for b in cell_boxes)), y2=int(max(b.y2 for b in cell_boxes)),
                    )
                else:
                    col_x = int(col_edges[c])
                    row_y = int(row_bands[r][0])
                    cell_bboxes[r][c] = BBox(x1=col_x, y1=row_y, x2=col_x + 1, y2=row_y + 1)

        fill = sum(1 for row in values for v in row if v) / (n_rows * n_cols)
        if fill < 0.5:
            logger.info("ruled_text: dropped %dx%d candidate, fill=%.0f%%", n_rows, n_cols, fill * 100)
            continue

        region_x1 = min(b.x1 for b in region_boxes)
        region_x2 = max(b.x2 for b in region_boxes)
        table_bbox = BBox(x1=int(region_x1), y1=int(region.y_top), x2=int(region_x2), y2=int(region.y_bottom))
        content = OrderedDict(
            (r, [TableCell(bbox=cell_bboxes[r][c], value=values[r][c]) for c in range(n_cols)])
            for r in range(n_rows)
        )
        tables.append(ExtractedTable(bbox=table_bbox, title=None, content=content))

    return tables
