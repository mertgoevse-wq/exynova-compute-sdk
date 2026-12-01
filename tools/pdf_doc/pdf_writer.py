"""Zero-dependency pure-Python PDF 1.4 generator with Markdown support."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import io
from pathlib import Path
import re
from typing import Any, Iterable


PAGE_WIDTH = 595.28   # A4 width in points
PAGE_HEIGHT = 841.89  # A4 height in points
MARGIN_X = 50.0
MARGIN_TOP = 54.0
MARGIN_BOTTOM = 58.0
CONTENT_WIDTH = PAGE_WIDTH - 2.0 * MARGIN_X

# Base-14 PDF font aliases
FONT_REGULAR = "F1"      # Helvetica
FONT_BOLD = "F2"         # Helvetica-Bold
FONT_OBLIQUE = "F3"      # Helvetica-Oblique
FONT_MONO = "F4"         # Courier
FONT_MONO_BOLD = "F5"    # Courier-Bold

UNICODE_FALLBACKS = {
    "\u2014": "--",   # em dash
    "\u2013": "-",    # en dash
    "\u2018": "'",    # left single quote
    "\u2019": "'",    # right single quote
    "\u201c": '"',    # left double quote
    "\u201d": '"',    # right double quote
    "\u2026": "...",  # ellipsis
    "\u2192": "->",   # right arrow
    "\u2190": "<-",   # left arrow
    "\u2264": "<=",
    "\u2265": ">=",
    "\u2260": "!=",
    "\u00d7": "x",
    "\u2022": "*",
    "\u00a0": " ",
}


def _sanitize_text(text: str) -> str:
    for src, dst in UNICODE_FALLBACKS.items():
        if src in text:
            text = text.replace(src, dst)
    # Remove control chars except tab/newline
    return "".join(ch if (ch >= " " or ch in "\n\t") else " " for ch in text)


def _pdf_escape_bytes(text: str) -> bytes:
    cleaned = _sanitize_text(text).replace("\t", "    ")
    winansi = cleaned.encode("cp1252", errors="replace")
    escaped = (
        winansi.replace(b"\\", b"\\\\")
        .replace(b"(", b"\\(")
        .replace(b")", b"\\)")
    )
    return escaped


def _char_width_em(ch: str, font: str) -> float:
    if font in (FONT_MONO, FONT_MONO_BOLD):
        return 0.60
    scale = 1.06 if font == FONT_BOLD else 1.0
    if ch in " ilIjtf.,:;!'|`":
        return 0.28 * scale
    if ch in "r-()[]{}\\/\"":
        return 0.34 * scale
    if ch in "mwMW@%":
        return 0.80 * scale
    if ch.isupper() or ch.isdigit():
        return 0.62 * scale
    return 0.52 * scale


def estimate_text_width(text: str, font: str, font_size: float) -> float:
    return sum(_char_width_em(ch, font) for ch in _sanitize_text(text)) * font_size


def wrap_text(text: str, max_width: float, font: str, font_size: float) -> list[str]:
    """Word-wrap `text` (preserving explicit newlines) to fit within `max_width` points."""
    cleaned = _sanitize_text(text)
    if not cleaned:
        return [""]

    wrapped_lines: list[str] = []
    for raw_line in cleaned.split("\n"):
        if not raw_line.strip():
            wrapped_lines.append("")
            continue

        # Preserve leading indentation for code/monospace blocks
        if font in (FONT_MONO, FONT_MONO_BOLD):
            char_w = max(1.0, 0.60 * font_size)
            max_chars = max(8, int(max_width / char_w))
            pos = 0
            while pos < len(raw_line):
                wrapped_lines.append(raw_line[pos : pos + max_chars])
                pos += max_chars
            continue

        words = raw_line.split()
        current = ""
        for word in words:
            candidate = word if not current else f"{current} {word}"
            if estimate_text_width(candidate, font, font_size) <= max_width:
                current = candidate
            else:
                if current:
                    wrapped_lines.append(current)
                    current = ""
                # Break oversized single word (e.g., long URL/path) if needed
                if estimate_text_width(word, font, font_size) <= max_width:
                    current = word
                else:
                    chunk = ""
                    for ch in word:
                        if estimate_text_width(chunk + ch, font, font_size) > max_width and chunk:
                            wrapped_lines.append(chunk)
                            chunk = ch
                        else:
                            chunk += ch
                    current = chunk
        if current:
            wrapped_lines.append(current)

    return wrapped_lines or [""]


@dataclass
class _PageCanvas:
    """Accumulator of PDF vector & text operators for a single page."""

    commands: list[bytes] = field(default_factory=list)

    def add_cmd(self, cmd: str) -> None:
        self.commands.append(cmd.encode("ascii"))

    def set_fill_rgb(self, r: float, g: float, b: float) -> None:
        self.add_cmd(f"{r:.3f} {g:.3f} {b:.3f} rg")

    def set_stroke_rgb(self, r: float, g: float, b: float) -> None:
        self.add_cmd(f"{r:.3f} {g:.3f} {b:.3f} RG")

    def draw_rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        fill_rgb: tuple[float, float, float] | None = None,
        stroke_rgb: tuple[float, float, float] | None = None,
        line_width: float = 0.75,
    ) -> None:
        self.add_cmd("q")
        if fill_rgb is not None:
            self.set_fill_rgb(*fill_rgb)
        if stroke_rgb is not None:
            self.set_stroke_rgb(*stroke_rgb)
            self.add_cmd(f"{line_width:.2f} w")
        op = "B" if (fill_rgb and stroke_rgb) else ("f" if fill_rgb else "S")
        self.add_cmd(f"{x:.2f} {y:.2f} {w:.2f} {h:.2f} re {op}")
        self.add_cmd("Q")

    def draw_line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        stroke_rgb: tuple[float, float, float] = (0.8, 0.83, 0.88),
        line_width: float = 0.75,
    ) -> None:
        self.add_cmd("q")
        self.set_stroke_rgb(*stroke_rgb)
        self.add_cmd(f"{line_width:.2f} w {x1:.2f} {y1:.2f} m {x2:.2f} {y2:.2f} l S")
        self.add_cmd("Q")

    def draw_text(
        self,
        x: float,
        y: float,
        text: str,
        font: str = FONT_REGULAR,
        font_size: float = 10.0,
        rgb: tuple[float, float, float] = (0.12, 0.16, 0.23),
    ) -> None:
        esc = _pdf_escape_bytes(text)
        self.commands.append(
            b"BT /"
            + font.encode("ascii")
            + f" {font_size:.2f} Tf {rgb[0]:.3f} {rgb[1]:.3f} {rgb[2]:.3f} rg {x:.2f} {y:.2f} Td (".encode("ascii")
            + esc
            + b") Tj ET"
        )

    def to_bytes(self) -> bytes:
        return b"\n".join(self.commands)


class _PdfLayoutEngine:
    """Paginates document blocks into A4 PDF pages and stamps footers."""

    def __init__(self, title: str, author: str) -> None:
        self.title = title
        self.author = author
        self.pages: list[_PageCanvas] = [_PageCanvas()]
        self.cursor_y = PAGE_HEIGHT - MARGIN_TOP

    @property
    def page(self) -> _PageCanvas:
        return self.pages[-1]

    def new_page(self) -> None:
        self.pages.append(_PageCanvas())
        self.cursor_y = PAGE_HEIGHT - MARGIN_TOP

    def ensure_space(self, needed_h: float) -> None:
        if self.cursor_y - needed_h < MARGIN_BOTTOM:
            self.new_page()

    def draw_title_header(self) -> None:
        title_lines = wrap_text(self.title, CONTENT_WIDTH - 16.0, FONT_BOLD, 20.0)
        banner_h = 26.0 + len(title_lines) * 24.0
        self.ensure_space(banner_h + 12.0)

        top_y = self.cursor_y
        self.page.draw_rect(
            MARGIN_X,
            top_y - banner_h,
            CONTENT_WIDTH,
            banner_h,
            fill_rgb=(0.06, 0.09, 0.16),
        )
        # Left accent strip
        self.page.draw_rect(
            MARGIN_X,
            top_y - banner_h,
            4.5,
            banner_h,
            fill_rgb=(0.22, 0.74, 0.97),
        )
        y = top_y - 24.0
        for line in title_lines:
            self.page.draw_text(MARGIN_X + 16.0, y, line, font=FONT_BOLD, font_size=20.0, rgb=(0.97, 0.98, 1.0))
            y -= 24.0
        date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        self.page.draw_text(
            MARGIN_X + 16.0,
            top_y - banner_h + 9.0,
            f"Author: {self.author}   |   Generated: {date_str}",
            font=FONT_REGULAR,
            font_size=8.5,
            rgb=(0.65, 0.74, 0.85),
        )
        self.cursor_y = top_y - banner_h - 16.0

    def add_heading(self, text: str, level: int = 1) -> None:
        lvl = max(1, min(3, int(level)))
        sizes = {1: 15.0, 2: 12.5, 3: 11.0}
        leading = {1: 19.0, 2: 16.0, 3: 14.5}
        fsize = sizes[lvl]
        lead = leading[lvl]
        lines = wrap_text(text, CONTENT_WIDTH, FONT_BOLD, fsize)
        needed = len(lines) * lead + (14.0 if lvl == 1 else 10.0) + 28.0  # orphan guard
        self.ensure_space(needed)

        self.cursor_y -= 6.0 if lvl > 1 else 8.0
        for line in lines:
            self.page.draw_text(MARGIN_X, self.cursor_y, line, font=FONT_BOLD, font_size=fsize, rgb=(0.06, 0.09, 0.16))
            self.cursor_y -= lead
        if lvl == 1:
            self.page.draw_line(MARGIN_X, self.cursor_y + 5.0, PAGE_WIDTH - MARGIN_X, self.cursor_y + 5.0, stroke_rgb=(0.22, 0.74, 0.97), line_width=1.2)
            self.cursor_y -= 6.0
        else:
            self.cursor_y -= 2.0

    def add_paragraph(self, text: str, font: str = FONT_REGULAR, font_size: float = 10.0) -> None:
        leading = font_size * 1.45
        lines = wrap_text(text, CONTENT_WIDTH, font, font_size)
        for line in lines:
            if line == "":
                self.cursor_y -= leading * 0.55
                continue
            self.ensure_space(leading + 2.0)
            self.page.draw_text(MARGIN_X, self.cursor_y, line, font=font, font_size=font_size, rgb=(0.15, 0.19, 0.25))
            self.cursor_y -= leading
        self.cursor_y -= 5.0

    def add_blockquote(self, text: str) -> None:
        font_size = 9.8
        leading = 14.0
        lines = wrap_text(text, CONTENT_WIDTH - 24.0, FONT_OBLIQUE, font_size)
        block_h = len(lines) * leading + 12.0
        self.ensure_space(block_h + 6.0)
        top_y = self.cursor_y
        self.page.draw_rect(MARGIN_X, top_y - block_h, CONTENT_WIDTH, block_h, fill_rgb=(0.96, 0.97, 0.99))
        self.page.draw_rect(MARGIN_X, top_y - block_h, 3.5, block_h, fill_rgb=(0.39, 0.45, 0.95))
        y = top_y - 14.0
        for line in lines:
            self.page.draw_text(MARGIN_X + 14.0, y, line, font=FONT_OBLIQUE, font_size=font_size, rgb=(0.22, 0.27, 0.36))
            y -= leading
        self.cursor_y = top_y - block_h - 8.0

    def add_bullets(self, items: Iterable[str], ordered: bool = False) -> None:
        font_size = 10.0
        leading = 14.2
        indent = 16.0
        for idx, item in enumerate(items, start=1):
            marker = f"{idx}." if ordered else "*"
            lines = wrap_text(str(item), CONTENT_WIDTH - indent, FONT_REGULAR, font_size)
            self.ensure_space(leading + 2.0)
            self.page.draw_text(MARGIN_X + 4.0, self.cursor_y, marker, font=FONT_BOLD, font_size=font_size, rgb=(0.15, 0.39, 0.92))
            for line_idx, line in enumerate(lines):
                if line_idx > 0:
                    self.ensure_space(leading + 2.0)
                self.page.draw_text(MARGIN_X + indent, self.cursor_y, line, font=FONT_REGULAR, font_size=font_size, rgb=(0.15, 0.19, 0.25))
                self.cursor_y -= leading
            self.cursor_y -= 2.0
        self.cursor_y -= 4.0

    def add_code_block(self, code: str, language: str = "") -> None:
        font_size = 8.4
        leading = 11.8
        pad = 9.0
        lines = wrap_text(code.rstrip("\n"), CONTENT_WIDTH - 2.0 * pad, FONT_MONO, font_size)

        # Render in chunks that fit comfortably on pages so long code blocks paginate cleanly.
        idx = 0
        first_chunk = True
        while idx < len(lines):
            avail_h = self.cursor_y - MARGIN_BOTTOM - 6.0
            max_lines = max(1, int((avail_h - 2.0 * pad) / leading))
            if max_lines < 3 and len(lines) - idx >= 3:
                self.new_page()
                avail_h = self.cursor_y - MARGIN_BOTTOM - 6.0
                max_lines = max(1, int((avail_h - 2.0 * pad) / leading))

            chunk = lines[idx : idx + max_lines]
            idx += len(chunk)
            box_h = len(chunk) * leading + 2.0 * pad + (11.0 if (first_chunk and language) else 0.0)
            top_y = self.cursor_y
            self.page.draw_rect(
                MARGIN_X,
                top_y - box_h,
                CONTENT_WIDTH,
                box_h,
                fill_rgb=(0.95, 0.96, 0.98),
                stroke_rgb=(0.80, 0.84, 0.90),
                line_width=0.75,
            )
            y = top_y - pad - 7.0
            if first_chunk and language:
                self.page.draw_text(MARGIN_X + pad, y, language.upper(), font=FONT_MONO_BOLD, font_size=7.5, rgb=(0.39, 0.45, 0.55))
                y -= 11.0
            for line in chunk:
                self.page.draw_text(MARGIN_X + pad, y, line, font=FONT_MONO, font_size=font_size, rgb=(0.10, 0.14, 0.22))
                y -= leading
            self.cursor_y = top_y - box_h - 8.0
            first_chunk = False

    def add_hr(self) -> None:
        self.ensure_space(12.0)
        self.page.draw_line(MARGIN_X, self.cursor_y - 3.0, PAGE_WIDTH - MARGIN_X, self.cursor_y - 3.0, stroke_rgb=(0.82, 0.85, 0.90), line_width=0.8)
        self.cursor_y -= 12.0

    def add_table(self, headers: list[str], rows: list[list[Any]]) -> None:
        if not headers and not rows:
            return
        num_cols = max(len(headers), max((len(r) for r in rows), default=0))
        if num_cols == 0:
            return

        norm_headers = [str(headers[c]) if c < len(headers) else "" for c in range(num_cols)]
        norm_rows = [[str(r[c]) if c < len(r) else "" for c in range(num_cols)] for r in rows]

        # Compute balanced column widths from text lengths.
        max_lens = [max(len(norm_headers[c]), max((len(r[c]) for r in norm_rows), default=4), 4) for c in range(num_cols)]
        capped_lens = [min(42, max(6, ml)) for ml in max_lens]
        total_w = sum(capped_lens)
        col_widths = [CONTENT_WIDTH * (w / total_w) for w in capped_lens]

        font_size = 9.0
        leading = 12.0
        cell_pad_x = 6.0
        cell_pad_y = 5.0

        def _row_layout(cells: list[str], font: str) -> tuple[list[list[str]], float]:
            wrapped_cells = [
                wrap_text(cells[c], max(20.0, col_widths[c] - 2.0 * cell_pad_x), font, font_size)
                for c in range(num_cols)
            ]
            max_lines = max(len(wc) for wc in wrapped_cells)
            row_h = max_lines * leading + 2.0 * cell_pad_y
            return wrapped_cells, row_h

        def _draw_row(
            wrapped_cells: list[list[str]],
            row_h: float,
            font: str,
            fill_rgb: tuple[float, float, float],
            text_rgb: tuple[float, float, float],
        ) -> None:
            top_y = self.cursor_y
            x = MARGIN_X
            for c in range(num_cols):
                w = col_widths[c]
                self.page.draw_rect(
                    x,
                    top_y - row_h,
                    w,
                    row_h,
                    fill_rgb=fill_rgb,
                    stroke_rgb=(0.79, 0.83, 0.89),
                    line_width=0.6,
                )
                ty = top_y - cell_pad_y - font_size + 1.5
                for line in wrapped_cells[c]:
                    self.page.draw_text(x + cell_pad_x, ty, line, font=font, font_size=font_size, rgb=text_rgb)
                    ty -= leading
                x += w
            self.cursor_y = top_y - row_h

        hdr_wrapped, hdr_h = _row_layout(norm_headers, FONT_BOLD)
        self.ensure_space(hdr_h + 24.0)
        _draw_row(hdr_wrapped, hdr_h, FONT_BOLD, fill_rgb=(0.09, 0.14, 0.24), text_rgb=(0.98, 0.99, 1.0))

        for r_idx, row in enumerate(norm_rows):
            row_wrapped, row_h = _row_layout(row, FONT_REGULAR)
            if self.cursor_y - row_h < MARGIN_BOTTOM:
                self.new_page()
                _draw_row(hdr_wrapped, hdr_h, FONT_BOLD, fill_rgb=(0.09, 0.14, 0.24), text_rgb=(0.98, 0.99, 1.0))
            bg = (1.0, 1.0, 1.0) if (r_idx % 2 == 0) else (0.96, 0.97, 0.99)
            _draw_row(row_wrapped, row_h, FONT_REGULAR, fill_rgb=bg, text_rgb=(0.14, 0.18, 0.25))

        self.cursor_y -= 10.0

    def stamp_footers(self) -> None:
        total = len(self.pages)
        for idx, page in enumerate(self.pages, start=1):
            page.draw_line(MARGIN_X, 42.0, PAGE_WIDTH - MARGIN_X, 42.0, stroke_rgb=(0.82, 0.85, 0.90), line_width=0.6)
            left_label = f"{self.title}  |  {self.author}"
            if len(left_label) > 68:
                left_label = left_label[:65] + "..."
            page.draw_text(MARGIN_X, 28.0, left_label, font=FONT_REGULAR, font_size=8.0, rgb=(0.45, 0.50, 0.58))
            right_label = f"Page {idx} of {total}"
            rw = estimate_text_width(right_label, FONT_REGULAR, 8.0)
            page.draw_text(PAGE_WIDTH - MARGIN_X - rw, 28.0, right_label, font=FONT_REGULAR, font_size=8.0, rgb=(0.45, 0.50, 0.58))


def _serialize_pdf(pages: list[_PageCanvas], title: str, author: str) -> bytes:
    """Assemble valid PDF 1.4 binary bytes with exact 10-digit xref offsets."""
    objects: dict[int, bytes] = {}
    next_id = 3  # 1 = Catalog, 2 = Pages

    # Base-14 Type1 Fonts
    font_specs = [
        (FONT_REGULAR, b"Helvetica"),
        (FONT_BOLD, b"Helvetica-Bold"),
        (FONT_OBLIQUE, b"Helvetica-Oblique"),
        (FONT_MONO, b"Courier"),
        (FONT_MONO_BOLD, b"Courier-Bold"),
    ]
    font_obj_ids: dict[str, int] = {}
    for alias, base_font in font_specs:
        fid = next_id
        next_id += 1
        font_obj_ids[alias] = fid
        objects[fid] = (
            b"<< /Type /Font /Subtype /Type1 /BaseFont /"
            + base_font
            + b" /Encoding /WinAnsiEncoding >>"
        )

    font_dict_bytes = b"<< " + b" ".join(
        f"/{alias} {fid} 0 R".encode("ascii") for alias, fid in font_obj_ids.items()
    ) + b" >>"

    page_ids: list[int] = []
    for page in pages:
        stream_data = page.to_bytes()
        stream_id = next_id
        next_id += 1
        objects[stream_id] = (
            f"<< /Length {len(stream_data)} >>\nstream\n".encode("ascii")
            + stream_data
            + b"\nendstream"
        )

        page_id = next_id
        next_id += 1
        page_ids.append(page_id)
        objects[page_id] = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {PAGE_WIDTH:.2f} {PAGE_HEIGHT:.2f}] "
            f"/Resources << /Font ".encode("ascii")
            + font_dict_bytes
            + f" >> /Contents {stream_id} 0 R >>".encode("ascii")
        )

    info_id = next_id
    next_id += 1
    now_str = datetime.now(timezone.utc).strftime("D:%Y%m%d%H%M%SZ")
    objects[info_id] = (
        b"<< /Title (" + _pdf_escape_bytes(title) + b") "
        b"/Author (" + _pdf_escape_bytes(author) + b") "
        b"/Creator (ExyNova PDF 1.4 Generator) "
        b"/Producer (ExyNova Pure-Python PDF Writer) "
        b"/CreationDate (" + now_str.encode("ascii") + b") >>"
    )

    kids_str = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[1] = b"<< /Type /Catalog /Pages 2 0 R >>"
    objects[2] = f"<< /Type /Pages /Kids [ {kids_str} ] /Count {len(page_ids)} >>".encode("ascii")

    max_id = next_id - 1
    buf = io.BytesIO()
    buf.write(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")

    offsets: dict[int, int] = {}
    for obj_id in range(1, max_id + 1):
        offsets[obj_id] = buf.tell()
        buf.write(f"{obj_id} 0 obj\n".encode("ascii"))
        buf.write(objects[obj_id])
        buf.write(b"\nendobj\n")

    xref_offset = buf.tell()
    buf.write(f"xref\n0 {max_id + 1}\n".encode("ascii"))
    buf.write(b"0000000000 65535 f \n")
    for obj_id in range(1, max_id + 1):
        buf.write(f"{offsets[obj_id]:010d} 00000 n \n".encode("ascii"))

    buf.write(
        f"trailer\n<< /Size {max_id + 1} /Root 1 0 R /Info {info_id} 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n".encode("ascii")
    )
    return buf.getvalue()


def _render_section_item(layout: _PdfLayoutEngine, item: Any) -> None:
    if isinstance(item, str):
        layout.add_paragraph(item)
        return
    if not isinstance(item, dict):
        layout.add_paragraph(str(item))
        return

    btype = str(item.get("type", "")).lower().strip()
    if btype == "heading":
        layout.add_heading(str(item.get("text", "")), level=int(item.get("level", 1)))
        return
    if btype == "paragraph":
        layout.add_paragraph(str(item.get("text", "")))
        return
    if btype == "quote":
        layout.add_blockquote(str(item.get("text", "")))
        return
    if btype == "bullets":
        layout.add_bullets(item.get("items", []), ordered=bool(item.get("ordered", False)))
        return
    if btype == "code":
        layout.add_code_block(str(item.get("text", "")), language=str(item.get("language", "")))
        return
    if btype == "table":
        layout.add_table(list(item.get("headers", [])), list(item.get("rows", [])))
        return
    if btype == "hr":
        layout.add_hr()
        return

    # Structured section dictionary: heading + optional body, bullets, code, table, quote
    heading = item.get("heading") or item.get("title")
    if heading:
        layout.add_heading(str(heading), level=int(item.get("level", 1)))

    body = item.get("body") if "body" in item else item.get("text")
    if isinstance(body, (list, tuple)):
        for para in body:
            layout.add_paragraph(str(para))
    elif body:
        for para in str(body).split("\n\n"):
            if para.strip():
                layout.add_paragraph(para.strip())

    if item.get("quote"):
        layout.add_blockquote(str(item["quote"]))

    bullets = item.get("bullets") or item.get("items")
    if bullets:
        layout.add_bullets(bullets, ordered=bool(item.get("ordered", False)))

    if item.get("code"):
        layout.add_code_block(str(item["code"]), language=str(item.get("language", "")))

    table = item.get("table")
    if isinstance(table, dict):
        layout.add_table(list(table.get("headers", [])), list(table.get("rows", [])))


def generate_pdf(
    title: str,
    sections: Iterable[Any],
    out_path: str | Path,
    author: str = "ExyNova Studio",
) -> Path:
    """Generate a multi-page PDF 1.4 document from structured sections/blocks."""
    doc_title = title.strip() if title else "ExyNova Document"
    layout = _PdfLayoutEngine(title=doc_title, author=author)
    layout.draw_title_header()

    for item in sections:
        _render_section_item(layout, item)

    layout.stamp_footers()
    pdf_bytes = _serialize_pdf(layout.pages, title=doc_title, author=author)

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(pdf_bytes)
    return dest


def _strip_inline_md(text: str) -> str:
    text = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1 (\2)", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"__([^_]+)__", r"\1", text)
    text = re.sub(r"(?<!\w)\*([^*]+)\*(?!\w)", r"\1", text)
    text = re.sub(r"(?<!\w)_([^_]+)_(?!\w)", r"\1", text)
    return text


def _is_table_separator(line: str) -> bool:
    stripped = line.strip()
    if "|" not in stripped:
        return False
    cells = [c.strip() for c in stripped.strip("|").split("|")]
    return bool(cells) and all(re.match(r"^:?-{3,}:?$", c) for c in cells)


def _split_table_row(line: str) -> list[str]:
    stripped = line.strip().strip("|")
    return [_strip_inline_md(c.strip()) for c in stripped.split("|")]


def parse_markdown_blocks(md_text: str) -> tuple[str | None, list[dict[str, Any]]]:
    """Parse Markdown text into a list of typed document blocks and optional H1 title."""
    lines = md_text.splitlines()
    blocks: list[dict[str, Any]] = []
    extracted_title: str | None = None

    i = 0
    n = len(lines)
    para_buf: list[str] = []

    def _flush_para() -> None:
        if para_buf:
            joined = " ".join(s.strip() for s in para_buf if s.strip())
            if joined:
                blocks.append({"type": "paragraph", "text": _strip_inline_md(joined)})
            para_buf.clear()

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            _flush_para()
            i += 1
            continue

        # Fenced code block
        if stripped.startswith("```"):
            _flush_para()
            lang = stripped[3:].strip()
            code_lines: list[str] = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            if i < n:
                i += 1
            blocks.append({"type": "code", "language": lang, "text": "\n".join(code_lines)})
            continue

        # ATX Heading
        h_match = re.match(r"^(#{1,3})\s+(.+?)\s*#*$", stripped)
        if h_match:
            _flush_para()
            lvl = len(h_match.group(1))
            htext = _strip_inline_md(h_match.group(2))
            if lvl == 1 and extracted_title is None:
                extracted_title = htext
            else:
                blocks.append({"type": "heading", "level": lvl, "text": htext})
            i += 1
            continue

        # Horizontal rule
        if re.match(r"^([-*_])\1{2,}$", stripped):
            _flush_para()
            blocks.append({"type": "hr"})
            i += 1
            continue

        # Markdown pipe table
        if "|" in stripped and (i + 1 < n) and _is_table_separator(lines[i + 1]):
            _flush_para()
            headers = _split_table_row(line)
            i += 2
            rows: list[list[str]] = []
            while i < n and "|" in lines[i].strip() and lines[i].strip():
                rows.append(_split_table_row(lines[i]))
                i += 1
            blocks.append({"type": "table", "headers": headers, "rows": rows})
            continue

        # Blockquote
        if stripped.startswith(">"):
            _flush_para()
            q_lines: list[str] = []
            while i < n and lines[i].strip().startswith(">"):
                q_lines.append(lines[i].strip().lstrip(">").strip())
                i += 1
            blocks.append({"type": "quote", "text": _strip_inline_md(" ".join(q_lines))})
            continue

        # Unordered or ordered list
        ul_match = re.match(r"^[-*+]\s+(.+)$", stripped)
        ol_match = re.match(r"^\d+\.\s+(.+)$", stripped)
        if ul_match or ol_match:
            _flush_para()
            ordered = bool(ol_match)
            items: list[str] = []
            pattern = r"^\d+\.\s+(.+)$" if ordered else r"^[-*+]\s+(.+)$"
            while i < n:
                cur_s = lines[i].strip()
                m = re.match(pattern, cur_s)
                if not m:
                    break
                items.append(_strip_inline_md(m.group(1)))
                i += 1
            blocks.append({"type": "bullets", "ordered": ordered, "items": items})
            continue

        para_buf.append(line)
        i += 1

    _flush_para()
    return extracted_title, blocks


def markdown_to_pdf(
    md_text: str,
    out_path: str | Path,
    title: str | None = None,
    author: str = "ExyNova Studio",
) -> Path:
    """Convert a Markdown string directly into a formatted multi-page PDF 1.4 file."""
    extracted_title, blocks = parse_markdown_blocks(md_text)
    doc_title = title or extracted_title or "ExyNova Markdown Document"
    return generate_pdf(title=doc_title, sections=blocks, out_path=out_path, author=author)


__all__ = [
    "generate_pdf",
    "markdown_to_pdf",
    "parse_markdown_blocks",
    "wrap_text",
]
