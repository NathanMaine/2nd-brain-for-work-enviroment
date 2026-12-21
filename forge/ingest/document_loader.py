"""Document loading for PDF, DOCX, PPTX, XLSX, TXT, MD, HTML, CSV.

Each loader returns a dict with ``text``, ``title``, and ``metadata`` keys.
The top-level :func:`load_document` dispatches to the correct loader
based on file extension.
"""
import codecs
import csv
import io
import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)


def decode_text(data: bytes) -> str:
    """Decode a text file without mangling the common Windows encodings.

    UTF-16 with a byte order mark, then UTF-8. A file with no valid non-ASCII
    UTF-8 at all, but invalid bytes, is read as cp1252; a mostly UTF-8 file with
    a stray bad byte stays UTF-8.
    """
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return data.decode("utf-16", errors="replace")
    text = data.decode("utf-8-sig", errors="replace")
    if "\ufffd" in text and not any(ord(c) > 127 and c != "\ufffd" for c in text):
        return data.decode("cp1252", errors="replace")
    return text


def _read_text(filepath: str) -> str:
    with open(filepath, "rb") as f:
        return decode_text(f.read()).replace("\r\n", "\n").replace("\r", "\n")


def _leaf_shapes(shapes):
    """Every shape on a slide, including those inside groups."""
    for shape in shapes:
        if hasattr(shape, "shapes"):
            yield from _leaf_shapes(shape.shapes)
        else:
            yield shape


def load_pdf(filepath: str) -> dict:
    """Extract text from a PDF using PyMuPDF (fitz).

    Parameters
    ----------
    filepath:
        Path to the PDF file.

    Returns
    -------
    dict
        ``{text: str, title: str, metadata: dict}``

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ImportError
        If PyMuPDF is not installed.
    """
    _check_exists(filepath)
    try:
        import fitz  # PyMuPDF
    except ImportError as exc:
        raise ImportError("PyMuPDF (fitz) is required to load PDFs: pip install pymupdf") from exc

    doc = fitz.open(filepath)
    pages: list[str] = []
    for page in doc:
        text = page.get_text()
        if text and text.strip():
            pages.append(text.strip())

    full_text = "\n\n".join(pages)

    # Try to get title from metadata
    meta = doc.metadata or {}
    title = meta.get("title", "") or Path(filepath).stem

    doc.close()

    return {
        "text": full_text,
        "title": title,
        "metadata": {
            "format": "pdf",
            "pages": len(pages),
            "filepath": filepath,
            **{k: v for k, v in meta.items() if v},
        },
    }


def load_docx(filepath: str) -> dict:
    """Extract text from a DOCX file.

    Uses ``zipfile`` to read the underlying XML directly, avoiding
    a dependency on ``python-docx`` while still extracting paragraph text.

    Parameters
    ----------
    filepath:
        Path to the DOCX file.

    Returns
    -------
    dict
        ``{text: str, title: str, metadata: dict}``

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    """
    import re
    import zipfile

    _check_exists(filepath)

    structured = _load_docx_structured(filepath)
    if structured is not None:
        return structured

    paragraphs: list[str] = []
    title = Path(filepath).stem

    with zipfile.ZipFile(filepath, "r") as zf:
        # Extract document.xml for body text
        if "word/document.xml" in zf.namelist():
            xml = zf.read("word/document.xml").decode("utf-8")
            # Extract text from <w:t> elements
            texts = re.findall(r"<w:t(?: [^>]*)?>(.*?)</w:t>", xml, re.DOTALL)
            # Group by paragraphs (rough: split on </w:p>)
            raw = " ".join(texts)
            if raw.strip():
                paragraphs.append(raw.strip())

        # Try to get title from core.xml
        if "docProps/core.xml" in zf.namelist():
            core_xml = zf.read("docProps/core.xml").decode("utf-8")
            title_match = re.search(
                r"<dc:title>(.*?)</dc:title>", core_xml, re.DOTALL
            )
            if title_match and title_match.group(1).strip():
                title = title_match.group(1).strip()

    full_text = "\n\n".join(paragraphs)

    return {
        "text": full_text,
        "title": title,
        "metadata": {
            "format": "docx",
            "filepath": filepath,
        },
    }


_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
# Deleted or moved-away text, formatting properties, and the duplicate copy
# Word stores for older readers
_DOCX_SKIP = {
    f"{_W}del", f"{_W}moveFrom", f"{_W}pPr", f"{_W}rPr",
    "{http://schemas.openxmlformats.org/markup-compatibility/2006}Fallback",
}


def _docx_text(element) -> str:
    """Visible text of one paragraph, including insertions and text boxes."""
    out: list[str] = []
    for child in element:
        if child.tag in _DOCX_SKIP:
            continue
        if child.tag == f"{_W}t":
            out.append(child.text or "")
        elif child.tag == f"{_W}noBreakHyphen":
            out.append("-")
        elif child.tag in (f"{_W}tab", f"{_W}ptab"):
            out.append("\t")
        elif child.tag in (f"{_W}br", f"{_W}cr"):
            out.append("\n")
        elif child.tag == f"{_W}p":  # paragraph inside a text box
            out.append("\n" + _docx_text(child))
        else:
            out.append(_docx_text(child))
    return "".join(out)


def _docx_find(element, tag: str):
    """Children with *tag*, looking through content controls and tracked wrappers."""
    for child in element:
        if child.tag in _DOCX_SKIP:
            continue
        if child.tag == tag:
            yield child
        else:
            yield from _docx_find(child, tag)


def _docx_blocks(container, is_heading) -> list[str]:
    """Paragraphs and table rows under *container*, in document order."""
    blocks: list[str] = []
    for child in container:
        if child.tag in _DOCX_SKIP:
            continue
        if child.tag == f"{_W}p":
            text = _docx_text(child).strip()
            if text:
                blocks.append(f"## {text}" if is_heading(child) else text)
        elif child.tag == f"{_W}tbl":
            for row in _docx_find(child, f"{_W}tr"):
                cells = ["\n".join(_docx_blocks(cell, is_heading))
                         for cell in _docx_find(row, f"{_W}tc")]
                if any(cells):
                    blocks.append(" | ".join(cells))
        else:  # content control, tracked insertion and other wrappers
            blocks.extend(_docx_blocks(child, is_heading))
    return blocks


def _load_docx_structured(filepath: str) -> dict | None:
    """Paragraph- and table-aware DOCX extraction via python-docx.

    Returns None if python-docx is missing or cannot parse the file, in
    which case :func:`load_docx` falls back to raw XML extraction.
    """
    try:
        import docx  # python-docx
    except ImportError:
        return None
    try:
        document = docx.Document(filepath)
    except Exception:  # python-docx raises many kinds of error on a damaged file; the caller falls back
        logger.debug("python-docx could not read %s; using raw XML extraction", filepath, exc_info=True)
        return None

    from docx.text.paragraph import Paragraph

    def is_heading(element) -> bool:
        style = Paragraph(element, document._body).style
        return style is not None and (style.name or "").lower().startswith("heading")

    blocks = _docx_blocks(document.element.body, is_heading)

    title = (document.core_properties.title or "").strip() or Path(filepath).stem
    return {
        "text": "\n\n".join(blocks),
        "title": title,
        "metadata": {
            "format": "docx",
            "filepath": filepath,
            "paragraphs": len(document.paragraphs),
            "tables": len(document.tables),
        },
    }


def load_pptx(filepath: str) -> dict:
    """Extract slide text (titles, bodies, tables, speaker notes) from a PPTX.

    Each slide becomes a ``## Slide N: <title>`` block so chunks keep their
    slide reference.
    """
    _check_exists(filepath)
    try:
        from pptx import Presentation
    except ImportError as exc:
        raise ImportError("python-pptx is required to load PPTX files: pip install python-pptx") from exc

    prs = Presentation(filepath)
    blocks: list[str] = []
    for idx, slide in enumerate(prs.slides, 1):
        slide_title = ""
        if slide.shapes.title is not None and slide.shapes.title.has_text_frame:
            slide_title = slide.shapes.title.text_frame.text.strip()
        lines: list[str] = []
        for shape in _leaf_shapes(slide.shapes):
            if shape == slide.shapes.title:
                continue
            if getattr(shape, "has_text_frame", False) and shape.has_text_frame:
                text = shape.text_frame.text.strip()
                if text:
                    lines.append(text)
            if getattr(shape, "has_table", False) and shape.has_table:
                for row in shape.table.rows:
                    cells = [c.text.strip() for c in row.cells]
                    if any(cells):
                        lines.append(" | ".join(cells))
        if slide.has_notes_slide:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                lines.append(f"Speaker notes: {notes}")
        if slide_title or lines:
            header = f"## Slide {idx}" + (f": {slide_title}" if slide_title else "")
            blocks.append("\n".join([header] + lines))

    title = (prs.core_properties.title or "").strip() or Path(filepath).stem
    return {
        "text": "\n\n".join(blocks),
        "title": title,
        "metadata": {"format": "pptx", "filepath": filepath, "slides": len(prs.slides)},
    }


def load_xlsx(filepath: str) -> dict:
    """Extract sheet contents from an XLSX as header-labelled rows.

    Each row becomes ``Header: value; Header: value`` so a chunk is
    readable on its own.  Formula cells use their last cached value.
    Every row is read.
    """
    _check_exists(filepath)
    try:
        import openpyxl
    except ImportError as exc:
        raise ImportError("openpyxl is required to load XLSX files: pip install openpyxl") from exc

    wb = openpyxl.load_workbook(filepath, read_only=True, data_only=True)
    blocks: list[str] = []
    try:
        for ws in wb.worksheets:
            # The stored sheet size can be wrong and would cut rows off.
            ws.reset_dimensions()
            rows = ws.iter_rows(values_only=True)
            header: list[str] | None = None
            lines: list[str] = []
            for row in rows:
                values = ["" if v is None else str(v).strip() for v in row]
                if not any(values):
                    continue
                if header is None:
                    header = [v or f"col{i + 1}" for i, v in enumerate(values)]
                    continue
                header += [f"col{i + 1}" for i in range(len(header), len(values))]
                pairs = [f"{h}: {v}" for h, v in zip(header, values) if v]
                if pairs:
                    lines.append("; ".join(pairs))
            if lines:
                blocks.append("\n".join([f"## Sheet: {ws.title}"] + lines))
            elif header:
                blocks.append(f"## Sheet: {ws.title}\n" + " | ".join(header))
        sheet_count = len(wb.worksheets)
    finally:
        wb.close()

    return {
        "text": "\n\n".join(blocks),
        "title": Path(filepath).stem,
        "metadata": {
            "format": "xlsx",
            "filepath": filepath,
            "sheets": sheet_count,
        },
    }


def load_text(filepath: str) -> dict:
    """Load a plain text or markdown file.

    Parameters
    ----------
    filepath:
        Path to the .txt or .md file.

    Returns
    -------
    dict
        ``{text: str, title: str, metadata: dict}``

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    """
    _check_exists(filepath)

    text = _read_text(filepath)

    ext = Path(filepath).suffix.lower()
    title = Path(filepath).stem

    # For markdown, try to extract first heading as title
    if ext == ".md":
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("# "):
                title = stripped.lstrip("# ").strip()
                break

    return {
        "text": text,
        "title": title,
        "metadata": {
            "format": ext.lstrip("."),
            "filepath": filepath,
            "size_bytes": os.path.getsize(filepath),
        },
    }


def load_html(filepath: str) -> dict:
    """Extract text from an HTML file using trafilatura.

    Parameters
    ----------
    filepath:
        Path to the HTML file.

    Returns
    -------
    dict
        ``{text: str, title: str, metadata: dict}``

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ImportError
        If trafilatura is not installed.
    """
    import re

    _check_exists(filepath)

    try:
        import trafilatura
    except ImportError as exc:
        raise ImportError("trafilatura is required to load HTML: pip install trafilatura") from exc

    html_content = _read_text(filepath)

    text = trafilatura.extract(
        html_content,
        include_comments=False,
        include_tables=True,
    )
    if text is None:
        text = ""

    # Try to extract title
    title = Path(filepath).stem
    title_match = re.search(r"<title>(.*?)</title>", html_content, re.IGNORECASE)
    if title_match and title_match.group(1).strip():
        title = title_match.group(1).strip()

    return {
        "text": text,
        "title": title,
        "metadata": {
            "format": "html",
            "filepath": filepath,
        },
    }


def load_csv(filepath: str) -> dict:
    """Load a CSV file as a text representation.

    Converts the CSV into a readable text format with column headers
    and row data for ingestion into the knowledge graph.

    Parameters
    ----------
    filepath:
        Path to the CSV file.

    Returns
    -------
    dict
        ``{text: str, title: str, metadata: dict}``

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    """
    _check_exists(filepath)

    with open(filepath, "rb") as f:
        rows = list(csv.reader(io.StringIO(decode_text(f.read()), newline="")))

    if not rows:
        return {
            "text": "",
            "title": Path(filepath).stem,
            "metadata": {"format": "csv", "filepath": filepath, "rows": 0, "columns": 0},
        }

    headers = rows[0]
    lines: list[str] = []
    lines.append("Columns: " + ", ".join(headers))
    lines.append("")

    for i, row in enumerate(rows[1:], start=1):
        parts = []
        for header, value in zip(headers, row):
            parts.append(f"{header}: {value}")
        parts.extend(value for value in row[len(headers):] if value)  # cells with no header
        lines.append(f"Row {i}: " + " | ".join(parts))

    full_text = "\n".join(lines)

    return {
        "text": full_text,
        "title": Path(filepath).stem,
        "metadata": {
            "format": "csv",
            "filepath": filepath,
            "rows": len(rows) - 1,
            "columns": len(headers),
        },
    }


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------

LOADERS = {
    ".pdf": load_pdf,
    ".docx": load_docx,
    ".pptx": load_pptx,
    ".xlsx": load_xlsx,
    ".txt": load_text,
    ".md": load_text,
    ".html": load_html,
    ".csv": load_csv,
}


def load_document(filepath: str) -> dict:
    """Load any supported document by dispatching on file extension.

    Supported extensions: ``.pdf``, ``.docx``, ``.pptx``, ``.xlsx``,
    ``.txt``, ``.md``, ``.html``, ``.csv``.

    Parameters
    ----------
    filepath:
        Path to the document file.

    Returns
    -------
    dict
        ``{text: str, title: str, metadata: dict}``

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If the file extension is not supported.
    """
    ext = Path(filepath).suffix.lower()
    loader = LOADERS.get(ext)
    if loader is None:
        supported = ", ".join(sorted(LOADERS.keys()))
        raise ValueError(
            f"Unsupported file type '{ext}'. Supported: {supported}"
        )
    return loader(filepath)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _check_exists(filepath: str) -> None:
    """Raise FileNotFoundError if the file does not exist."""
    if not os.path.isfile(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")
