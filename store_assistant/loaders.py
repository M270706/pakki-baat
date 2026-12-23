"""Turn PDF, DOCX, CSV, Markdown and text files into page-level documents."""
import csv
import io
import logging
from dataclasses import dataclass
from pathlib import Path

import pymupdf
from docx import Document as DocxDocument

log = logging.getLogger(__name__)
SUPPORTED = (".pdf", ".docx", ".csv", ".md", ".txt")
CSV_ROWS_PER_PAGE = 20


@dataclass(frozen=True)
class Page:
    text: str
    source: str    # file name shown in citations
    location: str  # "page 3", "rows 1-20", a section heading, or ""


def _ocr(page: "pymupdf.Page") -> str:
    """Read a scanned page with Tesseract. Returns "" if Tesseract is missing."""
    try:
        import pytesseract
        from PIL import Image

        image = Image.open(io.BytesIO(page.get_pixmap(dpi=200).tobytes("png")))
        return pytesseract.image_to_string(image)
    except Exception as exc:  # Tesseract is optional, so never fail the whole file
        log.warning("OCR skipped: %s", exc)
        return ""


def _load_pdf(data: bytes, name: str) -> list[Page]:
    pages = []
    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        for number, page in enumerate(pdf, start=1):
            text = page.get_text().strip() or _ocr(page).strip()
            pages.append(Page(text, name, f"page {number}"))
    return pages


def _load_docx(data: bytes, name: str) -> list[Page]:
    doc = DocxDocument(io.BytesIO(data))
    parts = [p.text for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        parts += [" | ".join(cell.text for cell in row.cells) for row in table.rows]
    return [Page("\n\n".join(parts), name, "")]


def _load_csv(data: bytes, name: str) -> list[Page]:
    """Write each row as "column: value" so a row still makes sense on its own."""
    rows = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig", errors="replace"))))
    lines = ["; ".join(f"{k}: {v}" for k, v in row.items() if k and v) for row in rows]
    return [
        Page("\n\n".join(lines[i : i + CSV_ROWS_PER_PAGE]), name,
             f"rows {i + 1}-{min(i + CSV_ROWS_PER_PAGE, len(lines))}")
        for i in range(0, len(lines), CSV_ROWS_PER_PAGE)
    ]


def _load_markdown(data: bytes, name: str) -> list[Page]:
    """One page per section, so a citation can name the section."""
    title, heading, lines, pages = "", "", [], []

    def close():
        if any(line.strip() for line in lines):
            label = " > ".join(part for part in (title, heading) if part)
            pages.append(Page(f"{label}\n" + "\n".join(lines).strip(), name, heading))
        lines.clear()

    for line in data.decode("utf-8-sig", errors="replace").splitlines():
        if line.startswith("# "):
            close()
            title, heading = line[2:].strip(), ""
        elif line.startswith("## "):
            close()
            heading = line[3:].strip()
        else:
            lines.append(line)
    close()
    return pages


def _load_text(data: bytes, name: str) -> list[Page]:
    return [Page(data.decode("utf-8-sig", errors="replace"), name, "")]


_LOADERS = {".pdf": _load_pdf, ".docx": _load_docx, ".csv": _load_csv,
            ".md": _load_markdown, ".txt": _load_text}


def load_bytes(data: bytes, name: str) -> list[Page]:
    """Load one file. Raises ValueError if it is unsupported, broken or has no text."""
    suffix = Path(name).suffix.lower()
    if suffix not in _LOADERS:
        raise ValueError(f"{name}: unsupported type. Use {', '.join(SUPPORTED)}")
    try:
        pages = _LOADERS[suffix](data, name)
    except Exception as exc:
        raise ValueError(f"{name}: could not be read ({exc})") from exc
    pages = [p for p in pages if p.text.strip()]
    if not pages:
        raise ValueError(f"{name}: no readable text found (a scanned PDF needs Tesseract installed)")
    return pages


def load_folder(folder: str | Path) -> list[Page]:
    pages = []
    for path in sorted(Path(folder).rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED:
            try:
                pages += load_bytes(path.read_bytes(), path.name)
            except ValueError as exc:
                log.warning("Skipped %s", exc)
    return pages
