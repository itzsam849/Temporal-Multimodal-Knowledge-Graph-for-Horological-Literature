import json
from datetime import datetime, timezone
from pathlib import Path

import fitz


def _document_id(pdf_path: Path) -> str:
    return pdf_path.stem


def _page_text_filename(page_number: int) -> str:
    return f"page_{page_number:03d}.txt"


def _image_filename(page_number: int, image_index: int, extension: str) -> str:
    ext = extension.lstrip(".").lower() or "png"
    return f"page_{page_number:03d}_img_{image_index:03d}.{ext}"


def _page_render_filename(page_number: int) -> str:
    return f"page_{page_number:03d}.png"


def _image_extension(image_bytes: bytes) -> str:
    if image_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if image_bytes.startswith(b"\xff\xd8\xff"):
        return "jpg"
    if image_bytes.startswith(b"GIF87a") or image_bytes.startswith(b"GIF89a"):
        return "gif"
    if image_bytes[:4] == b"RIFF" and image_bytes[8:12] == b"WEBP":
        return "webp"
    return "png"


def _max_page_coverage(page: fitz.Page, xref: int) -> float:
    page_area = page.rect.width * page.rect.height
    if page_area <= 0:
        return 0.0

    max_coverage = 0.0
    for rect in page.get_image_rects(xref):
        coverage = (rect.width * rect.height) / page_area
        max_coverage = max(max_coverage, coverage)
    return max_coverage


def _is_page_background(coverage: float, threshold: float) -> bool:
    return coverage >= threshold


def _render_page_snapshot(
    page: fitz.Page,
    output_path: Path,
    dpi: int,
) -> None:
    zoom = dpi / 72.0
    matrix = fitz.Matrix(zoom, zoom)
    pixmap = page.get_pixmap(matrix=matrix, alpha=False)
    pixmap.save(output_path)


def extract_pdf(
    pdf_path: Path,
    text_output_dir: Path,
    images_output_dir: Path,
    page_renders_output_dir: Path | None = None,
    skip_page_background_images: bool = True,
    page_background_threshold: float = 0.85,
    render_pages_without_text: bool = False,
    page_render_dpi: int = 150,
) -> dict:
    """
    Extract page-wise text and meaningful images from a PDF.

    Scanned PDFs often store each page as one or two full-page JPEG2000
    layers (image + soft mask). Those backgrounds are skipped by default so
    ``image_count`` reflects inline figures only, not duplicate page scans.

    Returns metadata dict suitable for writing to metadata.json.
    """
    doc_id = _document_id(pdf_path)
    doc_text_dir = text_output_dir / doc_id
    doc_images_dir = images_output_dir / doc_id
    doc_text_dir.mkdir(parents=True, exist_ok=True)
    doc_images_dir.mkdir(parents=True, exist_ok=True)

    doc_page_renders_dir: Path | None = None
    if render_pages_without_text:
        if page_renders_output_dir is None:
            page_renders_output_dir = images_output_dir.parent / "page_renders"
        doc_page_renders_dir = page_renders_output_dir / doc_id
        doc_page_renders_dir.mkdir(parents=True, exist_ok=True)

    pages_metadata: list[dict] = []
    total_images = 0
    total_background_skipped = 0
    total_page_renders = 0
    total_chars = 0

    with fitz.open(pdf_path) as document:
        for page_index in range(document.page_count):
            page_number = page_index + 1
            page = document[page_index]

            text = page.get_text("text").strip()
            text_file = _page_text_filename(page_number)
            (doc_text_dir / text_file).write_text(text, encoding="utf-8")
            total_chars += len(text)

            page_images: list[str] = []
            background_skipped = 0
            seen_xrefs: set[int] = set()
            figure_index = 0

            for image_info in page.get_images(full=True):
                xref = image_info[0]
                if xref in seen_xrefs:
                    background_skipped += 1
                    continue
                seen_xrefs.add(xref)

                coverage = _max_page_coverage(page, xref)
                is_background = _is_page_background(coverage, page_background_threshold)
                if skip_page_background_images and is_background:
                    background_skipped += 1
                    continue

                try:
                    base_image = document.extract_image(xref)
                except Exception:
                    continue

                image_bytes = base_image.get("image")
                if not image_bytes:
                    continue

                extension = base_image.get("ext") or _image_extension(image_bytes)
                image_file = _image_filename(page_number, figure_index, extension)
                (doc_images_dir / image_file).write_bytes(image_bytes)
                page_images.append(image_file)
                figure_index += 1
                total_images += 1

            total_background_skipped += background_skipped

            page_render_file: str | None = None
            if render_pages_without_text and not text and doc_page_renders_dir is not None:
                page_render_file = _page_render_filename(page_number)
                _render_page_snapshot(
                    page,
                    doc_page_renders_dir / page_render_file,
                    page_render_dpi,
                )
                total_page_renders += 1

            page_entry: dict = {
                "page_number": page_number,
                "text_file": text_file,
                "char_count": len(text),
                "image_count": len(page_images),
                "images": page_images,
                "background_images_skipped": background_skipped,
            }
            if page_render_file is not None:
                page_entry["page_render"] = page_render_file

            pages_metadata.append(page_entry)

        metadata = {
            "document_id": doc_id,
            "source_file": str(pdf_path.resolve()),
            "filename": pdf_path.name,
            "page_count": document.page_count,
            "extracted_at": datetime.now(timezone.utc).isoformat(),
            "text_dir": str(doc_text_dir.resolve()),
            "images_dir": str(doc_images_dir.resolve()),
            "extraction_notes": {
                "skip_page_background_images": skip_page_background_images,
                "page_background_threshold": page_background_threshold,
                "description": (
                    "image_count counts inline figures only. Full-page scan layers "
                    "(common in digitized books) are recorded in background_images_skipped."
                ),
            },
            "pages": pages_metadata,
            "stats": {
                "total_images": total_images,
                "total_background_images_skipped": total_background_skipped,
                "total_page_renders": total_page_renders,
                "total_chars": total_chars,
            },
        }

        if doc_page_renders_dir is not None:
            metadata["page_renders_dir"] = str(doc_page_renders_dir.resolve())

    metadata_path = doc_text_dir / "metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    metadata["metadata_file"] = str(metadata_path.resolve())

    return metadata
