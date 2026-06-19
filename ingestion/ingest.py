from pathlib import Path

from ingestion.config import IngestionConfig
from ingestion.pdf_reader import extract_pdf


def _iter_pdfs(data_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in data_dir.iterdir()
        if path.is_file() and path.suffix.lower() == ".pdf"
    )


def _extract_kwargs(config: IngestionConfig) -> dict:
    return {
        "text_output_dir": config.text_dir,
        "images_output_dir": config.images_dir,
        "page_renders_output_dir": config.page_renders_dir,
        "skip_page_background_images": config.skip_page_background_images,
        "page_background_threshold": config.page_background_threshold,
        "render_pages_without_text": config.render_pages_without_text,
        "page_render_dpi": config.page_render_dpi,
    }


def ingest_pdf(pdf_path: Path, config: IngestionConfig | None = None) -> dict:
    """Ingest a single PDF and return its metadata."""
    cfg = config or IngestionConfig.from_project_root()
    cfg.ensure_directories()

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(f"Not a PDF file: {pdf_path}")

    return extract_pdf(pdf_path=pdf_path, **_extract_kwargs(cfg))


def ingest_all(config: IngestionConfig | None = None) -> list[dict]:
    """Ingest every PDF in the data folder."""
    cfg = config or IngestionConfig.from_project_root()
    cfg.ensure_directories()

    pdf_files = _iter_pdfs(cfg.data_dir)
    if not pdf_files:
        return []

    kwargs = _extract_kwargs(cfg)
    return [extract_pdf(pdf_path=pdf_path, **kwargs) for pdf_path in pdf_files]
