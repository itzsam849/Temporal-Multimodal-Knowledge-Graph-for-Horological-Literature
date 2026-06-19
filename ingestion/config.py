from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class IngestionConfig:
    """Paths and settings for PDF ingestion."""

    project_root: Path
    data_dir: Path
    extracted_dir: Path
    text_dir: Path
    images_dir: Path
    page_renders_dir: Path
    skip_page_background_images: bool = True
    page_background_threshold: float = 0.85
    render_pages_without_text: bool = False
    page_render_dpi: int = 150

    @classmethod
    def from_project_root(cls, project_root: Path | None = None) -> "IngestionConfig":
        root = (project_root or Path(__file__).resolve().parents[1]).resolve()
        extracted = root / "extracted"
        return cls(
            project_root=root,
            data_dir=root / "data",
            extracted_dir=extracted,
            text_dir=extracted / "text",
            images_dir=extracted / "images",
            page_renders_dir=extracted / "page_renders",
        )

    def ensure_directories(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.text_dir.mkdir(parents=True, exist_ok=True)
        self.images_dir.mkdir(parents=True, exist_ok=True)
        if self.render_pages_without_text:
            self.page_renders_dir.mkdir(parents=True, exist_ok=True)
