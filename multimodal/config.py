from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CLIPConfig:
    """Paths and settings for CLIP image understanding."""

    project_root: Path
    extracted_dir: Path
    images_dir: Path
    image_metadata_dir: Path
    clip_captions_dir: Path
    clip_metadata_dir: Path
    model_name: str = "openai/clip-vit-base-patch32"
    top_k: int = 3
    batch_size: int = 8
    store_embeddings: bool = True
    semantic_image_weight: float = 0.35
    semantic_text_weight: float = 0.65
    clip_max_text_tokens: int = 77

    @classmethod
    def from_project_root(
        cls,
        project_root: Path | None = None,
        model_name: str = "openai/clip-vit-base-patch32",
    ) -> "CLIPConfig":
        root = (project_root or Path(__file__).resolve().parents[1]).resolve()
        extracted = root / "extracted"
        return cls(
            project_root=root,
            extracted_dir=extracted,
            images_dir=extracted / "images",
            image_metadata_dir=extracted / "image_metadata",
            clip_captions_dir=extracted / "clip_captions",
            clip_metadata_dir=extracted / "clip_metadata",
            model_name=model_name,
        )

    def ensure_directories(self) -> None:
        self.clip_captions_dir.mkdir(parents=True, exist_ok=True)
        self.clip_metadata_dir.mkdir(parents=True, exist_ok=True)
