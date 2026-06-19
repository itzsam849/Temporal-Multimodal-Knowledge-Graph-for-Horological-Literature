"""OpenAI CLIP captioning for horological images."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image, UnidentifiedImageError
from transformers import CLIPModel, CLIPProcessor

from multimodal.prompts import HOROLOGY_CLIP_PROMPTS

logger = logging.getLogger(__name__)


class CLIPCaptionError(Exception):
    """Raised when CLIP captioning fails."""


@dataclass
class CLIPCaptionResult:
    primary_caption: str
    description: str
    top_captions: list[dict[str, float]]
    image_embedding: list[float] | None = None


class CLIPImageCaptioner:
    """
    Generate captions for watch/horology images using OpenAI CLIP.

    Uses zero-shot prompt scoring: the model ranks domain-specific text
    prompts against each image and returns the best matches.
    """

    def __init__(
        self,
        model_name: str = "openai/clip-vit-base-patch32",
        prompts: tuple[str, ...] = HOROLOGY_CLIP_PROMPTS,
        top_k: int = 3,
        store_embeddings: bool = True,
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.prompts = prompts
        self.top_k = top_k
        self.store_embeddings = store_embeddings
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._model: CLIPModel | None = None
        self._processor: CLIPProcessor | None = None

    def load_model(self) -> None:
        if self._model is not None:
            return
        logger.info("Loading CLIP model %s on %s", self.model_name, self.device)
        self._processor = CLIPProcessor.from_pretrained(self.model_name)
        self._model = CLIPModel.from_pretrained(self.model_name)
        self._model.to(self.device)
        self._model.eval()

    @property
    def model(self) -> CLIPModel:
        if self._model is None:
            self.load_model()
        assert self._model is not None
        return self._model

    @property
    def processor(self) -> CLIPProcessor:
        if self._processor is None:
            self.load_model()
        assert self._processor is not None
        return self._processor

    @staticmethod
    def _load_image(image_path: Path) -> Image.Image:
        if not image_path.exists():
            raise CLIPCaptionError(f"Image not found: {image_path}")
        try:
            return Image.open(image_path).convert("RGB")
        except UnidentifiedImageError as exc:
            raise CLIPCaptionError(f"Unsupported or corrupt image: {image_path}") from exc

    def _build_description(
        self,
        primary_caption: str,
        top_captions: list[dict[str, float]],
        source_caption: str | None,
        figure_number: str | None,
        page_number: int,
    ) -> str:
        parts: list[str] = []
        if figure_number:
            parts.append(f"Figure {figure_number}")
        parts.append(f"page {page_number}")
        parts.append(primary_caption)
        if source_caption and source_caption.lower() != "full-page plate (minimal text on page)":
            parts.append(source_caption)
        elif len(top_captions) > 1:
            parts.append(top_captions[1]["caption"])
        return ". ".join(parts) + "."

    def _score_image(
        self,
        image: Image.Image,
    ) -> tuple[list[dict[str, float]], list[float] | None]:
        """Run CLIP forward pass for one image against all prompts."""
        with torch.no_grad():
            inputs = self.processor(
                text=list(self.prompts),
                images=image,
                return_tensors="pt",
                padding=True,
            )
            inputs = {key: value.to(self.device) for key, value in inputs.items()}
            outputs = self.model(**inputs)

            logits = outputs.logits_per_image[0]
            probabilities = logits.softmax(dim=0)
            top_values, top_indices = torch.topk(
                probabilities, k=min(self.top_k, len(self.prompts))
            )

            top_captions = [
                {
                    "caption": self.prompts[index.item()],
                    "score": round(value.item(), 6),
                }
                for value, index in zip(top_values, top_indices)
            ]

            embedding: list[float] | None = None
            if self.store_embeddings:
                image_features = outputs.image_embeds[0]
                image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)
                embedding = [round(float(x), 6) for x in image_features.cpu().tolist()]

        return top_captions, embedding

    def caption_image(
        self,
        image_path: Path,
        *,
        source_caption: str | None = None,
        figure_number: str | None = None,
        page_number: int = 0,
    ) -> CLIPCaptionResult:
        """Score an image against horological prompts and return captions."""
        image = self._load_image(image_path)
        top_captions, embedding = self._score_image(image)

        primary_caption = top_captions[0]["caption"]
        description = self._build_description(
            primary_caption,
            top_captions,
            source_caption,
            figure_number,
            page_number,
        )

        return CLIPCaptionResult(
            primary_caption=primary_caption,
            description=description,
            top_captions=top_captions,
            image_embedding=embedding,
        )

    def caption_batch(
        self,
        image_paths: list[Path],
        *,
        source_captions: list[str | None] | None = None,
        figure_numbers: list[str | None] | None = None,
        page_numbers: list[int] | None = None,
    ) -> list[CLIPCaptionResult]:
        """Caption multiple images (one CLIP forward pass per image)."""
        if not image_paths:
            return []

        source_captions = source_captions or [None] * len(image_paths)
        figure_numbers = figure_numbers or [None] * len(image_paths)
        page_numbers = page_numbers or [0] * len(image_paths)

        results: list[CLIPCaptionResult] = []
        for image_path, source_caption, figure_number, page_number in zip(
            image_paths, source_captions, figure_numbers, page_numbers
        ):
            image = self._load_image(image_path)
            top_captions, embedding = self._score_image(image)

            primary_caption = top_captions[0]["caption"]
            description = self._build_description(
                primary_caption,
                top_captions,
                source_caption,
                figure_number,
                page_number,
            )

            results.append(
                CLIPCaptionResult(
                    primary_caption=primary_caption,
                    description=description,
                    top_captions=top_captions,
                    image_embedding=embedding,
                )
            )

        return results

    def encode_text(self, text: str) -> list[float]:
        """Encode natural-language text into a normalized CLIP text vector."""
        vectors = self.encode_texts([text])
        return vectors[0]

    def encode_texts(self, texts: list[str]) -> list[list[float]]:
        """Encode multiple texts with CLIP truncation (max 77 tokens)."""
        if not texts:
            return []

        self.load_model()
        cleaned = [text.strip() or "horological illustration" for text in texts]

        with torch.no_grad():
            inputs = self.processor(
                text=cleaned,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=77,
            )
            inputs = {key: value.to(self.device) for key, value in inputs.items()}
            text_outputs = self.model.text_model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs.get("attention_mask"),
            )
            pooled = text_outputs.pooler_output
            if pooled is None:
                pooled = text_outputs.last_hidden_state[:, 0]
            features = self.model.text_projection(pooled)
            features = features / features.norm(p=2, dim=-1, keepdim=True)
            return [
                [round(float(x), 6) for x in row.cpu().tolist()] for row in features
            ]

    @staticmethod
    def semantic_caption_text(record: dict) -> str:
        """
        Best short text for semantic matching.

        Prefers the book's figure caption (mentions chronograph, escapement, etc.)
        over generic CLIP prompt labels.
        """
        source = (record.get("source_caption") or "").strip()
        placeholder = "full-page plate (minimal text on page)"
        if source and source.lower() != placeholder:
            return source
        return (
            record.get("clip_description")
            or record.get("clip_primary_caption")
            or "horological technical illustration"
        )
