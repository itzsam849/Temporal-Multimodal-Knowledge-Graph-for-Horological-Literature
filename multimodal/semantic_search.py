"""Semantic and hybrid image search using CLIP embeddings."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from multimodal.clip_captioner import CLIPImageCaptioner
from multimodal.config import CLIPConfig

logger = logging.getLogger(__name__)


class SemanticSearchError(Exception):
    """Raised when semantic search cannot run."""


def cosine_similarity(query_vector: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Cosine similarity between one query vector and each row of matrix."""
    query_norm = np.linalg.norm(query_vector)
    if query_norm == 0:
        return np.zeros(matrix.shape[0])
    row_norms = np.linalg.norm(matrix, axis=1)
    row_norms[row_norms == 0] = 1.0
    return (matrix @ query_vector) / (row_norms * query_norm)


def reciprocal_rank_fusion(
    ranked_ids: list[list[str]],
    *,
    k: int = 60,
) -> list[tuple[str, float]]:
    """Combine multiple ranked lists using Reciprocal Rank Fusion."""
    scores: dict[str, float] = {}
    for ranking in ranked_ids:
        for rank, image_id in enumerate(ranking):
            scores[image_id] = scores.get(image_id, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


class ImageSemanticSearch:
    """
    Search horological images with multimodal CLIP similarity.

    Image-only CLIP similarity is weak on scanned technical line drawings.
    We combine:
      - image embedding similarity (visual)
      - text embedding similarity (figure captions from the book)
    """

    def __init__(self, config: CLIPConfig, captioner: CLIPImageCaptioner) -> None:
        self.config = config
        self.captioner = captioner
        self._records: list[dict] = []
        self._image_embeddings: np.ndarray | None = None
        self._text_embeddings: np.ndarray | None = None
        self._id_to_record: dict[str, dict] = {}

    def _ensure_text_embeddings(self) -> None:
        if self._text_embeddings is not None:
            return

        missing_indices = [
            index
            for index, record in enumerate(self._records)
            if not record.get("text_embedding")
        ]
        if not missing_indices:
            self._text_embeddings = np.array(
                [record["text_embedding"] for record in self._records],
                dtype=np.float32,
            )
            return

        logger.info("Computing caption text embeddings for %d images", len(missing_indices))
        self.captioner.load_model()
        caption_texts = [
            CLIPImageCaptioner.semantic_caption_text(self._records[index])
            for index in missing_indices
        ]
        vectors = self.captioner.encode_texts(caption_texts)
        for index, vector in zip(missing_indices, vectors):
            self._records[index]["text_embedding"] = vector
            self._records[index]["semantic_caption_text"] = CLIPImageCaptioner.semantic_caption_text(
                self._records[index]
            )

        self._text_embeddings = np.array(
            [record["text_embedding"] for record in self._records],
            dtype=np.float32,
        )

    def load_embeddings(self) -> int:
        """Load image records with CLIP embeddings from caption JSON files."""
        records: list[dict] = []
        for clip_file in sorted(self.config.clip_captions_dir.glob("*_clip.json")):
            payload = json.loads(clip_file.read_text(encoding="utf-8"))
            for item in payload.get("images", []):
                if item.get("clip_embedding"):
                    records.append(item)

        if not records:
            raise SemanticSearchError(
                "No CLIP embeddings found. Run captioning first:\n"
                "  python run_clip_captioning.py"
            )

        self._records = records
        self._id_to_record = {record["image_id"]: record for record in records}
        self._image_embeddings = np.array(
            [record["clip_embedding"] for record in records],
            dtype=np.float32,
        )
        self._ensure_text_embeddings()
        return len(records)

    def semantic_search(self, query: str, limit: int = 10) -> list[dict]:
        """Find images using combined visual + caption-text CLIP similarity."""
        if self._image_embeddings is None or not self._records:
            self.load_embeddings()

        assert self._image_embeddings is not None
        assert self._text_embeddings is not None

        query_vector = np.array(self.captioner.encode_text(query), dtype=np.float32)
        image_scores = cosine_similarity(query_vector, self._image_embeddings)
        text_scores = cosine_similarity(query_vector, self._text_embeddings)

        image_weight = self.config.semantic_image_weight
        text_weight = self.config.semantic_text_weight
        combined_scores = (image_weight * image_scores) + (text_weight * text_scores)

        ranked_indices = np.argsort(combined_scores)[::-1][:limit]
        results: list[dict] = []
        for index in ranked_indices:
            record = self._records[int(index)]
            results.append(
                {
                    **self._slim_record(record),
                    "semantic_score": round(float(combined_scores[index]), 6),
                    "image_score": round(float(image_scores[index]), 6),
                    "text_score": round(float(text_scores[index]), 6),
                    "semantic_caption_text": record.get("semantic_caption_text")
                    or CLIPImageCaptioner.semantic_caption_text(record),
                    "search_type": "semantic",
                }
            )
        return results

    @staticmethod
    def _slim_record(record: dict) -> dict:
        image_filename = record.get("image_filename")
        if not image_filename and record.get("image_path"):
            image_filename = Path(record["image_path"]).name
        return {
            "image_id": record.get("image_id"),
            "pdf_name": record.get("pdf_name"),
            "page_number": record.get("page_number"),
            "figure_number": record.get("figure_number"),
            "image_filename": image_filename,
            "clip_primary_caption": record.get("clip_primary_caption"),
            "clip_description": record.get("clip_description"),
            "source_caption": record.get("source_caption"),
        }

    def hybrid_search(
        self,
        query: str,
        keyword_results: list[dict],
        limit: int = 10,
        *,
        rrf_k: int = 60,
    ) -> list[dict]:
        """Combine keyword and semantic rankings with Reciprocal Rank Fusion."""
        semantic_results = self.semantic_search(query, limit=max(limit * 3, 20))

        keyword_ranking = [item["image_id"] for item in keyword_results if item.get("image_id")]
        semantic_ranking = [item["image_id"] for item in semantic_results if item.get("image_id")]

        if not keyword_ranking and not semantic_ranking:
            return []

        fused = reciprocal_rank_fusion(
            [ranking for ranking in (keyword_ranking, semantic_ranking) if ranking],
            k=rrf_k,
        )

        semantic_by_id = {item["image_id"]: item for item in semantic_results}
        keyword_by_id = {item["image_id"]: item for item in keyword_results}

        combined: list[dict] = []
        for image_id, fusion_score in fused[:limit]:
            base = self._id_to_record.get(image_id, {})
            result = self._slim_record(base) if base else {}
            if not result.get("image_id"):
                result = keyword_by_id.get(image_id) or semantic_by_id.get(image_id) or {
                    "image_id": image_id
                }

            result = dict(result)
            result["search_type"] = "hybrid"
            result["fusion_score"] = round(fusion_score, 6)
            if image_id in semantic_by_id:
                for key in ("semantic_score", "image_score", "text_score", "semantic_caption_text"):
                    if key in semantic_by_id[image_id]:
                        result[key] = semantic_by_id[image_id][key]
            if image_id in keyword_by_id:
                result["keyword_score"] = keyword_by_id[image_id].get("match_score")
            combined.append(result)

        return combined

    def save_embedding_index(self) -> Path:
        """Persist image + text embeddings for semantic search."""
        if self._image_embeddings is None or not self._records:
            self.load_embeddings()

        payload = {
            "model": self.config.model_name,
            "record_count": len(self._records),
            "embedding_dim": int(self._image_embeddings.shape[1])
            if self._image_embeddings is not None
            else 0,
            "semantic_image_weight": self.config.semantic_image_weight,
            "semantic_text_weight": self.config.semantic_text_weight,
            "records": [
                {
                    "image_id": record["image_id"],
                    "document_id": record.get("document_id"),
                    "page_number": record.get("page_number"),
                    "figure_number": record.get("figure_number"),
                    "semantic_caption_text": record.get("semantic_caption_text")
                    or CLIPImageCaptioner.semantic_caption_text(record),
                    "clip_embedding": record["clip_embedding"],
                    "text_embedding": record.get("text_embedding"),
                }
                for record in self._records
            ],
        }
        index_path = self.config.clip_metadata_dir / "semantic_embedding_index.json"
        index_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return index_path
