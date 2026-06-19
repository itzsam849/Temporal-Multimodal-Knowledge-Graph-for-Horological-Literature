"""Pipeline: CLIP captions + searchable image metadata linked to PDF pages."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from multimodal.clip_captioner import CLIPCaptionError, CLIPImageCaptioner
from multimodal.config import CLIPConfig
from multimodal.semantic_search import ImageSemanticSearch, SemanticSearchError

logger = logging.getLogger(__name__)


@dataclass
class ImageUnderstandingPipeline:
    """
    Generate CLIP captions for extracted horological images and build
    searchable metadata linked back to source PDF pages.
    """

    config: CLIPConfig = field(default_factory=CLIPConfig.from_project_root)
    captioner: CLIPImageCaptioner | None = None
    _records: list[dict] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        if self.captioner is None:
            self.captioner = CLIPImageCaptioner(
                model_name=self.config.model_name,
                top_k=self.config.top_k,
                store_embeddings=self.config.store_embeddings,
            )

    def _iter_image_metadata_files(self) -> list[Path]:
        if not self.config.image_metadata_dir.exists():
            return []
        return sorted(self.config.image_metadata_dir.glob("*_images.json"))

    @staticmethod
    def _build_search_text(record: dict) -> str:
        parts = [
            record.get("pdf_name", ""),
            f"page {record.get('page_number', '')}",
            record.get("figure_number") and f"figure {record['figure_number']}",
            record.get("source_caption", ""),
            record.get("clip_primary_caption", ""),
            record.get("clip_description", ""),
        ]
        for item in record.get("clip_top_captions", []):
            parts.append(item.get("caption", ""))
        return " ".join(part for part in parts if part).lower()

    def _process_metadata_file(self, metadata_path: Path) -> dict:
        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        document_id = metadata_path.stem.replace("_images", "")
        images_dir = self.config.images_dir / document_id

        pdf_name = payload.get("pdf_name", f"{document_id}.pdf")
        pdf_path = payload.get("pdf_path", "")

        document_record = {
            "document_id": document_id,
            "pdf_name": pdf_name,
            "pdf_path": pdf_path,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "model": self.config.model_name,
            "total_images": 0,
            "images": [],
            "errors": [],
        }

        images = payload.get("images", [])
        batch_size = self.config.batch_size

        for start in range(0, len(images), batch_size):
            batch = images[start : start + batch_size]
            paths: list[Path] = []
            valid_batch: list[dict] = []

            for image_meta in batch:
                image_path = images_dir / image_meta["image_filename"]
                if not image_path.exists():
                    message = (
                        f"Missing image file for {image_meta['image_id']}: "
                        f"{image_path.name}"
                    )
                    logger.warning(message)
                    document_record["errors"].append(message)
                    continue
                paths.append(image_path)
                valid_batch.append(image_meta)

            if not paths:
                continue

            try:
                assert self.captioner is not None
                caption_results = self.captioner.caption_batch(
                    paths,
                    source_captions=[item.get("caption") for item in valid_batch],
                    figure_numbers=[item.get("figure_number") for item in valid_batch],
                    page_numbers=[item.get("page_number", 0) for item in valid_batch],
                )
            except CLIPCaptionError as exc:
                document_record["errors"].append(str(exc))
                continue
            except Exception as exc:
                message = f"CLIP batch failed at index {start}: {exc}"
                logger.exception(message)
                document_record["errors"].append(message)
                continue

            for image_meta, image_path, clip_result in zip(
                valid_batch, paths, caption_results
            ):
                record = {
                    "image_id": image_meta["image_id"],
                    "document_id": document_id,
                    "pdf_name": pdf_name,
                    "pdf_path": pdf_path,
                    "page_number": image_meta["page_number"],
                    "figure_number": image_meta.get("figure_number"),
                    "image_filename": image_meta["image_filename"],
                    "image_path": str(image_path.resolve()),
                    "width": image_meta.get("width"),
                    "height": image_meta.get("height"),
                    "source_caption": image_meta.get("caption"),
                    "extraction_method": image_meta.get("extraction_method"),
                    "clip_primary_caption": clip_result.primary_caption,
                    "clip_description": clip_result.description,
                    "clip_top_captions": clip_result.top_captions,
                }
                if clip_result.image_embedding is not None:
                    record["clip_embedding"] = clip_result.image_embedding
                    record["clip_embedding_dim"] = len(clip_result.image_embedding)

                record["semantic_caption_text"] = self.captioner.semantic_caption_text(record)
                record["search_text"] = self._build_search_text(record)
                document_record["images"].append(record)
                self._records.append(record)

        document_record["total_images"] = len(document_record["images"])
        self._attach_text_embeddings(document_record["images"])
        return document_record

    def _attach_text_embeddings(self, images: list[dict]) -> None:
        """Precompute CLIP text embeddings from figure captions."""
        if not images:
            return
        assert self.captioner is not None
        texts = [self.captioner.semantic_caption_text(image) for image in images]
        vectors = self.captioner.encode_texts(texts)
        for image, vector in zip(images, vectors):
            image["text_embedding"] = vector

    def process_all(self, metadata_files: list[Path] | None = None) -> list[dict]:
        """Run CLIP captioning for all image metadata files."""
        self.config.ensure_directories()
        self._records = []

        targets = metadata_files or self._iter_image_metadata_files()
        if not targets:
            logger.warning("No image metadata files found in %s", self.config.image_metadata_dir)
            return []

        assert self.captioner is not None
        self.captioner.load_model()

        results: list[dict] = []
        for metadata_path in targets:
            logger.info("Processing %s", metadata_path.name)
            document_result = self._process_metadata_file(metadata_path)
            output_path = self.config.clip_captions_dir / (
                f"{document_result['document_id']}_clip.json"
            )
            output_path.write_text(
                json.dumps(document_result, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            document_result["output_file"] = str(output_path.resolve())
            results.append(document_result)

        self._save_search_index(results)
        self._save_semantic_index()
        return results

    def _semantic_searcher(self) -> ImageSemanticSearch:
        assert self.captioner is not None
        return ImageSemanticSearch(self.config, self.captioner)

    def _save_semantic_index(self) -> Path | None:
        try:
            searcher = self._semantic_searcher()
            return searcher.save_embedding_index()
        except SemanticSearchError as exc:
            logger.warning(str(exc))
            return None

    def _save_search_index(self, documents: list[dict]) -> Path:
        index = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "model": self.config.model_name,
            "document_count": len(documents),
            "image_count": len(self._records),
            "records": [
                {
                    "image_id": record["image_id"],
                    "document_id": record["document_id"],
                    "pdf_name": record["pdf_name"],
                    "pdf_path": record["pdf_path"],
                    "page_number": record["page_number"],
                    "figure_number": record.get("figure_number"),
                    "image_filename": record.get("image_filename"),
                    "image_path": record["image_path"],
                    "clip_primary_caption": record["clip_primary_caption"],
                    "clip_description": record["clip_description"],
                    "source_caption": record.get("source_caption"),
                    "search_text": record["search_text"],
                    "has_embedding": "clip_embedding" in record,
                }
                for record in self._records
            ],
        }

        index_path = self.config.clip_metadata_dir / "searchable_image_index.json"
        index_path.write_text(
            json.dumps(index, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return index_path

    def _ensure_keyword_records(self) -> None:
        if self._records:
            return
        index_path = self.config.clip_metadata_dir / "searchable_image_index.json"
        if index_path.exists():
            payload = json.loads(index_path.read_text(encoding="utf-8"))
            self._records = payload.get("records", [])

    def search_keyword(self, query: str, limit: int = 10) -> list[dict]:
        """Keyword search over pre-built ``search_text`` fields."""
        query_terms = query.lower().split()
        if not query_terms:
            return []

        self._ensure_keyword_records()

        scored: list[tuple[int, dict]] = []
        for record in self._records:
            haystack = record.get("search_text", "")
            score = sum(term in haystack for term in query_terms)
            if score:
                scored.append((score, record))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            {**self._slim_record(record, score), "search_type": "keyword"}
            for score, record in scored[:limit]
        ]

    def search_semantic(self, query: str, limit: int = 10) -> list[dict]:
        """Semantic search using CLIP text-image embedding similarity."""
        assert self.captioner is not None
        self.captioner.load_model()
        searcher = self._semantic_searcher()
        return searcher.semantic_search(query, limit=limit)

    def search_hybrid(self, query: str, limit: int = 10) -> list[dict]:
        """Hybrid search: keyword + semantic fused with Reciprocal Rank Fusion."""
        keyword_results = self.search_keyword(query, limit=max(limit * 3, 20))
        assert self.captioner is not None
        self.captioner.load_model()
        searcher = self._semantic_searcher()
        return searcher.hybrid_search(query, keyword_results, limit=limit)

    def search(
        self,
        query: str,
        limit: int = 10,
        mode: str = "hybrid",
    ) -> list[dict]:
        """
        Search image metadata.

        Modes: ``keyword``, ``semantic``, ``hybrid`` (default).
        """
        if mode == "keyword":
            return self.search_keyword(query, limit=limit)
        if mode == "semantic":
            return self.search_semantic(query, limit=limit)
        if mode == "hybrid":
            return self.search_hybrid(query, limit=limit)
        raise ValueError(f"Unknown search mode: {mode}")

    @staticmethod
    def _slim_record(record: dict, score: int | None = None) -> dict:
        """Return a concise view suitable for CLI display."""
        image_filename = record.get("image_filename")
        if not image_filename and record.get("image_path"):
            image_filename = Path(record["image_path"]).name

        slim = {
            "image_id": record.get("image_id"),
            "pdf_name": record.get("pdf_name"),
            "page_number": record.get("page_number"),
            "figure_number": record.get("figure_number"),
            "image_filename": image_filename,
            "clip_primary_caption": record.get("clip_primary_caption"),
            "clip_description": record.get("clip_description"),
            "source_caption": record.get("source_caption"),
        }
        if score is not None:
            slim["match_score"] = score
        return slim