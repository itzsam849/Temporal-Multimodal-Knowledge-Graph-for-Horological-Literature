"""Phase 2: Horological entity extraction with spaCy EntityRuler."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import spacy
from spacy.language import Language
from spacy.pipeline import EntityRuler

from knowledge_graph.chunk_loader import TextChunk
from knowledge_graph.config import KnowledgeGraphConfig
from knowledge_graph.patterns import build_entity_ruler_patterns
from knowledge_graph.schema import ENTITY_TYPE_TO_LABEL


ALLOWED_ENTITY_TYPES = frozenset(ENTITY_TYPE_TO_LABEL.keys())


@dataclass(frozen=True)
class ExtractedEntity:
    entity: str
    entity_type: str
    label: str
    chunk_id: str
    page: int
    document_id: str
    document_name: str
    start_char: int
    end_char: int

    def to_dict(self) -> dict:
        return {
            "entity": self.entity,
            "type": self.entity_type,
            "label": self.label,
            "chunk_id": self.chunk_id,
            "page": self.page,
            "document_id": self.document_id,
            "document_name": self.document_name,
            "start_char": self.start_char,
            "end_char": self.end_char,
        }

    @property
    def normalized_key(self) -> str:
        return f"{self.label}::{self.entity.strip().lower()}"


@dataclass
class HorologyEntityExtractor:
    """Extract domain-specific horological entities from text chunks."""

    config: KnowledgeGraphConfig
    nlp: Language | None = None
    _entities: list[ExtractedEntity] = field(default_factory=list, init=False)

    def load_spacy(self) -> Language:
        if self.nlp is not None:
            return self.nlp

        try:
            nlp = spacy.load(self.config.spacy_model, disable=["ner"])
        except OSError as exc:
            raise RuntimeError(
                f"spaCy model '{self.config.spacy_model}' not found. "
                f"Run: python -m spacy download {self.config.spacy_model}"
            ) from exc

        if "entity_ruler" in nlp.pipe_names:
            nlp.remove_pipe("entity_ruler")

        ruler: EntityRuler = nlp.add_pipe("entity_ruler")
        ruler.add_patterns(build_entity_ruler_patterns())
        self.nlp = nlp
        return nlp

    @staticmethod
    def _clean_entity_text(text: str) -> str:
        cleaned = re.sub(r"\s+", " ", text).strip(" ,.;:")
        return cleaned

    def extract_from_chunk(self, chunk: TextChunk) -> list[ExtractedEntity]:
        nlp = self.load_spacy()
        doc = nlp(chunk.text)
        found: list[ExtractedEntity] = []

        for ent in doc.ents:
            if ent.label_ not in ALLOWED_ENTITY_TYPES:
                continue
            entity_text = self._clean_entity_text(ent.text)
            if len(entity_text) < self.config.min_entity_length:
                continue
            entity_type = ent.label_
            neo4j_label = ENTITY_TYPE_TO_LABEL.get(entity_type, entity_type)
            found.append(
                ExtractedEntity(
                    entity=entity_text,
                    entity_type=entity_type,
                    label=neo4j_label,
                    chunk_id=chunk.chunk_id,
                    page=chunk.page,
                    document_id=chunk.document_id,
                    document_name=chunk.document_name,
                    start_char=ent.start_char,
                    end_char=ent.end_char,
                )
            )

        # Rule-based year fallback
        for match in re.finditer(r"\b(1[5-9]\d{2}|20\d{2})\b", chunk.text):
            year = match.group(1)
            found.append(
                ExtractedEntity(
                    entity=year,
                    entity_type="Year",
                    label=ENTITY_TYPE_TO_LABEL["Year"],
                    chunk_id=chunk.chunk_id,
                    page=chunk.page,
                    document_id=chunk.document_id,
                    document_name=chunk.document_name,
                    start_char=match.start(),
                    end_char=match.end(),
                )
            )

        return self._dedupe_chunk_entities(found)

    def _dedupe_chunk_entities(self, entities: list[ExtractedEntity]) -> list[ExtractedEntity]:
        seen: set[tuple[str, str, int, int]] = set()
        unique: list[ExtractedEntity] = []
        for entity in entities:
            key = (entity.normalized_key, entity.chunk_id, entity.start_char, entity.end_char)
            if key in seen:
                continue
            seen.add(key)
            unique.append(entity)
        return unique

    def extract_from_chunks(self, chunks: list[TextChunk]) -> list[ExtractedEntity]:
        self._entities = []
        for chunk in chunks:
            self._entities.extend(self.extract_from_chunk(chunk))
        return self.merge_global_entities(self._entities)

    @staticmethod
    def merge_global_entities(entities: list[ExtractedEntity]) -> list[ExtractedEntity]:
        """Merge duplicate entities across chunks while keeping provenance."""
        merged: dict[str, ExtractedEntity] = {}
        provenance: dict[str, list[dict]] = {}

        for entity in entities:
            key = entity.normalized_key
            provenance.setdefault(key, []).append(
                {
                    "chunk_id": entity.chunk_id,
                    "page": entity.page,
                    "document_id": entity.document_id,
                }
            )
            if key not in merged:
                merged[key] = entity

        results: list[ExtractedEntity] = []
        for key, entity in merged.items():
            results.append(entity)
        return sorted(results, key=lambda item: (item.label, item.entity.lower()))

    def save_entities(self, entities: list[ExtractedEntity], output_path: Path | None = None) -> Path:
        self.config.ensure_directories()
        path = output_path or (self.config.graphs_dir / "entities.json")
        payload = {
            "entity_count": len(entities),
            "entities": [entity.to_dict() for entity in entities],
        }
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return path
