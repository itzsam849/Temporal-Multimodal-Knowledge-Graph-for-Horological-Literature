"""Phase 3: Horological relationship extraction."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from knowledge_graph.chunk_loader import TextChunk
from knowledge_graph.config import KnowledgeGraphConfig
from knowledge_graph.entity_extractor import ExtractedEntity, HorologyEntityExtractor
from knowledge_graph.schema import (
    REL_CONTAINS,
    REL_DEVELOPED_BY,
    REL_EVOLVED_FROM,
    REL_INTRODUCED,
    REL_INTRODUCED_IN,
    REL_INVENTED_BY,
    REL_MENTIONED_IN,
    REL_PART_OF,
    REL_REGULATES,
    REL_RELATED_TO,
    REL_REPLACED_BY,
    REL_USES,
    REL_WORKS_WITH,
)


@dataclass(frozen=True)
class ExtractedRelationship:
    source: str
    source_label: str
    relation: str
    target: str
    target_label: str
    chunk_id: str
    page: int
    document_id: str
    document_name: str
    evidence: str

    def to_dict(self) -> dict:
        return {
            "source": self.source,
            "source_label": self.source_label,
            "relation": self.relation,
            "target": self.target,
            "target_label": self.target_label,
            "chunk_id": self.chunk_id,
            "page": self.page,
            "document_id": self.document_id,
            "document_name": self.document_name,
            "evidence": self.evidence,
        }


RELATION_PATTERNS: list[tuple[str, re.Pattern[str], str, str]] = [
  # (relation, regex, source_group, target_group)
  (
      REL_INTRODUCED,
      re.compile(
          r"(?P<source>[A-Z][A-Za-z0-9\-\.\s]{1,40}?)\s+introduced\s+(?:the\s+)?(?P<target>[A-Za-z][A-Za-z0-9\-\.\s]{1,50})",
          re.IGNORECASE,
      ),
      "source",
      "target",
  ),
  (
      REL_INTRODUCED_IN,
      re.compile(
          r"(?P<source>[A-Za-z][A-Za-z0-9\-\.\s]{1,50}?)\s+(?:was\s+)?introduced\s+in\s+(?P<target>1[5-9]\d{2}|20\d{2})",
          re.IGNORECASE,
      ),
      "source",
      "target",
  ),
  (
      REL_REGULATES,
      re.compile(
          r"(?P<source>[A-Za-z][A-Za-z0-9\-\.\s]{1,40}?)\s+regulates?\s+(?:the\s+)?(?P<target>[A-Za-z][A-Za-z0-9\-\.\s]{1,50})",
          re.IGNORECASE,
      ),
      "source",
      "target",
  ),
  (
      REL_WORKS_WITH,
      re.compile(
          r"(?P<source>[A-Za-z][A-Za-z0-9\-\.\s]{1,40}?)\s+works?\s+with\s+(?:the\s+)?(?P<target>[A-Za-z][A-Za-z0-9\-\.\s]{1,50})",
          re.IGNORECASE,
      ),
      "source",
      "target",
  ),
  (
      REL_PART_OF,
      re.compile(
          r"(?P<source>[A-Za-z][A-Za-z0-9\-\.\s]{1,40}?)\s+is\s+part\s+of\s+(?:the\s+)?(?P<target>[A-Za-z][A-Za-z0-9\-\.\s]{1,50})",
          re.IGNORECASE,
      ),
      "source",
      "target",
  ),
  (
      REL_CONTAINS,
      re.compile(
          r"(?P<source>[A-Za-z][A-Za-z0-9\-\.\s]{1,40}?)\s+contains?\s+(?:the\s+)?(?P<target>[A-Za-z][A-Za-z0-9\-\.\s]{1,50})",
          re.IGNORECASE,
      ),
      "source",
      "target",
  ),
  (
      REL_USES,
      re.compile(
          r"(?P<source>[A-Za-z][A-Za-z0-9\-\.\s]{1,40}?)\s+uses?\s+(?:the\s+)?(?P<target>[A-Za-z][A-Za-z0-9\-\.\s]{1,50})",
          re.IGNORECASE,
      ),
      "source",
      "target",
  ),
  (
      REL_EVOLVED_FROM,
      re.compile(
          r"(?P<source>[A-Za-z][A-Za-z0-9\-\.\s]{1,40}?)\s+evolved\s+from\s+(?:the\s+)?(?P<target>[A-Za-z][A-Za-z0-9\-\.\s]{1,50})",
          re.IGNORECASE,
      ),
      "source",
      "target",
  ),
  (
      REL_REPLACED_BY,
      re.compile(
          r"(?P<source>[A-Za-z][A-Za-z0-9\-\.\s]{1,40}?)\s+was\s+replaced\s+by\s+(?:the\s+)?(?P<target>[A-Za-z][A-Za-z0-9\-\.\s]{1,50})",
          re.IGNORECASE,
      ),
      "source",
      "target",
  ),
  (
      REL_INVENTED_BY,
      re.compile(
          r"(?P<source>[A-Za-z][A-Za-z0-9\-\.\s]{1,50}?)\s+(?:was\s+)?invented\s+by\s+(?P<target>[A-Z][A-Za-z\.\s]{2,40})",
          re.IGNORECASE,
      ),
      "source",
      "target",
  ),
  (
      REL_DEVELOPED_BY,
      re.compile(
          r"(?P<source>[A-Za-z][A-Za-z0-9\-\.\s]{1,50}?)\s+(?:was\s+)?developed\s+by\s+(?P<target>[A-Z][A-Za-z\.\s]{2,40})",
          re.IGNORECASE,
      ),
      "source",
      "target",
  ),
]


@dataclass
class RelationshipExtractor:
    """Extract horological relationships from chunks and entities."""

    config: KnowledgeGraphConfig
    entity_extractor: HorologyEntityExtractor
    _relationships: list[ExtractedRelationship] = field(default_factory=list, init=False)

    def _guess_label(self, text: str, entities: list[ExtractedEntity]) -> str:
        normalized = text.strip().lower()
        for entity in entities:
            if entity.entity.lower() == normalized:
                return entity.label
        if re.fullmatch(r"1[5-9]\d{2}|20\d{2}", text.strip()):
            return "Year"
        return "TechnicalConcept"

    def extract_from_chunk(
        self,
        chunk: TextChunk,
        entities: list[ExtractedEntity],
    ) -> list[ExtractedRelationship]:
        chunk_entities = [entity for entity in entities if entity.chunk_id == chunk.chunk_id]
        relationships: list[ExtractedRelationship] = []

        for relation, pattern, source_group, target_group in RELATION_PATTERNS:
            for match in pattern.finditer(chunk.text):
                source = HorologyEntityExtractor._clean_entity_text(match.group(source_group))
                target = HorologyEntityExtractor._clean_entity_text(match.group(target_group))
                if not source or not target or source.lower() == target.lower():
                    continue
                relationships.append(
                    ExtractedRelationship(
                        source=source,
                        source_label=self._guess_label(source, chunk_entities),
                        relation=relation,
                        target=target,
                        target_label=self._guess_label(target, chunk_entities),
                        chunk_id=chunk.chunk_id,
                        page=chunk.page,
                        document_id=chunk.document_id,
                        document_name=chunk.document_name,
                        evidence=match.group(0).strip(),
                    )
                )

        # Sentence-level co-occurrence between known entities (limited)
        nlp = self.entity_extractor.load_spacy()
        doc = nlp(chunk.text)
        for sent in doc.sents:
            sent_entities = [
                entity
                for entity in chunk_entities
                if entity.start_char >= sent.start_char and entity.end_char <= sent.end_char
            ]
            if len(sent_entities) < 2 or len(sent_entities) > 8:
                continue
            for i, left in enumerate(sent_entities):
                for right in sent_entities[i + 1 :]:
                    if left.normalized_key == right.normalized_key:
                        continue
                    relationships.append(
                        ExtractedRelationship(
                            source=left.entity,
                            source_label=left.label,
                            relation=REL_RELATED_TO,
                            target=right.entity,
                            target_label=right.label,
                            chunk_id=chunk.chunk_id,
                            page=chunk.page,
                            document_id=chunk.document_id,
                            document_name=chunk.document_name,
                            evidence=sent.text.strip()[:200],
                        )
                    )

        # Link entities to source text chunk
        for entity in chunk_entities:
            relationships.append(
                ExtractedRelationship(
                    source=entity.entity,
                    source_label=entity.label,
                    relation=REL_MENTIONED_IN,
                    target=chunk.chunk_id,
                    target_label="TextChunk",
                    chunk_id=chunk.chunk_id,
                    page=chunk.page,
                    document_id=chunk.document_id,
                    document_name=chunk.document_name,
                    evidence=f"Mentioned in {chunk.chunk_id}",
                )
            )

        return self._dedupe_relationships(relationships)

    @staticmethod
    def _dedupe_relationships(
        relationships: list[ExtractedRelationship],
    ) -> list[ExtractedRelationship]:
        seen: set[tuple[str, str, str, str, str]] = set()
        unique: list[ExtractedRelationship] = []
        for rel in relationships:
            key = (
                rel.source.lower(),
                rel.relation,
                rel.target.lower(),
                rel.chunk_id,
                rel.source_label,
            )
            if key in seen:
                continue
            seen.add(key)
            unique.append(rel)
        return unique

    def extract_from_chunks(
        self,
        chunks: list[TextChunk],
        entities: list[ExtractedEntity],
    ) -> list[ExtractedRelationship]:
        self._relationships = []
        for chunk in chunks:
            self._relationships.extend(self.extract_from_chunk(chunk, entities))
        return self._relationships

    def save_relationships(
        self,
        relationships: list[ExtractedRelationship],
        output_path: Path | None = None,
    ) -> Path:
        self.config.ensure_directories()
        path = output_path or (self.config.graphs_dir / "relationships.json")
        payload = {
            "relationship_count": len(relationships),
            "relationships": [rel.to_dict() for rel in relationships],
        }
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return path
