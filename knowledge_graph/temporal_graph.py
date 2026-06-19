"""Phase 4: Temporal knowledge graph construction."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from knowledge_graph.chunk_loader import TextChunk
from knowledge_graph.config import KnowledgeGraphConfig
from knowledge_graph.entity_extractor import ExtractedEntity
from knowledge_graph.relationship_extractor import ExtractedRelationship
from knowledge_graph.schema import (
    LABEL_YEAR,
    REL_EVOLVED_FROM,
    REL_INTRODUCED_IN,
    REL_PRECEDES,
    REL_REPLACED_BY,
    REL_SUCCEEDED_BY,
)


@dataclass(frozen=True)
class TemporalEvent:
    entity: str
    entity_label: str
    year: str
    chunk_id: str
    page: int
    document_id: str
    evidence: str

    def to_dict(self) -> dict:
        return {
            "entity": self.entity,
            "entity_label": self.entity_label,
            "year": self.year,
            "chunk_id": self.chunk_id,
            "page": self.page,
            "document_id": self.document_id,
            "evidence": self.evidence,
        }


@dataclass
class TemporalGraphBuilder:
    """Build temporal relationships from entities, years, and text."""

    config: KnowledgeGraphConfig
    _events: list[TemporalEvent] = field(default_factory=list, init=False)
    _temporal_relationships: list[ExtractedRelationship] = field(default_factory=list, init=False)

    # Known horological timeline anchors (supplement extraction)
    TIMELINE_ANCHORS: tuple[tuple[str, str, str], ...] = (
        ("Verge Escapement", "Component", "1750"),
        ("Lever Escapement", "Component", "1800"),
        ("Oyster Case", "Component", "1926"),
        ("Quartz Revolution", "HistoricalEvent", "1969"),
    )

    EVOLUTION_CHAIN: tuple[tuple[str, str], ...] = (
        ("Lever Escapement", "Verge Escapement"),
        ("Co-Axial Escapement", "Lever Escapement"),
        ("Detent Escapement", "Verge Escapement"),
    )

    def extract_year_entity_pairs(
        self,
        chunks: list[TextChunk],
        entities: list[ExtractedEntity],
    ) -> list[TemporalEvent]:
        events: list[TemporalEvent] = []
        entity_by_chunk: dict[str, list[ExtractedEntity]] = {}
        for entity in entities:
            if entity.entity_type == "Year":
                continue
            entity_by_chunk.setdefault(entity.chunk_id, []).append(entity)

        year_patterns = [
            re.compile(
                r"(?P<entity>[A-Za-z][A-Za-z0-9\-\.\s]{2,50}?)\s+(?:in|of|during|about|circa|c\.)\s+(?P<year>1[5-9]\d{2}|20\d{2})",
                re.IGNORECASE,
            ),
            re.compile(
                r"(?P<year>1[5-9]\d{2}|20\d{2})\s*[—\-–,]\s*(?P<entity>[A-Za-z][A-Za-z0-9\-\.\s]{2,50})",
                re.IGNORECASE,
            ),
            re.compile(
                r"(?P<entity>[A-Za-z][A-Za-z0-9\-\.\s]{2,50}?)\s+(?:was\s+)?introduced\s+in\s+(?P<year>1[5-9]\d{2}|20\d{2})",
                re.IGNORECASE,
            ),
        ]

        for chunk in chunks:
            chunk_entities = entity_by_chunk.get(chunk.chunk_id, [])
            for pattern in year_patterns:
                for match in pattern.finditer(chunk.text):
                    entity_text = match.group("entity").strip(" ,.;:")
                    year = match.group("year")
                    label = self._guess_label(entity_text, chunk_entities)
                    events.append(
                        TemporalEvent(
                            entity=entity_text,
                            entity_label=label,
                            year=year,
                            chunk_id=chunk.chunk_id,
                            page=chunk.page,
                            document_id=chunk.document_id,
                            evidence=match.group(0).strip(),
                        )
                    )

        # Add anchor events if mentioned in corpus
        corpus_text = " ".join(chunk.text.lower() for chunk in chunks)
        for entity, label, year in self.TIMELINE_ANCHORS:
            if entity.lower() in corpus_text:
                events.append(
                    TemporalEvent(
                        entity=entity,
                        entity_label=label,
                        year=year,
                        chunk_id="anchor",
                        page=0,
                        document_id="timeline_anchor",
                        evidence=f"Horological timeline anchor: {entity} ({year})",
                    )
                )

        self._events = self._dedupe_events(events)
        return self._events

    @staticmethod
    def _guess_label(text: str, entities: list[ExtractedEntity]) -> str:
        normalized = text.strip().lower()
        for entity in entities:
            if entity.entity.lower() == normalized:
                return entity.label
        return "TechnicalConcept"

    @staticmethod
    def _dedupe_events(events: list[TemporalEvent]) -> list[TemporalEvent]:
        seen: set[tuple[str, str]] = set()
        unique: list[TemporalEvent] = []
        for event in events:
            key = (event.entity.lower(), event.year)
            if key in seen:
                continue
            seen.add(key)
            unique.append(event)
        return sorted(unique, key=lambda item: (int(item.year), item.entity.lower()))

    def build_temporal_relationships(
        self,
        events: list[TemporalEvent],
        existing_relationships: list[ExtractedRelationship] | None = None,
    ) -> list[ExtractedRelationship]:
        relationships: list[ExtractedRelationship] = list(existing_relationships or [])

        for event in events:
            relationships.append(
                ExtractedRelationship(
                    source=event.entity,
                    source_label=event.entity_label,
                    relation=REL_INTRODUCED_IN,
                    target=event.year,
                    target_label=LABEL_YEAR,
                    chunk_id=event.chunk_id,
                    page=event.page,
                    document_id=event.document_id,
                    document_name="",
                    evidence=event.evidence,
                )
            )

        # PRECEDES / SUCCEEDED_BY from ordered events
        by_year = sorted(events, key=lambda item: int(item.year))
        for left, right in zip(by_year, by_year[1:]):
            relationships.append(
                ExtractedRelationship(
                    source=left.entity,
                    source_label=left.entity_label,
                    relation=REL_PRECEDES,
                    target=right.entity,
                    target_label=right.entity_label,
                    chunk_id=left.chunk_id,
                    page=left.page,
                    document_id=left.document_id,
                    document_name="",
                    evidence=f"{left.year} precedes {right.year}",
                )
            )
            relationships.append(
                ExtractedRelationship(
                    source=right.entity,
                    source_label=right.entity_label,
                    relation=REL_SUCCEEDED_BY,
                    target=left.entity,
                    target_label=left.entity_label,
                    chunk_id=right.chunk_id,
                    page=right.page,
                    document_id=right.document_id,
                    document_name="",
                    evidence=f"{right.year} succeeds {left.year}",
                )
            )

        # EVOLVED_FROM chain
        entity_names = {event.entity.lower() for event in events}
        for newer, older in self.EVOLUTION_CHAIN:
            if newer.lower() in entity_names or older.lower() in entity_names:
                relationships.append(
                    ExtractedRelationship(
                        source=newer,
                        source_label="Component",
                        relation=REL_EVOLVED_FROM,
                        target=older,
                        target_label="Component",
                        chunk_id="evolution_chain",
                        page=0,
                        document_id="timeline_anchor",
                        document_name="",
                        evidence=f"Known horological evolution: {newer} evolved from {older}",
                    )
                )
                relationships.append(
                    ExtractedRelationship(
                        source=older,
                        source_label="Component",
                        relation=REL_REPLACED_BY,
                        target=newer,
                        target_label="Component",
                        chunk_id="evolution_chain",
                        page=0,
                        document_id="timeline_anchor",
                        document_name="",
                        evidence=f"Known horological evolution: {older} replaced by {newer}",
                    )
                )

        self._temporal_relationships = self._dedupe_temporal(relationships)
        return self._temporal_relationships

    @staticmethod
    def _dedupe_temporal(
        relationships: list[ExtractedRelationship],
    ) -> list[ExtractedRelationship]:
        seen: set[tuple[str, str, str]] = set()
        unique: list[ExtractedRelationship] = []
        for rel in relationships:
            key = (rel.source.lower(), rel.relation, rel.target.lower())
            if key in seen:
                continue
            seen.add(key)
            unique.append(rel)
        return unique

    def save_timeline(
        self,
        events: list[TemporalEvent],
        relationships: list[ExtractedRelationship],
        output_path: Path | None = None,
    ) -> Path:
        self.config.ensure_directories()
        path = output_path or (self.config.graphs_dir / "timeline.json")
        temporal_rels = [
            rel.to_dict()
            for rel in relationships
            if rel.relation in {
                REL_PRECEDES,
                REL_SUCCEEDED_BY,
                REL_EVOLVED_FROM,
                REL_REPLACED_BY,
                REL_INTRODUCED_IN,
            }
        ]
        payload = {
            "event_count": len(events),
            "temporal_relationship_count": len(temporal_rels),
            "events": [event.to_dict() for event in events],
            "temporal_relationships": temporal_rels,
        }
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return path
