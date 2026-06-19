"""Phase 5-6: Neo4j schema setup and graph loading."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from knowledge_graph.chunk_loader import TextChunk
from knowledge_graph.config import KnowledgeGraphConfig
from knowledge_graph.entity_extractor import ExtractedEntity
from knowledge_graph.relationship_extractor import ExtractedRelationship
from knowledge_graph.schema import (
    LABEL_IMAGE,
    LABEL_TABLE,
    LABEL_TEXT_CHUNK,
    REL_DEPICTS,
    REL_DESCRIBED_IN,
    REL_EXPLAINED_IN,
)

logger = logging.getLogger(__name__)


def _sanitize_label(label: str) -> str:
    """Ensure label is safe for Cypher interpolation."""
    allowed = {
        "Brand", "Movement", "Component", "Complication", "Model",
        "HistoricalEvent", "Year", "TechnicalConcept", "Person",
        "Image", "Table", "TextChunk",
    }
    if label not in allowed:
        return "TechnicalConcept"
    return label


def _sanitize_relation(relation: str) -> str:
    allowed = {
        "INTRODUCED", "INTRODUCED_IN", "USES", "CONTAINS", "REGULATES",
        "WORKS_WITH", "PART_OF", "EVOLVED_FROM", "REPLACED_BY",
        "INVENTED_BY", "DEVELOPED_BY", "RELATED_TO", "PRECEDES",
        "SUCCEEDED_BY", "MENTIONED_IN", "DEPICTS", "EXPLAINED_IN",
        "DESCRIBED_IN",
    }
    if relation not in allowed:
        return "RELATED_TO"
    return relation


@dataclass
class Neo4jLoader:
    """Load horological knowledge graph into Neo4j with MERGE deduplication."""

    config: KnowledgeGraphConfig
    driver: Any = None

    def connect(self) -> Any:
        if self.driver is not None:
            return self.driver
        try:
            from neo4j import GraphDatabase
        except ImportError as exc:
            raise RuntimeError(
                "neo4j package not installed. Run: pip install neo4j"
            ) from exc

        self.driver = GraphDatabase.driver(
            self.config.neo4j_uri,
            auth=(self.config.neo4j_user, self.config.neo4j_password),
        )
        self.driver.verify_connectivity()
        logger.info("Connected to Neo4j at %s", self.config.neo4j_uri)
        return self.driver

    def close(self) -> None:
        if self.driver is not None:
            self.driver.close()
            self.driver = None

    def setup_schema(self) -> None:
        """Create constraints and indexes for horological graph."""
        driver = self.connect()
        statements = [
            "CREATE CONSTRAINT brand_name IF NOT EXISTS FOR (n:Brand) REQUIRE n.name IS UNIQUE",
            "CREATE CONSTRAINT movement_name IF NOT EXISTS FOR (n:Movement) REQUIRE n.name IS UNIQUE",
            "CREATE CONSTRAINT component_name IF NOT EXISTS FOR (n:Component) REQUIRE n.name IS UNIQUE",
            "CREATE CONSTRAINT complication_name IF NOT EXISTS FOR (n:Complication) REQUIRE n.name IS UNIQUE",
            "CREATE CONSTRAINT model_name IF NOT EXISTS FOR (n:Model) REQUIRE n.name IS UNIQUE",
            "CREATE CONSTRAINT event_name IF NOT EXISTS FOR (n:HistoricalEvent) REQUIRE n.name IS UNIQUE",
            "CREATE CONSTRAINT year_value IF NOT EXISTS FOR (n:Year) REQUIRE n.value IS UNIQUE",
            "CREATE CONSTRAINT concept_name IF NOT EXISTS FOR (n:TechnicalConcept) REQUIRE n.name IS UNIQUE",
            "CREATE CONSTRAINT person_name IF NOT EXISTS FOR (n:Person) REQUIRE n.name IS UNIQUE",
            "CREATE CONSTRAINT image_id IF NOT EXISTS FOR (n:Image) REQUIRE n.image_id IS UNIQUE",
            "CREATE CONSTRAINT table_id IF NOT EXISTS FOR (n:Table) REQUIRE n.table_id IS UNIQUE",
            "CREATE CONSTRAINT chunk_id IF NOT EXISTS FOR (n:TextChunk) REQUIRE n.chunk_id IS UNIQUE",
            "CREATE INDEX entity_name IF NOT EXISTS FOR (n:Brand) ON (n.name)",
            "CREATE INDEX component_name_idx IF NOT EXISTS FOR (n:Component) ON (n.name)",
            "CREATE INDEX year_idx IF NOT EXISTS FOR (n:Year) ON (n.value)",
        ]
        with driver.session(database=self.config.neo4j_database) as session:
            for statement in statements:
                session.run(statement)
        logger.info("Neo4j schema constraints and indexes ensured")

    def merge_entity(self, entity: ExtractedEntity) -> None:
        label = _sanitize_label(entity.label)
        driver = self.connect()
        prop_key = "value" if label == "Year" else "name"
        prop_value = entity.entity

        query = f"""
        MERGE (n:{label} {{{prop_key}: $value}})
        ON CREATE SET
            n.created_at = datetime(),
            n.source = 'horology_extractor'
        SET
            n.updated_at = datetime(),
            n.last_page = $page,
            n.last_chunk_id = $chunk_id,
            n.document_id = $document_id
        """
        with driver.session(database=self.config.neo4j_database) as session:
            session.run(
                query,
                value=prop_value,
                page=entity.page,
                chunk_id=entity.chunk_id,
                document_id=entity.document_id,
            )

    def merge_text_chunk(self, chunk: TextChunk) -> None:
        driver = self.connect()
        query = """
        MERGE (c:TextChunk {chunk_id: $chunk_id})
        ON CREATE SET c.created_at = datetime()
        SET
            c.page = $page,
            c.document_id = $document_id,
            c.document_name = $document_name,
            c.text = $text,
            c.source_file = $source_file,
            c.updated_at = datetime()
        """
        with driver.session(database=self.config.neo4j_database) as session:
            session.run(
                query,
                chunk_id=chunk.chunk_id,
                page=chunk.page,
                document_id=chunk.document_id,
                document_name=chunk.document_name,
                text=chunk.text[:4000],
                source_file=chunk.source_file,
            )

    def merge_relationship(self, rel: ExtractedRelationship) -> None:
        source_label = _sanitize_label(rel.source_label)
        target_label = _sanitize_label(rel.target_label)
        relation = _sanitize_relation(rel.relation)
        driver = self.connect()

        source_key = "value" if source_label == "Year" else "name"
        target_key = "value" if target_label == "Year" else (
            "chunk_id" if target_label == LABEL_TEXT_CHUNK else "name"
        )
        source_value = rel.source
        target_value = rel.target

        if target_label == LABEL_TEXT_CHUNK:
            target_match = f"(t:{target_label} {{{target_key}: $target_value}})"
        elif target_label == LABEL_IMAGE:
            target_match = f"(t:{target_label} {{image_id: $target_value}})"
        elif target_label == LABEL_TABLE:
            target_match = f"(t:{target_label} {{table_id: $target_value}})"
        else:
            target_match = f"(t:{target_label} {{{target_key}: $target_value}})"

        query = f"""
        MERGE (s:{source_label} {{{source_key}: $source_value}})
        MERGE {target_match}
        MERGE (s)-[r:{relation}]->(t)
        ON CREATE SET r.created_at = datetime()
        SET
            r.evidence = $evidence,
            r.page = $page,
            r.chunk_id = $chunk_id,
            r.document_id = $document_id,
            r.updated_at = datetime()
        """
        with driver.session(database=self.config.neo4j_database) as session:
            session.run(
                query,
                source_value=source_value,
                target_value=target_value,
                evidence=rel.evidence[:500],
                page=rel.page,
                chunk_id=rel.chunk_id,
                document_id=rel.document_id,
            )

    def register_multimodal_placeholders(self) -> None:
        """Phase 5: ensure multimodal node labels and relationship types exist."""
        driver = self.connect()
        setup_queries = [
            """
            MERGE (schema:SchemaMeta {name: 'HorologyMultimodal'})
            SET schema.labels = $labels,
                schema.multimodal_relationships = $multimodal_rels,
                schema.updated_at = datetime()
            """,
        ]
        with driver.session(database=self.config.neo4j_database) as session:
            for query in setup_queries:
                session.run(
                    query,
                    labels=[LABEL_IMAGE, LABEL_TABLE, LABEL_TEXT_CHUNK],
                    multimodal_rels=[REL_DEPICTS, REL_EXPLAINED_IN, REL_DESCRIBED_IN],
                )

    def load_graph(
        self,
        chunks: list[TextChunk],
        entities: list[ExtractedEntity],
        relationships: list[ExtractedRelationship],
    ) -> dict[str, int]:
        self.setup_schema()
        self.register_multimodal_placeholders()

        for chunk in chunks:
            self.merge_text_chunk(chunk)

        for entity in entities:
            self.merge_entity(entity)

        for rel in relationships:
            try:
                self.merge_relationship(rel)
            except Exception as exc:
                logger.warning("Skipped relationship %s: %s", rel.to_dict(), exc)

        stats = {
            "chunks": len(chunks),
            "entities": len(entities),
            "relationships": len(relationships),
        }
        logger.info("Loaded graph to Neo4j: %s", stats)
        return stats

    def export_cypher_script(
        self,
        chunks: list[TextChunk],
        entities: list[ExtractedEntity],
        relationships: list[ExtractedRelationship],
        output_path: Path | None = None,
    ) -> Path:
        """Export MERGE Cypher for offline use when Neo4j is unavailable."""
        self.config.ensure_directories()
        path = output_path or (self.config.graphs_dir / "load_graph.cypher")
        lines: list[str] = [
            "// Horological Knowledge Graph - MERGE script",
            "// Run in Neo4j Browser or cypher-shell",
            "",
        ]

        for chunk in chunks:
            text_escaped = chunk.text.replace("\\", "\\\\").replace('"', '\\"')[:500]
            lines.append(
                f'MERGE (c:TextChunk {{chunk_id: "{chunk.chunk_id}"}}) '
                f'SET c.page = {chunk.page}, c.document_id = "{chunk.document_id}", '
                f'c.document_name = "{chunk.document_name}", '
                f'c.text = "{text_escaped}...";'
            )

        for entity in entities:
            label = _sanitize_label(entity.label)
            prop_key = "value" if label == "Year" else "name"
            value = entity.entity.replace('"', '\\"')
            lines.append(
                f'MERGE (n:{label} {{{prop_key}: "{value}"}}) '
                f'SET n.document_id = "{entity.document_id}", n.last_page = {entity.page};'
            )

        for rel in relationships:
            sl = _sanitize_label(rel.source_label)
            tl = _sanitize_label(rel.target_label)
            rt = _sanitize_relation(rel.relation)
            sk = "value" if sl == "Year" else "name"
            tk = "chunk_id" if tl == "TextChunk" else ("value" if tl == "Year" else "name")
            sv = rel.source.replace('"', '\\"')
            tv = rel.target.replace('"', '\\"')
            lines.append(
                f'MERGE (s:{sl} {{{sk}: "{sv}"}}) '
                f'MERGE (t:{tl} {{{tk}: "{tv}"}}) '
                f'MERGE (s)-[:{rt}]->(t);'
            )

        path.write_text("\n".join(lines), encoding="utf-8")
        return path

    def save_graph_summary(
        self,
        chunks: list[TextChunk],
        entities: list[ExtractedEntity],
        relationships: list[ExtractedRelationship],
        output_path: Path | None = None,
    ) -> Path:
        self.config.ensure_directories()
        path = output_path or (self.config.graphs_dir / "graph_summary.json")
        by_label: dict[str, int] = {}
        for entity in entities:
            by_label[entity.label] = by_label.get(entity.label, 0) + 1

        by_relation: dict[str, int] = {}
        for rel in relationships:
            by_relation[rel.relation] = by_relation.get(rel.relation, 0) + 1

        payload = {
            "chunk_count": len(chunks),
            "entity_count": len(entities),
            "relationship_count": len(relationships),
            "entities_by_label": by_label,
            "relationships_by_type": by_relation,
            "sample_entities": [entity.to_dict() for entity in entities[:25]],
            "sample_relationships": [rel.to_dict() for rel in relationships[:25]],
        }
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return path
