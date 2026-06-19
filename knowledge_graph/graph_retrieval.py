"""Phase 7: Graph retrieval queries for horological knowledge graph."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from knowledge_graph.config import KnowledgeGraphConfig

logger = logging.getLogger(__name__)


@dataclass
class GraphRetriever:
    """Query horological knowledge graph from Neo4j or local JSON exports."""

    config: KnowledgeGraphConfig
    driver: Any = None

    def connect(self) -> Any:
        if self.driver is not None:
            return self.driver
        from neo4j import GraphDatabase

        self.driver = GraphDatabase.driver(
            self.config.neo4j_uri,
            auth=(self.config.neo4j_user, self.config.neo4j_password),
        )
        return self.driver

    def close(self) -> None:
        if self.driver is not None:
            self.driver.close()
            self.driver = None

    def _run_query(self, query: str, **params: Any) -> list[dict]:
        driver = self.connect()
        with driver.session(database=self.config.neo4j_database) as session:
            result = session.run(query, **params)
            return [dict(record) for record in result]

    def get_entity(self, entity_name: str) -> dict | None:
        query = """
        MATCH (n)
        WHERE toLower(n.name) = toLower($name)
           OR toLower(n.value) = toLower($name)
        RETURN labels(n) AS labels,
               coalesce(n.name, n.value) AS name,
               n.document_id AS document_id,
               n.last_page AS page,
               n.last_chunk_id AS chunk_id
        LIMIT 1
        """
        rows = self._run_query(query, name=entity_name)
        return rows[0] if rows else None

    def get_neighbors(self, entity_name: str, depth: int = 1) -> list[dict]:
        query = """
        MATCH (n)
        WHERE toLower(n.name) = toLower($name)
           OR toLower(n.value) = toLower($name)
        MATCH path = (n)-[r*1..$depth]-(m)
        UNWIND relationships(path) AS rel
        WITH startNode(rel) AS source, rel, endNode(rel) AS target
        RETURN DISTINCT
            coalesce(source.name, source.value, source.chunk_id) AS source,
            type(rel) AS relation,
            coalesce(target.name, target.value, target.chunk_id) AS target,
            rel.page AS page,
            rel.evidence AS evidence
        LIMIT 100
        """
        return self._run_query(query, name=entity_name, depth=depth)

    def get_entity_timeline(self, entity_name: str) -> list[dict]:
        query = """
        MATCH (n)
        WHERE toLower(n.name) = toLower($name)
           OR toLower(n.value) = toLower($name)
        OPTIONAL MATCH (n)-[:INTRODUCED_IN|PRECEDES|SUCCEEDED_BY|EVOLVED_FROM|REPLACED_BY]-(y:Year)
        OPTIONAL MATCH (n)-[t]-(related)
        WHERE type(t) IN ['PRECEDES', 'SUCCEEDED_BY', 'EVOLVED_FROM', 'REPLACED_BY', 'INTRODUCED_IN']
        RETURN DISTINCT
            coalesce(y.value, related.value) AS year,
            coalesce(related.name, related.value) AS related_entity,
            type(t) AS relation
        ORDER BY toInteger(coalesce(y.value, related.value, '0'))
        """
        return self._run_query(query, name=entity_name)

    def get_subgraph(self, entity_name: str, depth: int = 2) -> dict:
        query = """
        MATCH (n)
        WHERE toLower(n.name) = toLower($name)
           OR toLower(n.value) = toLower($name)
        CALL apoc.path.subgraphAll(n, {maxLevel: $depth})
        YIELD nodes, relationships
        RETURN nodes, relationships
        """
        try:
            rows = self._run_query(query, name=entity_name, depth=depth)
            if rows:
                return rows[0]
        except Exception:
            logger.info("APOC not available; using fallback subgraph query")

        fallback = """
        MATCH (n)
        WHERE toLower(n.name) = toLower($name)
           OR toLower(n.value) = toLower($name)
        MATCH path = (n)-[r*1..$depth]-(m)
        WITH collect(DISTINCT n) + collect(DISTINCT m) AS node_list,
             collect(DISTINCT r) AS rel_list
        UNWIND node_list AS node
        WITH collect(DISTINCT {
            id: id(node),
            label: head(labels(node)),
            name: coalesce(node.name, node.value, node.chunk_id)
        }) AS nodes, rel_list
        UNWIND rel_list AS rels
        UNWIND rels AS rel
        RETURN nodes,
               collect(DISTINCT {
                   source: coalesce(startNode(rel).name, startNode(rel).value, startNode(rel).chunk_id),
                   relation: type(rel),
                   target: coalesce(endNode(rel).name, endNode(rel).value, endNode(rel).chunk_id)
               }) AS relationships
        """
        rows = self._run_query(fallback, name=entity_name, depth=depth)
        return rows[0] if rows else {"nodes": [], "relationships": []}

    def search_entities(self, keyword: str, limit: int = 20) -> list[dict]:
        query = """
        MATCH (n)
        WHERE (n.name IS NOT NULL AND toLower(n.name) CONTAINS toLower($keyword))
           OR (n.value IS NOT NULL AND toLower(n.value) CONTAINS toLower($keyword))
        RETURN labels(n)[0] AS label,
               coalesce(n.name, n.value) AS name,
               n.last_page AS page
        ORDER BY size(coalesce(n.name, n.value)) ASC
        LIMIT $limit
        """
        return self._run_query(query, keyword=keyword, limit=limit)

    # ---- JSON fallback when Neo4j is offline ----

    def _load_json_export(self, filename: str) -> dict:
        path = self.config.graphs_dir / filename
        if not path.exists():
            return {}
        return json.loads(path.read_text(encoding="utf-8"))

    def search_entities_local(self, keyword: str, limit: int = 20) -> list[dict]:
        data = self._load_json_export("entities.json")
        keyword_lower = keyword.lower()
        results = []
        for entity in data.get("entities", []):
            if keyword_lower in entity.get("entity", "").lower():
                results.append(
                    {
                        "label": entity.get("label"),
                        "name": entity.get("entity"),
                        "page": entity.get("page"),
                    }
                )
        return results[:limit]

    def get_neighbors_local(self, entity_name: str) -> list[dict]:
        data = self._load_json_export("relationships.json")
        name_lower = entity_name.lower()
        neighbors = []
        for rel in data.get("relationships", []):
            if rel.get("source", "").lower() == name_lower:
                neighbors.append(
                    {
                        "source": rel["source"],
                        "relation": rel["relation"],
                        "target": rel["target"],
                        "page": rel.get("page"),
                    }
                )
            elif rel.get("target", "").lower() == name_lower:
                neighbors.append(
                    {
                        "source": rel["target"],
                        "relation": rel["relation"],
                        "target": rel["source"],
                        "page": rel.get("page"),
                    }
                )
        return neighbors

    def save_query_examples(self, output_path: Path | None = None) -> Path:
        self.config.ensure_directories()
        path = output_path or (self.config.graphs_dir / "example_cypher_queries.cypher")
        examples = """// Horological Knowledge Graph - Example Cypher Queries

// 1. Find an entity
MATCH (n)
WHERE toLower(n.name) = toLower('Escapement')
RETURN n;

// 2. Get neighbors of Escapement
MATCH (n:Component {name: 'Escapement'})-[r]-(m)
RETURN n.name, type(r), labels(m), coalesce(m.name, m.value);

// 3. Timeline for Lever Escapement
MATCH (c:Component {name: 'Lever Escapement'})-[r:INTRODUCED_IN|PRECEDES|EVOLVED_FROM]-(y)
RETURN c.name, type(r), coalesce(y.value, y.name);

// 4. Search entities by keyword
MATCH (n)
WHERE toLower(n.name) CONTAINS 'chronograph'
RETURN labels(n)[0], n.name, n.last_page
LIMIT 20;

// 5. Brand introductions
MATCH (b:Brand)-[:INTRODUCED]->(item)-[:INTRODUCED_IN]->(y:Year)
RETURN b.name, item.name, y.value;

// 6. Component regulation chain
MATCH (c:Component)-[:REGULATES]->(concept)
RETURN c.name, concept.name;

// 7. Multimodal-ready: images depicting components (future)
MATCH (img:Image)-[:DEPICTS]->(c:Component)
RETURN img.image_id, c.name;

// 8. Text chunks mentioning escapement
MATCH (c:Component {name: 'Escapement'})-[:MENTIONED_IN]->(t:TextChunk)
RETURN t.chunk_id, t.page, left(t.text, 200);
"""
        path.write_text(examples, encoding="utf-8")
        return path
