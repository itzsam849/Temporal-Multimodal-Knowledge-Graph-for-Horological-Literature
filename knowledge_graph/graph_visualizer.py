"""Phase 8: Interactive Pyvis graph visualization."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

from knowledge_graph.config import KnowledgeGraphConfig
from knowledge_graph.entity_extractor import ExtractedEntity
from knowledge_graph.relationship_extractor import ExtractedRelationship

logger = logging.getLogger(__name__)

LABEL_COLORS: dict[str, str] = {
    "Brand": "#E74C3C",
    "Movement": "#3498DB",
    "Component": "#2ECC71",
    "Complication": "#9B59B6",
    "Model": "#F39C12",
    "HistoricalEvent": "#E67E22",
    "Year": "#1ABC9C",
    "TechnicalConcept": "#34495E",
    "Person": "#D35400",
    "TextChunk": "#95A5A6",
    "Image": "#8E44AD",
    "Table": "#7F8C8D",
}


@dataclass
class GraphVisualizer:
    """Generate interactive Pyvis visualizations from extracted graph data."""

    config: KnowledgeGraphConfig

    def build_network(
        self,
        entities: list[ExtractedEntity],
        relationships: list[ExtractedRelationship],
        *,
        max_nodes: int = 150,
        focus_entity: str | None = None,
    ):
        from pyvis.network import Network

        net = Network(
            height="750px",
            width="100%",
            bgcolor="#1a1a2e",
            font_color="#ffffff",
            directed=True,
            notebook=False,
        )
        net.barnes_hut(
            gravity=-8000,
            central_gravity=0.3,
            spring_length=120,
            spring_strength=0.05,
        )

        if focus_entity:
            relationships = self._filter_for_focus(relationships, focus_entity, depth=2)
            entity_names = {focus_entity.lower()}
            for rel in relationships:
                entity_names.add(rel.source.lower())
                entity_names.add(rel.target.lower())
            entities = [entity for entity in entities if entity.entity.lower() in entity_names]

        entities = entities[:max_nodes]
        entity_ids: dict[str, str] = {}

        for entity in entities:
            node_id = f"{entity.label}::{entity.entity}"
            entity_ids[entity.entity.lower()] = node_id
            color = LABEL_COLORS.get(entity.label, "#BDC3C7")
            title = (
                f"<b>{entity.entity}</b><br>"
                f"Type: {entity.label}<br>"
                f"Page: {entity.page}<br>"
                f"Chunk: {entity.chunk_id}"
            )
            net.add_node(
                node_id,
                label=entity.entity,
                title=title,
                color=color,
                size=22 if entity.label != "Year" else 16,
            )

        added_edges: set[tuple[str, str, str]] = set()
        for rel in relationships:
            if rel.target_label == "TextChunk":
                continue
            source_id = entity_ids.get(rel.source.lower())
            target_id = entity_ids.get(rel.target.lower())
            if not source_id or not target_id:
                continue
            edge_key = (source_id, rel.relation, target_id)
            if edge_key in added_edges:
                continue
            added_edges.add(edge_key)
            net.add_edge(
                source_id,
                target_id,
                label=rel.relation,
                title=rel.evidence[:200] if rel.evidence else rel.relation,
                arrows="to",
                color="#ECF0F1",
            )

        return net

    @staticmethod
    def _filter_for_focus(
        relationships: list[ExtractedRelationship],
        focus_entity: str,
        depth: int = 2,
    ) -> list[ExtractedRelationship]:
        focus_lower = focus_entity.lower()
        selected: list[ExtractedRelationship] = []
        frontier = {focus_lower}
        visited = {focus_lower}

        for _ in range(depth):
            next_frontier: set[str] = set()
            for rel in relationships:
                if rel.source.lower() in frontier or rel.target.lower() in frontier:
                    selected.append(rel)
                    for name in (rel.source.lower(), rel.target.lower()):
                        if name not in visited:
                            next_frontier.add(name)
                            visited.add(name)
            frontier = next_frontier
            if not frontier:
                break
        return selected

    def render_html(
        self,
        entities: list[ExtractedEntity],
        relationships: list[ExtractedRelationship],
        output_path: Path | None = None,
        *,
        focus_entity: str | None = None,
    ) -> Path:
        self.config.ensure_directories()
        path = output_path or (self.config.visualizations_dir / "horology_graph.html")

        net = self.build_network(
            entities,
            relationships,
            focus_entity=focus_entity,
        )
        net.set_options(
            """
            {
              "interaction": {"hover": true, "navigationButtons": true},
              "physics": {"enabled": true, "stabilization": {"iterations": 120}},
              "edges": {
                "font": {"size": 10, "color": "#ffffff"},
                "smooth": {"type": "dynamic"}
              },
              "nodes": {"font": {"size": 14}}
            }
            """
        )
        net.save_graph(str(path))
        logger.info("Saved visualization to %s", path)
        return path

    def render_timeline_html(
        self,
        timeline_path: Path | None = None,
        output_path: Path | None = None,
    ) -> Path | None:
        path = timeline_path or (self.config.graphs_dir / "timeline.json")
        if not path.exists():
            return None

        from pyvis.network import Network

        data = json.loads(path.read_text(encoding="utf-8"))
        events = data.get("events", [])
        if not events:
            return None

        self.config.ensure_directories()
        out = output_path or (self.config.visualizations_dir / "horology_timeline.html")
        net = Network(height="500px", width="100%", directed=True, bgcolor="#0f0f23", font_color="#fff")

        year_nodes: dict[str, str] = {}
        for event in sorted(events, key=lambda item: int(item["year"])):
            year = event["year"]
            entity = event["entity"]
            if year not in year_nodes:
                year_id = f"year_{year}"
                year_nodes[year] = year_id
                net.add_node(year_id, label=year, color=LABEL_COLORS["Year"], shape="box")
            entity_id = f"entity_{entity}_{year}"
            net.add_node(entity_id, label=entity, color=LABEL_COLORS.get(event.get("entity_label", "Component"), "#2ECC71"))
            net.add_edge(entity_id, year_nodes[year], label="INTRODUCED_IN", arrows="to")

        for i in range(len(events) - 1):
            left = events[i]
            right = events[i + 1]
            left_id = f"entity_{left['entity']}_{left['year']}"
            right_id = f"entity_{right['entity']}_{right['year']}"
            net.add_edge(left_id, right_id, label="PRECEDES", dashes=True, arrows="to")

        net.save_graph(str(out))
        return out
