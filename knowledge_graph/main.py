"""Horological Knowledge Graph pipeline orchestration."""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import replace
from pathlib import Path

from knowledge_graph.chunk_loader import ChunkLoader
from knowledge_graph.config import KnowledgeGraphConfig
from knowledge_graph.entity_extractor import HorologyEntityExtractor
from knowledge_graph.graph_retrieval import GraphRetriever
from knowledge_graph.graph_visualizer import GraphVisualizer
from knowledge_graph.neo4j_loader import Neo4jLoader
from knowledge_graph.relationship_extractor import RelationshipExtractor
from knowledge_graph.temporal_graph import TemporalGraphBuilder

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("knowledge_graph")


def run_pipeline(
    config: KnowledgeGraphConfig,
    *,
    document_id: str | None = None,
    max_pages: int | None = None,
    focus_entity: str | None = None,
    skip_neo4j: bool = False,
) -> dict:
    """Run full Phases 1-8 knowledge graph pipeline."""
    config.ensure_directories()

    # Phase 1: Load chunks
    loader = ChunkLoader(config)
    documents = [document_id] if document_id else loader.list_documents()
    if not documents:
        raise FileNotFoundError(
            f"No extracted text found in {config.extracted_text_dir}. "
            "Run: python run_ingestion.py"
        )

    logger.info("Phase 1: Loading text chunks from %s", documents)
    chunks = loader.load_all_chunks(documents)
    if max_pages:
        chunks = [chunk for chunk in chunks if chunk.page <= max_pages]
    chunks_path = loader.save_chunks(chunks)
    logger.info("Loaded %d chunks -> %s", len(chunks), chunks_path)

    # Phase 2: Entity extraction
    logger.info("Phase 2: Extracting horological entities")
    entity_extractor = HorologyEntityExtractor(config)
    all_entities = []
    for chunk in chunks:
        all_entities.extend(entity_extractor.extract_from_chunk(chunk))
    entities = entity_extractor.merge_global_entities(all_entities)
    entities_path = entity_extractor.save_entities(entities)
    logger.info("Extracted %d unique entities -> %s", len(entities), entities_path)

    # Phase 3: Relationship extraction
    logger.info("Phase 3: Extracting relationships")
    rel_extractor = RelationshipExtractor(config, entity_extractor)
    relationships = rel_extractor.extract_from_chunks(chunks, all_entities)
    rels_path = rel_extractor.save_relationships(relationships)
    logger.info("Extracted %d relationships -> %s", len(relationships), rels_path)

    # Phase 4: Temporal graph
    logger.info("Phase 4: Building temporal knowledge graph")
    temporal_builder = TemporalGraphBuilder(config)
    events = temporal_builder.extract_year_entity_pairs(chunks, all_entities)
    all_relationships = temporal_builder.build_temporal_relationships(events, relationships)
    timeline_path = temporal_builder.save_timeline(events, all_relationships)
    rel_extractor.save_relationships(all_relationships, config.graphs_dir / "all_relationships.json")
    logger.info("Timeline: %d events -> %s", len(events), timeline_path)

    # Phase 5-6: Neo4j storage
    neo4j_loader = Neo4jLoader(config)
    neo4j_stats = None
    cypher_path = neo4j_loader.export_cypher_script(chunks, entities, all_relationships)
    summary_path = neo4j_loader.save_graph_summary(chunks, entities, all_relationships)
    logger.info("Exported Cypher script -> %s", cypher_path)
    logger.info("Graph summary -> %s", summary_path)

    if config.load_to_neo4j and not skip_neo4j:
        try:
            logger.info("Phase 6: Loading graph into Neo4j")
            neo4j_stats = neo4j_loader.load_graph(chunks, entities, all_relationships)
        except Exception as exc:
            logger.warning("Neo4j load skipped: %s", exc)
    else:
        logger.info("Neo4j load disabled (set KG_LOAD_NEO4J=true to enable)")

    # Phase 7: Retrieval examples
    retriever = GraphRetriever(config)
    retriever.save_query_examples()
    sample_searches = {}
    for keyword in ("escapement", "chronograph", "balance"):
        try:
            sample_searches[keyword] = retriever.search_entities(keyword, limit=5)
        except Exception:
            sample_searches[keyword] = retriever.search_entities_local(keyword, limit=5)

    # Phase 8: Visualization
    viz_path = None
    timeline_viz_path = None
    if config.generate_visualization:
        logger.info("Phase 8: Generating Pyvis visualization")
        visualizer = GraphVisualizer(config)
        viz_path = visualizer.render_html(
            entities,
            all_relationships,
            focus_entity=focus_entity,
        )
        timeline_viz_path = visualizer.render_timeline_html()
        logger.info("Visualization -> %s", viz_path)

    neo4j_loader.close()
    retriever.close()

    return {
        "chunks": len(chunks),
        "entities": len(entities),
        "relationships": len(all_relationships),
        "timeline_events": len(events),
        "chunks_path": str(chunks_path),
        "entities_path": str(entities_path),
        "relationships_path": str(rels_path),
        "timeline_path": str(timeline_path),
        "cypher_path": str(cypher_path),
        "summary_path": str(summary_path),
        "visualization_path": str(viz_path) if viz_path else None,
        "timeline_visualization_path": str(timeline_viz_path) if timeline_viz_path else None,
        "neo4j_stats": neo4j_stats,
        "sample_searches": sample_searches,
        "sample_entities": [entity.to_dict() for entity in entities[:15]],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Horological Knowledge Graph Construction Pipeline",
    )
    parser.add_argument(
        "--document",
        default="2015.5860.Horology_text",
        help="Document ID (folder name under extracted/text/)",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=None,
        help="Limit processing to first N pages (for quick tests)",
    )
    parser.add_argument(
        "--focus",
        default=None,
        help="Focus visualization on a specific entity",
    )
    parser.add_argument(
        "--skip-neo4j",
        action="store_true",
        help="Skip Neo4j loading (JSON/Cypher export only)",
    )
    parser.add_argument(
        "--search",
        default=None,
        help="Search entities by keyword (retrieval mode)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = KnowledgeGraphConfig.from_project_root()

    if args.search:
        retriever = GraphRetriever(config)
        try:
            results = retriever.search_entities(args.search, limit=20)
        except Exception:
            results = retriever.search_entities_local(args.search, limit=20)
        retriever.close()
        for row in results:
            print(f"  [{row.get('label', '?')}] {row.get('name')} (page {row.get('page', '?')})")
        return 0

    if args.skip_neo4j:
        config = replace(config, load_to_neo4j=False)

    result = run_pipeline(
        config,
        document_id=args.document,
        max_pages=args.max_pages,
        focus_entity=args.focus,
        skip_neo4j=args.skip_neo4j,
    )

    print("\n=== Horological Knowledge Graph Pipeline Complete ===")
    print(f"  Chunks:        {result['chunks']}")
    print(f"  Entities:      {result['entities']}")
    print(f"  Relationships: {result['relationships']}")
    print(f"  Timeline:      {result['timeline_events']} events")
    print(f"  Entities JSON: {result['entities_path']}")
    print(f"  Graph HTML:    {result['visualization_path']}")
    if result["neo4j_stats"]:
        print(f"  Neo4j loaded:  {result['neo4j_stats']}")

    print("\nSample entities:")
    for entity in result["sample_entities"][:10]:
        print(f"  - [{entity['type']}] {entity['entity']} (p.{entity['page']})")

    return 0


if __name__ == "__main__":
    sys.exit(main())
