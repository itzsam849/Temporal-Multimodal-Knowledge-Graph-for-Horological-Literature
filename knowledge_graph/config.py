from dataclasses import dataclass
from pathlib import Path
import os


@dataclass(frozen=True)
class KnowledgeGraphConfig:
    """Configuration for horological knowledge graph pipeline."""

    project_root: Path
    extracted_text_dir: Path
    graphs_dir: Path
    visualizations_dir: Path
    spacy_model: str = "en_core_web_sm"
    chunk_max_chars: int = 1200
    chunk_overlap_chars: int = 150
    min_entity_length: int = 2
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "horology123"
    neo4j_database: str = "neo4j"
    load_to_neo4j: bool = True
    generate_visualization: bool = True

    @classmethod
    def from_project_root(cls, project_root: Path | None = None) -> "KnowledgeGraphConfig":
        root = (project_root or Path(__file__).resolve().parents[1]).resolve()
        graphs = root / "graphs"
        return cls(
            project_root=root,
            extracted_text_dir=root / "extracted" / "text",
            graphs_dir=graphs,
            visualizations_dir=graphs / "visualizations",
            neo4j_uri=os.getenv("NEO4J_URI", "bolt://localhost:7687"),
            neo4j_user=os.getenv("NEO4J_USER", "neo4j"),
            neo4j_password=os.getenv("NEO4J_PASSWORD", "horology123"),
            neo4j_database=os.getenv("NEO4J_DATABASE", "neo4j"),
            load_to_neo4j=os.getenv("KG_LOAD_NEO4J", "true").lower() in {"1", "true", "yes"},
            generate_visualization=os.getenv("KG_VISUALIZE", "true").lower() in {"1", "true", "yes"},
        )

    def ensure_directories(self) -> None:
        self.graphs_dir.mkdir(parents=True, exist_ok=True)
        self.visualizations_dir.mkdir(parents=True, exist_ok=True)
