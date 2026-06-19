"""Phase 1: Load and chunk extracted horological text."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from knowledge_graph.config import KnowledgeGraphConfig


@dataclass(frozen=True)
class TextChunk:
    chunk_id: str
    document_id: str
    document_name: str
    page: int
    text: str
    source_file: str

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "document_name": self.document_name,
            "page": self.page,
            "text": self.text,
            "source_file": self.source_file,
        }


def _normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _split_into_subchunks(
    text: str,
    *,
    max_chars: int,
    overlap: int,
) -> list[str]:
    text = _normalize_whitespace(text)
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            split_at = text.rfind(". ", start, end)
            if split_at > start + max_chars // 3:
                end = split_at + 1
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


class ChunkLoader:
    """Load page-wise extracted text and produce indexed chunks."""

    def __init__(self, config: KnowledgeGraphConfig) -> None:
        self.config = config

    def list_documents(self) -> list[str]:
        if not self.config.extracted_text_dir.exists():
            return []
        return sorted(
            path.name
            for path in self.config.extracted_text_dir.iterdir()
            if path.is_dir() and (path / "metadata.json").exists()
        )

    def load_document_chunks(self, document_id: str) -> list[TextChunk]:
        doc_dir = self.config.extracted_text_dir / document_id
        if not doc_dir.exists():
            raise FileNotFoundError(f"Extracted text not found for document: {document_id}")

        metadata_path = doc_dir / "metadata.json"
        pdf_name = f"{document_id}.pdf"
        if metadata_path.exists():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            pdf_name = metadata.get("filename", pdf_name)

        page_files = sorted(doc_dir.glob("page_*.txt"))
        chunks: list[TextChunk] = []

        for page_file in page_files:
            match = re.search(r"page_(\d+)\.txt$", page_file.name)
            if not match:
                continue
            page_number = int(match.group(1))
            raw_text = page_file.read_text(encoding="utf-8")
            subchunks = _split_into_subchunks(
                raw_text,
                max_chars=self.config.chunk_max_chars,
                overlap=self.config.chunk_overlap_chars,
            )
            if not subchunks:
                continue

            for index, text in enumerate(subchunks, start=1):
                chunk_id = f"{document_id}_p{page_number:03d}_c{index:03d}"
                chunks.append(
                    TextChunk(
                        chunk_id=chunk_id,
                        document_id=document_id,
                        document_name=pdf_name,
                        page=page_number,
                        text=text,
                        source_file=str(page_file.resolve()),
                    )
                )
        return chunks

    def load_all_chunks(self, document_ids: list[str] | None = None) -> list[TextChunk]:
        targets = document_ids or self.list_documents()
        all_chunks: list[TextChunk] = []
        for document_id in targets:
            all_chunks.extend(self.load_document_chunks(document_id))
        return all_chunks

    def save_chunks(self, chunks: list[TextChunk], output_path: Path | None = None) -> Path:
        self.config.ensure_directories()
        path = output_path or (self.config.graphs_dir / "chunks.json")
        payload = {
            "chunk_count": len(chunks),
            "chunks": [chunk.to_dict() for chunk in chunks],
        }
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return path
