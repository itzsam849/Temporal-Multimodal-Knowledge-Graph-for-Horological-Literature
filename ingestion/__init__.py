"""PDF ingestion module for horological document processing."""

from ingestion.ingest import ingest_all, ingest_pdf
from ingestion.config import IngestionConfig

__all__ = ["ingest_all", "ingest_pdf", "IngestionConfig"]
