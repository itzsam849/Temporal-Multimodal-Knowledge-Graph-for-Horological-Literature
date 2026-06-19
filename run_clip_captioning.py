"""CLI entry point for CLIP image understanding."""

import argparse
import logging
import sys
from dataclasses import replace
from pathlib import Path

from multimodal import CLIPConfig, ImageUnderstandingPipeline


def _print_search_results(query: str, matches: list[dict], mode: str) -> None:
    print()
    print(f"{mode.title()} search for '{query}' ({len(matches)} matches):")
    if not matches:
        print("  No matches found.")
        return

    for index, match in enumerate(matches, start=1):
        figure = match.get("figure_number")
        figure_label = f"Fig. {figure}" if figure else "plate/figure"
        print(f"\n{index}. {figure_label} — page {match.get('page_number')}")
        print(f"   File: {match.get('image_filename')}")
        print(f"   CLIP: {match.get('clip_primary_caption')}")
        source = match.get("source_caption") or ""
        if source and source.lower() != "full-page plate (minimal text on page)":
            preview = source if len(source) <= 100 else source[:97] + "..."
            print(f"   Source: {preview}")
        if "semantic_score" in match:
            print(f"   Semantic: {match['semantic_score']:.4f}", end="")
            if "image_score" in match and "text_score" in match:
                print(f" (image {match['image_score']:.3f}, text {match['text_score']:.3f})")
            else:
                print()
        if "keyword_score" in match:
            print(f"   Keyword: {match['keyword_score']}")
        if "fusion_score" in match:
            print(f"   Fusion: {match['fusion_score']:.4f}")
        elif "match_score" in match:
            print(f"   Keyword: {match['match_score']}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate CLIP captions and searchable metadata for extracted images."
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        help="Path to a single *_images.json metadata file.",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=None,
        help="Project root directory.",
    )
    parser.add_argument(
        "--model",
        default="openai/clip-vit-base-patch32",
        help="Hugging Face CLIP model name.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Images processed per CLIP batch.",
    )
    parser.add_argument(
        "--no-embeddings",
        action="store_true",
        help="Skip storing CLIP image embeddings in output JSON.",
    )
    parser.add_argument(
        "--search",
        type=str,
        help="Search query (use with --search-only to skip reprocessing).",
    )
    parser.add_argument(
        "--search-only",
        action="store_true",
        help="Search existing index without re-running CLIP captioning.",
    )
    parser.add_argument(
        "--search-mode",
        choices=("keyword", "semantic", "hybrid"),
        default="hybrid",
        help="Search strategy: keyword, semantic (CLIP vectors), or hybrid (default).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Max search results to display.",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    config = CLIPConfig.from_project_root(args.project_root, model_name=args.model)
    config = replace(
        config,
        model_name=args.model,
        batch_size=args.batch_size,
        store_embeddings=not args.no_embeddings,
    )

    pipeline = ImageUnderstandingPipeline(config=config)

    if args.search_only:
        if not args.search:
            print("--search-only requires --search <query>", file=sys.stderr)
            return 1
        matches = pipeline.search(args.search, limit=args.limit, mode=args.search_mode)
        print(f"Keyword index: {config.clip_metadata_dir / 'searchable_image_index.json'}")
        print(f"Semantic index: {config.clip_metadata_dir / 'semantic_embedding_index.json'}")
        _print_search_results(args.search, matches, args.search_mode)
        return 0

    metadata_files = [args.metadata] if args.metadata else None
    results = pipeline.process_all(metadata_files)

    if not results:
        print("No images processed.", file=sys.stderr)
        return 1

    for document in results:
        print(f"Document: {document['document_id']}")
        print(f"  PDF: {document['pdf_name']}")
        print(f"  Captions: {document['total_images']}")
        print(f"  Output: {document['output_file']}")
        if document["errors"]:
            print(f"  Warnings: {len(document['errors'])}")

    print(f"Keyword index: {config.clip_metadata_dir / 'searchable_image_index.json'}")
    print(f"Semantic index: {config.clip_metadata_dir / 'semantic_embedding_index.json'}")

    if args.search:
        matches = pipeline.search(args.search, limit=args.limit, mode=args.search_mode)
        _print_search_results(args.search, matches, args.search_mode)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
