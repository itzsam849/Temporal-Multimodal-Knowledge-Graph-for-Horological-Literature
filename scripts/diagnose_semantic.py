import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from multimodal import ImageUnderstandingPipeline

query = "Swiss chronograph with lever and wheels"
pipeline = ImageUnderstandingPipeline()
results = pipeline.search_semantic(query, limit=8)

print(f"Query: {query}\n")
for i, r in enumerate(results, 1):
    fig = r.get("figure_number")
    label = f"Fig. {fig}" if fig else "plate/figure"
    print(f"{i}. {label} page {r['page_number']} score={r['semantic_score']:.4f}")
    print(f"   image={r.get('image_score', 0):.3f} text={r.get('text_score', 0):.3f}")
    cap = (r.get("semantic_caption_text") or r.get("source_caption") or "")[:100]
    print(f"   caption: {cap}")
