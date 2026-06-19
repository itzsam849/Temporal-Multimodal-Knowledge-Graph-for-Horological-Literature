import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from image_extractor import PDFImageExtractor
import fitz

e = PDFImageExtractor()
doc = fitz.open("data/2015.5860.Horology_text.pdf")
for pn in [19, 23, 28, 29, 40, 249]:
    page = doc[pn - 1]
    regions = e._find_figure_regions(page)
    print(f"Page {pn}: {len(regions)} regions")
    for r in regions:
        fig = r.get("figure_number")
        cap = r["caption"][:60]
        print(f"  fig={fig} method={r['extraction_method']} | {cap}")
doc.close()
