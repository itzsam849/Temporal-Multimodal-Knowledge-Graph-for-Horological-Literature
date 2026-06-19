"""Temporary script to analyze embedded images in a PDF."""
import fitz
from pathlib import Path

pdf = Path("data/2015.5860.Horology_text.pdf")
doc = fitz.open(pdf)

for pn in [1, 2, 320, 321, 322, 4]:
    page = doc[pn - 1]
    imgs = page.get_images(full=True)
    text_len = len(page.get_text("text").strip())
    pw, ph = page.rect.width, page.rect.height
    print(f"=== Page {pn} (text len={text_len}, page={pw:.0f}x{ph:.0f}) ===")
    print(f"  get_images count: {len(imgs)}")
    seen_xrefs: set[int] = set()
    for i, info in enumerate(imgs):
        xref = info[0]
        smask = info[1]
        width = info[2]
        height = info[3]
        try:
            bi = doc.extract_image(xref)
            w, h = bi.get("width"), bi.get("height")
            ext = bi.get("ext")
            size = len(bi.get("image", b""))
            rects = page.get_image_rects(xref)
            dup = xref in seen_xrefs
            seen_xrefs.add(xref)
            print(
                f"  img {i}: xref={xref} smask={smask} "
                f"info={width}x{height} extracted={w}x{h} ext={ext} "
                f"bytes={size} rects={len(rects)} duplicate_xref={dup}"
            )
            for r in rects:
                coverage = (r.width * r.height) / (pw * ph) * 100
                print(f"    rect: {r.width:.0f}x{r.height:.0f} @ ({r.x0:.0f},{r.y0:.0f}) coverage={coverage:.1f}%")
        except Exception as e:
            print(f"  img {i}: error {e}")
    print()

doc.close()
