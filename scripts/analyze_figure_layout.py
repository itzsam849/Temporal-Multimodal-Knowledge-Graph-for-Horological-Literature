import fitz
import re

doc = fitz.open("data/2015.5860.Horology_text.pdf")
page = doc[248]  # page 249
pw, ph = page.rect.width, page.rect.height
print(f"Page size: {pw:.1f} x {ph:.1f}")

caption_re = re.compile(
    r"^(?:FIG\.|Fig\.|PLATE|Plate)\.?\s*(\d+[A-Za-z]?)\s*[.—–-]",
    re.IGNORECASE,
)

for block in page.get_text("dict")["blocks"]:
    if block.get("type") != 0:
        continue
    text = "".join(s["text"] for line in block["lines"] for s in line["spans"]).strip()
    if not text:
        continue
    flat = " ".join(text.split())
    if re.search(r"Fig\.\s*9[12]", flat, re.I):
        bbox = block["bbox"]
        print(f"bbox={bbox} coverage={(bbox[3]-bbox[1])/ph*100:.1f}% from top")
        print(f"  {flat[:100]}")

print("\nAll blocks on page:")
for block in page.get_text("dict")["blocks"]:
    if block.get("type") != 0:
        continue
    text = "".join(s["text"] for line in block["lines"] for s in line["spans"]).strip()
    flat = " ".join(text.split())[:80]
    bbox = block["bbox"]
    print(f"  y={bbox[1]:.0f}-{bbox[3]:.0f} ({(bbox[3]-bbox[1])/ph*100:.0f}%h) | {flat}")

doc.close()
