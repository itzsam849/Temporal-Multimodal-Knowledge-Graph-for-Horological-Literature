"""
Image extraction and counting for horological PDF documents.

By default extracts **figures** (diagrams with captions like "Fig. 92.—") by
rendering page regions. Scanned books store each page as full-page background
images (the usual ``image_count: 2``); those are skipped.

Usage:
    python image_extractor.py
    python image_extractor.py --pdf data/pdfs/book.pdf
    python image_extractor.py --mode embedded   # raw embedded images only
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import fitz

logger = logging.getLogger(__name__)

SUPPORTED_IMAGE_EXTENSIONS = frozenset(
    {"png", "jpg", "jpeg", "jpx", "jp2", "gif", "bmp", "tiff", "tif", "webp"}
)

CAPTION_DASH = r"[.—\-–\u2014\u2013]"
FIGURE_ID = r"([IVXLCDM]+|\d+[A-Za-z]?)"

# "Fig. 92.— ..." or "Fig. I.— ..." (Roman numerals)
FIGURE_CAPTION_RE = re.compile(
    rf"^(?:FIG\.|Fig\.)\.?\s*{FIGURE_ID}\s*{CAPTION_DASH}",
    re.IGNORECASE,
)

# "Plate XVI.— ..." or OCR variants like "i'K 11."
PLATE_CAPTION_RE = re.compile(
    rf"^(?:Plate|PLATE|i'K|Pi\.)\.?\s*([IVXLCDM]+|\d+[A-Za-z]?|[A-Z])\s*(?:{CAPTION_DASH}|\.|\s)",
    re.IGNORECASE,
)

FIGURE_NUMBER_RE = re.compile(
    rf"(?:FIG\.|Fig\.|Plate|PLATE|i'K)\.?\s*{FIGURE_ID}",
    re.IGNORECASE,
)

INLINE_FIGURE_RE = re.compile(
    rf"(?:Fig\.|FIG\.)\s*{FIGURE_ID}",
    re.IGNORECASE,
)


class PDFImageExtractionError(Exception):
    """Base error for image extraction failures."""


class CorruptedPDFError(PDFImageExtractionError):
    """Raised when a PDF cannot be opened or read."""


class UnsupportedImageFormatError(PDFImageExtractionError):
    """Raised when an embedded image uses an unsupported format."""


@dataclass
class TextBlock:
    bbox: tuple[float, float, float, float]
    text: str


@dataclass
class ImageRecord:
    image_id: str
    page_number: int
    image_filename: str
    width: int
    height: int
    format: str
    xref: int | None = None
    byte_size: int = 0
    figure_number: str | None = None
    caption: str | None = None
    extraction_method: str = "embedded"
    bbox: list[float] | None = None


@dataclass
class PDFExtractionResult:
    pdf_name: str
    pdf_path: str
    page_count: int
    total_images: int
    extraction_mode: str = "figures"
    images_per_page: dict[int, int] = field(default_factory=dict)
    images: list[ImageRecord] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


@dataclass
class PDFImageExtractor:
    """
    Extract horological figures or embedded images from PDFs.

    Default mode ``figures`` detects caption lines (Fig. 92.—, Plate XV.—),
    crops the diagram region above each caption from a rendered page, and saves
    viewable PNG files. This handles scanned books where diagrams are not
    separate embedded objects.
    """

    project_root: Path = field(
        default_factory=lambda: Path(__file__).resolve().parent
    )
    pdf_dir: Path | None = None
    images_dir: Path | None = None
    metadata_dir: Path | None = None
    reports_dir: Path | None = None
    output_format: str = "png"
    extraction_mode: str = "figures"
    render_dpi: int = 200
    min_figure_gap_ratio: float = 0.08
    plate_page_char_threshold: int = 40
    page_background_threshold: float = 0.85
    horizontal_margin: float = 8.0
    vertical_padding: float = 4.0
    narrow_column_ratio: float = 0.55

    _results: list[PDFExtractionResult] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        root = self.project_root.resolve()
        self.pdf_dir = (self.pdf_dir or root / "data" / "pdfs").resolve()
        self.images_dir = (self.images_dir or root / "extracted" / "images").resolve()
        self.metadata_dir = (
            self.metadata_dir or root / "extracted" / "image_metadata"
        ).resolve()
        self.reports_dir = (self.reports_dir or root / "extracted" / "reports").resolve()

    def ensure_directories(self) -> None:
        self.pdf_dir.mkdir(parents=True, exist_ok=True)
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    def _iter_pdfs(self) -> list[Path]:
        candidates: list[Path] = []
        search_dirs = [self.pdf_dir, self.project_root / "data"]

        for directory in search_dirs:
            if not directory.exists():
                continue
            for path in directory.iterdir():
                if path.is_file() and path.suffix.lower() == ".pdf":
                    candidates.append(path.resolve())

        unique: dict[str, Path] = {}
        for path in sorted(candidates):
            unique.setdefault(path.name, path)
        return list(unique.values())

    def _open_pdf(self, pdf_path: Path) -> fitz.Document:
        try:
            document = fitz.open(pdf_path)
        except Exception as exc:
            raise CorruptedPDFError(f"Cannot open PDF '{pdf_path.name}': {exc}") from exc

        if document.page_count == 0:
            document.close()
            raise CorruptedPDFError(f"PDF '{pdf_path.name}' has no pages.")

        return document

    @staticmethod
    def _block_text(block: dict) -> str:
        return "".join(
            span["text"] for line in block["lines"] for span in line["spans"]
        ).strip()

    @staticmethod
    def _normalize_text(text: str) -> str:
        return " ".join(text.split())

    def _get_text_blocks(self, page: fitz.Page) -> list[TextBlock]:
        blocks: list[TextBlock] = []
        for block in page.get_text("dict")["blocks"]:
            if block.get("type") != 0:
                continue
            text = self._block_text(block)
            if text:
                blocks.append(TextBlock(bbox=tuple(block["bbox"]), text=text))
        blocks.sort(key=lambda item: (item.bbox[1], item.bbox[0]))
        return blocks

    @staticmethod
    def _caption_kind(text: str) -> str | None:
        normalized = " ".join(text.split())
        if FIGURE_CAPTION_RE.match(normalized):
            return "figure"
        if PLATE_CAPTION_RE.match(normalized):
            return "plate"
        return None

    @staticmethod
    def _figure_number_from_caption(text: str) -> str | None:
        match = FIGURE_NUMBER_RE.search(" ".join(text.split()))
        return match.group(1) if match else None

    @staticmethod
    def _figure_slug(figure_number: str | None, fallback: str) -> str:
        if not figure_number:
            return fallback
        slug = re.sub(r"[^\w]+", "_", figure_number).strip("_")
        return slug or fallback

    def _region_top_before_caption(
        self,
        blocks: list[TextBlock],
        cap_index: int,
        cap_y0: float,
        page_rect: fitz.Rect,
        min_gap: float,
    ) -> float:
        """Use the deepest body-text break before a large vertical gap."""
        region_top = page_rect.y0 + self.vertical_padding
        for index in range(cap_index):
            block_bottom = blocks[index].bbox[3]
            if cap_y0 - block_bottom >= min_gap:
                region_top = max(region_top, block_bottom + self.vertical_padding)
        return region_top

    def _expand_horizontal_bounds(
        self,
        blocks: list[TextBlock],
        region_top: float,
        region_bottom: float,
        cap_x0: float,
        cap_x1: float,
        page_rect: fitz.Rect,
    ) -> tuple[float, float]:
        x0 = max(page_rect.x0 + self.horizontal_margin, cap_x0 - self.horizontal_margin)
        x1 = min(page_rect.x1 - self.horizontal_margin, cap_x1 + self.horizontal_margin)
        for block in blocks:
            bx0, by0, bx1, by1 = block.bbox
            if by1 >= region_top and by0 <= region_bottom:
                x0 = min(x0, bx0)
                x1 = max(x1, bx1)
        x0 = max(page_rect.x0 + self.horizontal_margin, x0 - self.horizontal_margin)
        x1 = min(page_rect.x1 - self.horizontal_margin, x1 + self.horizontal_margin)
        return x0, x1

    def _append_region(
        self,
        regions: list[dict],
        *,
        figure_number: str | None,
        caption: str,
        bbox: list[float],
        method: str,
    ) -> None:
        x0, y0, x1, y1 = bbox
        if x1 <= x0 or y1 <= y0:
            return
        if (y1 - y0) < 30 or (x1 - x0) < 30:
            return
        regions.append(
            {
                "figure_number": figure_number,
                "caption": caption,
                "bbox": bbox,
                "extraction_method": method,
            }
        )

    def _dedupe_regions(self, regions: list[dict]) -> list[dict]:
        kept: list[dict] = []
        for region in sorted(regions, key=lambda item: item["bbox"][1]):
            rx0, ry0, rx1, ry1 = region["bbox"]
            area = max((rx1 - rx0) * (ry1 - ry0), 1.0)
            duplicate = False
            for existing in kept:
                ex0, ey0, ex1, ey1 = existing["bbox"]
                ix0, iy0 = max(rx0, ex0), max(ry0, ey0)
                ix1, iy1 = min(rx1, ex1), min(ry1, ey1)
                if ix1 <= ix0 or iy1 <= iy0:
                    continue
                overlap = (ix1 - ix0) * (iy1 - iy0) / area
                if overlap > 0.65:
                    duplicate = True
                    break
            if not duplicate:
                kept.append(region)
        return kept

    def _find_fig_above_caption_regions(
        self,
        page: fitz.Page,
        blocks: list[TextBlock],
        min_gap: float,
    ) -> list[dict]:
        regions: list[dict] = []
        caption_indices = [
            index
            for index, block in enumerate(blocks)
            if self._caption_kind(block.text) == "figure"
        ]

        for cap_index in caption_indices:
            caption_block = blocks[cap_index]
            cap_x0, cap_y0, cap_x1, _ = caption_block.bbox
            region_top = self._region_top_before_caption(
                blocks, cap_index, cap_y0, page.rect, min_gap
            )
            region_bottom = cap_y0 - self.vertical_padding
            if region_bottom - region_top < min_gap:
                continue

            x0, x1 = self._expand_horizontal_bounds(
                blocks, region_top, region_bottom, cap_x0, cap_x1, page.rect
            )
            self._append_region(
                regions,
                figure_number=self._figure_number_from_caption(caption_block.text),
                caption=self._normalize_text(caption_block.text),
                bbox=[x0, region_top, x1, region_bottom],
                method="figure_crop",
            )
        return regions

    def _find_plate_regions(self, page: fitz.Page, blocks: list[TextBlock]) -> list[dict]:
        """Plate captions at top with illustration below, or multiple plates per page."""
        regions: list[dict] = []
        min_gap = page.rect.height * self.min_figure_gap_ratio
        caption_indices = [
            index
            for index, block in enumerate(blocks)
            if self._caption_kind(block.text) == "plate"
        ]

        for position, cap_index in enumerate(caption_indices):
            caption_block = blocks[cap_index]
            cap_y1 = caption_block.bbox[3]

            caption_end = cap_y1
            scan = cap_index
            while scan + 1 < len(blocks):
                next_block = blocks[scan + 1]
                if next_block.bbox[1] - caption_end > 28:
                    break
                if self._caption_kind(next_block.text):
                    break
                caption_end = max(caption_end, next_block.bbox[3])
                scan += 1

            if position + 1 < len(caption_indices):
                region_bottom = blocks[caption_indices[position + 1]].bbox[1] - self.vertical_padding
            else:
                region_bottom = page.rect.y1 - self.horizontal_margin

            region_top = caption_end + self.vertical_padding
            if region_bottom - region_top < min_gap:
                continue

            x0 = page.rect.x0 + self.horizontal_margin
            x1 = page.rect.x1 - self.horizontal_margin
            self._append_region(
                regions,
                figure_number=self._figure_number_from_caption(caption_block.text),
                caption=self._normalize_text(caption_block.text),
                bbox=[x0, region_top, x1, region_bottom],
                method="plate_crop",
            )
        return regions

    def _find_full_page_plate_regions(
        self,
        page: fitz.Page,
        blocks: list[TextBlock],
    ) -> list[dict]:
        total_chars = sum(len(block.text) for block in blocks)
        if total_chars >= self.plate_page_char_threshold:
            return []

        margin = self.horizontal_margin
        bbox = [
            page.rect.x0 + margin,
            page.rect.y0 + margin,
            page.rect.x1 - margin,
            page.rect.y1 - margin,
        ]
        return [
            {
                "figure_number": None,
                "caption": "Full-page plate (minimal text on page)",
                "bbox": bbox,
                "extraction_method": "full_page_plate",
            }
        ]

    def _find_inline_figure_regions(
        self,
        page: fitz.Page,
        blocks: list[TextBlock],
    ) -> list[dict]:
        """Text wraps in a narrow column beside an illustration (e.g. Fig. 7 on page 40)."""
        regions: list[dict] = []
        page_width = page.rect.width
        narrow_limit = page_width * self.narrow_column_ratio
        min_height = page.rect.height * 0.12

        index = 0
        while index < len(blocks):
            block = blocks[index]
            match = INLINE_FIGURE_RE.search(block.text)
            if not match or self._caption_kind(block.text):
                index += 1
                continue

            figure_number = match.group(1)
            run = [block]
            cursor = index + 1
            while cursor < len(blocks):
                candidate = blocks[cursor]
                if self._caption_kind(candidate.text):
                    break
                if candidate.bbox[2] > narrow_limit:
                    break
                if abs(candidate.bbox[0] - block.bbox[0]) > 35:
                    break
                if candidate.bbox[1] - run[-1].bbox[3] > 40:
                    break
                run.append(candidate)
                cursor += 1

            if len(run) < 2:
                index += 1
                continue

            y0 = run[0].bbox[1] - self.vertical_padding
            y1 = run[-1].bbox[3] + self.vertical_padding
            if y1 - y0 < min_height:
                index = cursor
                continue

            text_right = max(item.bbox[2] for item in run)
            x0 = text_right + self.vertical_padding
            x1 = page.rect.x1 - self.horizontal_margin
            if x1 - x0 < page_width * 0.22:
                index = cursor
                continue

            caption = self._normalize_text(run[0].text)
            self._append_region(
                regions,
                figure_number=figure_number,
                caption=caption,
                bbox=[x0, y0, x1, y1],
                method="inline_crop",
            )
            index = cursor
        return regions

    def _find_figure_regions(self, page: fitz.Page) -> list[dict]:
        blocks = self._get_text_blocks(page)
        min_gap = page.rect.height * self.min_figure_gap_ratio

        regions: list[dict] = []
        regions.extend(self._find_fig_above_caption_regions(page, blocks, min_gap))
        regions.extend(self._find_plate_regions(page, blocks))
        regions.extend(self._find_inline_figure_regions(page, blocks))
        regions.extend(self._find_full_page_plate_regions(page, blocks))
        return self._dedupe_regions(regions)

    def _render_region(
        self,
        page: fitz.Page,
        bbox: tuple[float, float, float, float],
        output_path: Path,
    ) -> tuple[int, int, int]:
        zoom = self.render_dpi / 72.0
        matrix = fitz.Matrix(zoom, zoom)
        clip = fitz.Rect(bbox)
        pixmap = page.get_pixmap(matrix=matrix, clip=clip, alpha=False)
        try:
            width, height = pixmap.width, pixmap.height
            pixmap.save(output_path)
        finally:
            pixmap = None
        return width, height, output_path.stat().st_size

    def _max_page_coverage(self, page: fitz.Page, xref: int) -> float:
        page_area = page.rect.width * page.rect.height
        if page_area <= 0:
            return 0.0
        return max(
            (rect.width * rect.height) / page_area
            for rect in page.get_image_rects(xref)
        ) or 0.0

    def _save_decoded_image(
        self,
        document: fitz.Document,
        xref: int,
        output_path: Path,
    ) -> tuple[int, int, int]:
        pixmap = fitz.Pixmap(document, xref)
        try:
            if pixmap.n - pixmap.alpha > 3:
                rgb = fitz.Pixmap(fitz.csRGB, pixmap)
                pixmap = rgb
            width, height = pixmap.width, pixmap.height
            if self.output_format == "jpg":
                pixmap.save(output_path, output="jpeg")
            else:
                pixmap.save(output_path)
        finally:
            pixmap = None
        return width, height, output_path.stat().st_size

    def _extract_figures(self, pdf_path: Path, result: PDFExtractionResult) -> None:
        pdf_stem = pdf_path.stem
        output_dir = self.images_dir / pdf_stem
        document = self._open_pdf(pdf_path)
        result.page_count = document.page_count

        global_index = 0

        try:
            for page_index in range(document.page_count):
                page_number = page_index + 1
                page = document[page_index]
                page_figure_count = 0

                try:
                    regions = self._find_figure_regions(page)
                except Exception as exc:
                    message = f"Page {page_number}: figure detection failed ({exc})"
                    logger.warning(message)
                    result.errors.append(message)
                    result.images_per_page[page_number] = 0
                    continue

                for region_index, region in enumerate(regions):
                    figure_number = region.get("figure_number")
                    if figure_number:
                        slug = self._figure_slug(figure_number, str(region_index + 1))
                        name_part = f"fig_{slug}"
                    elif region.get("extraction_method") == "full_page_plate":
                        name_part = "plate_full"
                    else:
                        name_part = f"fig_{region_index + 1:02d}"

                    image_filename = (
                        f"page_{page_number:03d}_{name_part}.{self.output_format}"
                    )
                    image_id = f"{pdf_stem}_p{page_number:03d}_fig{global_index:04d}"
                    output_path = output_dir / image_filename

                    try:
                        width, height, byte_size = self._render_region(
                            page,
                            tuple(region["bbox"]),
                            output_path,
                        )
                    except Exception as exc:
                        label = figure_number or name_part
                        message = (
                            f"Page {page_number}, {label}: "
                            f"failed to render figure ({exc})"
                        )
                        logger.warning(message)
                        result.errors.append(message)
                        continue

                    if byte_size == 0:
                        output_path.unlink(missing_ok=True)
                        continue

                    result.images.append(
                        ImageRecord(
                            image_id=image_id,
                            page_number=page_number,
                            image_filename=image_filename,
                            width=width,
                            height=height,
                            format=self.output_format,
                            byte_size=byte_size,
                            figure_number=figure_number,
                            caption=region["caption"],
                            extraction_method=region.get("extraction_method", "figure_crop"),
                            bbox=region["bbox"],
                        )
                    )
                    page_figure_count += 1
                    global_index += 1

                result.images_per_page[page_number] = page_figure_count
        finally:
            document.close()

        result.total_images = len(result.images)

    def _extract_embedded(self, pdf_path: Path, result: PDFExtractionResult) -> None:
        pdf_stem = pdf_path.stem
        output_dir = self.images_dir / pdf_stem
        document = self._open_pdf(pdf_path)
        result.page_count = document.page_count
        global_index = 0

        try:
            for page_index in range(document.page_count):
                page_number = page_index + 1
                page = document[page_index]
                page_image_count = 0
                seen_xrefs: set[int] = set()

                for image_info in page.get_images(full=True):
                    xref = image_info[0]
                    if xref in seen_xrefs:
                        continue
                    seen_xrefs.add(xref)

                    coverage = self._max_page_coverage(page, xref)
                    if coverage >= self.page_background_threshold:
                        continue

                    image_filename = (
                        f"page_{page_number:03d}_img_{page_image_count:03d}"
                        f".{self.output_format}"
                    )
                    output_path = output_dir / image_filename

                    try:
                        width, height, byte_size = self._save_decoded_image(
                            document, xref, output_path
                        )
                    except Exception as exc:
                        result.errors.append(
                            f"Page {page_number}, xref {xref}: decode failed ({exc})"
                        )
                        continue

                    if byte_size == 0:
                        output_path.unlink(missing_ok=True)
                        continue

                    result.images.append(
                        ImageRecord(
                            image_id=f"{pdf_stem}_p{page_number:03d}_img{global_index:04d}",
                            page_number=page_number,
                            image_filename=image_filename,
                            width=width,
                            height=height,
                            format=self.output_format,
                            xref=xref,
                            byte_size=byte_size,
                            extraction_method="embedded",
                        )
                    )
                    page_image_count += 1
                    global_index += 1

                result.images_per_page[page_number] = page_image_count
        finally:
            document.close()

        result.total_images = len(result.images)

    def _extract_single_pdf(self, pdf_path: Path) -> PDFExtractionResult:
        pdf_stem = pdf_path.stem
        output_dir = self.images_dir / pdf_stem
        if output_dir.exists():
            shutil.rmtree(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        result = PDFExtractionResult(
            pdf_name=pdf_path.name,
            pdf_path=str(pdf_path.resolve()),
            page_count=0,
            total_images=0,
            extraction_mode=self.extraction_mode,
        )

        try:
            if self.extraction_mode == "embedded":
                self._extract_embedded(pdf_path, result)
            else:
                self._extract_figures(pdf_path, result)
        except CorruptedPDFError:
            raise

        self._save_image_metadata(pdf_stem, result)
        return result

    def _save_image_metadata(self, pdf_stem: str, result: PDFExtractionResult) -> Path:
        payload = {
            "pdf_name": result.pdf_name,
            "pdf_path": result.pdf_path,
            "extracted_at": datetime.now(timezone.utc).isoformat(),
            "extraction_mode": result.extraction_mode,
            "page_count": result.page_count,
            "total_images": result.total_images,
            "images": [
                {
                    "image_id": record.image_id,
                    "page_number": record.page_number,
                    "image_filename": record.image_filename,
                    "width": record.width,
                    "height": record.height,
                    "format": record.format,
                    "figure_number": record.figure_number,
                    "caption": record.caption,
                    "extraction_method": record.extraction_method,
                    "bbox": record.bbox,
                    "xref": record.xref,
                    "byte_size": record.byte_size,
                }
                for record in result.images
            ],
            "images_per_page": {
                str(page): count for page, count in sorted(result.images_per_page.items())
            },
            "errors": result.errors,
        }
        metadata_path = self.metadata_dir / f"{pdf_stem}_images.json"
        metadata_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return metadata_path

    def extract_images(self, pdf_paths: list[Path] | None = None) -> list[PDFExtractionResult]:
        """Extract figures or embedded images from PDFs."""
        self.ensure_directories()
        targets = pdf_paths if pdf_paths is not None else self._iter_pdfs()

        results: list[PDFExtractionResult] = []
        for pdf_path in targets:
            try:
                results.append(self._extract_single_pdf(pdf_path))
            except CorruptedPDFError as exc:
                logger.error(str(exc))
                results.append(
                    PDFExtractionResult(
                        pdf_name=pdf_path.name,
                        pdf_path=str(pdf_path.resolve()),
                        page_count=0,
                        total_images=0,
                        extraction_mode=self.extraction_mode,
                        errors=[str(exc)],
                    )
                )

        self._results = results
        return results

    def count_images(self, pdf_path: Path | None = None) -> dict:
        if pdf_path is not None:
            cached = next(
                (r for r in self._results if r.pdf_path == str(pdf_path.resolve())),
                None,
            )
            if cached is not None:
                return {
                    "pdf_name": cached.pdf_name,
                    "page_count": cached.page_count,
                    "total_images": cached.total_images,
                    "images_per_page": dict(cached.images_per_page),
                }

            document = self._open_pdf(pdf_path)
            try:
                images_per_page: dict[int, int] = {}
                total = 0
                for page_index in range(document.page_count):
                    page_number = page_index + 1
                    page = document[page_index]
                    if self.extraction_mode == "figures":
                        count = len(self._find_figure_regions(page))
                    else:
                        seen: set[int] = set()
                        count = 0
                        for image_info in page.get_images(full=True):
                            xref = image_info[0]
                            if xref in seen:
                                continue
                            seen.add(xref)
                            if self._max_page_coverage(page, xref) < self.page_background_threshold:
                                count += 1
                    images_per_page[page_number] = count
                    total += count
                return {
                    "pdf_name": pdf_path.name,
                    "page_count": document.page_count,
                    "total_images": total,
                    "images_per_page": images_per_page,
                }
            finally:
                document.close()

        if not self._results:
            self.extract_images()

        return {
            result.pdf_name: {
                "page_count": result.page_count,
                "total_images": result.total_images,
                "images_per_page": dict(result.images_per_page),
            }
            for result in self._results
        }

    def generate_report(self) -> dict:
        self.ensure_directories()

        if not self._results:
            self.extract_images()

        documents = []
        for result in self._results:
            documents.append(
                {
                    "pdf_name": result.pdf_name,
                    "pdf_path": result.pdf_path,
                    "extraction_mode": result.extraction_mode,
                    "page_count": result.page_count,
                    "total_images_extracted": result.total_images,
                    "images_per_page": {
                        str(page): count
                        for page, count in sorted(result.images_per_page.items())
                    },
                    "metadata_file": str(
                        (self.metadata_dir / f"{Path(result.pdf_name).stem}_images.json").resolve()
                    ),
                    "images_dir": str(
                        (self.images_dir / Path(result.pdf_name).stem).resolve()
                    ),
                    "errors": result.errors,
                }
            )

        report = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "pdf_count": len(documents),
            "total_images_extracted": sum(doc["total_images_extracted"] for doc in documents),
            "documents": documents,
        }

        report_path = self.reports_dir / "image_report.json"
        report_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        report["report_path"] = str(report_path.resolve())
        return report

    def print_summary(self, result: PDFExtractionResult) -> None:
        print(f"PDF: {result.pdf_name}")
        print(f"Mode: {result.extraction_mode}")
        print(f"Pages: {result.page_count}")
        print(f"Images Extracted: {result.total_images}")
        print(f"Images folder: {(self.images_dir / Path(result.pdf_name).stem).resolve()}")
        print()

        for page_number in range(1, result.page_count + 1):
            count = result.images_per_page.get(page_number, 0)
            print(f"Page {page_number} -> {count} images")

        figures = [r for r in result.images if r.figure_number][:5]
        if figures:
            print()
            print("Sample figures:")
            for record in figures:
                print(
                    f"  Fig. {record.figure_number} (page {record.page_number}) "
                    f"-> {record.image_filename}"
                )

        if result.errors:
            print()
            print(f"Warnings: {len(result.errors)}")
            for error in result.errors[:5]:
                print(f"  - {error}")
            if len(result.errors) > 5:
                print(f"  ... and {len(result.errors) - 5} more")


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="Extract horological figures or embedded images from PDFs."
    )
    parser.add_argument("--pdf", type=Path, help="Process a single PDF file.")
    parser.add_argument("--project-root", type=Path, default=None)
    parser.add_argument(
        "--mode",
        choices=("figures", "embedded"),
        default="figures",
        help="figures = crop diagrams by caption (default); embedded = decode inline images",
    )
    parser.add_argument("--dpi", type=int, default=200, help="Render DPI for figure crops.")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    extractor = PDFImageExtractor(
        project_root=args.project_root or Path(__file__).resolve().parent,
        extraction_mode=args.mode,
        render_dpi=args.dpi,
    )
    extractor.ensure_directories()

    pdf_targets = [args.pdf] if args.pdf else None
    if pdf_targets is None and not extractor._iter_pdfs():
        print(f"No PDF files found in {extractor.pdf_dir} or data/", file=sys.stderr)
        return 1

    results = extractor.extract_images(pdf_targets)
    report = extractor.generate_report()

    if not args.quiet:
        for index, result in enumerate(results):
            if index > 0:
                print()
            extractor.print_summary(result)
        print()
        print(f"Report saved: {report['report_path']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
