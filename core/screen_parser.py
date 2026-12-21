"""Multi-scale screenshot grid/ROI + OCR/element bounding box extractor.

Implements:
- `BBox` geometric primitives (pixel, normalized [0,1], and Qwen2.5-VL [0,1000] coords)
- `MultiScaleGridPlanner` for coarse global grids + overlapping high-res ROI tiles
- `ScreenParser` combining optional RapidOCR + OpenCV UI element detection + cross-scale NMS/fusion
- Set-of-Mark (SoM) annotated screenshot rendering for VLM prompting
- Deterministic synthetic UI generator for offline demos, benchmarks, and tests
"""

from __future__ import annotations

import logging
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    import cv2  # type: ignore

    _HAS_CV2 = True
except Exception:  # pragma: no cover
    cv2 = None
    _HAS_CV2 = False

try:
    from rapidocr_onnxruntime import RapidOCR  # type: ignore

    _HAS_RAPIDOCR = True
except Exception:  # pragma: no cover
    RapidOCR = None
    _HAS_RAPIDOCR = False

logger = logging.getLogger(__name__)

ImageInput = Union[Image.Image, np.ndarray, str, Path]


@dataclass(frozen=True)
class BBox:
    """Axis-aligned 2D bounding box in pixel coordinates [x1, y1, x2, y2]."""

    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self) -> None:
        x1, x2 = float(self.x1), float(self.x2)
        y1, y2 = float(self.y1), float(self.y2)
        if x2 < x1:
            x1, x2 = x2, x1
        if y2 < y1:
            y1, y2 = y2, y1
        object.__setattr__(self, "x1", x1)
        object.__setattr__(self, "y1", y1)
        object.__setattr__(self, "x2", x2)
        object.__setattr__(self, "y2", y2)

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> Tuple[float, float]:
        return ((self.x1 + self.x2) * 0.5, (self.y1 + self.y2) * 0.5)

    def as_int_tuple(self) -> Tuple[int, int, int, int]:
        return (
            int(round(self.x1)),
            int(round(self.y1)),
            int(round(self.x2)),
            int(round(self.y2)),
        )

    def as_list(self) -> List[float]:
        return [float(self.x1), float(self.y1), float(self.x2), float(self.y2)]

    def clamp(self, img_width: int, img_height: int) -> "BBox":
        return BBox(
            x1=max(0.0, min(float(img_width), self.x1)),
            y1=max(0.0, min(float(img_height), self.y1)),
            x2=max(0.0, min(float(img_width), self.x2)),
            y2=max(0.0, min(float(img_height), self.y2)),
        )

    def expand(self, pad_x: float, pad_y: Optional[float] = None) -> "BBox":
        py = pad_x if pad_y is None else pad_y
        return BBox(self.x1 - pad_x, self.y1 - py, self.x2 + pad_x, self.y2 + py)

    def translate(self, dx: float, dy: float) -> "BBox":
        return BBox(self.x1 + dx, self.y1 + dy, self.x2 + dx, self.y2 + dy)

    def scale(self, sx: float, sy: Optional[float] = None) -> "BBox":
        scale_y = sx if sy is None else sy
        return BBox(self.x1 * sx, self.y1 * scale_y, self.x2 * sx, self.y2 * scale_y)

    def contains_point(self, x: float, y: float, margin: float = 0.0) -> bool:
        return (
            (self.x1 - margin) <= x <= (self.x2 + margin)
            and (self.y1 - margin) <= y <= (self.y2 + margin)
        )

    def intersection_area(self, other: "BBox") -> float:
        ix1 = max(self.x1, other.x1)
        iy1 = max(self.y1, other.y1)
        ix2 = min(self.x2, other.x2)
        iy2 = min(self.y2, other.y2)
        return max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)

    def iou(self, other: "BBox") -> float:
        inter = self.intersection_area(other)
        if inter <= 0.0:
            return 0.0
        union = self.area + other.area - inter
        return inter / union if union > 0.0 else 0.0

    def to_normalized(
        self, img_width: int, img_height: int, scale: float = 1.0
    ) -> Tuple[float, float, float, float]:
        w = max(1.0, float(img_width))
        h = max(1.0, float(img_height))
        return (
            (self.x1 / w) * scale,
            (self.y1 / h) * scale,
            (self.x2 / w) * scale,
            (self.y2 / h) * scale,
        )

    def to_qwen_1000(self, img_width: int, img_height: int) -> Tuple[int, int, int, int]:
        nx1, ny1, nx2, ny2 = self.to_normalized(img_width, img_height, scale=1000.0)
        return (
            max(0, min(1000, int(round(nx1)))),
            max(0, min(1000, int(round(ny1)))),
            max(0, min(1000, int(round(nx2)))),
            max(0, min(1000, int(round(ny2)))),
        )

    @classmethod
    def from_normalized(
        cls,
        coords: Sequence[float],
        img_width: int,
        img_height: int,
        scale: float = 1.0,
    ) -> "BBox":
        x1, y1, x2, y2 = coords
        return cls(
            x1=(float(x1) / scale) * img_width,
            y1=(float(y1) / scale) * img_height,
            x2=(float(x2) / scale) * img_width,
            y2=(float(y2) / scale) * img_height,
        ).clamp(img_width, img_height)


@dataclass
class GridCell:
    """A single labeled cell in the coarse screenshot grid (e.g. A1..D4)."""

    label: str
    row: int
    col: int
    bbox: BBox

    def to_dict(self) -> Dict[str, Any]:
        return {
            "label": self.label,
            "row": self.row,
            "col": self.col,
            "bbox": self.bbox.as_list(),
        }


@dataclass
class ROICrop:
    """A region-of-interest crop with scale metadata for multi-scale extraction."""

    roi_id: str
    scale_level: int
    bbox: BBox
    upscale_factor: float = 1.0
    reason: str = "grid_tile"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "roi_id": self.roi_id,
            "scale_level": self.scale_level,
            "bbox": self.bbox.as_list(),
            "upscale_factor": self.upscale_factor,
            "reason": self.reason,
        }


@dataclass
class UIElement:
    """A detected interactive or textual element grounded on screen."""

    element_id: str
    text: str
    element_type: str
    bbox: BBox
    confidence: float
    source: str
    scale_level: int = 0
    grid_cell: str = ""
    roi_id: str = "global"
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def center(self) -> Tuple[float, float]:
        return self.bbox.center

    def to_dict(self, img_width: Optional[int] = None, img_height: Optional[int] = None) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "element_id": self.element_id,
            "text": self.text,
            "element_type": self.element_type,
            "bbox": self.bbox.as_list(),
            "center": list(self.center),
            "confidence": round(float(self.confidence), 4),
            "source": self.source,
            "scale_level": self.scale_level,
            "grid_cell": self.grid_cell,
            "roi_id": self.roi_id,
            "metadata": self.metadata,
        }
        if img_width and img_height:
            payload["bbox_norm1000"] = list(self.bbox.to_qwen_1000(img_width, img_height))
        return payload


@dataclass
class ParsedScreen:
    """Structured output of multi-scale screen parsing."""

    width: int
    height: int
    elements: List[UIElement]
    grid_cells: List[GridCell]
    rois: List[ROICrop]
    metadata: Dict[str, Any] = field(default_factory=dict)

    def find_by_text(self, query: str, case_sensitive: bool = False) -> List[UIElement]:
        q = query if case_sensitive else query.lower()
        matches: List[UIElement] = []
        for elem in self.elements:
            txt = elem.text if case_sensitive else elem.text.lower()
            if q and q in txt:
                matches.append(elem)
        return matches

    def element_at(self, x: float, y: float) -> Optional[UIElement]:
        candidates = [e for e in self.elements if e.bbox.contains_point(x, y)]
        if not candidates:
            return None
        # Prefer tightest (smallest area) element when boxes are nested.
        candidates.sort(key=lambda e: (e.bbox.area, -e.confidence))
        return candidates[0]

    def to_prompt_context(self, max_elements: int = 80) -> str:
        lines = [
            f"Screen: {self.width}x{self.height} | Detected elements: {len(self.elements)} | Grid cells: {len(self.grid_cells)}",
            "Elements (id | type | cell | norm1000_bbox | text):",
        ]
        for elem in self.elements[:max_elements]:
            qbox = elem.bbox.to_qwen_1000(self.width, self.height)
            clean_text = elem.text.replace("\n", " ").strip() or "<unlabeled>"
            lines.append(
                f"  [{elem.element_id}] {elem.element_type:<8} | {elem.grid_cell:<3} | "
                f"({qbox[0]},{qbox[1]},{qbox[2]},{qbox[3]}) | conf={elem.confidence:.2f} | {clean_text}"
            )
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "width": self.width,
            "height": self.height,
            "elements": [e.to_dict(self.width, self.height) for e in self.elements],
            "grid_cells": [c.to_dict() for c in self.grid_cells],
            "rois": [r.to_dict() for r in self.rois],
            "metadata": self.metadata,
        }


def load_image_rgb(image: ImageInput) -> Image.Image:
    """Normalize PIL Image, NumPy array, or filesystem path into an RGB PIL Image."""
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, (str, Path)):
        return Image.open(image).convert("RGB")
    if isinstance(image, np.ndarray):
        arr = image
        if arr.ndim == 2:
            return Image.fromarray(arr).convert("RGB")
        if arr.shape[2] == 4:
            return Image.fromarray(arr[:, :, :3].astype(np.uint8)).convert("RGB")
        return Image.fromarray(arr.astype(np.uint8)).convert("RGB")
    raise TypeError(f"Unsupported image input type: {type(image)!r}")


class MultiScaleGridPlanner:
    """Generates coarse coordinate grids and overlapping high-resolution ROI tiles."""

    def __init__(
        self,
        grid_rows: int = 4,
        grid_cols: int = 4,
        tile_rows: int = 2,
        tile_cols: int = 2,
        tile_overlap: float = 0.12,
        tile_upscale: float = 1.5,
    ) -> None:
        self.grid_rows = max(1, grid_rows)
        self.grid_cols = max(1, grid_cols)
        self.tile_rows = max(1, tile_rows)
        self.tile_cols = max(1, tile_cols)
        self.tile_overlap = max(0.0, min(0.45, tile_overlap))
        self.tile_upscale = max(1.0, tile_upscale)

    @staticmethod
    def _col_label(col_idx: int) -> str:
        # 0 -> A, 1 -> B, ..., 26 -> AA
        label = ""
        idx = col_idx
        while True:
            label = chr(ord("A") + (idx % 26)) + label
            idx = idx // 26 - 1
            if idx < 0:
                break
        return label

    def build_grid(self, width: int, height: int) -> List[GridCell]:
        cells: List[GridCell] = []
        cell_w = width / self.grid_cols
        cell_h = height / self.grid_rows
        for r in range(self.grid_rows):
            for c in range(self.grid_cols):
                label = f"{self._col_label(c)}{r + 1}"
                bbox = BBox(
                    x1=c * cell_w,
                    y1=r * cell_h,
                    x2=(c + 1) * cell_w,
                    y2=(r + 1) * cell_h,
                ).clamp(width, height)
                cells.append(GridCell(label=label, row=r, col=c, bbox=bbox))
        return cells

    def cell_for_point(
        self, x: float, y: float, grid_cells: Sequence[GridCell]
    ) -> str:
        for cell in grid_cells:
            if cell.bbox.contains_point(x, y):
                return cell.label
        if not grid_cells:
            return ""
        # Fallback to nearest cell center
        best = min(
            grid_cells,
            key=lambda c: math.hypot(c.bbox.center[0] - x, c.bbox.center[1] - y),
        )
        return best.label

    def build_multiscale_rois(
        self,
        width: int,
        height: int,
        focus_regions: Optional[Sequence[BBox]] = None,
    ) -> List[ROICrop]:
        rois: List[ROICrop] = [
            ROICrop(
                roi_id="global",
                scale_level=0,
                bbox=BBox(0.0, 0.0, float(width), float(height)),
                upscale_factor=1.0,
                reason="full_screen",
            )
        ]

        # Scale level 1: overlapping tiled ROIs for small text / dense toolbars
        tile_w = width / self.tile_cols
        tile_h = height / self.tile_rows
        pad_x = tile_w * self.tile_overlap
        pad_y = tile_h * self.tile_overlap
        for r in range(self.tile_rows):
            for c in range(self.tile_cols):
                raw_box = BBox(
                    x1=c * tile_w - pad_x,
                    y1=r * tile_h - pad_y,
                    x2=(c + 1) * tile_w + pad_x,
                    y2=(r + 1) * tile_h + pad_y,
                ).clamp(width, height)
                rois.append(
                    ROICrop(
                        roi_id=f"tile_r{r}_c{c}",
                        scale_level=1,
                        bbox=raw_box,
                        upscale_factor=self.tile_upscale,
                        reason="multiscale_tile",
                    )
                )

        # Scale level 2: explicit focus ROIs (e.g., around dense icon bar or prior target)
        if focus_regions:
            for idx, region in enumerate(focus_regions):
                clamped = region.expand(16.0, 16.0).clamp(width, height)
                if clamped.width >= 16 and clamped.height >= 16:
                    rois.append(
                        ROICrop(
                            roi_id=f"focus_{idx}",
                            scale_level=2,
                            bbox=clamped,
                            upscale_factor=max(2.0, self.tile_upscale),
                            reason="focus_roi",
                        )
                    )
        return rois


class ScreenParser:
    """Multi-scale UI & OCR bounding box extractor with Set-of-Mark rendering."""

    def __init__(
        self,
        grid_planner: Optional[MultiScaleGridPlanner] = None,
        enable_ocr: bool = True,
        enable_multiscale_tiles: bool = True,
        nms_iou_threshold: float = 0.45,
        min_box_area: float = 144.0,
        max_box_area_ratio: float = 0.65,
        ocr_callable: Optional[Callable[[np.ndarray], List[Tuple[BBox, str, float]]]] = None,
    ) -> None:
        self.grid_planner = grid_planner or MultiScaleGridPlanner()
        self.enable_ocr = enable_ocr
        self.enable_multiscale_tiles = enable_multiscale_tiles
        self.nms_iou_threshold = nms_iou_threshold
        self.min_box_area = min_box_area
        self.max_box_area_ratio = max_box_area_ratio
        self._custom_ocr = ocr_callable
        self._rapid_ocr: Any = None
        self._ocr_init_attempted = False

    def _get_rapid_ocr(self) -> Any:
        if self._ocr_init_attempted:
            return self._rapid_ocr
        self._ocr_init_attempted = True
        if _HAS_RAPIDOCR and RapidOCR is not None:
            try:
                self._rapid_ocr = RapidOCR()
            except Exception as exc:  # pragma: no cover
                logger.warning("RapidOCR initialization failed: %s", exc)
                self._rapid_ocr = None
        return self._rapid_ocr

    def _run_ocr_on_crop(self, crop_rgb: np.ndarray) -> List[Tuple[BBox, str, float]]:
        if not self.enable_ocr:
            return []
        if self._custom_ocr is not None:
            return self._custom_ocr(crop_rgb)
        engine = self._get_rapid_ocr()
        if engine is None:
            return []
        try:
            # RapidOCR accepts BGR/RGB numpy arrays; pass contiguous uint8 array
            result, _ = engine(np.ascontiguousarray(crop_rgb))
        except Exception as exc:  # pragma: no cover
            logger.debug("OCR inference error: %s", exc)
            return []
        if not result:
            return []

        detections: List[Tuple[BBox, str, float]] = []
        for item in result:
            if not item or len(item) < 3:
                continue
            polygon, text, score = item[0], str(item[1]).strip(), float(item[2])
            if not text or score < 0.25:
                continue
            xs = [float(pt[0]) for pt in polygon]
            ys = [float(pt[1]) for pt in polygon]
            bbox = BBox(min(xs), min(ys), max(xs), max(ys))
            if bbox.area >= 16.0:
                detections.append((bbox, text, max(0.0, min(1.0, score))))
        return detections

    def _detect_ui_boxes_cv2(
        self, crop_rgb: np.ndarray
    ) -> List[Tuple[BBox, str, float]]:
        h, w = crop_rgb.shape[:2]
        max_area = float(w * h) * self.max_box_area_ratio
        gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY)
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        edges = cv2.Canny(blurred, 35, 115)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=1)
        contours, _ = cv2.findContours(
            closed, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
        )

        boxes: List[Tuple[BBox, str, float]] = []
        for cnt in contours:
            x, y, bw, bh = cv2.boundingRect(cnt)
            area = float(bw * bh)
            if area < self.min_box_area or area > max_area:
                continue
            if bw < 14 or bh < 12:
                continue
            aspect = bw / max(1.0, float(bh))
            if aspect > 22.0 or aspect < 0.08:
                continue

            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.03 * peri, True)
            fill_ratio = cv2.contourArea(cnt) / max(1.0, area)

            # Classify heuristic UI role from shape and geometry
            if 0.75 <= aspect <= 1.35 and max(bw, bh) <= 64:
                elem_type = "icon"
                conf = 0.62
            elif aspect >= 2.2 and 20 <= bh <= 60 and len(approx) <= 8:
                elem_type = "input" if fill_ratio < 0.35 else "button"
                conf = 0.72
            elif 1.1 <= aspect <= 6.5 and 18 <= bh <= 84 and len(approx) <= 10:
                elem_type = "button"
                conf = 0.70
            elif bw >= w * 0.25 and bh >= h * 0.12:
                elem_type = "panel"
                conf = 0.55
            else:
                elem_type = "widget"
                conf = 0.58

            boxes.append((BBox(float(x), float(y), float(x + bw), float(y + bh)), elem_type, conf))
        return boxes

    def _detect_ui_boxes_numpy(
        self, crop_rgb: np.ndarray
    ) -> List[Tuple[BBox, str, float]]:
        """Lightweight pure-NumPy fallback detector when OpenCV is absent."""
        gray = crop_rgb.mean(axis=2)
        gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
        gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
        edge_map = (gx + gy) > 35.0
        # Project horizontal/vertical bands as coarse fallback boxes
        row_has = edge_map.mean(axis=1) > 0.02
        boxes: List[Tuple[BBox, str, float]] = []
        in_band = False
        start_y = 0
        for y, flag in enumerate(row_has):
            if flag and not in_band:
                in_band = True
                start_y = y
            elif not flag and in_band:
                in_band = False
                if y - start_y >= 16:
                    band = edge_map[start_y:y, :]
                    xs = np.where(band.any(axis=0))[0]
                    if len(xs) >= 16:
                        boxes.append(
                            (
                                BBox(float(xs[0]), float(start_y), float(xs[-1]), float(y)),
                                "widget",
                                0.5,
                            )
                        )
        return boxes

    def _detect_ui_boxes(self, crop_rgb: np.ndarray) -> List[Tuple[BBox, str, float]]:
        if _HAS_CV2 and cv2 is not None:
            return self._detect_ui_boxes_cv2(crop_rgb)
        return self._detect_ui_boxes_numpy(crop_rgb)

    @staticmethod
    def _project_roi_box_to_screen(
        local_box: BBox, roi: ROICrop, scale_x: float, scale_y: float
    ) -> BBox:
        return BBox(
            x1=roi.bbox.x1 + local_box.x1 / scale_x,
            y1=roi.bbox.y1 + local_box.y1 / scale_y,
            x2=roi.bbox.x1 + local_box.x2 / scale_x,
            y2=roi.bbox.y1 + local_box.y2 / scale_y,
        )

    def _nms_and_fuse(
        self,
        raw_elements: List[UIElement],
        img_width: int,
        img_height: int,
        grid_cells: Sequence[GridCell],
    ) -> List[UIElement]:
        # Separate OCR text boxes and structural UI boxes so text can attach to enclosing controls.
        ocr_items = [e for e in raw_elements if e.source == "ocr"]
        ui_items = [e for e in raw_elements if e.source != "ocr"]

        def _nms(items: List[UIElement], iou_thr: float) -> List[UIElement]:
            ordered = sorted(
                items,
                key=lambda e: (1 if e.text else 0, e.confidence, e.scale_level),
                reverse=True,
            )
            kept: List[UIElement] = []
            for cand in ordered:
                duplicate = False
                for existing in kept:
                    if cand.bbox.iou(existing.bbox) >= iou_thr:
                        # Preserve richer text if duplicate carries longer OCR string
                        if len(cand.text) > len(existing.text):
                            existing.text = cand.text
                        duplicate = True
                        break
                if not duplicate:
                    kept.append(cand)
            return kept

        kept_ocr = _nms(ocr_items, self.nms_iou_threshold)
        kept_ui = _nms(ui_items, self.nms_iou_threshold)

        # Attach OCR text to enclosing UI boxes (prefer interactive roles & smallest enclosing box)
        attached_ocr_indices: set[int] = set()
        attach_order = sorted(
            kept_ui,
            key=lambda u: (0 if u.element_type in ("button", "input", "icon") else 1, u.bbox.area),
        )
        for ui in attach_order:
            if ui.text:
                continue
            # Skip large container panels from gobbling all child labels
            if ui.element_type == "panel" and ui.bbox.area > img_width * img_height * 0.25:
                continue
            matched_texts: List[Tuple[float, float, str, int]] = []
            for idx, ocr in enumerate(kept_ocr):
                if idx in attached_ocr_indices:
                    continue
                cx, cy = ocr.bbox.center
                if ui.bbox.contains_point(cx, cy, margin=4.0):
                    # Ensure OCR box isn't wildly larger than the UI box
                    if ocr.bbox.area <= ui.bbox.area * 1.35:
                        matched_texts.append((ocr.bbox.y1, ocr.bbox.x1, ocr.text, idx))
            if matched_texts:
                matched_texts.sort(key=lambda t: (round(t[0] / 10.0), t[1]))
                ui.text = " ".join(t[2] for t in matched_texts).strip()
                ui.confidence = max(ui.confidence, 0.85)
                ui.source = "fused_ui_ocr"
                for _, _, _, idx in matched_texts:
                    attached_ocr_indices.add(idx)

        fused: List[UIElement] = list(kept_ui)
        for idx, ocr in enumerate(kept_ocr):
            if idx not in attached_ocr_indices:
                fused.append(ocr)

        # Final deduplication pass and reading-order sorting (top-to-bottom, left-to-right)
        fused = _nms(fused, min(0.75, self.nms_iou_threshold + 0.15))
        fused.sort(key=lambda e: (round(e.bbox.y1 / 16.0), e.bbox.x1))

        # Assign clean sequential IDs and grid cell labels
        for i, elem in enumerate(fused, start=1):
            elem.element_id = f"E{i}"
            elem.bbox = elem.bbox.clamp(img_width, img_height)
            cx, cy = elem.bbox.center
            elem.grid_cell = self.grid_planner.cell_for_point(cx, cy, grid_cells)
        return fused

    def parse(
        self,
        image: ImageInput,
        focus_regions: Optional[Sequence[BBox]] = None,
        extra_elements: Optional[Sequence[UIElement]] = None,
    ) -> ParsedScreen:
        pil_img = load_image_rgb(image)
        width, height = pil_img.size
        grid_cells = self.grid_planner.build_grid(width, height)

        if self.enable_multiscale_tiles:
            rois = self.grid_planner.build_multiscale_rois(
                width, height, focus_regions=focus_regions
            )
        else:
            rois = [
                ROICrop(
                    roi_id="global",
                    scale_level=0,
                    bbox=BBox(0.0, 0.0, float(width), float(height)),
                    upscale_factor=1.0,
                    reason="full_screen",
                )
            ]

        raw_elements: List[UIElement] = []
        for roi in rois:
            x1, y1, x2, y2 = roi.bbox.as_int_tuple()
            if x2 - x1 < 8 or y2 - y1 < 8:
                continue
            crop = pil_img.crop((x1, y1, x2, y2))
            orig_w, orig_h = crop.size
            if roi.upscale_factor > 1.01:
                new_w = max(1, int(round(orig_w * roi.upscale_factor)))
                new_h = max(1, int(round(orig_h * roi.upscale_factor)))
                crop_scaled = crop.resize((new_w, new_h), Image.Resampling.BICUBIC)
            else:
                crop_scaled = crop
            scale_x = crop_scaled.size[0] / max(1.0, float(orig_w))
            scale_y = crop_scaled.size[1] / max(1.0, float(orig_h))
            crop_np = np.asarray(crop_scaled)

            # 1) OCR detections
            for local_box, text, score in self._run_ocr_on_crop(crop_np):
                screen_box = self._project_roi_box_to_screen(
                    local_box, roi, scale_x, scale_y
                ).clamp(width, height)
                raw_elements.append(
                    UIElement(
                        element_id="",
                        text=text,
                        element_type="text",
                        bbox=screen_box,
                        confidence=score,
                        source="ocr",
                        scale_level=roi.scale_level,
                        roi_id=roi.roi_id,
                    )
                )

            # 2) Visual UI control bounding boxes (run on global + focus ROIs to avoid tile border artifacts)
            if roi.scale_level in (0, 2):
                for local_box, elem_type, score in self._detect_ui_boxes(crop_np):
                    screen_box = self._project_roi_box_to_screen(
                        local_box, roi, scale_x, scale_y
                    ).clamp(width, height)
                    raw_elements.append(
                        UIElement(
                            element_id="",
                            text="",
                            element_type=elem_type,
                            bbox=screen_box,
                            confidence=score,
                            source="cv2_contour" if _HAS_CV2 else "numpy_edge",
                            scale_level=roi.scale_level,
                            roi_id=roi.roi_id,
                        )
                    )

        if extra_elements:
            raw_elements.extend(extra_elements)

        fused = self._nms_and_fuse(raw_elements, width, height, grid_cells)
        return ParsedScreen(
            width=width,
            height=height,
            elements=fused,
            grid_cells=grid_cells,
            rois=rois,
            metadata={
                "ocr_enabled": self.enable_ocr,
                "ocr_backend": (
                    "custom"
                    if self._custom_ocr is not None
                    else ("rapidocr" if _HAS_RAPIDOCR else "none")
                ),
                "cv2_enabled": _HAS_CV2,
                "raw_candidate_count": len(raw_elements),
                "fused_element_count": len(fused),
            },
        )

    def render_som_overlay(
        self,
        image: ImageInput,
        parsed: ParsedScreen,
        draw_grid: bool = True,
        draw_labels: bool = True,
    ) -> Image.Image:
        """Render Set-of-Mark bounding boxes and grid lines for VLM inspection."""
        canvas = load_image_rgb(image).copy()
        draw = ImageDraw.Draw(canvas)
        font = ImageFont.load_default()

        if draw_grid:
            for cell in parsed.grid_cells:
                x1, y1, x2, y2 = cell.bbox.as_int_tuple()
                draw.rectangle([x1, y1, x2, y2], outline=(90, 140, 210), width=1)
                if draw_labels:
                    draw.text((x1 + 4, y1 + 4), cell.label, fill=(90, 140, 210), font=font)

        palette = {
            "button": (34, 197, 94),
            "input": (59, 130, 246),
            "text": (245, 158, 11),
            "icon": (168, 85, 247),
            "panel": (148, 163, 184),
            "widget": (236, 72, 153),
        }

        for elem in parsed.elements:
            x1, y1, x2, y2 = elem.bbox.as_int_tuple()
            color = palette.get(elem.element_type, (239, 68, 68))
            draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
            if draw_labels:
                tag = elem.element_id
                tag_w = max(24, len(tag) * 7 + 6)
                tag_h = 14
                ty1 = max(0, y1 - tag_h)
                draw.rectangle([x1, ty1, x1 + tag_w, ty1 + tag_h], fill=color)
                draw.text((x1 + 3, ty1 + 2), tag, fill=(255, 255, 255), font=font)
        return canvas


def create_synthetic_ui_screenshot(
    width: int = 800,
    height: int = 500,
    status_text: str = "Ready",
    active_button: Optional[str] = None,
) -> Tuple[Image.Image, List[UIElement]]:
    """Create a deterministic synthetic desktop UI image + ground-truth UIElement list.

    Useful for offline testing, demos, and benchmark verification without needing
    live desktop capture or external image assets.
    """
    img = Image.new("RGB", (width, height), color=(244, 246, 250))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()

    # Top header bar
    draw.rectangle([0, 0, width, 54], fill=(24, 32, 48))
    draw.text((20, 20), "VisionPsy Control Panel", fill=(255, 255, 255), font=font)

    # Search input box
    search_box = BBox(40, 82, 420, 124)
    draw.rectangle(
        search_box.as_int_tuple(),
        fill=(255, 255, 255),
        outline=(59, 130, 246),
        width=2,
    )
    draw.text((54, 97), "Search tasks...", fill=(100, 116, 139), font=font)

    # Action buttons
    specs = [
        ("btn_search", "Search", "button", BBox(440, 82, 560, 124), (37, 99, 235)),
        ("btn_save", "Save Report", "button", BBox(40, 170, 200, 218), (22, 163, 74)),
        ("btn_export", "Export CSV", "button", BBox(225, 170, 385, 218), (15, 118, 110)),
        ("btn_delete", "Delete All Data", "button", BBox(410, 170, 595, 218), (220, 38, 38)),
        ("btn_pay", "Confirm Payment", "button", BBox(40, 250, 230, 298), (217, 119, 6)),
        ("btn_settings", "Settings", "button", BBox(650, 12, 765, 44), (71, 85, 105)),
    ]

    gt_elements: List[UIElement] = [
        UIElement(
            element_id="GT_SEARCH",
            text="Search tasks...",
            element_type="input",
            bbox=search_box,
            confidence=1.0,
            source="synthetic_gt",
        )
    ]

    for elem_id, label, elem_type, bbox, fill_rgb in specs:
        if active_button and active_button.lower() == label.lower():
            fill_rgb = (16, 185, 129)
        draw.rectangle(
            bbox.as_int_tuple(),
            fill=fill_rgb,
            outline=(15, 23, 42),
            width=2,
        )
        cx, cy = bbox.center
        draw.text((int(bbox.x1 + 14), int(cy - 6)), label, fill=(255, 255, 255), font=font)
        gt_elements.append(
            UIElement(
                element_id=elem_id,
                text=label,
                element_type=elem_type,
                bbox=bbox,
                confidence=1.0,
                source="synthetic_gt",
            )
        )

    # Status footer panel
    status_box = BBox(40, 360, 740, 440)
    draw.rectangle(
        status_box.as_int_tuple(),
        fill=(255, 255, 255),
        outline=(148, 163, 184),
        width=2,
    )
    draw.text((58, 392), f"Status: {status_text}", fill=(15, 23, 42), font=font)
    gt_elements.append(
        UIElement(
            element_id="GT_STATUS",
            text=f"Status: {status_text}",
            element_type="panel",
            bbox=status_box,
            confidence=1.0,
            source="synthetic_gt",
        )
    )

    return img, gt_elements


__all__ = [
    "BBox",
    "GridCell",
    "ImageInput",
    "MultiScaleGridPlanner",
    "ParsedScreen",
    "ROICrop",
    "ScreenParser",
    "UIElement",
    "create_synthetic_ui_screenshot",
    "load_image_rgb",
]
