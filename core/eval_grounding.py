"""IoU & Click-in-BBox Grounding Benchmark Evaluator.

Evaluates GUI visual grounding models (e.g., Qwen2.5-VL LoRA/QLoRA checkpoints,
Set-of-Mark agents, heuristic parsers) on:
- Bounding-box IoU & Generalized IoU (GIoU)
- Recall @ IoU thresholds (0.25, 0.50, 0.75)
- Click-in-BBox Accuracy (Acc@Click) & Center-in-BBox Accuracy
- Normalized L2 Center Distance
- Per-category / per-element-type breakdowns and inference latency
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

try:
    from .screen_parser import BBox
except ImportError:  # pragma: no cover
    import sys

    _core_dir = str(Path(__file__).resolve().parent)
    if _core_dir not in sys.path:
        sys.path.insert(0, _core_dir)
    from screen_parser import BBox


def _to_bbox(box: Union[BBox, Sequence[float]]) -> BBox:
    if isinstance(box, BBox):
        return box
    if len(box) != 4:
        raise ValueError(f"Expected 4 coordinates for bbox, got {len(box)}")
    return BBox(float(box[0]), float(box[1]), float(box[2]), float(box[3]))


def compute_iou(
    pred_bbox: Union[BBox, Sequence[float]],
    gt_bbox: Union[BBox, Sequence[float]],
) -> float:
    """Compute Intersection-over-Union (IoU) in [0.0, 1.0]."""
    p = _to_bbox(pred_bbox)
    g = _to_bbox(gt_bbox)
    return p.iou(g)


def compute_giou(
    pred_bbox: Union[BBox, Sequence[float]],
    gt_bbox: Union[BBox, Sequence[float]],
) -> float:
    """Compute Generalized IoU (GIoU) in [-1.0, 1.0]."""
    p = _to_bbox(pred_bbox)
    g = _to_bbox(gt_bbox)
    inter = p.intersection_area(g)
    union = p.area + g.area - inter
    if union <= 0.0:
        return -1.0
    iou = inter / union
    cx1 = min(p.x1, g.x1)
    cy1 = min(p.y1, g.y1)
    cx2 = max(p.x2, g.x2)
    cy2 = max(p.y2, g.y2)
    enclosing_area = max(0.0, cx2 - cx1) * max(0.0, cy2 - cy1)
    if enclosing_area <= 0.0:
        return iou
    return iou - ((enclosing_area - union) / enclosing_area)


def is_click_in_bbox(
    click_xy: Tuple[float, float],
    gt_bbox: Union[BBox, Sequence[float]],
    margin: float = 0.0,
) -> bool:
    """Return True if click point (x, y) lands inside ground-truth bbox (+ optional margin)."""
    g = _to_bbox(gt_bbox)
    return g.contains_point(float(click_xy[0]), float(click_xy[1]), margin=margin)


def normalized_center_distance(
    pred_point: Tuple[float, float],
    gt_bbox: Union[BBox, Sequence[float]],
    img_width: int,
    img_height: int,
) -> float:
    """Compute L2 distance from predicted point to GT bbox center normalized by screen diagonal."""
    g = _to_bbox(gt_bbox)
    gx, gy = g.center
    diag = math.hypot(max(1.0, float(img_width)), max(1.0, float(img_height)))
    return math.hypot(float(pred_point[0]) - gx, float(pred_point[1]) - gy) / diag


_QWEN_BOX_RE = re.compile(
    r"(?:<\|box_start\|>\s*)?\(\s*([0-9]+(?:\.[0-9]+)?)\s*,\s*([0-9]+(?:\.[0-9]+)?)\s*\)\s*,\s*"
    r"\(\s*([0-9]+(?:\.[0-9]+)?)\s*,\s*([0-9]+(?:\.[0-9]+)?)\s*\)(?:\s*<\|box_end\|>)?"
)
_BRACKET_BOX_RE = re.compile(
    r"\[\s*([0-9]+(?:\.[0-9]+)?)\s*,\s*([0-9]+(?:\.[0-9]+)?)\s*,\s*"
    r"([0-9]+(?:\.[0-9]+)?)\s*,\s*([0-9]+(?:\.[0-9]+)?)\s*\]"
)
_POINT_RE = re.compile(
    r"(?:click|point|coord(?:inate)?s?)\D{0,12}[\(\[]\s*([0-9]+(?:\.[0-9]+)?)\s*,\s*([0-9]+(?:\.[0-9]+)?)\s*[\)\]]",
    re.IGNORECASE,
)


def _rescale_coords(
    coords: Sequence[float],
    img_width: int,
    img_height: int,
    coord_space: str,
) -> Tuple[float, ...]:
    vals = [float(v) for v in coords]
    space = coord_space.lower()
    if space == "auto":
        max_v = max(vals) if vals else 0.0
        if max_v <= 1.0:
            space = "norm1"
        elif max_v <= 1000.0 and (img_width > 1000 or img_height > 1000):
            space = "norm1000"
        else:
            space = "pixel"

    if space == "norm1":
        if len(vals) == 4:
            return (
                vals[0] * img_width,
                vals[1] * img_height,
                vals[2] * img_width,
                vals[3] * img_height,
            )
        return (vals[0] * img_width, vals[1] * img_height)
    if space == "norm1000":
        if len(vals) == 4:
            return (
                (vals[0] / 1000.0) * img_width,
                (vals[1] / 1000.0) * img_height,
                (vals[2] / 1000.0) * img_width,
                (vals[3] / 1000.0) * img_height,
            )
        return ((vals[0] / 1000.0) * img_width, (vals[1] / 1000.0) * img_height)
    return tuple(vals)


def parse_grounding_prediction(
    raw_output: Union[str, Dict[str, Any], Sequence[float], BBox],
    img_width: int,
    img_height: int,
    coord_space: str = "norm1000",
) -> Tuple[Optional[BBox], Optional[Tuple[float, float]]]:
    """Parse VLM text or structured output into pixel `(pred_bbox, pred_click)`."""
    if isinstance(raw_output, BBox):
        clamped = raw_output.clamp(img_width, img_height)
        return clamped, clamped.center

    if isinstance(raw_output, (list, tuple)):
        if len(raw_output) == 4:
            x1, y1, x2, y2 = _rescale_coords(raw_output, img_width, img_height, coord_space)
            box = BBox(x1, y1, x2, y2).clamp(img_width, img_height)
            return box, box.center
        if len(raw_output) == 2:
            px, py = _rescale_coords(raw_output, img_width, img_height, coord_space)
            return None, (px, py)
        return None, None

    if isinstance(raw_output, dict):
        pred_box: Optional[BBox] = None
        pred_click: Optional[Tuple[float, float]] = None
        space = str(raw_output.get("coord_space", coord_space))
        box_val = raw_output.get("bbox") or raw_output.get("bbox_2d") or raw_output.get("box")
        if isinstance(box_val, BBox):
            pred_box = box_val.clamp(img_width, img_height)
        elif isinstance(box_val, (list, tuple)) and len(box_val) == 4:
            x1, y1, x2, y2 = _rescale_coords(box_val, img_width, img_height, space)
            pred_box = BBox(x1, y1, x2, y2).clamp(img_width, img_height)

        click_val = raw_output.get("click") or raw_output.get("point")
        if isinstance(click_val, (list, tuple)) and len(click_val) == 2:
            px, py = _rescale_coords(click_val, img_width, img_height, space)
            pred_click = (px, py)
        elif pred_box is not None:
            pred_click = pred_box.center
        return pred_box, pred_click

    text = str(raw_output).strip()
    if not text:
        return None, None

    # 1) Try JSON object embedded in text (e.g. ```json {"bbox": [...], "click": [...]} ```)
    json_match = re.search(r"\{[^{}]*\}", text, re.DOTALL)
    if json_match:
        try:
            obj = json.loads(json_match.group(0))
            if isinstance(obj, dict):
                box, pt = parse_grounding_prediction(obj, img_width, img_height, coord_space)
                if box is not None or pt is not None:
                    return box, pt
        except json.JSONDecodeError:
            pass

    # 2) Qwen2.5-VL native box format: <|box_start|>(x1,y1),(x2,y2)<|box_end|>
    m_qwen = _QWEN_BOX_RE.search(text)
    pred_box = None
    if m_qwen:
        coords = [float(m_qwen.group(i)) for i in range(1, 5)]
        x1, y1, x2, y2 = _rescale_coords(coords, img_width, img_height, coord_space)
        pred_box = BBox(x1, y1, x2, y2).clamp(img_width, img_height)
    else:
        m_br = _BRACKET_BOX_RE.search(text)
        if m_br:
            coords = [float(m_br.group(i)) for i in range(1, 5)]
            x1, y1, x2, y2 = _rescale_coords(coords, img_width, img_height, coord_space)
            pred_box = BBox(x1, y1, x2, y2).clamp(img_width, img_height)

    # 3) Explicit click point if present
    pred_click: Optional[Tuple[float, float]] = None
    m_pt = _POINT_RE.search(text)
    if m_pt:
        px, py = _rescale_coords(
            [float(m_pt.group(1)), float(m_pt.group(2))],
            img_width,
            img_height,
            coord_space,
        )
        pred_click = (px, py)
    elif pred_box is not None:
        pred_click = pred_box.center

    return pred_box, pred_click


@dataclass
class GroundingEvalSample:
    """Single benchmark sample with ground-truth bounding box in pixel coordinates."""

    sample_id: str
    instruction: str
    gt_bbox: BBox
    img_width: int
    img_height: int
    category: str = "desktop"
    element_type: str = "button"
    image_path: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SampleEvalResult:
    """Per-sample evaluation outcome."""

    sample_id: str
    category: str
    element_type: str
    gt_bbox: List[float]
    pred_bbox: Optional[List[float]]
    pred_click: Optional[List[float]]
    iou: float
    giou: float
    click_in_bbox: bool
    center_in_bbox: bool
    center_distance_norm: float
    parse_success: bool
    latency_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CategoryMetrics:
    """Aggregated grounding metrics for a slice or the full benchmark."""

    count: int
    parse_rate: float
    mean_iou: float
    median_iou: float
    mean_giou: float
    iou_at_25: float
    iou_at_50: float
    iou_at_75: float
    click_accuracy: float
    center_accuracy: float
    mean_center_distance: float
    mean_latency_ms: float
    p95_latency_ms: float

    def to_dict(self) -> Dict[str, Any]:
        return {k: round(v, 4) if isinstance(v, float) else v for k, v in asdict(self).items()}


@dataclass
class BenchmarkReport:
    """Full grounding evaluation report with overall and per-slice breakdowns."""

    benchmark_name: str
    overall: CategoryMetrics
    by_category: Dict[str, CategoryMetrics]
    by_element_type: Dict[str, CategoryMetrics]
    results: List[SampleEvalResult]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "benchmark_name": self.benchmark_name,
            "overall": self.overall.to_dict(),
            "by_category": {k: v.to_dict() for k, v in self.by_category.items()},
            "by_element_type": {k: v.to_dict() for k, v in self.by_element_type.items()},
            "results": [r.to_dict() for r in self.results],
        }

    def to_markdown(self) -> str:
        o = self.overall
        lines = [
            f"# VisionPsy Grounding Benchmark Report: {self.benchmark_name}",
            "",
            "| Metric | Value |",
            "| --- | ---: |",
            f"| Samples | {o.count} |",
            f"| Parse Success Rate | {o.parse_rate * 100:.2f}% |",
            f"| Click-in-BBox Acc | {o.click_accuracy * 100:.2f}% |",
            f"| Center-in-BBox Acc | {o.center_accuracy * 100:.2f}% |",
            f"| Mean IoU | {o.mean_iou:.4f} |",
            f"| Median IoU | {o.median_iou:.4f} |",
            f"| Mean GIoU | {o.mean_giou:.4f} |",
            f"| IoU@0.25 | {o.iou_at_25 * 100:.2f}% |",
            f"| IoU@0.50 | {o.iou_at_50 * 100:.2f}% |",
            f"| IoU@0.75 | {o.iou_at_75 * 100:.2f}% |",
            f"| Norm Center Dist (L2) | {o.mean_center_distance:.4f} |",
            f"| Mean Latency (ms) | {o.mean_latency_ms:.2f} |",
        ]
        if self.by_category:
            lines.extend(
                [
                    "",
                    "## Breakdown by Category",
                    "| Category | N | Click Acc | Mean IoU | IoU@0.50 |",
                    "| --- | ---: | ---: | ---: | ---: |",
                ]
            )
            for cat, m in sorted(self.by_category.items()):
                lines.append(
                    f"| {cat} | {m.count} | {m.click_accuracy * 100:.2f}% | "
                    f"{m.mean_iou:.4f} | {m.iou_at_50 * 100:.2f}% |"
                )
        return "\n".join(lines)


class GroundingEvaluator:
    """Computes IoU, GIoU, and click-in-bbox accuracy across grounding datasets."""

    def __init__(self, click_margin_px: float = 0.0) -> None:
        self.click_margin_px = click_margin_px

    def evaluate_sample(
        self,
        sample: GroundingEvalSample,
        prediction: Union[str, Dict[str, Any], Sequence[float], BBox, None],
        coord_space: str = "pixel",
        latency_ms: float = 0.0,
    ) -> SampleEvalResult:
        pred_box: Optional[BBox] = None
        pred_click: Optional[Tuple[float, float]] = None
        if prediction is not None:
            pred_box, pred_click = parse_grounding_prediction(
                prediction,
                sample.img_width,
                sample.img_height,
                coord_space=coord_space,
            )

        parse_success = pred_box is not None or pred_click is not None
        iou = compute_iou(pred_box, sample.gt_bbox) if pred_box is not None else 0.0
        giou = compute_giou(pred_box, sample.gt_bbox) if pred_box is not None else -1.0
        click_ok = (
            is_click_in_bbox(pred_click, sample.gt_bbox, margin=self.click_margin_px)
            if pred_click is not None
            else False
        )
        center_ok = (
            is_click_in_bbox(pred_box.center, sample.gt_bbox, margin=self.click_margin_px)
            if pred_box is not None
            else False
        )
        ref_point = pred_click if pred_click is not None else (pred_box.center if pred_box else None)
        dist = (
            normalized_center_distance(
                ref_point, sample.gt_bbox, sample.img_width, sample.img_height
            )
            if ref_point is not None
            else 1.0
        )

        return SampleEvalResult(
            sample_id=sample.sample_id,
            category=sample.category,
            element_type=sample.element_type,
            gt_bbox=sample.gt_bbox.as_list(),
            pred_bbox=pred_box.as_list() if pred_box is not None else None,
            pred_click=[float(pred_click[0]), float(pred_click[1])] if pred_click is not None else None,
            iou=iou,
            giou=giou,
            click_in_bbox=click_ok,
            center_in_bbox=center_ok,
            center_distance_norm=dist,
            parse_success=parse_success,
            latency_ms=latency_ms,
        )

    @staticmethod
    def _aggregate(results: Sequence[SampleEvalResult]) -> CategoryMetrics:
        n = len(results)
        if n == 0:
            return CategoryMetrics(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0)
        ious = [r.iou for r in results]
        gious = [r.giou for r in results]
        lats = sorted(r.latency_ms for r in results)
        p95_idx = min(n - 1, int(math.ceil(0.95 * n)) - 1)
        return CategoryMetrics(
            count=n,
            parse_rate=sum(1 for r in results if r.parse_success) / n,
            mean_iou=sum(ious) / n,
            median_iou=statistics.median(ious),
            mean_giou=sum(gious) / n,
            iou_at_25=sum(1 for v in ious if v >= 0.25) / n,
            iou_at_50=sum(1 for v in ious if v >= 0.50) / n,
            iou_at_75=sum(1 for v in ious if v >= 0.75) / n,
            click_accuracy=sum(1 for r in results if r.click_in_bbox) / n,
            center_accuracy=sum(1 for r in results if r.center_in_bbox) / n,
            mean_center_distance=sum(r.center_distance_norm for r in results) / n,
            mean_latency_ms=sum(lats) / n,
            p95_latency_ms=lats[p95_idx],
        )

    def evaluate_dataset(
        self,
        samples: Sequence[GroundingEvalSample],
        predictor: Callable[[GroundingEvalSample], Any],
        benchmark_name: str = "visionpsy_grounding",
        coord_space: str = "pixel",
    ) -> BenchmarkReport:
        results: List[SampleEvalResult] = []
        for sample in samples:
            t0 = time.perf_counter()
            pred = predictor(sample)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            results.append(
                self.evaluate_sample(
                    sample, pred, coord_space=coord_space, latency_ms=elapsed_ms
                )
            )
        return self.summarize(results, benchmark_name=benchmark_name)

    def summarize(
        self,
        results: Sequence[SampleEvalResult],
        benchmark_name: str = "visionpsy_grounding",
    ) -> BenchmarkReport:
        by_cat_groups: Dict[str, List[SampleEvalResult]] = {}
        by_type_groups: Dict[str, List[SampleEvalResult]] = {}
        for r in results:
            by_cat_groups.setdefault(r.category, []).append(r)
            by_type_groups.setdefault(r.element_type, []).append(r)

        return BenchmarkReport(
            benchmark_name=benchmark_name,
            overall=self._aggregate(results),
            by_category={k: self._aggregate(v) for k, v in by_cat_groups.items()},
            by_element_type={k: self._aggregate(v) for k, v in by_type_groups.items()},
            results=list(results),
        )


def load_eval_jsonl(path: Union[str, Path]) -> Tuple[List[GroundingEvalSample], Dict[str, Any]]:
    """Load evaluation samples (and optional precomputed predictions) from JSONL."""
    samples: List[GroundingEvalSample] = []
    predictions: Dict[str, Any] = {}
    with Path(path).open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            sid = str(row.get("sample_id", f"sample_{idx}"))
            width = int(row.get("img_width", row.get("width", 1920)))
            height = int(row.get("img_height", row.get("height", 1080)))
            gt_raw = row["gt_bbox"]
            gt_space = str(row.get("gt_coord_space", "pixel"))
            gx1, gy1, gx2, gy2 = _rescale_coords(gt_raw, width, height, gt_space)
            samples.append(
                GroundingEvalSample(
                    sample_id=sid,
                    instruction=str(row.get("instruction", "")),
                    gt_bbox=BBox(gx1, gy1, gx2, gy2),
                    img_width=width,
                    img_height=height,
                    category=str(row.get("category", "desktop")),
                    element_type=str(row.get("element_type", "button")),
                    image_path=row.get("image_path"),
                    metadata=dict(row.get("metadata", {})),
                )
            )
            if "prediction" in row or "pred_bbox" in row or "pred_click" in row:
                predictions[sid] = (
                    row["prediction"]
                    if "prediction" in row
                    else {
                        "bbox": row.get("pred_bbox"),
                        "click": row.get("pred_click"),
                        "coord_space": row.get("pred_coord_space", "pixel"),
                    }
                )
    return samples, predictions


def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="VisionPsy Grounding Benchmark Evaluator (IoU & Click-in-BBox)"
    )
    parser.add_argument("--input", type=str, required=True, help="Path to evaluation JSONL file.")
    parser.add_argument(
        "--coord-space",
        type=str,
        default="pixel",
        choices=["pixel", "norm1000", "norm1", "auto"],
        help="Coordinate space of predictions if not specified per sample.",
    )
    parser.add_argument("--margin", type=float, default=0.0, help="Click tolerance margin in pixels.")
    parser.add_argument("--output-json", type=str, default=None, help="Optional path to save JSON report.")
    parser.add_argument("--output-md", type=str, default=None, help="Optional path to save Markdown summary.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_cli().parse_args(argv)
    samples, predictions = load_eval_jsonl(args.input)
    evaluator = GroundingEvaluator(click_margin_px=args.margin)
    report = evaluator.evaluate_dataset(
        samples,
        predictor=lambda s: predictions.get(s.sample_id),
        benchmark_name=Path(args.input).stem,
        coord_space=args.coord_space,
    )
    print(report.to_markdown())
    if args.output_json:
        Path(args.output_json).write_text(
            json.dumps(report.to_dict(), indent=2), encoding="utf-8"
        )
    if args.output_md:
        Path(args.output_md).write_text(report.to_markdown(), encoding="utf-8")
    return 0


__all__ = [
    "BenchmarkReport",
    "CategoryMetrics",
    "GroundingEvalSample",
    "GroundingEvaluator",
    "SampleEvalResult",
    "compute_giou",
    "compute_iou",
    "is_click_in_bbox",
    "load_eval_jsonl",
    "normalized_center_distance",
    "parse_grounding_prediction",
]

if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
