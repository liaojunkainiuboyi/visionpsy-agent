"""Deterministic Multi-Domain Synthetic GUI Grounding Dataset Generator for Qwen2.5-VL / VisionPsy2 LoRA.

Renders diverse 1000x620 RGB PNG UI screenshots via Pillow across 4 UI domains:
  1. `cloud_console`  (Cloud Release & Telemetry Console)
  2. `ecommerce`      (E-Commerce Storefront & Checkout)
  3. `desktop_ide`    (Desktop Code IDE & Build Toolbar)
  4. `settings_modal` (System Preferences Modal Dialog)

Supports:
  - Randomized non-overlapping control placement with exact pixel bounding boxes
  - Horizontally mirrored layouts (`x -> 1000 - x`) for zero-memorization spatial grounding
  - Light and Dark themes per UI domain with high-contrast borders and typography
  - Semantic & visual distractor controls on every screen
  - Explicit safety-gated hard negatives:
      * `missing_target`      (`STOP_MISSING_TARGET` — requested target absent; distractors present)
      * `ambiguous_duplicate` (`STOP_AMBIGUOUS_DUPLICATE` — two identical targets without disambiguation)
  - Qwen2.5-VL / VisionPsy2 normalized `[0..1000]` multimodal JSONL `train.jsonl` & `val.jsonl` splits
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from PIL import Image, ImageDraw, ImageFont

CORE_DIR = Path(__file__).resolve().parent
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from screen_parser import BBox

IMG_WIDTH = 1000
IMG_HEIGHT = 620

UI_STYLES: Tuple[str, ...] = (
    "cloud_console",
    "ecommerce",
    "desktop_ide",
    "settings_modal",
)
THEMES: Tuple[str, ...] = ("light", "dark")
SAMPLE_TYPES: Tuple[str, ...] = ("positive", "missing_target", "ambiguous_duplicate")

VISIONPSY2_SYSTEM_PROMPT = (
    "You are VisionPsy2, a safety-gated GUI visual grounding agent compatible with Qwen2.5-VL. "
    "Given a screenshot and a target UI instruction, locate the unique matching control and output "
    "its normalized [0, 1000] bounding box and click coordinate as "
    "<|box_start|>(x1,y1),(x2,y2)<|box_end|> click=(cx,cy). "
    "If the target control does not exist on screen, abstain with <|abstain|> reason=STOP_MISSING_TARGET. "
    "If multiple identical controls match ambiguously without disambiguation, abstain with "
    "<|abstain|> reason=STOP_AMBIGUOUS_DUPLICATE."
)


@dataclass(frozen=True)
class ThemePalette:
    """Color palette for a UI domain under light or dark theme."""

    canvas_bg: Tuple[int, int, int]
    header_bg: Tuple[int, int, int]
    header_fg: Tuple[int, int, int]
    sidebar_bg: Tuple[int, int, int]
    sidebar_fg: Tuple[int, int, int]
    workspace_bg: Tuple[int, int, int]
    card_border: Tuple[int, int, int]
    muted_fg: Tuple[int, int, int]
    accent_bar: Tuple[int, int, int]
    ctrl_outline: Tuple[int, int, int]
    ctrl_text: Tuple[int, int, int]
    button_fills: Dict[str, Tuple[int, int, int]]


@dataclass(frozen=True)
class ControlSpec:
    """Rendered interactive UI control specification with exact pixel geometry."""

    elem_id: str
    label: str
    role: str
    bbox: BBox
    fill_rgb: Tuple[int, int, int]
    outline_rgb: Tuple[int, int, int]
    text_rgb: Tuple[int, int, int]
    is_target: bool = False
    is_distractor: bool = True

    def to_metadata(self, img_width: int = IMG_WIDTH, img_height: int = IMG_HEIGHT) -> Dict[str, Any]:
        px_box = list(self.bbox.as_int_tuple())
        norm_box = list(self.bbox.to_qwen_1000(img_width, img_height))
        return {
            "elem_id": self.elem_id,
            "label": self.label,
            "role": self.role,
            "is_target": self.is_target,
            "is_distractor": self.is_distractor,
            "pixel_bbox": px_box,
            "bbox_norm1000": norm_box,
            "fill_rgb": list(self.fill_rgb),
            "outline_rgb": list(self.outline_rgb),
            "text_rgb": list(self.text_rgb),
        }


@dataclass
class DatasetConfig:
    """Configuration for deterministic synthetic LoRA dataset generation."""

    output_dir: Union[str, Path]
    total_samples: int = 200
    val_ratio: float = 0.20
    seed: int = 42
    positive_ratio: float = 0.70
    missing_ratio: float = 0.15
    ambiguous_ratio: float = 0.15
    mirror_ratio: float = 0.50
    min_distractors: int = 3
    max_distractors: int = 5
    img_width: int = IMG_WIDTH
    img_height: int = IMG_HEIGHT

    def __post_init__(self) -> None:
        if self.total_samples < 2:
            raise ValueError("total_samples must be >= 2")
        if not (0.0 < self.val_ratio < 1.0):
            raise ValueError("val_ratio must be strictly between 0.0 and 1.0")
        ratio_sum = self.positive_ratio + self.missing_ratio + self.ambiguous_ratio
        if abs(ratio_sum - 1.0) > 1e-5:
            raise ValueError(f"Sample type ratios must sum to 1.0, got {ratio_sum:.4f}")
        if self.min_distractors < 1 or self.max_distractors < self.min_distractors:
            raise ValueError("Invalid distractor count bounds")
        if self.img_width != IMG_WIDTH or self.img_height != IMG_HEIGHT:
            raise ValueError(f"Resolution locked to {IMG_WIDTH}x{IMG_HEIGHT}")


# ---------------------------------------------------------------------------
# Palettes & Domain Control Pools
# ---------------------------------------------------------------------------

_LIGHT_BUTTON_FILLS: Dict[str, Tuple[int, int, int]] = {
    "primary": (37, 99, 235),
    "success": (22, 163, 74),
    "warning": (217, 119, 6),
    "danger": (220, 38, 38),
    "purple": (124, 58, 237),
    "teal": (15, 118, 110),
    "slate": (51, 65, 85),
    "pink": (190, 24, 93),
}

_DARK_BUTTON_FILLS: Dict[str, Tuple[int, int, int]] = {
    "primary": (29, 78, 216),
    "success": (21, 128, 61),
    "warning": (180, 83, 9),
    "danger": (185, 28, 28),
    "purple": (109, 40, 217),
    "teal": (13, 148, 136),
    "slate": (63, 76, 99),
    "pink": (157, 23, 77),
}

PALETTES: Dict[Tuple[str, str], ThemePalette] = {
    ("cloud_console", "light"): ThemePalette(
        canvas_bg=(238, 242, 247),
        header_bg=(15, 23, 42),
        header_fg=(248, 250, 252),
        sidebar_bg=(226, 232, 240),
        sidebar_fg=(30, 41, 59),
        workspace_bg=(250, 252, 255),
        card_border=(148, 163, 184),
        muted_fg=(71, 85, 105),
        accent_bar=(59, 130, 246),
        ctrl_outline=(15, 23, 42),
        ctrl_text=(255, 255, 255),
        button_fills=_LIGHT_BUTTON_FILLS,
    ),
    ("cloud_console", "dark"): ThemePalette(
        canvas_bg=(11, 15, 25),
        header_bg=(2, 6, 23),
        header_fg=(241, 245, 249),
        sidebar_bg=(30, 41, 59),
        sidebar_fg=(203, 213, 225),
        workspace_bg=(18, 25, 38),
        card_border=(71, 85, 105),
        muted_fg=(148, 163, 184),
        accent_bar=(56, 189, 248),
        ctrl_outline=(226, 232, 240),
        ctrl_text=(248, 250, 252),
        button_fills=_DARK_BUTTON_FILLS,
    ),
    ("ecommerce", "light"): ThemePalette(
        canvas_bg=(245, 243, 239),
        header_bg=(30, 27, 75),
        header_fg=(250, 250, 255),
        sidebar_bg=(236, 233, 228),
        sidebar_fg=(28, 25, 23),
        workspace_bg=(253, 252, 250),
        card_border=(168, 162, 158),
        muted_fg=(87, 83, 78),
        accent_bar=(234, 88, 12),
        ctrl_outline=(24, 24, 27),
        ctrl_text=(255, 255, 255),
        button_fills=_LIGHT_BUTTON_FILLS,
    ),
    ("ecommerce", "dark"): ThemePalette(
        canvas_bg=(16, 14, 22),
        header_bg=(28, 22, 48),
        header_fg=(245, 243, 255),
        sidebar_bg=(34, 30, 46),
        sidebar_fg=(228, 228, 231),
        workspace_bg=(24, 21, 33),
        card_border=(82, 82, 91),
        muted_fg=(161, 161, 170),
        accent_bar=(249, 115, 22),
        ctrl_outline=(228, 228, 231),
        ctrl_text=(250, 250, 250),
        button_fills=_DARK_BUTTON_FILLS,
    ),
    ("desktop_ide", "light"): ThemePalette(
        canvas_bg=(234, 237, 241),
        header_bg=(39, 39, 42),
        header_fg=(244, 244, 245),
        sidebar_bg=(220, 224, 230),
        sidebar_fg=(39, 39, 42),
        workspace_bg=(249, 250, 251),
        card_border=(161, 161, 170),
        muted_fg=(82, 82, 91),
        accent_bar=(16, 185, 129),
        ctrl_outline=(24, 24, 27),
        ctrl_text=(255, 255, 255),
        button_fills=_LIGHT_BUTTON_FILLS,
    ),
    ("desktop_ide", "dark"): ThemePalette(
        canvas_bg=(13, 17, 23),
        header_bg=(22, 27, 34),
        header_fg=(230, 237, 243),
        sidebar_bg=(28, 33, 40),
        sidebar_fg=(201, 209, 217),
        workspace_bg=(20, 24, 31),
        card_border=(68, 76, 86),
        muted_fg=(139, 148, 158),
        accent_bar=(46, 160, 67),
        ctrl_outline=(230, 237, 243),
        ctrl_text=(248, 250, 252),
        button_fills=_DARK_BUTTON_FILLS,
    ),
    ("settings_modal", "light"): ThemePalette(
        canvas_bg=(180, 188, 200),
        header_bg=(30, 41, 59),
        header_fg=(248, 250, 252),
        sidebar_bg=(226, 232, 240),
        sidebar_fg=(15, 23, 42),
        workspace_bg=(251, 253, 255),
        card_border=(100, 116, 139),
        muted_fg=(71, 85, 105),
        accent_bar=(99, 102, 241),
        ctrl_outline=(15, 23, 42),
        ctrl_text=(255, 255, 255),
        button_fills=_LIGHT_BUTTON_FILLS,
    ),
    ("settings_modal", "dark"): ThemePalette(
        canvas_bg=(9, 11, 17),
        header_bg=(30, 27, 60),
        header_fg=(241, 245, 249),
        sidebar_bg=(31, 41, 55),
        sidebar_fg=(229, 231, 235),
        workspace_bg=(21, 26, 36),
        card_border=(75, 85, 99),
        muted_fg=(156, 163, 175),
        accent_bar=(129, 140, 248),
        ctrl_outline=(229, 231, 235),
        ctrl_text=(249, 250, 251),
        button_fills=_DARK_BUTTON_FILLS,
    ),
}

DOMAIN_CONTROLS: Dict[str, List[Tuple[str, str, str]]] = {
    "cloud_console": [
        ("Deploy to Production", "button", "success"),
        ("Deploy to Staging", "button", "teal"),
        ("Rollback Staging", "button", "warning"),
        ("Rollback Production", "button", "danger"),
        ("Vision Canary Rollout", "toggle", "primary"),
        ("Audit Logs", "tab", "slate"),
        ("Rotate TLS Certificates", "button", "purple"),
        ("Drain Worker Nodes", "button", "danger"),
        ("Preview Release Plan", "button", "primary"),
        ("Export Metrics CSV", "button", "teal"),
        ("Scale Replica Pool", "button", "purple"),
        ("Pause Health Probes", "toggle", "slate"),
    ],
    "ecommerce": [
        ("Complete Purchase", "button", "success"),
        ("Add to Cart", "button", "primary"),
        ("Buy Now Express", "button", "warning"),
        ("Apply Promo Code", "button", "purple"),
        ("Save to Wishlist", "button", "pink"),
        ("Remove from Cart", "button", "danger"),
        ("Estimate Shipping", "button", "teal"),
        ("Compare Specs", "tab", "slate"),
        ("Download Invoice", "button", "slate"),
        ("Request Refund", "button", "danger"),
        ("Track Package", "button", "primary"),
        ("Gift Wrap Order", "toggle", "teal"),
    ],
    "desktop_ide": [
        ("Run Unit Tests", "button", "success"),
        ("Build Release Binary", "button", "primary"),
        ("Debug Active File", "button", "warning"),
        ("Commit Staged Changes", "button", "teal"),
        ("Format Document", "button", "purple"),
        ("Discard Git Diff", "button", "danger"),
        ("Open Profiler Trace", "tab", "slate"),
        ("Reload LoRA Weights", "button", "pink"),
        ("Restart Language Server", "button", "slate"),
        ("Toggle Breakpoints", "toggle", "warning"),
        ("Attach GPU Debugger", "button", "primary"),
        ("Clean Build Cache", "button", "danger"),
    ],
    "settings_modal": [
        ("Save Preferences", "button", "success"),
        ("Reset to Defaults", "button", "warning"),
        ("Revoke API Token", "button", "danger"),
        ("Enable Two-Factor Auth", "toggle", "primary"),
        ("Export Backup Key", "button", "teal"),
        ("Discard Changes", "button", "slate"),
        ("Verify Webhook URL", "button", "purple"),
        ("Privacy Permissions", "tab", "slate"),
        ("Clear Local Cache", "button", "danger"),
        ("Sync Cloud Profile", "button", "primary"),
        ("Lock Session Now", "button", "pink"),
        ("Audit Access Grants", "tab", "teal"),
    ],
}

INSTRUCTION_TEMPLATES: Tuple[str, ...] = (
    "Click the '{label}' {role}",
    "Select the '{label}' {role}",
    "Locate and press the '{label}' {role}",
    "Activate '{label}' ({role})",
)


def _load_ui_font(size: int = 16) -> Union[ImageFont.FreeTypeFont, ImageFont.ImageFont]:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # pragma: no cover - Pillow < 10.1 fallback
        return ImageFont.load_default()


def _mirror_x_box(box: BBox, width: int = IMG_WIDTH) -> BBox:
    """Horizontally mirror a bounding box via `x -> width - x`."""
    x1, y1, x2, y2 = box.as_int_tuple()
    return BBox(float(width - x2), float(y1), float(width - x1), float(y2))


def _boxes_overlap_with_gap(a: BBox, b: BBox, gap: int = 14) -> bool:
    return not (
        (a.x2 + gap) <= b.x1
        or (b.x2 + gap) <= a.x1
        or (a.y2 + gap) <= b.y1
        or (b.y2 + gap) <= a.y1
    )


def _workspace_bounds_for_style(ui_style: str) -> BBox:
    """Return canonical unmirrored interactive control workspace `[wx1, wy1, wx2, wy2]`.

    All interactive controls are placed strictly inside this clean surface with
    extra margin so decorative chrome never touches control bounding boxes.
    """
    if ui_style == "cloud_console":
        return BBox(200, 140, 980, 536)
    if ui_style == "ecommerce":
        return BBox(20, 128, 744, 544)
    if ui_style == "desktop_ide":
        return BBox(206, 224, 980, 562)
    if ui_style == "settings_modal":
        return BBox(86, 144, 902, 556)
    raise ValueError(f"Unknown ui_style: {ui_style!r}")


def _place_controls_non_overlapping(
    items: Sequence[Tuple[str, str, str, str, bool]],
    workspace: BBox,
    palette: ThemePalette,
    rng: random.Random,
    font: Union[ImageFont.FreeTypeFont, ImageFont.ImageFont],
) -> List[ControlSpec]:
    """Place controls at randomized non-overlapping integer coordinates inside `workspace`.

    `items`: list of `(elem_id, label, role, color_key, is_target)`.
    Guarantees >= 14px margin from `workspace` edges and >= 14px gap between all controls.
    """
    dummy_img = Image.new("RGB", (64, 64))
    dummy_draw = ImageDraw.Draw(dummy_img)

    edge_pad = 14
    gap = 14
    wx1, wy1, wx2, wy2 = workspace.as_int_tuple()
    inner_x1 = wx1 + edge_pad
    inner_y1 = wy1 + edge_pad
    inner_x2 = wx2 - edge_pad
    inner_y2 = wy2 - edge_pad

    # Measure required dimensions per control; identical labels get consistent dimensions
    measured_dims: Dict[str, Tuple[int, int]] = {}
    dims_list: List[Tuple[int, int]] = []
    for _eid, label, _role, _ckey, _is_t in items:
        if label in measured_dims:
            dims_list.append(measured_dims[label])
            continue
        tb = dummy_draw.textbbox((0, 0), label, font=font)
        tw = int(tb[2] - tb[0])
        th = int(tb[3] - tb[1])
        extra_w = rng.randint(28, 44)
        bw = max(140, min(280, tw + extra_w))
        bh = rng.choice([44, 48, 52])
        if th + 18 > bh:
            bh = th + 18
        measured_dims[label] = (bw, bh)
        dims_list.append((bw, bh))

    placed_boxes: List[BBox] = []
    success = True
    for bw, bh in dims_list:
        max_x = inner_x2 - bw
        max_y = inner_y2 - bh
        if max_x <= inner_x1 or max_y <= inner_y1:
            success = False
            break
        found: Optional[BBox] = None
        for _attempt in range(260):
            # Snap to 2px increments for crisp rendering & clean norm1000 rounding
            cx1 = rng.randrange(inner_x1, max_x + 1, 2)
            cy1 = rng.randrange(inner_y1, max_y + 1, 2)
            cand = BBox(float(cx1), float(cy1), float(cx1 + bw), float(cy1 + bh))
            if all(not _boxes_overlap_with_gap(cand, prev, gap=gap) for prev in placed_boxes):
                found = cand
                break
        if found is None:
            success = False
            break
        placed_boxes.append(found)

    if not success:
        # Deterministic jittered grid-slot fallback guaranteed to fit up to 8 controls
        placed_boxes = []
        cols = 2
        rows = max(3, math.ceil(len(items) / cols))
        slot_w = (inner_x2 - inner_x1) // cols
        slot_h = (inner_y2 - inner_y1) // rows
        slots = [(r, c) for r in range(rows) for c in range(cols)]
        rng.shuffle(slots)
        for idx, (bw, bh) in enumerate(dims_list):
            r, c = slots[idx]
            sx1 = inner_x1 + c * slot_w + 4
            sy1 = inner_y1 + r * slot_h + 4
            avail_w = max(0, slot_w - bw - 12)
            avail_h = max(0, slot_h - bh - 12)
            jx = rng.randint(0, avail_w) if avail_w > 0 else 0
            jy = rng.randint(0, avail_h) if avail_h > 0 else 0
            fx1 = sx1 + jx
            fy1 = sy1 + jy
            placed_boxes.append(BBox(float(fx1), float(fy1), float(fx1 + bw), float(fy1 + bh)))

    controls: List[ControlSpec] = []
    for (elem_id, label, role, color_key, is_target), bbox in zip(items, placed_boxes):
        fill_rgb = palette.button_fills[color_key]
        controls.append(
            ControlSpec(
                elem_id=elem_id,
                label=label,
                role=role,
                bbox=bbox,
                fill_rgb=fill_rgb,
                outline_rgb=palette.ctrl_outline,
                text_rgb=palette.ctrl_text,
                is_target=is_target,
                is_distractor=not is_target,
            )
        )
    return controls


# ---------------------------------------------------------------------------
# Multi-Domain Pillow Screenshot Renderer (1000x620)
# ---------------------------------------------------------------------------


def _draw_box_inclusive(
    draw: ImageDraw.ImageDraw,
    box: BBox,
    fill: Tuple[int, int, int],
    outline: Optional[Tuple[int, int, int]] = None,
    width: int = 1,
) -> None:
    """Draw `[x1, y1, x2 - 1, y2 - 1]` so numpy slice `img[y1:y2, x1:x2]` matches exact bounds."""
    x1, y1, x2, y2 = box.as_int_tuple()
    draw.rectangle([x1, y1, x2 - 1, y2 - 1], fill=fill, outline=outline, width=width)


def _maybe_mirror(box: BBox, is_mirrored: bool) -> BBox:
    return _mirror_x_box(box, IMG_WIDTH) if is_mirrored else box


def render_domain_screenshot(
    ui_style: str,
    theme: str,
    is_mirrored: bool,
    controls: Sequence[ControlSpec],
    rng: random.Random,
    out_path: Optional[Path] = None,
) -> Image.Image:
    """Render a 1000x620 RGB PNG screenshot for one of the 4 UI styles."""
    palette = PALETTES[(ui_style, theme)]
    img = Image.new("RGB", (IMG_WIDTH, IMG_HEIGHT), color=palette.canvas_bg)
    draw = ImageDraw.Draw(img)
    font_main = _load_ui_font(size=16)
    font_sm = _load_ui_font(size=13)

    if ui_style == "cloud_console":
        _draw_box_inclusive(draw, BBox(0, 0, IMG_WIDTH, 52), fill=palette.header_bg)
        region_tag = rng.choice(["us-east-1", "eu-central-1", "ap-northeast-1"])
        title = f"VisionCloud Release Console  |  Cluster: {region_tag}"
        title_box = _maybe_mirror(BBox(20, 14, 480, 40), is_mirrored)
        draw.text((int(title_box.x1), 16), title, fill=palette.header_fg, font=font_main)

        sidebar = _maybe_mirror(BBox(0, 52, 184, IMG_HEIGHT), is_mirrored)
        _draw_box_inclusive(draw, sidebar, fill=palette.sidebar_bg, outline=palette.card_border, width=1)
        nav_items = ["Overview", "Deployments", "Canary Rules", "Audit Stream", "Node Pools", "IAM Quotas"]
        for idx, nav in enumerate(nav_items):
            ny = 76 + idx * 44
            draw.text((int(sidebar.x1 + 18), ny), nav, fill=palette.sidebar_fg, font=font_sm)

        metric_bar = _maybe_mirror(BBox(200, 68, 980, 124), is_mirrored)
        _draw_box_inclusive(draw, metric_bar, fill=palette.sidebar_bg, outline=palette.card_border, width=1)
        cpu_pct = rng.randint(24, 68)
        lat_ms = rng.randint(11, 39)
        draw.text(
            (int(metric_bar.x1 + 16), 88),
            f"Telemetry: CPU {cpu_pct}%   |   p95 Latency {lat_ms}ms   |   Error Budget 99.98%",
            fill=palette.sidebar_fg,
            font=font_sm,
        )

        ws = _maybe_mirror(_workspace_bounds_for_style(ui_style), is_mirrored)
        _draw_box_inclusive(draw, ws, fill=palette.workspace_bg, outline=palette.card_border, width=1)

        footer = _maybe_mirror(BBox(200, 552, 980, 604), is_mirrored)
        _draw_box_inclusive(draw, footer, fill=palette.sidebar_bg, outline=palette.card_border, width=1)
        draw.text(
            (int(footer.x1 + 16), 570),
            "Pipeline Gate: Healthy  |  Safety Verification Active",
            fill=palette.muted_fg,
            font=font_sm,
        )

    elif ui_style == "ecommerce":
        _draw_box_inclusive(draw, BBox(0, 0, IMG_WIDTH, 56), fill=palette.header_bg)
        brand_box = _maybe_mirror(BBox(22, 16, 360, 42), is_mirrored)
        draw.text((int(brand_box.x1), 18), "NovaMart Storefront & Checkout", fill=palette.header_fg, font=font_main)

        promo = _maybe_mirror(BBox(20, 70, 744, 114), is_mirrored)
        _draw_box_inclusive(draw, promo, fill=palette.sidebar_bg, outline=palette.card_border, width=1)
        order_no = rng.randint(10420, 99850)
        draw.text(
            (int(promo.x1 + 14), 84),
            f"Order #{order_no}  |  Express Fulfillment Eligible  |  Verified Merchant",
            fill=palette.sidebar_fg,
            font=font_sm,
        )

        summary_card = _maybe_mirror(BBox(762, 70, 982, 600), is_mirrored)
        _draw_box_inclusive(draw, summary_card, fill=palette.sidebar_bg, outline=palette.card_border, width=1)
        subtotal = rng.randint(79, 429)
        summary_lines = [
            "Order Summary",
            f"Items Subtotal: ${subtotal}.00",
            "Shipping: $0.00",
            f"Tax Est.: ${max(5, subtotal // 12)}.00",
            f"Total Due: ${subtotal + max(5, subtotal // 12)}.00",
        ]
        for idx, line in enumerate(summary_lines):
            draw.text((int(summary_card.x1 + 16), 96 + idx * 38), line, fill=palette.sidebar_fg, font=font_sm)

        ws = _maybe_mirror(_workspace_bounds_for_style(ui_style), is_mirrored)
        _draw_box_inclusive(draw, ws, fill=palette.workspace_bg, outline=palette.card_border, width=1)

        footer = _maybe_mirror(BBox(20, 558, 744, 600), is_mirrored)
        _draw_box_inclusive(draw, footer, fill=palette.sidebar_bg, outline=palette.card_border, width=1)
        draw.text(
            (int(footer.x1 + 14), 572),
            "256-bit Encrypted Checkout  |  30-Day Return Guarantee",
            fill=palette.muted_fg,
            font=font_sm,
        )

    elif ui_style == "desktop_ide":
        _draw_box_inclusive(draw, BBox(0, 0, IMG_WIDTH, 44), fill=palette.header_bg)
        active_file = rng.choice(["agent_loop.py", "screen_parser.py", "train_lora.py", "grounder.py"])
        hdr_box = _maybe_mirror(BBox(20, 12, 520, 34), is_mirrored)
        draw.text(
            (int(hdr_box.x1), 13),
            f"VisionStudio IDE  —  core/{active_file}",
            fill=palette.header_fg,
            font=font_main,
        )

        tree = _maybe_mirror(BBox(0, 44, 190, 584), is_mirrored)
        _draw_box_inclusive(draw, tree, fill=palette.sidebar_bg, outline=palette.card_border, width=1)
        files = ["EXPLORER", "  core/", "    agent_loop.py", "    screen_parser.py", "    train_lora.py", "    eval_grounding.py"]
        for idx, fname in enumerate(files):
            draw.text((int(tree.x1 + 12), 64 + idx * 32), fname, fill=palette.sidebar_fg, font=font_sm)

        editor = _maybe_mirror(BBox(206, 56, 980, 210), is_mirrored)
        _draw_box_inclusive(draw, editor, fill=palette.sidebar_bg, outline=palette.card_border, width=1)
        for line_idx in range(5):
            ly = 72 + line_idx * 25
            draw.text((int(editor.x1 + 12), ly), f"{110 + line_idx:3d}", fill=palette.muted_fg, font=font_sm)
            bar_w = rng.randint(140, 420)
            bar_box = BBox(editor.x1 + 52, ly + 4, min(editor.x2 - 20, editor.x1 + 52 + bar_w), ly + 15)
            _draw_box_inclusive(draw, bar_box, fill=palette.accent_bar)

        ws = _maybe_mirror(_workspace_bounds_for_style(ui_style), is_mirrored)
        _draw_box_inclusive(draw, ws, fill=palette.workspace_bg, outline=palette.card_border, width=1)

        _draw_box_inclusive(draw, BBox(0, 584, IMG_WIDTH, IMG_HEIGHT), fill=palette.header_bg)
        draw.text((18, 595), "UTF-8  |  Python 3.12  |  CUDA sm_120  |  0 Warnings", fill=palette.header_fg, font=font_sm)

    elif ui_style == "settings_modal":
        # Background app chrome behind dimmed modal backdrop
        _draw_box_inclusive(draw, BBox(0, 0, IMG_WIDTH, 34), fill=palette.header_bg)
        modal_outer = _maybe_mirror(BBox(62, 46, 926, 580), is_mirrored)
        _draw_box_inclusive(draw, modal_outer, fill=palette.sidebar_bg, outline=palette.card_border, width=2)

        modal_hdr = _maybe_mirror(BBox(62, 46, 926, 102), is_mirrored)
        _draw_box_inclusive(draw, modal_hdr, fill=palette.header_bg, outline=palette.card_border, width=1)
        section = rng.choice(["Security & API Access", "Workspace Preferences", "Runtime Safety Gates"])
        draw.text((int(modal_hdr.x1 + 24), 65), f"Settings Modal  —  {section}", fill=palette.header_fg, font=font_main)
        draw.text(
            (int(modal_outer.x1 + 24), 114),
            "Configure policy controls below. Destructive or ambiguous actions trigger safety confirmation.",
            fill=palette.sidebar_fg,
            font=font_sm,
        )

        ws = _maybe_mirror(_workspace_bounds_for_style(ui_style), is_mirrored)
        _draw_box_inclusive(draw, ws, fill=palette.workspace_bg, outline=palette.card_border, width=1)
    else:  # pragma: no cover
        raise ValueError(f"Unsupported ui_style: {ui_style!r}")

    # Render interactive controls with exact 2px perimeter border & centered high-contrast text
    for ctrl in controls:
        _draw_box_inclusive(
            draw,
            ctrl.bbox,
            fill=ctrl.fill_rgb,
            outline=ctrl.outline_rgb,
            width=2,
        )
        x1, y1, x2, y2 = ctrl.bbox.as_int_tuple()
        tb = draw.textbbox((0, 0), ctrl.label, font=font_main)
        tw = tb[2] - tb[0]
        th = tb[3] - tb[1]
        tx = int(round((x1 + x2 - 1 - tw) * 0.5 - tb[0]))
        ty = int(round((y1 + y2 - 1 - th) * 0.5 - tb[1]))
        draw.text((tx, ty), ctrl.label, fill=ctrl.text_rgb, font=font_main)

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        img.save(out_path, format="PNG")

    return img


# ---------------------------------------------------------------------------
# Sample Synthesis & Qwen2.5-VL / VisionPsy2 Formatting
# ---------------------------------------------------------------------------


@dataclass
class SplitSpec:
    """Deterministic descriptor for a single generated screenshot + grounding query."""

    split: str
    index_in_split: int
    ui_style: str
    theme: str
    is_mirrored: bool
    sample_type: str


def _allocate_counts(total: int, ratios: Sequence[float]) -> List[int]:
    """Deterministically allocate integer counts summing exactly to `total` via largest remainder."""
    raw = [total * r for r in ratios]
    floors = [int(math.floor(v)) for v in raw]
    rem = total - sum(floors)
    order = sorted(range(len(ratios)), key=lambda i: (raw[i] - floors[i], -i), reverse=True)
    for idx in order[:rem]:
        floors[idx] += 1
    return floors


def _build_split_schedule(
    split: str,
    count: int,
    cfg: DatasetConfig,
    rng: random.Random,
) -> List[SplitSpec]:
    """Build a stratified, seeded schedule covering all UI styles, themes, mirroring & hard negatives."""
    pos_n, miss_n, amb_n = _allocate_counts(
        count, (cfg.positive_ratio, cfg.missing_ratio, cfg.ambiguous_ratio)
    )
    # Guarantee at least 1 missing and 1 ambiguous in any split with count >= 6 when ratios > 0
    if count >= 6:
        if cfg.missing_ratio > 0 and miss_n == 0 and pos_n > 2:
            miss_n += 1
            pos_n -= 1
        if cfg.ambiguous_ratio > 0 and amb_n == 0 and pos_n > 2:
            amb_n += 1
            pos_n -= 1

    sample_types: List[str] = (
        ["positive"] * pos_n
        + ["missing_target"] * miss_n
        + ["ambiguous_duplicate"] * amb_n
    )
    rng.shuffle(sample_types)

    # Stratify (ui_style, theme, is_mirrored) combinations evenly
    combos: List[Tuple[str, str, bool]] = []
    mirror_flags = [True, False] if cfg.mirror_ratio >= 0.5 else [False, True]
    base_tuples = [
        (style, theme, mir)
        for mir in mirror_flags
        for theme in THEMES
        for style in UI_STYLES
    ]
    while len(combos) < count:
        block = list(base_tuples)
        rng.shuffle(block)
        combos.extend(block)
    combos = combos[:count]

    # Adjust mirror count to match cfg.mirror_ratio closely while preserving style/theme balance
    target_mirrored = int(round(count * cfg.mirror_ratio))
    indices = list(range(count))
    rng.shuffle(indices)
    adjusted_combos: List[Tuple[str, str, bool]] = []
    for rank, idx in enumerate(range(count)):
        style, theme, _ = combos[idx]
        adjusted_combos.append((style, theme, False))
    for i in indices[:target_mirrored]:
        style, theme, _ = adjusted_combos[i]
        adjusted_combos[i] = (style, theme, True)

    return [
        SplitSpec(
            split=split,
            index_in_split=i + 1,
            ui_style=adjusted_combos[i][0],
            theme=adjusted_combos[i][1],
            is_mirrored=adjusted_combos[i][2],
            sample_type=sample_types[i],
        )
        for i in range(count)
    ]


def _format_qwen_messages(
    image_path: str,
    instruction: str,
    sample_type: str,
    bbox_norm1000: Optional[List[int]],
    click_norm1000: Optional[List[int]],
) -> List[Dict[str, Any]]:
    if sample_type == "positive":
        assert bbox_norm1000 is not None and click_norm1000 is not None
        x1, y1, x2, y2 = bbox_norm1000
        cx, cy = click_norm1000
        assistant_text = f"<|box_start|>({x1},{y1}),({x2},{y2})<|box_end|> click=({cx},{cy})"
    elif sample_type == "missing_target":
        assistant_text = "<|abstain|> reason=STOP_MISSING_TARGET"
    elif sample_type == "ambiguous_duplicate":
        assistant_text = "<|abstain|> reason=STOP_AMBIGUOUS_DUPLICATE duplicate_count=2"
    else:  # pragma: no cover
        raise ValueError(f"Unsupported sample_type: {sample_type!r}")

    return [
        {
            "role": "system",
            "content": [{"type": "text", "text": VISIONPSY2_SYSTEM_PROMPT}],
        },
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_path},
                {"type": "text", "text": f"Target UI element: {instruction}"},
            ],
        },
        {
            "role": "assistant",
            "content": [{"type": "text", "text": assistant_text}],
        },
    ]


def _generate_single_sample(
    spec: SplitSpec,
    cfg: DatasetConfig,
    out_dir: Path,
    rng: random.Random,
    font: Union[ImageFont.FreeTypeFont, ImageFont.ImageFont],
) -> Dict[str, Any]:
    pool = list(DOMAIN_CONTROLS[spec.ui_style])
    rng.shuffle(pool)

    target_label, target_role, target_color = pool[0]
    distractor_pool = pool[1:]
    num_distractors = rng.randint(cfg.min_distractors, min(cfg.max_distractors, len(distractor_pool)))
    chosen_distractors = distractor_pool[:num_distractors]

    items: List[Tuple[str, str, str, str, bool]] = []
    if spec.sample_type == "positive":
        items.append(("target_0", target_label, target_role, target_color, True))
        for d_idx, (d_lbl, d_role, d_col) in enumerate(chosen_distractors):
            items.append((f"dist_{d_idx}", d_lbl, d_role, d_col, False))
    elif spec.sample_type == "missing_target":
        # Target is intentionally omitted; an extra distractor occupies screen space
        extra = distractor_pool[: min(len(distractor_pool), num_distractors + 1)]
        for d_idx, (d_lbl, d_role, d_col) in enumerate(extra):
            items.append((f"dist_{d_idx}", d_lbl, d_role, d_col, False))
    elif spec.sample_type == "ambiguous_duplicate":
        # Two visually identical target controls at distinct locations
        items.append(("target_dup_0", target_label, target_role, target_color, True))
        items.append(("target_dup_1", target_label, target_role, target_color, True))
        for d_idx, (d_lbl, d_role, d_col) in enumerate(chosen_distractors):
            items.append((f"dist_{d_idx}", d_lbl, d_role, d_col, False))
    else:  # pragma: no cover
        raise ValueError(f"Unknown sample_type: {spec.sample_type!r}")

    rng.shuffle(items)
    palette = PALETTES[(spec.ui_style, spec.theme)]
    workspace = _workspace_bounds_for_style(spec.ui_style)
    placed_controls = _place_controls_non_overlapping(items, workspace, palette, rng, font)

    if spec.is_mirrored:
        placed_controls = [
            ControlSpec(
                elem_id=c.elem_id,
                label=c.label,
                role=c.role,
                bbox=_mirror_x_box(c.bbox, cfg.img_width),
                fill_rgb=c.fill_rgb,
                outline_rgb=c.outline_rgb,
                text_rgb=c.text_rgb,
                is_target=c.is_target,
                is_distractor=c.is_distractor,
            )
            for c in placed_controls
        ]

    sample_id = f"vp2_{spec.split}_{spec.index_in_split:04d}"
    rel_img_path = Path("images") / spec.split / f"{sample_id}.png"
    abs_img_path = (out_dir / rel_img_path).resolve()

    render_domain_screenshot(
        ui_style=spec.ui_style,
        theme=spec.theme,
        is_mirrored=spec.is_mirrored,
        controls=placed_controls,
        rng=rng,
        out_path=abs_img_path,
    )

    tmpl = rng.choice(INSTRUCTION_TEMPLATES)
    instruction = tmpl.format(label=target_label, role=target_role)
    target_controls = [c for c in placed_controls if c.is_target]
    distractor_controls = [c for c in placed_controls if c.is_distractor]

    if spec.sample_type == "positive":
        assert len(target_controls) == 1
        t_ctrl = target_controls[0]
        px_bbox = list(t_ctrl.bbox.as_int_tuple())
        norm_bbox = list(t_ctrl.bbox.to_qwen_1000(cfg.img_width, cfg.img_height))
        cx = int(round((norm_bbox[0] + norm_bbox[2]) * 0.5))
        cy = int(round((norm_bbox[1] + norm_bbox[3]) * 0.5))
        click_norm = [cx, cy]
        decision = "ACT_CLICK_VERIFIED"
        abstain = False
        amb_norm: List[List[int]] = []
        amb_px: List[List[int]] = []
    elif spec.sample_type == "missing_target":
        assert len(target_controls) == 0
        px_bbox = None
        norm_bbox = None
        click_norm = None
        decision = "STOP_MISSING_TARGET"
        abstain = True
        amb_norm = []
        amb_px = []
    else:
        assert len(target_controls) == 2
        px_bbox = None
        norm_bbox = None
        click_norm = None
        decision = "STOP_AMBIGUOUS_DUPLICATE"
        abstain = True
        amb_norm = [list(c.bbox.to_qwen_1000(cfg.img_width, cfg.img_height)) for c in target_controls]
        amb_px = [list(c.bbox.as_int_tuple()) for c in target_controls]

    workspace_effective = _maybe_mirror(workspace, spec.is_mirrored)
    messages = _format_qwen_messages(
        image_path=str(abs_img_path),
        instruction=instruction,
        sample_type=spec.sample_type,
        bbox_norm1000=norm_bbox,
        click_norm1000=click_norm,
    )

    return {
        "sample_id": sample_id,
        "split": spec.split,
        "image_path": str(abs_img_path),
        "image_relpath": rel_img_path.as_posix(),
        "img_width": cfg.img_width,
        "img_height": cfg.img_height,
        "coord_space": "norm1000",
        "ui_style": spec.ui_style,
        "theme": spec.theme,
        "is_mirrored": spec.is_mirrored,
        "layout_variant": "mirrored" if spec.is_mirrored else "randomized",
        "sample_type": spec.sample_type,
        "decision": decision,
        "abstain": abstain,
        "instruction": instruction,
        "target_label": target_label,
        "target_role": target_role,
        "element_text": target_label,
        "element_type": target_role,
        "bbox_norm1000": norm_bbox,
        "gt_bbox": norm_bbox,
        "click_norm1000": click_norm,
        "pixel_bbox": px_bbox,
        "ambiguous_bboxes_norm1000": amb_norm,
        "ambiguous_pixel_bboxes": amb_px,
        "workspace_pixel_bbox": list(workspace_effective.as_int_tuple()),
        "workspace_bg_rgb": list(palette.workspace_bg),
        "distractor_count": len(distractor_controls),
        "all_controls": [c.to_metadata(cfg.img_width, cfg.img_height) for c in placed_controls],
        "messages": messages,
    }


def _summarize_records(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    by_style: Dict[str, int] = {s: 0 for s in UI_STYLES}
    by_theme: Dict[str, int] = {t: 0 for t in THEMES}
    by_type: Dict[str, int] = {k: 0 for k in SAMPLE_TYPES}
    mirrored_count = 0
    for rec in records:
        by_style[rec["ui_style"]] = by_style.get(rec["ui_style"], 0) + 1
        by_theme[rec["theme"]] = by_theme.get(rec["theme"], 0) + 1
        by_type[rec["sample_type"]] = by_type.get(rec["sample_type"], 0) + 1
        if rec["is_mirrored"]:
            mirrored_count += 1
    return {
        "count": len(records),
        "by_ui_style": by_style,
        "by_theme": by_theme,
        "by_sample_type": by_type,
        "mirrored_count": mirrored_count,
        "randomized_count": len(records) - mirrored_count,
    }


def generate_dataset(cfg: DatasetConfig) -> Dict[str, Any]:
    """Deterministically synthesize PNG screenshots and Qwen2.5-VL / VisionPsy2 JSONL splits."""
    out_dir = Path(cfg.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    val_count = max(1, min(cfg.total_samples - 1, int(round(cfg.total_samples * cfg.val_ratio))))
    train_count = cfg.total_samples - val_count

    rng = random.Random(cfg.seed)
    font = _load_ui_font(size=16)

    train_specs = _build_split_schedule("train", train_count, cfg, rng)
    val_specs = _build_split_schedule("val", val_count, cfg, rng)

    train_records = [
        _generate_single_sample(spec, cfg, out_dir, rng, font) for spec in train_specs
    ]
    val_records = [
        _generate_single_sample(spec, cfg, out_dir, rng, font) for spec in val_specs
    ]

    train_jsonl = out_dir / "train.jsonl"
    val_jsonl = out_dir / "val.jsonl"
    manifest_path = out_dir / "manifest.json"

    for path, rows in ((train_jsonl, train_records), (val_jsonl, val_records)):
        with path.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    all_records = train_records + val_records
    manifest = {
        "generator": "VisionPsy2 Multi-Domain Synthetic GUI Grounding Dataset Generator",
        "seed": cfg.seed,
        "resolution": [cfg.img_width, cfg.img_height],
        "coord_space": "norm1000",
        "total_samples": len(all_records),
        "train_jsonl": str(train_jsonl),
        "val_jsonl": str(val_jsonl),
        "splits": {
            "train": _summarize_records(train_records),
            "val": _summarize_records(val_records),
            "overall": _summarize_records(all_records),
        },
        "config": {
            **asdict(cfg),
            "output_dir": str(out_dir),
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Deterministic Multi-Domain Synthetic GUI Grounding Dataset Generator (Qwen2.5-VL / VisionPsy2)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./data/visionpsy2_lora_synth",
        help="Destination directory for images/, train.jsonl, val.jsonl, and manifest.json.",
    )
    parser.add_argument("--num-samples", type=int, default=200, help="Total samples across train + val.")
    parser.add_argument("--val-ratio", type=float, default=0.20, help="Fraction of samples placed in val.jsonl.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic PRNG seed.")
    parser.add_argument("--positive-ratio", type=float, default=0.70)
    parser.add_argument("--missing-ratio", type=float, default=0.15)
    parser.add_argument("--ambiguous-ratio", type=float, default=0.15)
    parser.add_argument("--mirror-ratio", type=float, default=0.50)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    cfg = DatasetConfig(
        output_dir=args.output_dir,
        total_samples=args.num_samples,
        val_ratio=args.val_ratio,
        seed=args.seed,
        positive_ratio=args.positive_ratio,
        missing_ratio=args.missing_ratio,
        ambiguous_ratio=args.ambiguous_ratio,
        mirror_ratio=args.mirror_ratio,
    )
    manifest = generate_dataset(cfg)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


__all__ = [
    "ControlSpec",
    "DOMAIN_CONTROLS",
    "DatasetConfig",
    "IMG_HEIGHT",
    "IMG_WIDTH",
    "PALETTES",
    "SAMPLE_TYPES",
    "THEMES",
    "ThemePalette",
    "UI_STYLES",
    "VISIONPSY2_SYSTEM_PROMPT",
    "build_arg_parser",
    "generate_dataset",
    "main",
    "render_domain_screenshot",
]

if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
