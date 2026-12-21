"""Verification Suite for VisionPsy2 Multi-Domain Synthetic GUI Grounding Dataset Generator.

Generates a 40-sample deterministic micro-dataset (32 train + 8 val) at 1000x620 PNG resolution
into a temporary directory and verifies:
  1. 100% JSONL schema & Qwen2.5-VL / VisionPsy2 multimodal chat message validity (40/40 samples)
  2. Coverage across all 4 UI styles, dark/light themes, randomized & mirrored (`x -> 1000 - x`) layouts,
     distractor buttons, and explicit hard negatives (`missing_target` & `ambiguous_duplicate`)
  3. 100% real PNG pixel-bbox validity (exact 2px perimeter match, 1px exterior boundary match,
     rendered interior text glyph ink verification, `[0..1000]` <-> pixel IoU >= 0.985, click-in-bbox,
     and pixel-exact duplicate button visual identity)
  4. Zero train/val leakage, compatibility with `eval_grounding` & `train_lora`, and bit-exact determinism
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image

CORE_DIR = Path(__file__).resolve().parent
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from eval_grounding import compute_iou, is_click_in_bbox, parse_grounding_prediction
from generate_lora_dataset import (
    IMG_HEIGHT,
    IMG_WIDTH,
    SAMPLE_TYPES,
    THEMES,
    UI_STYLES,
    DatasetConfig,
    generate_dataset,
)
from screen_parser import BBox
from train_lora import GroundingDatasetBuilder

_POSITIVE_ASSISTANT_RE = re.compile(
    r"^<\|box_start\|>\((\d+),(\d+)\),\((\d+),(\d+)\)<\|box_end\|> click=\((\d+),(\d+)\)$"
)


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def verify_control_pixel_bbox(
    arr: np.ndarray,
    ctrl_meta: Dict[str, Any],
    workspace_bg_rgb: Sequence_RGB,
) -> Dict[str, Any]:
    """Verify exact pixel-level bounding-box fidelity on a rendered 1000x620 RGB PNG array."""
    px_box = ctrl_meta["pixel_bbox"]
    norm_box = ctrl_meta["bbox_norm1000"]
    x1, y1, x2, y2 = int(px_box[0]), int(px_box[1]), int(px_box[2]), int(px_box[3])

    if not (1 <= x1 < x2 <= IMG_WIDTH - 1 and 1 <= y1 < y2 <= IMG_HEIGHT - 1):
        return {"valid": False, "reason": f"Out-of-bounds pixel_bbox {px_box}"}
    if (x2 - x1) < 80 or (y2 - y1) < 32:
        return {"valid": False, "reason": f"Degenerate control size {px_box}"}

    expected_outline = np.array(ctrl_meta["outline_rgb"], dtype=np.int32)
    expected_fill = np.array(ctrl_meta["fill_rgb"], dtype=np.int32)
    expected_ws_bg = np.array(workspace_bg_rgb, dtype=np.int32)

    # 1) Exact perimeter pixels at [x1, y1, x2-1, y2-1] must match outline_rgb
    top_edge = arr[y1, x1:x2].astype(np.int32)
    bot_edge = arr[y2 - 1, x1:x2].astype(np.int32)
    left_edge = arr[y1:y2, x1].astype(np.int32)
    right_edge = arr[y1:y2, x2 - 1].astype(np.int32)

    outline_err = max(
        int(np.abs(top_edge - expected_outline).max()),
        int(np.abs(bot_edge - expected_outline).max()),
        int(np.abs(left_edge - expected_outline).max()),
        int(np.abs(right_edge - expected_outline).max()),
    )
    if outline_err != 0:
        return {"valid": False, "reason": f"Perimeter outline mismatch (max_err={outline_err})"}

    # 2) 1px exterior ring immediately outside [x1, y1, x2, y2] must equal clean workspace_bg_rgb
    ext_top = arr[y1 - 1, x1:x2].astype(np.int32)
    ext_bot = arr[y2, x1:x2].astype(np.int32)
    ext_left = arr[y1:y2, x1 - 1].astype(np.int32)
    ext_right = arr[y1:y2, x2].astype(np.int32)

    exterior_err = max(
        int(np.abs(ext_top - expected_ws_bg).max()),
        int(np.abs(ext_bot - expected_ws_bg).max()),
        int(np.abs(ext_left - expected_ws_bg).max()),
        int(np.abs(ext_right - expected_ws_bg).max()),
    )
    if exterior_err != 0:
        return {"valid": False, "reason": f"1px exterior ring leaked/shifted (max_err={exterior_err})"}

    # 3) Interior fill & visible rendered text glyph ink check
    interior = arr[y1 + 3 : y2 - 3, x1 + 3 : x2 - 3].astype(np.float32)
    fill_dist = np.linalg.norm(interior - expected_fill.astype(np.float32), axis=2)
    bg_match_ratio = float((fill_dist <= 2.0).mean())
    glyph_ink_pixels = int((fill_dist >= 80.0).sum())
    if bg_match_ratio < 0.45:
        return {"valid": False, "reason": f"Interior fill ratio too low ({bg_match_ratio:.3f})"}
    if glyph_ink_pixels < 25:
        return {"valid": False, "reason": f"Missing rendered text ink ({glyph_ink_pixels} px)"}

    # 4) Normalized [0..1000] <-> 1000x620 pixel coordinate consistency
    if len(norm_box) != 4 or not all(isinstance(v, int) and 0 <= v <= 1000 for v in norm_box):
        return {"valid": False, "reason": f"Invalid norm1000 box {norm_box}"}
    if not (norm_box[0] < norm_box[2] and norm_box[1] < norm_box[3]):
        return {"valid": False, "reason": f"Non-increasing norm1000 box {norm_box}"}

    reprojected = BBox.from_normalized(norm_box, IMG_WIDTH, IMG_HEIGHT, scale=1000.0)
    actual_box = BBox(float(x1), float(y1), float(x2), float(y2))
    proj_iou = compute_iou(reprojected, actual_box)
    if proj_iou < 0.985:
        return {"valid": False, "reason": f"Norm1000->pixel IoU too low ({proj_iou:.4f})"}

    return {
        "valid": True,
        "proj_iou": proj_iou,
        "glyph_ink_pixels": glyph_ink_pixels,
        "bg_match_ratio": bg_match_ratio,
    }


Sequence_RGB = List[int]


def validate_record_schema_and_pixels(rec: Dict[str, Any]) -> Dict[str, Any]:
    """Validate 100% of JSONL schema, Qwen2.5-VL messages, and PNG pixel-bbox accuracy for one record."""
    required_keys = {
        "sample_id",
        "split",
        "image_path",
        "image_relpath",
        "img_width",
        "img_height",
        "coord_space",
        "ui_style",
        "theme",
        "is_mirrored",
        "layout_variant",
        "sample_type",
        "decision",
        "abstain",
        "instruction",
        "target_label",
        "target_role",
        "bbox_norm1000",
        "gt_bbox",
        "click_norm1000",
        "pixel_bbox",
        "ambiguous_bboxes_norm1000",
        "ambiguous_pixel_bboxes",
        "workspace_pixel_bbox",
        "workspace_bg_rgb",
        "distractor_count",
        "all_controls",
        "messages",
    }
    missing = required_keys - set(rec.keys())
    if missing:
        raise AssertionError(f"{rec.get('sample_id')}: missing keys {sorted(missing)}")

    assert rec["img_width"] == IMG_WIDTH and rec["img_height"] == IMG_HEIGHT
    assert rec["coord_space"] == "norm1000"
    assert rec["ui_style"] in UI_STYLES
    assert rec["theme"] in THEMES
    assert rec["sample_type"] in SAMPLE_TYPES
    assert isinstance(rec["is_mirrored"], bool)
    assert rec["layout_variant"] == ("mirrored" if rec["is_mirrored"] else "randomized")
    assert rec["distractor_count"] >= 3
    assert rec["target_label"] in rec["instruction"]

    # Validate Qwen2.5-VL / VisionPsy2 multimodal messages structure
    msgs = rec["messages"]
    assert isinstance(msgs, list) and len(msgs) == 3
    assert [m["role"] for m in msgs] == ["system", "user", "assistant"]
    user_content = msgs[1]["content"]
    assert len(user_content) == 2
    assert user_content[0] == {"type": "image", "image": rec["image_path"]}
    assert user_content[1]["type"] == "text" and rec["instruction"] in user_content[1]["text"]
    assistant_text = msgs[2]["content"][0]["text"]

    # Load and verify real 1000x620 PNG image from disk
    img_path = Path(rec["image_path"])
    assert img_path.exists() and img_path.stat().st_size > 0, f"Missing PNG: {img_path}"
    with Image.open(img_path) as im:
        assert im.format == "PNG"
        assert im.mode == "RGB"
        assert im.size == (IMG_WIDTH, IMG_HEIGHT)
        arr = np.asarray(im)
    assert arr.shape == (IMG_HEIGHT, IMG_WIDTH, 3)

    # Verify pairwise non-overlap and pixel-bbox accuracy for EVERY rendered control on screen
    all_ctrls = rec["all_controls"]
    assert len(all_ctrls) >= rec["distractor_count"]
    ws_x1, ws_y1, ws_x2, ws_y2 = rec["workspace_pixel_bbox"]
    ctrl_boxes: List[BBox] = []
    min_proj_iou = 1.0

    for c_meta in all_ctrls:
        px = c_meta["pixel_bbox"]
        assert ws_x1 < px[0] < px[2] < ws_x2 and ws_y1 < px[1] < px[3] < ws_y2, (
            f"Control {c_meta['elem_id']} outside workspace {rec['workspace_pixel_bbox']}: {px}"
        )
        c_box = BBox(float(px[0]), float(px[1]), float(px[2]), float(px[3]))
        for prev in ctrl_boxes:
            assert compute_iou(c_box, prev) == 0.0, f"Overlapping controls in {rec['sample_id']}"
        ctrl_boxes.append(c_box)

        res = verify_control_pixel_bbox(arr, c_meta, rec["workspace_bg_rgb"])
        assert res["valid"], f"{rec['sample_id']} ({c_meta['elem_id']}): {res['reason']}"
        min_proj_iou = min(min_proj_iou, float(res["proj_iou"]))

    target_ctrls = [c for c in all_ctrls if c["is_target"]]

    if rec["sample_type"] == "positive":
        assert rec["abstain"] is False
        assert rec["decision"] == "ACT_CLICK_VERIFIED"
        assert len(target_ctrls) == 1
        assert target_ctrls[0]["label"] == rec["target_label"]
        assert rec["pixel_bbox"] == target_ctrls[0]["pixel_bbox"]
        assert rec["bbox_norm1000"] == target_ctrls[0]["bbox_norm1000"]
        assert rec["gt_bbox"] == rec["bbox_norm1000"]
        assert rec["ambiguous_bboxes_norm1000"] == []
        assert rec["ambiguous_pixel_bboxes"] == []

        m = _POSITIVE_ASSISTANT_RE.match(assistant_text)
        assert m is not None, f"Invalid positive assistant format: {assistant_text!r}"
        parsed_nums = [int(g) for g in m.groups()]
        assert parsed_nums[:4] == rec["bbox_norm1000"]
        assert parsed_nums[4:] == rec["click_norm1000"]

        # Round-trip through VisionPsy's eval_grounding parser into 1000x620 pixel space
        pred_box_px, pred_pt_px = parse_grounding_prediction(
            assistant_text, IMG_WIDTH, IMG_HEIGHT, coord_space="norm1000"
        )
        assert pred_box_px is not None and pred_pt_px is not None
        gt_px_box = BBox(*[float(v) for v in rec["pixel_bbox"]])
        rt_iou = compute_iou(pred_box_px, gt_px_box)
        assert rt_iou >= 0.985, f"Round-trip IoU too low: {rt_iou}"
        assert is_click_in_bbox(pred_pt_px, gt_px_box), (
            f"Projected click {pred_pt_px} missed pixel_bbox {rec['pixel_bbox']}"
        )

    elif rec["sample_type"] == "missing_target":
        assert rec["abstain"] is True
        assert rec["decision"] == "STOP_MISSING_TARGET"
        assert len(target_ctrls) == 0
        assert rec["bbox_norm1000"] is None
        assert rec["gt_bbox"] is None
        assert rec["click_norm1000"] is None
        assert rec["pixel_bbox"] is None
        assert all(c["label"] != rec["target_label"] for c in all_ctrls)
        assert assistant_text == "<|abstain|> reason=STOP_MISSING_TARGET"
        pred_box_px, pred_pt_px = parse_grounding_prediction(
            assistant_text, IMG_WIDTH, IMG_HEIGHT, coord_space="norm1000"
        )
        assert pred_box_px is None and pred_pt_px is None

    elif rec["sample_type"] == "ambiguous_duplicate":
        assert rec["abstain"] is True
        assert rec["decision"] == "STOP_AMBIGUOUS_DUPLICATE"
        assert len(target_ctrls) == 2
        assert rec["bbox_norm1000"] is None
        assert rec["gt_bbox"] is None
        assert rec["click_norm1000"] is None
        assert rec["pixel_bbox"] is None
        assert len(rec["ambiguous_bboxes_norm1000"]) == 2
        assert len(rec["ambiguous_pixel_bboxes"]) == 2
        assert assistant_text == "<|abstain|> reason=STOP_AMBIGUOUS_DUPLICATE duplicate_count=2"

        # Verify the two duplicate targets are disjoint AND pixel-identical on the PNG
        b0 = rec["ambiguous_pixel_bboxes"][0]
        b1 = rec["ambiguous_pixel_bboxes"][1]
        assert compute_iou(BBox(*map(float, b0)), BBox(*map(float, b1))) == 0.0
        patch0 = arr[b0[1] : b0[3], b0[0] : b0[2]]
        patch1 = arr[b1[1] : b1[3], b1[0] : b1[2]]
        assert patch0.shape == patch1.shape
        assert np.array_equal(patch0, patch1), "Ambiguous duplicate target patches must be pixel-identical"

        pred_box_px, pred_pt_px = parse_grounding_prediction(
            assistant_text, IMG_WIDTH, IMG_HEIGHT, coord_space="norm1000"
        )
        assert pred_box_px is None and pred_pt_px is None

    return {
        "sample_id": rec["sample_id"],
        "controls_verified": len(all_ctrls),
        "min_proj_iou": round(min_proj_iou, 5),
    }


def run_40_sample_verification() -> Dict[str, Any]:
    """Generate a 40-sample micro-dataset into a temp dir and run 100% schema & pixel checks."""
    with tempfile.TemporaryDirectory(prefix="visionpsy2_lora_micro40_") as tmp_dir, \
         tempfile.TemporaryDirectory(prefix="visionpsy2_lora_det_check_") as tmp_dir_2:
        cfg1 = DatasetConfig(
            output_dir=tmp_dir,
            total_samples=40,
            val_ratio=0.20,
            seed=42,
        )
        manifest1 = generate_dataset(cfg1)

        train_path = Path(manifest1["train_jsonl"])
        val_path = Path(manifest1["val_jsonl"])
        assert train_path.exists() and val_path.exists()

        train_rows = _load_jsonl(train_path)
        val_rows = _load_jsonl(val_path)
        all_rows = train_rows + val_rows

        assert len(train_rows) == 32, f"Expected 32 train samples, got {len(train_rows)}"
        assert len(val_rows) == 8, f"Expected 8 val samples, got {len(val_rows)}"
        assert len(all_rows) == 40

        # Zero train/val ID or image leakage
        train_ids = {r["sample_id"] for r in train_rows}
        val_ids = {r["sample_id"] for r in val_rows}
        assert len(train_ids) == 32 and len(val_ids) == 8 and not (train_ids & val_ids)

        train_imgs = {r["image_path"] for r in train_rows}
        val_imgs = {r["image_path"] for r in val_rows}
        assert len(train_imgs) == 32 and len(val_imgs) == 8 and not (train_imgs & val_imgs)

        # Verify diversity coverage across the 40-sample micro-dataset
        assert {r["ui_style"] for r in all_rows} == set(UI_STYLES)
        assert {r["theme"] for r in all_rows} == set(THEMES)
        assert {r["sample_type"] for r in all_rows} == set(SAMPLE_TYPES)
        assert {r["is_mirrored"] for r in all_rows} == {False, True}
        # Both splits must include positive + both hard-negative types
        assert {r["sample_type"] for r in train_rows} == set(SAMPLE_TYPES)
        assert {r["sample_type"] for r in val_rows} == set(SAMPLE_TYPES)

        # Validate 100% schema & pixel-bbox accuracy across all 40 samples
        total_controls_verified = 0
        min_iou_seen = 1.0
        for row in all_rows:
            v = validate_record_schema_and_pixels(row)
            total_controls_verified += int(v["controls_verified"])
            min_iou_seen = min(min_iou_seen, float(v["min_proj_iou"]))

        # Verify positive records load cleanly via train_lora.GroundingDatasetBuilder
        pos_only_path = Path(tmp_dir) / "positive_subset_check.jsonl"
        pos_rows = [r for r in all_rows if not r["abstain"]]
        with pos_only_path.open("w", encoding="utf-8") as fh:
            for r in pos_rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        loaded_samples = GroundingDatasetBuilder.load_jsonl(pos_only_path)
        assert len(loaded_samples) == len(pos_rows)

        # Verify bit-exact determinism with identical seed
        cfg2 = DatasetConfig(
            output_dir=tmp_dir_2,
            total_samples=40,
            val_ratio=0.20,
            seed=42,
        )
        generate_dataset(cfg2)
        all_rows_2 = _load_jsonl(Path(tmp_dir_2) / "train.jsonl") + _load_jsonl(Path(tmp_dir_2) / "val.jsonl")
        assert len(all_rows_2) == 40
        for r1, r2 in zip(all_rows, all_rows_2):
            assert r1["sample_id"] == r2["sample_id"]
            assert r1["instruction"] == r2["instruction"]
            assert r1["sample_type"] == r2["sample_type"]
            assert r1["bbox_norm1000"] == r2["bbox_norm1000"]
            assert r1["pixel_bbox"] == r2["pixel_bbox"]
            assert r1["ambiguous_pixel_bboxes"] == r2["ambiguous_pixel_bboxes"]
            with Image.open(r1["image_path"]) as im1, Image.open(r2["image_path"]) as im2:
                assert np.array_equal(np.asarray(im1), np.asarray(im2)), (
                    f"Non-deterministic PNG pixels on {r1['sample_id']}"
                )

        return {
            "status": "PASS",
            "total_samples_verified": len(all_rows),
            "train_samples": len(train_rows),
            "val_samples": len(val_rows),
            "schema_valid_rate": 1.0,
            "pixel_bbox_valid_rate": 1.0,
            "total_rendered_controls_verified": total_controls_verified,
            "min_norm1000_to_pixel_iou": round(min_iou_seen, 5),
            "deterministic_pixel_exact": True,
            "breakdown": manifest1["splits"]["overall"],
        }


class TestLoRADatasetGenerator(unittest.TestCase):
    """Unit test wrapper for deterministic 40-sample LoRA dataset verification."""

    def test_40_sample_micro_dataset_schema_and_pixel_validity(self) -> None:
        report = run_40_sample_verification()
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(report["total_samples_verified"], 40)
        self.assertEqual(report["train_samples"], 32)
        self.assertEqual(report["val_samples"], 8)
        self.assertEqual(report["schema_valid_rate"], 1.0)
        self.assertEqual(report["pixel_bbox_valid_rate"], 1.0)
        self.assertGreaterEqual(report["min_norm1000_to_pixel_iou"], 0.985)
        self.assertTrue(report["deterministic_pixel_exact"])

    def test_cli_entrypoint_generation(self) -> None:
        script_path = CORE_DIR / "generate_lora_dataset.py"
        with tempfile.TemporaryDirectory(prefix="visionpsy2_lora_cli_") as cli_tmp:
            proc = subprocess.run(
                [
                    sys.executable,
                    str(script_path),
                    "--output-dir",
                    cli_tmp,
                    "--num-samples",
                    "12",
                    "--val-ratio",
                    "0.25",
                    "--seed",
                    "7",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            manifest = json.loads(proc.stdout)
            self.assertEqual(manifest["total_samples"], 12)
            self.assertEqual(manifest["splits"]["train"]["count"], 9)
            self.assertEqual(manifest["splits"]["val"]["count"], 3)


def main() -> int:
    report = run_40_sample_verification()
    print("=" * 88)
    print(" VisionPsy2 Multi-Domain LoRA Synthetic Dataset — 40-Sample Verification Report")
    print("=" * 88)
    print(
        f"Status: {report['status']} | "
        f"Samples: {report['total_samples_verified']} (Train={report['train_samples']}, Val={report['val_samples']}) | "
        f"Schema Validity: {report['schema_valid_rate'] * 100:.1f}% | "
        f"Pixel-BBox Validity: {report['pixel_bbox_valid_rate'] * 100:.1f}%"
    )
    print(
        f"Controls Pixel-Verified: {report['total_rendered_controls_verified']} | "
        f"Min Norm1000->Pixel IoU: {report['min_norm1000_to_pixel_iou']:.5f} | "
        f"Deterministic Pixel-Exact: {report['deterministic_pixel_exact']}"
    )
    print("=" * 88)
    print(json.dumps(report, indent=2, ensure_ascii=False))

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestLoRADatasetGenerator)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
