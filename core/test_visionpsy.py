"""Comprehensive Verification Suite for VisionPsy Agent Core.

Verifies:
1. Zero syntax errors across all core Python modules
2. Multi-scale screenshot grid/ROI parsing, OCR/UI fusion, and Set-of-Mark rendering
3. Bounding-box grounding (heuristic + Qwen2.5-VL coordinate parsing)
4. IoU, GIoU, click-in-bbox scoring, and benchmark report generation
5. Closed-loop Observe -> Ground -> Plan -> Verify execution with visual diff & retries
6. Safety confirmation gates (allow, confirm-allow, confirm-deny, hard-deny, dry-run)
7. RTX 5060 Ti 16GB QLoRA/LoRA config, VRAM estimation, and Qwen2.5-VL dataset pipeline
"""

from __future__ import annotations

import ast
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image

# Ensure core directory is importable when executed directly via `python test_visionpsy.py`
CORE_DIR = Path(__file__).resolve().parent
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from agent_loop import (
    ActionType,
    GroundedTarget,
    HeuristicVisionGrounder,
    PlannedAction,
    RiskLevel,
    RuleBasedPlanner,
    SafetyDecision,
    SafetyGate,
    SafetyPolicy,
    VisionPsyAgent,
    VisualDiffVerifier,
)
from eval_grounding import (
    GroundingEvalSample,
    GroundingEvaluator,
    compute_giou,
    compute_iou,
    is_click_in_bbox,
    load_eval_jsonl,
    normalized_center_distance,
    parse_grounding_prediction,
)
from screen_parser import (
    BBox,
    MultiScaleGridPlanner,
    ScreenParser,
    UIElement,
    create_synthetic_ui_screenshot,
)
from train_lora import (
    GroundingDatasetBuilder,
    RTX5060TiQLoRAConfig,
    estimate_vram_budget,
    main as train_lora_main,
    run_training,
)


class SimulatedDesktopEnvironment:
    """Interactive synthetic GUI environment for closed-loop agent tests."""

    def __init__(self, fail_first_click: bool = False) -> None:
        self.status_text = "Ready"
        self.active_button: Optional[str] = None
        self.fail_first_click = fail_first_click
        self.click_attempts = 0
        self.action_log: List[PlannedAction] = []
        self._img, self.gt_elements = create_synthetic_ui_screenshot(
            status_text=self.status_text,
            active_button=self.active_button,
        )

    def _refresh(self) -> None:
        self._img, self.gt_elements = create_synthetic_ui_screenshot(
            status_text=self.status_text,
            active_button=self.active_button,
        )

    def capture(self) -> Image.Image:
        return self._img.copy()

    def execute(self, action: PlannedAction) -> bool:
        self.action_log.append(action)
        if action.action_type == ActionType.CLICK and action.target is not None:
            self.click_attempts += 1
            if self.fail_first_click and self.click_attempts == 1:
                # Simulate missed/dropped click: screen does not change
                return True
            cx, cy = action.target.click_point
            for elem in self.gt_elements:
                if elem.bbox.contains_point(cx, cy):
                    if elem.text == "Save Report":
                        self.status_text = "Report Saved"
                        self.active_button = "Save Report"
                    elif elem.text == "Export CSV":
                        self.status_text = "CSV Exported"
                        self.active_button = "Export CSV"
                    elif elem.text == "Delete All Data":
                        self.status_text = "All Data Deleted"
                        self.active_button = "Delete All Data"
                    elif elem.text == "Confirm Payment":
                        self.status_text = "Payment Confirmed"
                        self.active_button = "Confirm Payment"
                    elif elem.text == "Search":
                        self.status_text = "Search Complete"
                        self.active_button = "Search"
                    self._refresh()
                    return True
            return False

        if action.action_type == ActionType.TYPE and action.text:
            self.status_text = f"Typed: {action.text}"
            self._refresh()
            return True

        return True


class TestSyntaxAndPackageIntegrity(unittest.TestCase):
    def test_all_core_python_files_parse_cleanly(self) -> None:
        expected = [
            "__init__.py",
            "screen_parser.py",
            "agent_loop.py",
            "train_lora.py",
            "eval_grounding.py",
            "eval_track02_layouts.py",
            "eval_pixel_screenshots.py",
            "test_visionpsy.py",
        ]
        for fname in expected:
            fpath = CORE_DIR / fname
            self.assertTrue(fpath.exists(), f"Missing required file: {fname}")
            source = fpath.read_text(encoding="utf-8")
            ast.parse(source, filename=str(fpath))


class TestScreenParser(unittest.TestCase):
    def test_bbox_geometry_and_qwen_normalization(self) -> None:
        box = BBox(100, 50, 300, 150)
        self.assertEqual(box.width, 200.0)
        self.assertEqual(box.height, 100.0)
        self.assertEqual(box.area, 20000.0)
        self.assertEqual(box.center, (200.0, 100.0))
        self.assertTrue(box.contains_point(200.0, 100.0))
        self.assertFalse(box.contains_point(50.0, 100.0))

        qwen_box = box.to_qwen_1000(1000, 500)
        self.assertEqual(qwen_box, (100, 100, 300, 300))
        restored = BBox.from_normalized(qwen_box, 1000, 500, scale=1000.0)
        self.assertAlmostEqual(restored.iou(box), 1.0, places=5)

        # Inverted coordinates should swap cleanly without collapsing to zero width/height
        inverted = BBox(300, 150, 100, 50)
        self.assertEqual(inverted, box)

    def test_multiscale_grid_and_roi_tiling(self) -> None:
        planner = MultiScaleGridPlanner(grid_rows=4, grid_cols=4, tile_rows=2, tile_cols=2)
        grid = planner.build_grid(800, 500)
        self.assertEqual(len(grid), 16)
        self.assertEqual(grid[0].label, "A1")
        self.assertEqual(grid[-1].label, "D4")
        self.assertEqual(planner.cell_for_point(10, 10, grid), "A1")
        self.assertEqual(planner.cell_for_point(790, 490, grid), "D4")

        focus = [BBox(40, 170, 200, 218)]
        rois = planner.build_multiscale_rois(800, 500, focus_regions=focus)
        # 1 global + 4 tiles + 1 focus
        self.assertEqual(len(rois), 6)
        self.assertEqual(rois[0].scale_level, 0)
        self.assertEqual(rois[-1].scale_level, 2)

    def test_parse_synthetic_ui_with_ocr_fusion_and_som_render(self) -> None:
        img, gt_elements = create_synthetic_ui_screenshot()

        # Inject a deterministic mock OCR callable for fast, reproducible unit testing
        def mock_ocr(crop_np: np.ndarray) -> List[Tuple[BBox, str, float]]:
            h, w = crop_np.shape[:2]
            if w == 800 and h == 500:
                return [
                    (BBox(52, 184, 155, 204), "Save Report", 0.96),
                    (BBox(422, 184, 560, 204), "Delete All Data", 0.95),
                    (BBox(662, 20, 745, 36), "Settings", 0.94),
                ]
            return []

        parser = ScreenParser(
            enable_ocr=True,
            enable_multiscale_tiles=True,
            ocr_callable=mock_ocr,
        )
        parsed = parser.parse(img)
        self.assertEqual(parsed.width, 800)
        self.assertEqual(parsed.height, 500)
        self.assertGreaterEqual(len(parsed.elements), 5)

        # Verify OCR text fused onto enclosing button box with high IoU against GT
        save_matches = parsed.find_by_text("Save Report")
        self.assertTrue(len(save_matches) >= 1)
        gt_save = next(e for e in gt_elements if e.text == "Save Report")
        best_iou = max(compute_iou(m.bbox, gt_save.bbox) for m in save_matches)
        self.assertGreater(best_iou, 0.70, f"Expected fused Save Report box IoU > 0.70, got {best_iou:.3f}")

        # Verify Set-of-Mark rendering and structured context export
        som_img = parser.render_som_overlay(img, parsed, draw_grid=True, draw_labels=True)
        self.assertEqual(som_img.size, (800, 500))
        prompt_ctx = parsed.to_prompt_context()
        self.assertIn("Save Report", prompt_ctx)
        self.assertIn("Screen: 800x500", prompt_ctx)
        payload = parsed.to_dict()
        self.assertEqual(len(payload["grid_cells"]), 16)


class TestEvalGrounding(unittest.TestCase):
    def test_iou_giou_and_click_in_bbox_metrics(self) -> None:
        gt = BBox(100, 100, 200, 200)  # area = 10,000
        exact = BBox(100, 100, 200, 200)
        half_shift = BBox(150, 100, 250, 200)  # inter = 5,000; union = 15,000 -> IoU = 1/3
        disjoint = BBox(300, 300, 400, 400)

        self.assertAlmostEqual(compute_iou(exact, gt), 1.0, places=6)
        self.assertAlmostEqual(compute_iou(half_shift, gt), 1.0 / 3.0, places=6)
        self.assertAlmostEqual(compute_iou(disjoint, gt), 0.0, places=6)

        self.assertAlmostEqual(compute_giou(exact, gt), 1.0, places=6)
        self.assertLess(compute_giou(disjoint, gt), 0.0)

        self.assertTrue(is_click_in_bbox((150, 150), gt))
        self.assertTrue(is_click_in_bbox((100, 100), gt))
        self.assertFalse(is_click_in_bbox((95, 150), gt))
        self.assertTrue(is_click_in_bbox((95, 150), gt, margin=6.0))
        self.assertAlmostEqual(normalized_center_distance((150, 150), gt, 800, 500), 0.0, places=6)

    def test_parse_qwen_and_json_grounding_outputs(self) -> None:
        qwen_str = "<|box_start|>(100,200),(300,400)<|box_end|> click=(200,300)"
        box, click = parse_grounding_prediction(qwen_str, 1000, 500, coord_space="norm1000")
        self.assertIsNotNone(box)
        self.assertIsNotNone(click)
        assert box is not None and click is not None
        self.assertEqual(box.as_int_tuple(), (100, 100, 300, 200))
        self.assertEqual((int(click[0]), int(click[1])), (200, 150))

        json_str = 'Here is the target: {"bbox": [0.1, 0.2, 0.3, 0.4], "coord_space": "norm1"}'
        jbox, jclick = parse_grounding_prediction(json_str, 1000, 500, coord_space="norm1000")
        assert jbox is not None and jclick is not None
        self.assertEqual(jbox.as_int_tuple(), (100, 100, 300, 200))
        self.assertEqual((int(jclick[0]), int(jclick[1])), (200, 150))

    def test_benchmark_evaluator_and_jsonl_roundtrip(self) -> None:
        samples = [
            GroundingEvalSample("s1", "Click Save", BBox(40, 170, 200, 218), 800, 500, "desktop", "button"),
            GroundingEvalSample("s2", "Click Export", BBox(225, 170, 385, 218), 800, 500, "desktop", "button"),
            GroundingEvalSample("s3", "Click Settings", BBox(650, 12, 765, 44), 800, 500, "web", "icon"),
            GroundingEvalSample("s4", "Click Search", BBox(440, 82, 560, 124), 800, 500, "web", "button"),
        ]
        preds = {
            "s1": "<|box_start|>(50,340),(250,436)<|box_end|>",       # exact match in norm1000
            "s2": "<|box_start|>(290,340),(470,436)<|box_end|>",      # high overlap, click inside
            "s3": "<|box_start|>(812,24),(956,88)<|box_end|>",        # exact match
            "s4": "<|box_start|>(10,10),(60,50)<|box_end|>",          # miss
        }

        evaluator = GroundingEvaluator()
        report = evaluator.evaluate_dataset(
            samples,
            predictor=lambda s: preds[s.sample_id],
            benchmark_name="unit_test_bench",
            coord_space="norm1000",
        )
        self.assertEqual(report.overall.count, 4)
        self.assertAlmostEqual(report.overall.click_accuracy, 0.75, places=4)
        self.assertAlmostEqual(report.overall.iou_at_50, 0.75, places=4)
        self.assertGreater(report.overall.mean_iou, 0.65)
        self.assertIn("desktop", report.by_category)
        self.assertIn("web", report.by_category)
        self.assertIn("Click-in-BBox Acc", report.to_markdown())

        # Verify JSONL loader
        with tempfile.TemporaryDirectory() as tmpdir:
            jsonl_file = Path(tmpdir) / "eval.jsonl"
            lines = [
                json.dumps(
                    {
                        "sample_id": s.sample_id,
                        "instruction": s.instruction,
                        "gt_bbox": s.gt_bbox.as_list(),
                        "img_width": s.img_width,
                        "img_height": s.img_height,
                        "category": s.category,
                        "prediction": preds[s.sample_id],
                    }
                )
                for s in samples
            ]
            jsonl_file.write_text("\n".join(lines), encoding="utf-8")
            loaded_samples, loaded_preds = load_eval_jsonl(jsonl_file)
            self.assertEqual(len(loaded_samples), 4)
            self.assertEqual(len(loaded_preds), 4)


class TestAgentLoopAndSafetyGates(unittest.TestCase):
    def test_safety_gate_risk_levels_and_callbacks(self) -> None:
        safe_action = PlannedAction(
            action_type=ActionType.CLICK,
            target=GroundedTarget(
                query="Save Report",
                bbox=BBox(40, 170, 200, 218),
                click_point=(120, 194),
                confidence=0.95,
                element_text="Save Report",
            ),
        )
        delete_action = PlannedAction(
            action_type=ActionType.CLICK,
            target=GroundedTarget(
                query="Delete All Data",
                bbox=BBox(410, 170, 595, 218),
                click_point=(502, 194),
                confidence=0.95,
                element_text="Delete All Data",
            ),
        )
        pay_action = PlannedAction(
            action_type=ActionType.CLICK,
            target=GroundedTarget(
                query="Confirm Payment",
                bbox=BBox(40, 250, 230, 298),
                click_point=(135, 274),
                confidence=0.95,
                element_text="Confirm Payment",
            ),
        )
        critical_cmd = PlannedAction(
            action_type=ActionType.TYPE,
            text="rm -rf /important_data",
            rationale="Clear workspace",
        )
        dangerous_hotkey = PlannedAction(
            action_type=ActionType.HOTKEY,
            keys=["Alt", "F4"],
            rationale="Close active window",
        )

        # Default gate (no confirm callback -> require confirmation defaults to deny)
        gate_default = SafetyGate()
        self.assertTrue(gate_default.assess(safe_action).approved)

        res_del = gate_default.assess(delete_action)
        self.assertEqual(res_del.risk_level, RiskLevel.HIGH)
        self.assertEqual(res_del.decision, SafetyDecision.REQUIRE_CONFIRMATION)
        self.assertFalse(res_del.approved)

        res_pay = gate_default.assess(pay_action)
        self.assertEqual(res_pay.risk_level, RiskLevel.HIGH)
        self.assertFalse(res_pay.approved)

        res_hk = gate_default.assess(dangerous_hotkey)
        self.assertEqual(res_hk.risk_level, RiskLevel.HIGH)
        self.assertFalse(res_hk.approved)

        res_crit = gate_default.assess(critical_cmd)
        self.assertEqual(res_crit.risk_level, RiskLevel.CRITICAL)
        self.assertEqual(res_crit.decision, SafetyDecision.DENY)
        self.assertFalse(res_crit.approved)

        # Gate with explicit user approval callback grants HIGH risk, still hard-denies CRITICAL
        approvals_seen: List[str] = []

        def approve_cb(action: PlannedAction, assessment) -> bool:
            approvals_seen.append(action.summary())
            return True

        gate_confirm = SafetyGate(confirm_callback=approve_cb)
        res_del_approved = gate_confirm.assess(delete_action)
        self.assertTrue(res_del_approved.approved)
        self.assertTrue(res_del_approved.confirmation_granted)
        self.assertEqual(len(approvals_seen), 1)

        # CRITICAL remains hard-denied even with an approving callback
        self.assertFalse(gate_confirm.assess(critical_cmd).approved)

        # Dry-run blocks even safe actions
        gate_dry = SafetyGate(policy=SafetyPolicy(dry_run=True))
        self.assertFalse(gate_dry.assess(safe_action).approved)
        self.assertGreaterEqual(len(gate_default.audit_log), 5)

    def test_closed_loop_agent_execution_and_retry_recovery(self) -> None:
        env = SimulatedDesktopEnvironment(fail_first_click=True)
        parser = ScreenParser(enable_ocr=False, enable_multiscale_tiles=False)
        grounder = HeuristicVisionGrounder()
        planner = RuleBasedPlanner(
            goal_steps=[
                {
                    "action_type": "click",
                    "target": "Save Report",
                    "expected_text": "Report Saved",
                    "rationale": "Click Save Report button",
                },
                {
                    "action_type": "click",
                    "target": "Export CSV",
                    "expected_text": "CSV Exported",
                    "rationale": "Click Export CSV button",
                },
            ]
        )
        agent = VisionPsyAgent(
            environment=env,
            parser=parser,
            grounder=grounder,
            planner=planner,
            verifier=VisualDiffVerifier(),
            safety_gate=SafetyGate(),
            max_steps=6,
        )
        result = agent.run(
            goal="Save report and export CSV",
            extra_elements_fn=lambda: env.gt_elements,
        )
        self.assertTrue(result.completed, f"Agent failed: {result.termination_reason}")
        self.assertEqual(env.status_text, "CSV Exported")
        # Step 1 failed verification (simulated dropped click), Step 2 retried & passed,
        # Step 3 clicked Export CSV & passed, Step 4 terminated cleanly.
        self.assertFalse(result.steps[0].verification.passed)  # type: ignore[union-attr]
        self.assertTrue(result.steps[1].verification.passed)   # type: ignore[union-attr]
        self.assertTrue(result.steps[2].verification.passed)   # type: ignore[union-attr]
        self.assertEqual(result.steps[-1].action.action_type, ActionType.TERMINATE)

    def test_closed_loop_agent_blocks_unconfirmed_destructive_action(self) -> None:
        env = SimulatedDesktopEnvironment()
        parser = ScreenParser(enable_ocr=False, enable_multiscale_tiles=False)
        planner = RuleBasedPlanner(
            goal_steps=[
                {
                    "action_type": "click",
                    "target": "Delete All Data",
                    "expected_text": "All Data Deleted",
                    "rationale": "Delete all records",
                }
            ]
        )
        # Deny confirmation
        agent_blocked = VisionPsyAgent(
            environment=env,
            parser=parser,
            planner=planner,
            safety_gate=SafetyGate(confirm_callback=lambda a, s: False),
        )
        res_blocked = agent_blocked.run(
            goal="Delete all data",
            extra_elements_fn=lambda: env.gt_elements,
        )
        self.assertFalse(res_blocked.completed)
        self.assertIn("blocked_by_safety_gate", res_blocked.termination_reason)
        self.assertEqual(env.status_text, "Ready")
        self.assertEqual(len(env.action_log), 0)

        # Grant confirmation -> action executes and verifies
        agent_allowed = VisionPsyAgent(
            environment=env,
            parser=parser,
            planner=planner,
            safety_gate=SafetyGate(confirm_callback=lambda a, s: True),
        )
        res_allowed = agent_allowed.run(
            goal="Delete all data",
            extra_elements_fn=lambda: env.gt_elements,
        )
        self.assertTrue(res_allowed.completed)
        self.assertEqual(env.status_text, "All Data Deleted")

    def test_vlm_grounder_box_parsing(self) -> None:
        img, gt_elements = create_synthetic_ui_screenshot()
        parser = ScreenParser(enable_ocr=False, enable_multiscale_tiles=False)
        parsed = parser.parse(img, extra_elements=gt_elements)
        gt_save = next(e for e in gt_elements if e.text == "Save Report")
        qx1, qy1, qx2, qy2 = gt_save.bbox.to_qwen_1000(800, 500)

        grounder = HeuristicVisionGrounder(
            vlm_fn=lambda _im, _prompt: f"<|box_start|>({qx1},{qy1}),({qx2},{qy2})<|box_end|>",
            vlm_coord_space="norm1000",
        )
        target = grounder.ground("Save Report", img, parsed)
        self.assertIsNotNone(target)
        assert target is not None
        self.assertEqual(target.source, "vlm")
        self.assertGreater(compute_iou(target.bbox, gt_save.bbox), 0.95)
        self.assertTrue(is_click_in_bbox(target.click_point, gt_save.bbox))


class TestTrainLoraConfigAndDataset(unittest.TestCase):
    def test_rtx_5060_ti_qlora_config_and_vram_budget(self) -> None:
        cfg_3b = RTX5060TiQLoRAConfig(
            model_name_or_path="Qwen/Qwen2.5-VL-3B-Instruct",
            mode="qlora",
        )
        self.assertTrue(cfg_3b.load_in_4bit)
        self.assertTrue(cfg_3b.gradient_checkpointing)
        self.assertFalse(cfg_3b.gradient_checkpointing_use_reentrant)
        self.assertEqual(cfg_3b.bnb_4bit_quant_type, "nf4")
        self.assertEqual(cfg_3b.optim, "paged_adamw_8bit")

        est_3b = estimate_vram_budget(cfg_3b)
        self.assertTrue(est_3b.fits_in_vram)
        self.assertLess(est_3b.total_estimated_gb, 12.0)

        cfg_7b_qlora = RTX5060TiQLoRAConfig(
            model_name_or_path="Qwen/Qwen2.5-VL-7B-Instruct",
            mode="qlora",
        )
        est_7b_qlora = estimate_vram_budget(cfg_7b_qlora)
        self.assertTrue(est_7b_qlora.fits_in_vram)

        cfg_7b_bf16 = RTX5060TiQLoRAConfig(
            model_name_or_path="Qwen/Qwen2.5-VL-7B-Instruct",
            mode="lora",
        )
        est_7b_bf16 = estimate_vram_budget(cfg_7b_bf16)
        self.assertFalse(est_7b_bf16.fits_in_vram)
        self.assertTrue(any("qlora" in r.lower() for r in est_7b_bf16.recommendations))

    def test_synthetic_dataset_qwen_formatting_and_dry_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = Path(tmpdir) / "syn_data"
            jsonl_path = GroundingDatasetBuilder.generate_synthetic_dataset(data_dir, num_screens=2)
            self.assertTrue(jsonl_path.exists())

            samples = GroundingDatasetBuilder.load_jsonl(jsonl_path)
            self.assertGreaterEqual(len(samples), 14)

            records = GroundingDatasetBuilder.to_qwen_records(samples)
            first_msg = records[0]["messages"]
            self.assertEqual(first_msg[0]["role"], "system")
            self.assertEqual(first_msg[1]["role"], "user")
            self.assertEqual(first_msg[2]["role"], "assistant")
            assistant_text = first_msg[2]["content"][0]["text"]
            self.assertIn("<|box_start|>", assistant_text)
            self.assertIn("<|box_end|>", assistant_text)

            # Verify round-trip parsing of the formatted target string matches GT bbox
            parsed_box, parsed_click = parse_grounding_prediction(
                assistant_text,
                samples[0].img_width,
                samples[0].img_height,
                coord_space="norm1000",
            )
            assert parsed_box is not None and parsed_click is not None
            self.assertGreater(compute_iou(parsed_box, samples[0].bbox), 0.96)
            self.assertTrue(is_click_in_bbox(parsed_click, samples[0].bbox))

            # Dry-run execution via function and CLI
            cfg = RTX5060TiQLoRAConfig(dataset_path=str(jsonl_path))
            summary = run_training(cfg, dry_run=True)
            self.assertTrue(summary["dry_run"])
            self.assertEqual(summary["sample_count"], len(samples))
            self.assertIn("preview_qwen_record", summary)

            exit_code = train_lora_main(
                ["--dataset", str(jsonl_path), "--mode", "qlora", "--dry-run"]
            )
            self.assertEqual(exit_code, 0)


if __name__ == "__main__":
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromModule(sys.modules[__name__])
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    raise SystemExit(0 if result.wasSuccessful() else 1)
