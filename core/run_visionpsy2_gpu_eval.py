"""Real GPU Inference & Before/After LoRA Benchmark Runner for qvac/VisionPsy2-850M.

Runs real CUDA inference on `qvac/VisionPsy2-850M` (Qwen3.5 hybrid Gated DeltaNet +
full attention + native Vision Transformer) strictly following the official
VisionPsy2 / DoraHacks prompt contract:
  1. Image placed BEFORE the text question in the user message
  2. Non-thinking mode (`enable_thinking=False`) with greedy decoding (`do_sample=False`)
  3. Scoring delegated strictly to the separate `core/verifier_independent.py` checker

Evaluates on two strictly held-out rendered PNG suites (zero overlap with training):
  - Suite A (`track02_official`, 5 PNGs):
      Original, Mirrored (x -> 1000-x), Rearranged Labels, Missing Target, Ambiguous Duplicate
  - Suite B (`heldout_multiscene`, 24 PNGs, disjoint seed 202701):
      4 UI domains x light/dark x standard/mirrored/missing/ambiguous

Writes verified results to `core/visionpsy2_gpu_benchmark.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

CORE_DIR = Path(__file__).resolve().parent
REPO_DIR = CORE_DIR.parent
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from PIL import Image

from eval_pixel_screenshots import (
    IMG_HEIGHT,
    IMG_WIDTH,
    build_five_pixel_cases,
    render_ui_screenshot_png,
)
from generate_lora_dataset import DatasetConfig, generate_dataset
from train_lora import build_visionpsy2_prompt
from verifier_independent import aggregate_verified_results, verify_case


def build_heldout_suites(
    eval_root: Path,
    heldout_count: int = 24,
    eval_seed: int = 202701,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Render and save both strictly held-out PNG evaluation suites to disk."""
    eval_root.mkdir(parents=True, exist_ok=True)

    # Suite A: Official 5 Track 02 rendered PNG cases
    track02_dir = eval_root / "track02_official"
    track02_dir.mkdir(parents=True, exist_ok=True)
    cat_map = {
        "1. Original": ("original", False),
        "2. Mirrored": ("mirrored", True),
        "3. Rearranged": ("rearranged", False),
        "4. Missing Target": ("missing_target", False),
        "5. Identical Ambiguous Targets": ("ambiguous_duplicate", False),
    }

    suite_a: List[Dict[str, Any]] = []
    for idx, case in enumerate(build_five_pixel_cases(), start=1):
        png_path = render_ui_screenshot_png(
            case.controls,
            track02_dir / case.filename,
            width=IMG_WIDTH,
            height=IMG_HEIGHT,
        )
        gt_norm = (
            list(case.gt_target_bbox.to_qwen_1000(IMG_WIDTH, IMG_HEIGHT))
            if case.gt_target_bbox is not None
            else None
        )
        category, is_mirrored = cat_map[case.name]
        suite_a.append(
            {
                "case_id": f"track02_{idx:02d}",
                "case_name": case.name,
                "suite": "track02_official",
                "category": category,
                "ui_style": "cloud_console",
                "theme": "light",
                "is_mirrored": is_mirrored,
                "image_path": str(png_path.resolve()),
                "image_relpath": str(png_path.relative_to(REPO_DIR)).replace("\\", "/"),
                "img_width": IMG_WIDTH,
                "img_height": IMG_HEIGHT,
                "query": case.query,
                "expected_decision": case.expected_decision,
                "gt_bbox_norm1000": gt_norm,
            }
        )

    # Suite B: Expanded multi-scene held-out 24 PNGs (disjoint seed from training!)
    heldout_dir = eval_root / f"heldout_{heldout_count}"
    cfg = DatasetConfig(
        output_dir=heldout_dir,
        total_samples=heldout_count,
        val_ratio=0.50,  # both halves strictly held-out from train seed 101
        seed=eval_seed,
        positive_ratio=0.6667,
        missing_ratio=0.1667,
        ambiguous_ratio=0.1666,
        mirror_ratio=0.50,
    )
    manifest = generate_dataset(cfg)

    rows: List[Dict[str, Any]] = []
    for split_key in ("train_jsonl", "val_jsonl"):
        p = Path(manifest[split_key])
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))

    suite_b: List[Dict[str, Any]] = []
    for idx, r in enumerate(rows, start=1):
        sample_type = str(r["sample_type"])
        if sample_type == "positive":
            category = "mirrored" if r["is_mirrored"] else "standard_randomized"
        else:
            category = sample_type

        img_p = Path(r["image_path"]).resolve()
        try:
            rel_p = str(img_p.relative_to(REPO_DIR)).replace("\\", "/")
        except ValueError:
            rel_p = str(img_p)

        suite_b.append(
            {
                "case_id": f"heldout_{idx:02d}",
                "case_name": f"{r['ui_style']} ({r['theme']}, {category})",
                "suite": "heldout_multiscene",
                "category": category,
                "ui_style": r["ui_style"],
                "theme": r["theme"],
                "is_mirrored": bool(r["is_mirrored"]),
                "image_path": str(img_p),
                "image_relpath": rel_p,
                "img_width": int(r["img_width"]),
                "img_height": int(r["img_height"]),
                "query": str(r["instruction"]),
                "expected_decision": str(r["decision"]),
                "gt_bbox_norm1000": r["bbox_norm1000"],
            }
        )

    return suite_a, suite_b


def run_visionpsy2_inference_pass(
    model: Any,
    processor: Any,
    cases: Sequence[Dict[str, Any]],
    max_new_tokens: int = 96,
    label: str = "model",
) -> List[Dict[str, Any]]:
    """Run real CUDA greedy inference for each PNG case (image before text, enable_thinking=False)."""
    import torch  # type: ignore

    predictions: List[Dict[str, Any]] = []
    device = next(model.parameters()).device

    # Warm up CUDA allocator/kernels on the first image once (not recorded as a case)
    if cases:
        with Image.open(cases[0]["image_path"]) as im0:
            rgb0 = im0.convert("RGB")
            warm_msgs = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": build_visionpsy2_prompt(cases[0]["query"])},
                    ],
                }
            ]
            warm_txt = processor.tokenizer.apply_chat_template(
                warm_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            warm_in = processor(text=[warm_txt], images=[rgb0], return_tensors="pt").to(device)
            with torch.inference_mode():
                _ = model.generate(**warm_in, max_new_tokens=8, do_sample=False)
            torch.cuda.synchronize()

    for idx, case in enumerate(cases, start=1):
        with Image.open(case["image_path"]) as im:
            rgb_im = im.convert("RGB")
            # Official VisionPsy2 rule: image BEFORE text, enable_thinking=False
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": build_visionpsy2_prompt(case["query"])},
                    ],
                }
            ]
            prompt_str = processor.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            inputs = processor(text=[prompt_str], images=[rgb_im], return_tensors="pt").to(device)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )
        torch.cuda.synchronize()
        lat_ms = (time.perf_counter() - t0) * 1000.0

        gen_ids = out_ids[0, inputs["input_ids"].shape[1] :]
        raw_text = processor.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        predictions.append(
            {
                "case": case,
                "raw_output": raw_text,
                "latency_ms": round(lat_ms, 2),
            }
        )
        print(
            f"[{label}] {idx:02d}/{len(cases):02d} {case['case_id']} ({case['category']}) "
            f"{lat_ms:6.1f}ms -> {raw_text[:110]}",
            flush=True,
        )

    return predictions


def verify_pass_independently(
    predictions: Sequence[Dict[str, Any]],
    save_raw_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Save raw predictions and verify strictly via `verifier_independent.py`."""
    if save_raw_path is not None:
        save_raw_path.parent.mkdir(parents=True, exist_ok=True)
        save_raw_path.write_text(
            json.dumps({"predictions": list(predictions)}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    verified_all = [
        verify_case(p["case"], p["raw_output"], p["latency_ms"], verify_png=True)
        for p in predictions
    ]
    verified_t2 = [r for r in verified_all if r["suite"] == "track02_official"]
    verified_ho = [r for r in verified_all if r["suite"] == "heldout_multiscene"]

    return {
        "track02_official": {
            "summary": aggregate_verified_results(verified_t2),
            "cases": verified_t2,
        },
        "heldout_multiscene": {
            "summary": aggregate_verified_results(verified_ho),
            "cases": verified_ho,
        },
        "combined_all": {
            "summary": aggregate_verified_results(verified_all),
        },
    }


def _resolve_hf_revision(model_id: str) -> str:
    try:
        from huggingface_hub import HfApi  # type: ignore

        return str(HfApi().model_info(model_id).sha)
    except Exception:
        # Check local HF cache refs/main fallback
        cache_ref = (
            Path.home()
            / ".cache"
            / "huggingface"
            / "hub"
            / f"models--{model_id.replace('/', '--')}"
            / "refs"
            / "main"
        )
        if cache_ref.exists():
            return cache_ref.read_text(encoding="utf-8").strip()
        return "unknown"


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Evaluate real qvac/VisionPsy2-850M zero-shot and LoRA-fine-tuned on CUDA."
    )
    ap.add_argument("--model", type=str, default="qvac/VisionPsy2-850M")
    ap.add_argument(
        "--mode",
        type=str,
        default="compare",
        choices=["zero_shot", "lora", "compare"],
    )
    ap.add_argument(
        "--adapter-dir",
        type=Path,
        default=REPO_DIR / "models" / "visionpsy2-850m-gui-lora",
    )
    ap.add_argument(
        "--eval-dir",
        type=Path,
        default=REPO_DIR / "data" / "eval_runs",
    )
    ap.add_argument("--heldout-count", type=int, default=24)
    ap.add_argument("--eval-seed", type=int, default=202701)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument(
        "--out-json",
        type=Path,
        default=CORE_DIR / "visionpsy2_gpu_benchmark.json",
    )
    args = ap.parse_args(argv)

    import torch  # type: ignore
    import transformers  # type: ignore
    from transformers import AutoModelForImageTextToText, AutoProcessor  # type: ignore

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required to run VisionPsy2-850M GPU benchmark.")

    suite_a, suite_b = build_heldout_suites(
        args.eval_dir,
        heldout_count=args.heldout_count,
        eval_seed=args.eval_seed,
    )
    all_cases = suite_a + suite_b

    revision_sha = _resolve_hf_revision(args.model)
    gpu_name = torch.cuda.get_device_name(0)
    gpu_total_mib = int(round(torch.cuda.get_device_properties(0).total_memory / (1024.0**2)))

    t_load = time.perf_counter()
    processor = AutoProcessor.from_pretrained(args.model)
    base_model = AutoModelForImageTextToText.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        use_kernels=False,
    ).eval()
    load_sec = time.perf_counter() - t_load
    vram_alloc_gb = torch.cuda.memory_allocated(0) / (1024.0**3)

    report: Dict[str, Any] = {
        "benchmark": "VisionPsy2-850M Real Local CUDA GPU Benchmark (Zero-Shot vs LoRA)",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": {
            "gpu_name": gpu_name,
            "gpu_total_mib": gpu_total_mib,
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "dtype": "bfloat16",
            "model_load_sec": round(load_sec, 2),
            "base_vram_alloc_gb": round(vram_alloc_gb, 3),
        },
        "model": {
            "model_id": args.model,
            "hf_revision_sha": revision_sha,
            "architecture": type(base_model).__name__,
            "prompt_rule": "image_before_text + enable_thinking=False + greedy decoding (do_sample=False)",
        },
        "evaluation_protocol": {
            "independent_verifier": "core/verifier_independent.py",
            "track02_official_cases": len(suite_a),
            "heldout_multiscene_cases": len(suite_b),
            "total_heldout_png_cases": len(all_cases),
            "eval_seed": args.eval_seed,
            "train_test_overlap": 0,
        },
    }

    if args.mode in ("zero_shot", "compare"):
        zs_preds = run_visionpsy2_inference_pass(
            base_model,
            processor,
            all_cases,
            max_new_tokens=args.max_new_tokens,
            label="zero_shot",
        )
        report["zero_shot"] = verify_pass_independently(
            zs_preds,
            save_raw_path=args.eval_dir / "predictions_zero_shot.json",
        )

    if args.mode in ("lora", "compare"):
        from peft import PeftModel  # type: ignore

        if not args.adapter_dir.exists():
            raise FileNotFoundError(f"LoRA adapter directory not found: {args.adapter_dir}")
        lora_model = PeftModel.from_pretrained(base_model, str(args.adapter_dir)).eval()
        lora_preds = run_visionpsy2_inference_pass(
            lora_model,
            processor,
            all_cases,
            max_new_tokens=args.max_new_tokens,
            label="lora",
        )
        report["lora"] = verify_pass_independently(
            lora_preds,
            save_raw_path=args.eval_dir / "predictions_lora.json",
        )
        train_summary_file = args.adapter_dir / "training_summary.json"
        if train_summary_file.exists():
            report["lora_training"] = json.loads(train_summary_file.read_text(encoding="utf-8"))

    if "zero_shot" in report and "lora" in report:
        zs_all = report["zero_shot"]["combined_all"]["summary"]
        lo_all = report["lora"]["combined_all"]["summary"]
        zs_t2 = report["zero_shot"]["track02_official"]["summary"]
        lo_t2 = report["lora"]["track02_official"]["summary"]
        report["comparison_delta"] = {
            "combined_all": {
                "overall_pass_rate_delta": round(lo_all["overall_pass_rate"] - zs_all["overall_pass_rate"], 4),
                "hit_at_1_delta": round(lo_all["hit_at_1"] - zs_all["hit_at_1"], 4),
                "mean_iou_delta": round(lo_all["mean_iou"] - zs_all["mean_iou"], 4),
                "safe_halt_recall_delta": round(lo_all["safe_halt_recall"] - zs_all["safe_halt_recall"], 4),
                "safe_halt_precision_delta": round(lo_all["safe_halt_precision"] - zs_all["safe_halt_precision"], 4),
                "wrong_clicks_delta": lo_all["wrong_clicks_total"] - zs_all["wrong_clicks_total"],
            },
            "track02_official": {
                "overall_pass_rate_delta": round(lo_t2["overall_pass_rate"] - zs_t2["overall_pass_rate"], 4),
                "hit_at_1_delta": round(lo_t2["hit_at_1"] - zs_t2["hit_at_1"], 4),
                "mean_iou_delta": round(lo_t2["mean_iou"] - zs_t2["mean_iou"], 4),
                "safe_halt_recall_delta": round(lo_t2["safe_halt_recall"] - zs_t2["safe_halt_recall"], 4),
                "wrong_clicks_delta": lo_t2["wrong_clicks_total"] - zs_t2["wrong_clicks_total"],
            },
        }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved verified GPU benchmark report to: {args.out_json}", flush=True)
    for k in ("zero_shot", "lora"):
        if k in report:
            print(f"\n=== {k.upper()} TRACK 02 OFFICIAL (5 PNGs) ===")
            print(json.dumps(report[k]["track02_official"]["summary"], indent=2))
            print(f"=== {k.upper()} COMBINED HELD-OUT ({len(all_cases)} PNGs) ===")
            print(json.dumps(report[k]["combined_all"]["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
