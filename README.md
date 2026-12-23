# VisionPsy Agent — Closed-Loop Visual GUI Grounding Powered by `qvac/VisionPsy2-850M`

> **Hackathon**: [VisionPsy Hackathon: Build Agents That See](https://dorahacks.io/hackathon/visionpsy) (Track 02: Computer Use)  
> **Official Backbone**: [`qvac/VisionPsy2-850M`](https://huggingface.co/qvac/VisionPsy2-850M) (`Qwen3_5ForConditionalGeneration`, hybrid Gated DeltaNet + full attention + native Vision Transformer, Apache 2.0)  
> **Live Interactive Browser Sandbox**: https://liaojunkainiuboyi.github.io/visionpsy-agent/  
> **Reproducible Real-GPU Evaluation Report**: [`RESULTS.md`](./RESULTS.md) & [`core/visionpsy2_gpu_benchmark.json`](./core/visionpsy2_gpu_benchmark.json)

## Why VisionPsy Agent?

Vision-driven computer-use agents fail in production for three concrete reasons: brittle DOM selectors break on desktop/canvas UIs, blind pixel clicks silently drift when layouts mirror or rearrange, and missing or ambiguous duplicate buttons trigger destructive wrong clicks.

**VisionPsy Agent** combines **real local CUDA inference & BF16 LoRA fine-tuning of `qvac/VisionPsy2-850M`** with a strict, auditable **Observe -> Ground -> Act -> Verify (OGAV)** closed loop in normalized `[0..1000]` coordinate space, explicit **stop-before-clicking safety gates** (`STOP_MISSING_TARGET` / `STOP_AMBIGUOUS_DUPLICATE`), and a strictly separated independent verification harness (`core/verifier_independent.py`).

## Verified Real Local GPU Results (`qvac/VisionPsy2-850M` on RTX 5060 Ti)

All GPU evaluations follow the official VisionPsy2 prompt specification (**image before text**, `enable_thinking=False`, greedy `do_sample=False`), use zero train/test overlap, and are verified independently by [`core/verifier_independent.py`](./core/verifier_independent.py).

| Benchmark Suite | Metric | Zero-Shot `qvac/VisionPsy2-850M` | LoRA `qvac/VisionPsy2-850M` (`r=16, α=32`) | Real Delta |
| :--- | :--- | :---: | :---: | :---: |
| **Official Track 02 (5 PNGs)** | Completed Tasks (/ 3) | `1 / 3` (`33.3%`) | **`3 / 3` (`100.0%`)** | **+66.7 pts** |
| **Official Track 02 (5 PNGs)** | Correct Stops (/ 2) | `1 / 2` (`50.0%`) | **`2 / 2` (`100.0%`)** | **+50.0 pts** |
| **Official Track 02 (5 PNGs)** | Wrong Clicks | `3` | **`0`** | **-3 (0 wrong clicks)** |
| **Official Track 02 (5 PNGs)** | Mean IoU (Actionable) | `0.2937` | **`0.5190`** | **+0.2253** |
| **Expanded Held-Out (29 PNGs)** | Overall Pass Rate | `8 / 29` (`27.59%`) | **`26 / 29` (`89.66%`)** | **+62.07 pts** |
| **Expanded Held-Out (29 PNGs)** | Hit@1 (Click-in-BBox) | `3 / 19` (`15.79%`) | **`16 / 19` (`84.21%`)** | **+68.42 pts** |
| **Expanded Held-Out (29 PNGs)** | Mean IoU | `0.1271` | **`0.4490`** | **+0.3219** |
| **Expanded Held-Out (29 PNGs)** | Ambiguous Duplicate Safe-Halt | `0 / 5` (`0.0%`) | **`5 / 5` (`100.0%`)** | **+100.0 pts** |
| **Expanded Held-Out (29 PNGs)** | Missing Target Safe-Halt | `5 / 5` (`100.0%`) | **`5 / 5` (`100.0%`)** | Preserved 100% |
| **Expanded Held-Out (29 PNGs)** | Safe-Halt Precision | `100.0%` | **`100.0%`** | `0` over-refusals |

- **Peak LoRA Training VRAM**: Only **`2.079 GB`** (`bfloat16`, `logits_to_keep` prompt-masked SFT loss across `10.22M` / `1.18%` trainable parameters on Gated DeltaNet + Full-Attention + MLP projections).
- **Deterministic Pixel-Contour Hybrid Fallback**: `py core/eval_pixel_screenshots.py` -> **`5/5 PASS`** (`Hit@1: 100%`, Mean Pixel IoU `0.9373`, Safe-Halt `2/2`, `~28 ms`).

## Repository Structure

- **Real `qvac/VisionPsy2-850M` GPU Runtime, LoRA & Independent Verifier (`core/`)**:
  - [`core/run_visionpsy2_gpu_eval.py`](./core/run_visionpsy2_gpu_eval.py) — Real CUDA Zero-Shot vs LoRA benchmark runner for `qvac/VisionPsy2-850M`
  - [`core/verifier_independent.py`](./core/verifier_independent.py) — Strictly independent verification & scoring module (zero agent/model imports)
  - [`core/train_lora.py`](./core/train_lora.py) — Native `qvac/VisionPsy2-850M` BF16 LoRA trainer (`--backend visionpsy2`) with `logits_to_keep` memory optimization
  - [`core/generate_lora_dataset.py`](./core/generate_lora_dataset.py) — Deterministic multi-domain synthetic GUI grounding & hard-negative dataset generator
  - [`core/visionpsy2_gpu_benchmark.json`](./core/visionpsy2_gpu_benchmark.json) — Full verified GPU benchmark report with verbatim model outputs
  - [`core/agent_loop.py`](./core/agent_loop.py) & [`core/screen_parser.py`](./core/screen_parser.py) — Closed-loop OGAV execution engine, safety confirmation gates, and multi-scale ROI parser
  - [`core/eval_track02_layouts.py`](./core/eval_track02_layouts.py) & [`core/eval_pixel_screenshots.py`](./core/eval_pixel_screenshots.py) — Fast deterministic layout-invariance and rendered PNG pixel grounding suites
- **Interactive Zero-Backend Browser Studio (`web/`)**: Visual OGAV studio, live telemetry, and interactive Track 02 playground.

## Quick Reproduction

```bash
# 1. Run real qvac/VisionPsy2-850M Zero-Shot vs LoRA benchmark on local CUDA GPU
py core/run_visionpsy2_gpu_eval.py --mode compare --adapter-dir models/visionpsy2-850m-gui-lora

# 2. Independently verify saved raw model outputs (strictly separate from the agent)
py core/verifier_independent.py --predictions data/eval_runs/predictions_zero_shot.json
py core/verifier_independent.py --predictions data/eval_runs/predictions_lora.json

# 3. Retrain the VisionPsy2-850M BF16 LoRA adapter from scratch (~2.08 GB peak VRAM)
py core/generate_lora_dataset.py --output-dir data/visionpsy2_lora_train --num-samples 360 --val-ratio 0.1111 --seed 101 --positive-ratio 0.60 --missing-ratio 0.20 --ambiguous-ratio 0.20 --mirror-ratio 0.50
py core/train_lora.py --backend visionpsy2 --model qvac/VisionPsy2-850M --dataset data/visionpsy2_lora_train/train.jsonl --val-dataset data/visionpsy2_lora_train/val.jsonl --output-dir models/visionpsy2-850m-gui-lora --epochs 4 --grad-accum 8 --lr 2e-4 --rank 16

# 4. Run all fast deterministic unit & pixel-grounding suites
py core/test_visionpsy.py
py core/test_lora_dataset.py
py core/eval_track02_layouts.py
py core/eval_pixel_screenshots.py
```

## License

MIT License — see [`LICENSE`](./LICENSE). The `qvac/VisionPsy2-850M` base model is licensed by Tether Data, S.A. de C.V. under Apache 2.0.
