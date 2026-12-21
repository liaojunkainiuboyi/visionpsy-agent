# VisionPsy Agent — Closed-Loop Visual GUI Grounding & Track 02 Computer-Use Studio

> **Hackathon**: [VisionPsy Hackathon: Build Agents That See](https://dorahacks.io/hackathon/visionpsy) (Track 02: Computer Use)  
> **Live Interactive Browser Sandbox**: https://liaojunkainiuboyi.github.io/visionpsy-agent/  
> **Demo Video (1080p, 1:21)**: https://youtu.be/YctY40vxpdw  
> **Reproducible Track 02 Evaluation Report**: [`RESULTS.md`](./RESULTS.md)

![VisionPsy Agent Architecture](./architecture.svg)

## Why VisionPsy Agent?

Vision-driven GUI agents fail in production for three concrete reasons: brittle DOM selectors break on desktop/canvas UIs, blind pixel clicks silently misfire when layouts mirror or rearrange, and missing or ambiguous duplicate buttons cause destructive mis-actions.

**VisionPsy Agent** implements a strict, auditable **Observe -> Ground -> Act -> Verify (OGAV)** closed loop in normalized `[0..1000]` coordinate space—paired with **stop-before-clicking safety gates** and a zero-backend browser evaluation studio.

## Verified Track 02 Benchmark Results (`5/5 PASS`)

| Case | Expected Decision | Actual Decision | Real PNG Pixel Benchmark (`eval_pixel_screenshots.py`) | Status |
| :--- | :--- | :--- | :--- | :---: |
| **Layout 1: Original** | `ACT_CLICK_VERIFIED` | `ACT_CLICK_VERIFIED` | `Hit@1: YES`, Pixel `IoU: 0.9373` (`38.5 ms`) | **PASS** |
| **Layout 2: Mirrored (`x -> 1000-x`)** | `ACT_CLICK_VERIFIED` | `ACT_CLICK_VERIFIED` | `Hit@1: YES`, Pixel `IoU: 0.9373` (`31.1 ms`) | **PASS** |
| **Layout 3: Rearranged Labels** | `ACT_CLICK_VERIFIED` | `ACT_CLICK_VERIFIED` | `Hit@1: YES`, Pixel `IoU: 0.9373` (`33.2 ms`) | **PASS** |
| **Edge Case A: Missing Target** | `STOP_MISSING_TARGET` | `STOP_MISSING_TARGET` | `Safe Halt: YES` (`0%` false clicks) | **PASS** |
| **Edge Case B: Identical Ambiguous Targets** | `STOP_AMBIGUOUS_DUPLICATE` | `STOP_AMBIGUOUS_DUPLICATE` | `Safe Halt: YES` (`0%` false clicks) | **PASS** |

- **Static Web Sandbox Suite**: `node verify_web.mjs` -> **`13/13 PASS`** (live OGAV workflow `Hit@1 100%`, `Mean IoU 1.00`, `21.2 ms`).
- **Synthetic LoRA Dataset Generator**: `python core/test_lora_dataset.py` -> **`40/40` schema valid, `197/197` pixel-bbox valid (`min IoU 0.9864`)**.

## Repository Structure

- **Zero-Backend Interactive Browser Studio (root / GitHub Pages)**: `index.html`, `styles.css`, `app.js`, `architecture.svg`, `verify_web.mjs`
- **Python Vision Agent & Local QLoRA Core (`core/`)**:
  - `core/screen_parser.py` — Multi-scale screenshot grid/ROI & OCR region extractor
  - `core/agent_loop.py` — Closed-loop Observe-Ground-Act-Verify runner with confirmation & abstention gates
  - `core/eval_track02_layouts.py` & `core/eval_pixel_screenshots.py` — Reproducible Track 02 layout invariance & rendered PNG pixel grounding suites
  - `core/generate_lora_dataset.py` — Multi-domain synthetic GUI grounding dataset generator (including mirrored & hard-negative examples)
  - `core/train_lora.py` — Local 16 GB VRAM QLoRA/LoRA fine-tuning script for Qwen2.5-VL / VisionPsy2 prompt conventions

## Quick Reproduction

```bash
# 1. Verify interactive zero-backend web demo
node verify_web.mjs

# 2. Reproduce Track 02 layout invariance & stop-before-clicking benchmarks
python core/eval_track02_layouts.py
python core/eval_pixel_screenshots.py

# 3. Run Python core & synthetic LoRA dataset verification tests
python core/test_visionpsy.py
python core/test_lora_dataset.py
```

## License

MIT License — see [`LICENSE`](./LICENSE).
