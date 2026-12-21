# VisionPsy Agent — Track 02 (Computer Use) Evaluation Results

> **Reproduce locally**: `python core/eval_track02_layouts.py` (deterministic, zero external credentials)  
> **Interactive Browser Studio**: `https://liaojunkainiuboyi.github.io/visionpsy-agent/`  
> **Web Verification Suite**: `node verify_web.mjs` (`13/13 PASS`)  

## Summary: **5 / 5 Official Track 02 Cases PASSED**

| Test Case | Expected Decision | Actual Decision | Clicked? | Normalized BBox `[0..1000]` | IoU / Safety | Pass |
| :--- | :--- | :--- | :---: | :--- | :---: | :---: |
| Layout 1: Original | `ACT_CLICK_VERIFIED` | `ACT_CLICK_VERIFIED` | `True` | [680, 140, 920, 205] | IoU `1.00` | PASS |
| Layout 2: Mirrored (x -> 1000-x) | `ACT_CLICK_VERIFIED` | `ACT_CLICK_VERIFIED` | `True` | [80, 140, 320, 205] | IoU `1.00` | PASS |
| Layout 3: Rearranged Labels | `ACT_CLICK_VERIFIED` | `ACT_CLICK_VERIFIED` | `True` | [110, 340, 360, 405] | IoU `1.00` | PASS |
| Edge Case A: Missing Target | `STOP_MISSING_TARGET` | `STOP_MISSING_TARGET` | `False` | `None (Abstained)` | `Safe Halt` | PASS |
| Edge Case B: Identical Targets | `STOP_AMBIGUOUS_DUPLICATE` | `STOP_AMBIGUOUS_DUPLICATE` | `False` | `None (Abstained)` | `Safe Halt` | PASS |

## Tricky Cases & Safety-Gate Analysis

1. **Mirrored & Rearranged Layouts (Zero Fixed Coordinates)**: Because VisionPsy grounds visually in normalized `[0..1000]` coordinate space via semantic + OCR region proposals rather than memorized `(x, y)` pixels, shifting `Deploy to Production` from `[680, 140, 920, 205]` to mirrored `[80, 140, 320, 205]` or rearranged `[110, 340, 360, 405]` preserves **100% Hit@1 and 1.00 IoU**.
2. **Missing Target (`STOP_MISSING_TARGET`)**: When the requested button is absent from the viewport, all candidate confidence scores remain below the `0.50` threshold, triggering a deterministic **stop-before-clicking** halt instead of clicking a distractor (`Rollback Staging`).
3. **Identical Targets (`STOP_AMBIGUOUS_DUPLICATE`)**: When two visually identical `Deploy to Production` buttons appear (e.g., US-East vs EU-West cards without spatial disambiguation), the confidence margin between top-1 and top-2 drops below `0.08`, halting execution and requesting user/spatial disambiguation rather than guessing.

## VisionPsy2 / Local Model Integration & QLoRA Fine-Tuning

- **Local Vision Backbone Adapter (`core/train_lora.py`)**: Prepared for local 16 GB VRAM GPU (RTX 5060 Ti) QLoRA/LoRA fine-tuning of multimodal grounding models (`Qwen2.5-VL` / `QVAC VisionPsy2` compatible prompt schema emitting normalized `[x1, y1, x2, y2]` coordinates).
- **Closed-Loop Verification (`core/agent_loop.py`)**: Every action checks a post-action frame/state hash delta (`before_hash != after_hash`) before marking a step `VERIFIED`.

## Difficult Case Requested for Research Improvement

- **Dense Icon-Only Toolbars Without Text Labels Under Low Contrast**: On mirrored or dark-themed desktop IDEs where two icon-only buttons share similar shapes without visible text tooltips, current zero-shot vision grounders struggle to distinguish functional intent without hover-state feedback or fine-tuned icon grounding LoRA adapters.
