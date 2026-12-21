# VisionPsy — Visual Grounding & Closed-Loop Screen Agent

> **DoraHacks Submission**: VisionPsy Hackathon: *Build Agents That See* ($2,750 USDT, Jan 11–17, 2027)
> **Live Interactive Playground**: https://liaojunkainiuboyi.github.io/visionpsy-agent/

![VisionPsy Architecture](./architecture.svg)

## Components
- **Interactive Web Grounding Sandbox (root / GitHub Pages)**: Zero-backend HTML5/Canvas visual UI-grounding agent playground (index.html, pp.js, styles.css).
- **Core Python Vision Agent & RTX 5060 Ti LoRA Trainer (core/)**: Multi-scale screenshot parser (screen_parser.py), Observe-Ground-Plan-Verify closed-loop agent with confirmation gates (gent_loop.py), Qwen2.5-VL QLoRA trainer (	rain_lora.py), and IoU/click-in-bbox benchmark evaluator (eval_grounding.py).
