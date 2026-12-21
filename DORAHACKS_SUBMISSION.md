# VisionPsy Agent — DoraHacks Submission Kit

> **Hackathon:** VisionPsy Hackathon: Build Agents That See  
> **Project Name:** VisionPsy Agent (`visionpsy-agent`)  
> **Tagline:** *A closed-loop Observe → Ground → Act → Verify visual GUI agent & zero-backend browser grounding evaluation sandbox.*

---

## 1. Elevator Pitch (Short Description for DoraHacks Card)

**VisionPsy Agent** makes vision-driven GUI agents inspectable, verifiable, and benchmark-ready directly in the browser. Instead of fragile DOM selectors or opaque black-box coordinate clicks, VisionPsy executes a strict **Observe → Ground → Act → Verify (OGAV)** loop in normalized `0..1000` coordinate space, visualizes Top-K bounding-box candidates, validates post-action visual state deltas, and exports reproducible `visionpsy.grounding_eval.v1` JSON traces — deployed as a 100% static, zero-backend GitHub Pages web studio.

---

## 2. Problem Statement

Modern GUI agents increasingly rely on multimodal vision models to operate desktop and web software directly from screenshots ("agents that see"). However, builders and evaluators face three recurring roadblocks:

1. **Fragile DOM Coupling:** Traditional automation breaks across canvas apps, native desktop UIs, dynamic Shadow DOMs, and obfuscated CSS classes.
2. **Opaque Coordinate Hallucinations:** Vision agents frequently emit raw `(x, y)` clicks with no visual trace of candidate bounding boxes, spatial reasoning cues, or confidence calibration — making misclicks hard to diagnose.
3. **Unverified Multi-Step Actions & Heavy Setup:** Without a post-action visual verifier, a single missed click (e.g., failing to open a confirmation modal) silently corrupts downstream steps. Worse, most visual-agent demos require GPUs, Docker, or private API keys before a judge can test a single grounding trace.

---

## 3. Solution Overview

We built an interactive, **zero-backend browser visual-grounding sandbox** paired with a strict **Observe → Ground → Act → Verify (OGAV)** execution model:

- **Built-in Stateful Desktop & Web Presets:** Test real multi-step GUI workflows across three interactive procedural scenes rendered on HTML5 Canvas:
  1. **VisionCloud Release Console (Desktop Web App):** Toggle Vision Canary rollout → Click `Deploy to Production` → Confirm inside dynamically rendered release modal → Verify live deployment state.
  2. **NovaGear Store Checkout (Web E-Commerce):** Type promo code `VISION25` → Click `Apply` (recalculating live cart total) → Click `Place Order` → Verify confirmation receipt.
  3. **CodeSight IDE · PR #418 Review (Desktop IDE):** Enter review comment → Click `Approve Changes` → Click `Squash and Merge` → Verify `MERGED` badge state transition.
- **Custom UI Screenshot Upload (Drag-and-Drop / File Picker):** Load any PNG, JPG, or WebP screenshot directly in the browser. A client-side visual edge/contrast region proposer automatically highlights candidate UI blocks so users can test natural-language grounding and click probes on their own apps without uploading images to any server.
- **Interactive Click-to-Test Grounding Trace:** Type a natural-language instruction to lock onto a predicted `[x1, y1, x2, y2]` bounding box (`0..1000` normalized space), then click anywhere on the screenshot to evaluate **Hit@1**, **Intersection over Union (IoU)**, and normalized center error in real time.
- **Structured OGAV Execution Log Inspector:** Filterable step-by-step telemetry across `OBSERVE`, `GROUND`, `ACT`, and `VERIFY` phases with latency, confidence, frame state hashes, and expandable JSON payloads.
- **Benchmark-Ready Grounding Eval JSON Export:** Export or inspect the full session as `visionpsy.grounding_eval.v1` JSON (compatible with ScreenSpot / OSWorld-style normalized bounding-box evaluation pipelines).

---

## 4. System Architecture

![VisionPsy Agent Architecture](./architecture.svg)

The pipeline enforces four explicit, auditable stages per step:

1. **OBSERVE:** Captures the active viewport frame (`1000 × 620` logical canvas or uploaded screenshot), computes a deterministic state fingerprint hash, and extracts candidate visual regions + OCR/role priors.
2. **GROUND:** Maps the natural-language referring expression to ranked bounding-box targets using semantic token matching, UI role cues, and spatial anchors (`top`, `bottom`, `left`, `right`, `center`), outputting normalized `[x1, y1, x2, y2]` coordinates in `0..1000` space plus Top-3 candidates and calibrated confidence.
3. **ACT:** Dispatches bounded GUI primitives (`click(cx, cy)`, `type(text)`, `toggle()`) with visual crosshair lock-on and safety coordinate clamping.
4. **VERIFY:** Computes post-action visual/state delta (`before_hash !== after_hash`), evaluates **Hit@1** and **IoU** on click probes, and feeds verified state back into the next `OBSERVE` cycle.

---

## 5. Evaluation Methodology & Metrics

The sandbox tracks five real-time visual grounding metrics inspired by **ScreenSpot** and **OSWorld**:

| Metric | Definition | Why It Matters |
| --- | --- | --- |
| **Hit@1 Accuracy** | Fraction of traces where the click point falls inside the predicted BBox (or predicted center falls inside ground-truth element BBox). | Standard point-grounding accuracy for GUI click execution. |
| **Mean IoU** | Average Intersection-over-Union between predicted `[x1, y1, x2, y2]` and ground-truth element BBox. | Measures box tightness beyond coarse center hits. |
| **OGAV Verified Steps** | Ratio of executed actions whose post-action state delta passed the `VERIFY` stage. | Catches silent no-op clicks and modal focus traps. |
| **Median Grounding Latency** | Median inference latency in milliseconds per grounding pass. | Ensures interactive responsiveness for real-time agents. |
| **Coordinate Normalization** | Resolution-independent `[0..1000]` bounding boxes mapped cleanly across arbitrary aspect ratios. | Makes exported eval JSON portable across desktop & web viewports. |

---

## 6. How to Run Locally & Deploy to GitHub Pages

Zero build tools, zero npm install, zero backend servers required.

### Option A: Open Directly or Serve Statically
```bash
# Serve the static web directory locally
npx serve .
# or Python 3:
python -m http.server 8080
```
Open `http://localhost:8080/index.html` in any modern browser.

### Option B: Run Automated Verification Suite
```bash
node verify_web.mjs
```
Validates file integrity, strictly relative GitHub Pages asset links, strict XML `architecture.svg` (`1200×620`), HTML/CSS structure, and headless execution of the visual grounding engine, click-probe IoU math, multi-step OGAV workflows, custom screenshot ingestion, and Eval JSON schema.

### Option C: Deploy to GitHub Pages
1. Push the repository to GitHub with `./index.html`, `./styles.css`, `./app.js`, and `./architecture.svg` in the published directory (e.g., `web/` or `docs/`).
2. Enable **Settings → Pages → Deploy from branch**.
3. Because every asset path is strictly relative (`./styles.css`, `./app.js`, `./architecture.svg`), the app works immediately on any subpath (`https://<user>.github.io/<repo>/`).

---

## 7. 2-Minute Judge Demo Walkthrough

1. **0:00 – 0:25 (Instant Visual Grounding):** Open `./index.html`. Notice the active **VisionCloud Release Console** with `"Click the Deploy to Production button"` already grounded with corner reticles, normalized `[x1, y1, x2, y2]` coordinates, and Top-K candidate overlays.
2. **0:25 – 0:55 (Click-to-Test Grounding Trace):** Click directly on the `Deploy to Production` button to record a `HIT@1 PASS · IoU 1.00` trace, then click elsewhere on the screen to observe a `HIT@1 MISS` diagnostic with pixel distance error (`Δ`) and live metric updates.
3. **0:55 – 1:25 (Multi-Step OGAV Loop):** Click **▶ Run Multi-Step OGAV**. Watch the agent autonomously toggle `Vision Canary`, click `Deploy to Production`, detect the newly rendered confirmation modal, click `Confirm Release`, and verify the live `✓ Deployed Live` state transition across all 4 OGAV phases in the right-hand inspector.
4. **1:25 – 1:45 (Custom Screenshot Grounding):** Drag and drop any PNG/JPG screenshot onto the viewport to see instant client-side edge-density region proposals and interactive click-to-ground tracing.
5. **1:45 – 2:00 (Export Benchmark Artifact):** Click **Inspect Eval JSON** or **Export Grounding Eval JSON** to download the complete `visionpsy.grounding_eval.v1` evaluation report.

---

## 8. Tech Stack & Project Structure

- **Frontend:** Vanilla HTML5, CSS3 (Dark Telemetry Grid), ES2022 Canvas 2D Engine (zero external runtime dependencies)
- **Visual Diagram:** Strict XML SVG (`./architecture.svg`, `1200 × 620`)
- **Automated Verification:** Node.js ESM harness (`./verify_web.mjs`)

```text
web/
├── index.html              # Interactive browser visual-grounding sandbox UI
├── styles.css              # Responsive dark-mode studio styling
├── app.js                  # Preset UIs, NL->BBox grounder, OGAV runner, custom screenshot proposer, JSON exporter
├── architecture.svg        # 1200x620 strict XML dark architecture diagram
├── DORAHACKS_SUBMISSION.md # Complete DoraHacks submission kit
└── verify_web.mjs          # Zero-dependency automated verification suite
```

---

## 9. Roadmap

- Plug-in WebGPU / ONNX Runtime Web adapter for running quantized Vision-Language grounding heads (`UI-TARS`, `OS-Atlas`, `ShowUI`) directly in-browser via WebGPU.
- Batch ScreenSpot / OSWorld JSONL dataset importer for side-by-side model checkpoint comparison in the sandbox.
- Live WebRTC screen-share capture mode for real-time grounding telemetry over live desktop windows.

---

## 10. DoraHacks Submission Checklist

- [x] Interactive zero-backend live demo (`./index.html`)
- [x] Built-in desktop & web UI presets + custom UI screenshot upload
- [x] Natural-language → bounding-box click-to-test grounding trace (IoU & Hit@1)
- [x] Multi-step Observe-Ground-Act-Verify execution log inspector
- [x] Exportable Grounding Eval JSON (`visionpsy.grounding_eval.v1`)
- [x] Strictly relative asset paths verified for GitHub Pages
- [x] `1200 × 620` strict XML dark architecture diagram (`./architecture.svg`)
- [x] 100% passing automated verification (`node verify_web.mjs`)
