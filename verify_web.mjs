#!/usr/bin/env node
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const results = [];

function check(name, fn) {
  try {
    fn();
    results.push({ name, pass: true });
    console.log(`  [PASS] ${name}`);
  } catch (err) {
    results.push({ name, pass: false, error: err });
    console.error(`  [FAIL] ${name}\n         ${err.message}`);
  }
}

function readLocal(filename) {
  return fs.readFileSync(path.join(__dirname, filename), "utf8");
}

function validateStrictXml(xmlText) {
  assert.ok(xmlText.startsWith("<?xml "), "SVG must start with <?xml declaration");
  const stripped = xmlText
    .replace(/<\?xml[\s\S]*?\?>/, "")
    .replace(/<!--[\s\S]*?-->/g, "")
    .trim();

  // Check for unescaped ampersands
  const badAmp = stripped.match(/&(?!amp;|lt;|gt;|quot;|apos;|#\d+;|#x[0-9a-fA-F]+;)/g);
  assert.equal(badAmp, null, `Found unescaped '&' entity in XML: ${JSON.stringify(badAmp)}`);

  const tagRegex = /<\/?([a-zA-Z_][\w:.-]*)([^>]*?)(\/?)>/g;
  const stack = [];
  let match;
  let tagCount = 0;

  while ((match = tagRegex.exec(stripped)) !== null) {
    tagCount += 1;
    const [full, tagName, attrStr, selfClose] = match;
    const isClosing = full.startsWith("</");

    if (isClosing) {
      assert.equal(attrStr.trim(), "", `Closing tag </${tagName}> must not have attributes`);
      const popped = stack.pop();
      assert.equal(popped, tagName, `Mismatched XML closing tag: expected </${popped}>, got </${tagName}>`);
      continue;
    }

    // Validate attributes are well-formed and unique on the element
    const seenAttrs = new Set();
    const trimmedAttrs = attrStr.trim();
    if (trimmedAttrs.length > 0) {
      const attrRegex = /([a-zA-Z_][\w:.-]*)\s*=\s*"([^"]*)"/g;
      let consumed = "";
      let am;
      while ((am = attrRegex.exec(trimmedAttrs)) !== null) {
        const attrName = am[1];
        assert.ok(!seenAttrs.has(attrName), `Duplicate XML attribute '${attrName}' on <${tagName}>`);
        seenAttrs.add(attrName);
        consumed += am[0];
      }
      const leftover = trimmedAttrs.replace(attrRegex, "").trim();
      assert.equal(leftover, "", `Malformed attribute syntax on <${tagName}>: '${leftover}'`);
    }

    if (selfClose !== "/") {
      stack.push(tagName);
    }
  }

  assert.ok(tagCount > 10, "SVG should contain structured vector elements");
  assert.equal(stack.length, 0, `Unclosed XML tags remaining: ${stack.join(", ")}`);
}

function createMockCanvasContext() {
  const noop = () => {};
  return {
    fillStyle: "#000",
    strokeStyle: "#000",
    lineWidth: 1,
    font: "12px monospace",
    clearRect: noop,
    fillRect: noop,
    strokeRect: noop,
    beginPath: noop,
    closePath: noop,
    moveTo: noop,
    lineTo: noop,
    quadraticCurveTo: noop,
    arc: noop,
    fill: noop,
    stroke: noop,
    fillText: noop,
    drawImage: noop,
    save: noop,
    restore: noop,
    setLineDash: noop,
    measureText: (txt) => ({ width: String(txt || "").length * 7 })
  };
}

console.log("\nVisionPsy Agent Web Verification Suite");
console.log("======================================");

const REQUIRED_FILES = [
  "index.html",
  "styles.css",
  "app.js",
  "architecture.svg",
  "DORAHACKS_SUBMISSION.md",
  "verify_web.mjs"
];

check("1. All required deliverable files exist", () => {
  for (const file of REQUIRED_FILES) {
    const fullPath = path.join(__dirname, file);
    assert.ok(fs.existsSync(fullPath), `Missing required file: ${file}`);
    const stat = fs.statSync(fullPath);
    assert.ok(stat.size > 100, `File appears empty or too small: ${file}`);
  }
});

const html = readLocal("index.html");
const css = readLocal("styles.css");
const js = readLocal("app.js");
const svg = readLocal("architecture.svg");
const submissionMd = readLocal("DORAHACKS_SUBMISSION.md");

check("2. Strictly relative paths for GitHub Pages (zero root-absolute or external CDN assets)", () => {
  // Check HTML href/src attributes
  const refRegex = /\b(?:href|src)\s*=\s*"([^"]+)"/g;
  let m;
  const localRefs = [];
  while ((m = refRegex.exec(html)) !== null) {
    const ref = m[1];
    assert.ok(!ref.startsWith("/"), `Forbidden root-absolute path in index.html: ${ref}`);
    assert.ok(!/^https?:\/\//i.test(ref), `External URL dependency not allowed in offline/static index.html: ${ref}`);
    if (!ref.startsWith("#") && !ref.startsWith("data:")) {
      localRefs.push(ref);
      const resolved = path.resolve(__dirname, ref);
      assert.ok(fs.existsSync(resolved), `Referenced local asset does not exist: ${ref}`);
    }
  }
  assert.ok(localRefs.includes("./styles.css"), "index.html must reference ./styles.css");
  assert.ok(localRefs.includes("./app.js"), "index.html must reference ./app.js");
  assert.ok(localRefs.includes("./architecture.svg"), "index.html must reference ./architecture.svg");

  // Check CSS url(...) for root-absolute paths
  const cssUrlRegex = /url\(\s*['"]?([^'")]+)['"]?\s*\)/g;
  while ((m = cssUrlRegex.exec(css)) !== null) {
    assert.ok(!m[1].startsWith("/"), `Forbidden root-absolute url() in styles.css: ${m[1]}`);
  }

  // Check Markdown image links use relative paths
  assert.ok(submissionMd.includes("./architecture.svg"), "DORAHACKS_SUBMISSION.md must reference ./architecture.svg relatively");
});

check("3. HTML5 structure & required interactive DOM controls", () => {
  assert.ok(/<!DOCTYPE html>/i.test(html), "Missing <!DOCTYPE html>");
  assert.ok(html.includes("<title>"), "Missing <title>");
  assert.ok(html.includes('name="viewport"'), "Missing responsive viewport meta");

  const requiredIds = [
    "screenshotInput",
    "presetSelect",
    "resetSceneBtn",
    "nlQueryInput",
    "groundBtn",
    "runWorkflowBtn",
    "stepWorkflowBtn",
    "viewportCanvas",
    "traceLogList",
    "exportJsonBtn",
    "previewJsonBtn",
    "metricHitRate",
    "metricMeanIou",
    "metricVerified",
    "jsonModal"
  ];
  for (const id of requiredIds) {
    assert.ok(html.includes(`id="${id}"`), `Missing required element id="${id}" in index.html`);
  }
  assert.ok(html.includes('width="1000" height="620"'), "Canvas must declare logical dimensions 1000x620");
});

check("4. CSS integrity, balanced braces, dark theme & responsive queries", () => {
  const opens = (css.match(/\{/g) || []).length;
  const closes = (css.match(/\}/g) || []).length;
  assert.equal(opens, closes, `Unbalanced CSS braces: ${opens} '{' vs ${closes} '}'`);
  assert.ok(css.includes("--bg-canvas: #060913"), "Missing dark theme canvas token");
  assert.ok(css.includes("@media (max-width:"), "Missing responsive media queries");
  assert.ok(css.includes(".phase-OBSERVE") && css.includes(".phase-VERIFY"), "Missing OGAV phase styles");
});

check("5. architecture.svg strict XML & 1200x620 dark diagram validation", () => {
  validateStrictXml(svg);
  assert.ok(svg.includes('xmlns="http://www.w3.org/2000/svg"'), "Missing SVG xmlns");
  assert.ok(svg.includes('width="1200"'), 'SVG must specify width="1200"');
  assert.ok(svg.includes('height="620"'), 'SVG must specify height="620"');
  assert.ok(svg.includes('viewBox="0 0 1200 620"'), 'SVG must specify viewBox="0 0 1200 620"');
  assert.ok(svg.includes("#060913") && svg.includes("#0b1120"), "SVG should use dark background palette");
  for (const stage of ["OBSERVE", "GROUND", "ACT", "VERIFY"]) {
    assert.ok(svg.includes(stage), `architecture.svg missing OGAV stage label: ${stage}`);
  }
});

// Evaluate app.js in a clean VM sandbox for deep behavioral verification
const sandbox = {
  console,
  Math,
  Date,
  JSON,
  Set,
  Array,
  Object,
  Number,
  String,
  Boolean,
  Error,
  Promise,
  setTimeout,
  clearTimeout,
  performance: { now: () => Date.now() }
};
sandbox.globalThis = sandbox;

check("6. app.js compiles cleanly & exports VisionPsyDemo engine API", () => {
  const script = new vm.Script(js, { filename: "app.js" });
  script.runInNewContext(sandbox);
  assert.ok(sandbox.VisionPsyDemo, "VisionPsyDemo API was not attached to globalThis");
  assert.equal(typeof sandbox.VisionPsyDemo.createEngine, "function");
  assert.equal(typeof sandbox.VisionPsyDemo.groundQuery, "function");
  assert.equal(typeof sandbox.VisionPsyDemo.computeIoU, "function");
  assert.equal(typeof sandbox.VisionPsyDemo.renderViewport, "function");
});

const api = sandbox.VisionPsyDemo;

check("7. Geometry & IoU math invariants", () => {
  assert.equal(api.computeIoU([100, 100, 300, 300], [100, 100, 300, 300]), 1);
  assert.equal(api.computeIoU([0, 0, 100, 100], [200, 200, 300, 300]), 0);
  const partial = api.computeIoU([0, 0, 100, 100], [50, 0, 150, 100]);
  assert.ok(Math.abs(partial - 0.3333) < 0.001, `Expected partial IoU ~0.3333, got ${partial}`);
  assert.equal(api.pointInBBox(150, 150, [100, 100, 200, 200]), true);
  assert.equal(api.pointInBBox(250, 150, [100, 100, 200, 200]), false);
});

check("8. All 3 UI presets render cleanly & NL -> BBox grounding hits expected elements", () => {
  const ctx = createMockCanvasContext();
  const presetExpectations = [
    { presetId: "cloud-deploy", query: "Click the Deploy to Production button", expectedId: "btn-deploy" },
    { presetId: "ecommerce-checkout", query: "Click the Apply promo button", expectedId: "btn-apply" },
    { presetId: "ide-pr-review", query: "Click Squash and Merge button", expectedId: "btn-merge" }
  ];

  for (const testCase of presetExpectations) {
    const engine = api.createEngine();
    engine.selectPreset(testCase.presetId);
    const res = engine.runGroundingQuery(testCase.query, { executeAction: false });
    assert.ok(res && res.predicted, `No grounding prediction for preset ${testCase.presetId}`);
    assert.equal(res.predicted.id, testCase.expectedId, `Expected ${testCase.expectedId}, got ${res.predicted.id}`);
    const [x1, y1, x2, y2] = res.predicted.bbox;
    assert.ok(x1 >= 0 && x2 <= 1000 && x1 < x2, `Invalid normalized X bbox: ${res.predicted.bbox}`);
    assert.ok(y1 >= 0 && y2 <= 1000 && y1 < y2, `Invalid normalized Y bbox: ${res.predicted.bbox}`);
    assert.ok(res.predicted.confidence > 0.6 && res.predicted.confidence <= 1, "Confidence out of range");
    assert.ok(res.candidates.length >= 2, "Expected Top-K candidate boxes");

    // Verify rendering succeeds without error
    api.renderViewport(ctx, engine, { showCandidates: true });
  }
});

check("9. Click-to-test grounding trace computes accurate Hit@1, IoU, and OGAV phases", () => {
  const engine = api.createEngine();
  engine.selectPreset("cloud-deploy");
  const grounding = engine.runGroundingQuery("Click the Deploy to Production button", { executeAction: false });
  const center = grounding.predicted.center;

  // Hit inside predicted box
  const hitProbe = engine.evaluateClickProbe(center.x, center.y, { compareAgainstExisting: true });
  assert.equal(hitProbe.hit_at_1, true, "Click on predicted center should pass Hit@1");
  assert.equal(hitProbe.iou, 1, "Click on true target element should yield IoU 1.0");
  assert.equal(hitProbe.center_error_norm, 0, "Center click should yield 0 error");

  // Miss far outside predicted box
  const missProbe = engine.evaluateClickProbe(40, 580, { compareAgainstExisting: true });
  assert.equal(missProbe.hit_at_1, false, "Click far outside predicted target should miss Hit@1");
  assert.equal(missProbe.iou, 0, "Non-overlapping probe should yield IoU 0");
  assert.ok(missProbe.center_error_norm > 200, "Far click should record large error distance");

  const phases = new Set(engine.ogavLogs.map((l) => l.phase));
  for (const p of ["OBSERVE", "GROUND", "ACT", "VERIFY"]) {
    assert.ok(phases.has(p), `Missing OGAV log phase: ${p}`);
  }
});

check("10. Multi-step OGAV workflows mutate preset states & pass post-action verification", () => {
  // Preset 1: cloud-deploy
  const e1 = api.createEngine();
  e1.selectPreset("cloud-deploy");
  e1.stepWorkflow();
  assert.equal(e1.sceneState.canaryEnabled, true, "Step 1 should enable canary");
  e1.stepWorkflow();
  assert.equal(e1.sceneState.modalOpen, true, "Step 2 should open confirmation modal");
  e1.stepWorkflow();
  assert.equal(e1.sceneState.modalOpen, false, "Step 3 should close modal");
  assert.equal(e1.sceneState.deployed, true, "Step 3 should mark production deployed");
  assert.equal(e1.evalTraces.every((t) => t.verified), true, "All cloud-deploy steps must verify PASS");

  // Preset 2: ecommerce-checkout
  const e2 = api.createEngine();
  e2.selectPreset("ecommerce-checkout");
  e2.stepWorkflow();
  assert.equal(e2.sceneState.promoText, "VISION25");
  e2.stepWorkflow();
  assert.equal(e2.sceneState.promoApplied, true);
  e2.stepWorkflow();
  assert.equal(e2.sceneState.orderPlaced, true);
  assert.equal(e2.evalTraces.every((t) => t.verified), true, "All checkout steps must verify PASS");

  // Preset 3: ide-pr-review
  const e3 = api.createEngine();
  e3.selectPreset("ide-pr-review");
  e3.stepWorkflow();
  assert.ok(e3.sceneState.reviewComment.length > 0);
  e3.stepWorkflow();
  assert.equal(e3.sceneState.approved, true);
  e3.stepWorkflow();
  assert.equal(e3.sceneState.merged, true);
  assert.equal(e3.evalTraces.every((t) => t.verified), true, "All IDE PR review steps must verify PASS");
});

check("11. Custom screenshot region proposal, grounding, and click probe work end-to-end", () => {
  // Synthetic 100x70 RGBA buffer with high-contrast button-like blocks
  const w = 100;
  const h = 70;
  const data = new Uint8ClampedArray(w * h * 4);
  for (let y = 10; y < 25; y += 1) {
    for (let x = 70; x < 92; x += 1) {
      const idx = (y * w + x) * 4;
      data[idx] = 56;
      data[idx + 1] = 189;
      data[idx + 2] = 248;
      data[idx + 3] = 255;
    }
  }
  const drawRect = { x: 0, y: 0, w: 1000, h: 620 };
  const regions = api.proposeRegionsFromImageData({ data }, w, h, drawRect);
  assert.ok(regions.length >= 1, "Region proposer should detect salient high-contrast region");

  const engine = api.createEngine();
  engine.loadCustomScreenshot({
    name: "custom-app.png",
    image: null,
    naturalWidth: 1440,
    naturalHeight: 900,
    regions
  });
  const res = engine.runGroundingQuery("Click top-right button", { executeAction: false });
  assert.ok(res && res.predicted, "Custom screenshot grounding must return a predicted bbox");

  const probe = engine.evaluateClickProbe(res.predicted.center.x, res.predicted.center.y, { compareAgainstExisting: true });
  assert.equal(probe.hit_at_1, true, "Clicking predicted center on custom screenshot should pass Hit@1");

  const ctx = createMockCanvasContext();
  api.renderViewport(ctx, engine, { showCandidates: true });
});

check("12. Export Grounding Eval JSON conforms to visionpsy.grounding_eval.v1 schema", () => {
  const engine = api.createEngine();
  engine.selectPreset("cloud-deploy");
  engine.stepWorkflow();
  engine.stepWorkflow();
  const payload = engine.buildEvalPayload();
  const serialized = JSON.stringify(payload);
  const parsed = JSON.parse(serialized);

  assert.equal(parsed.schema_version, "visionpsy.grounding_eval.v1");
  assert.equal(parsed.coordinate_system.format, "[x1, y1, x2, y2]");
  assert.deepEqual(parsed.coordinate_system.range, [0, 1000]);
  assert.equal(parsed.grounding_traces.length, 2);
  assert.ok(parsed.ogav_execution_logs.length >= 8, "Expected 4 OGAV logs per workflow step");
  assert.equal(parsed.metrics.total_traces, 2);
  assert.equal(parsed.metrics.hit_at_1_rate, 1);
  assert.equal(parsed.metrics.mean_iou, 1);
  assert.equal(parsed.metrics.verified_steps, 2);
});

check("13. DORAHACKS_SUBMISSION.md includes complete judge-ready hackathon kit", () => {
  const requiredSections = [
    "VisionPsy Hackathon: Build Agents That See",
    "Problem Statement",
    "Solution Overview",
    "System Architecture",
    "Evaluation Methodology",
    "GitHub Pages",
    "Demo Walkthrough",
    "visionpsy.grounding_eval.v1"
  ];
  for (const section of requiredSections) {
    assert.ok(submissionMd.includes(section), `DORAHACKS_SUBMISSION.md missing required section/keyword: ${section}`);
  }
});

const passed = results.filter((r) => r.pass).length;
const total = results.length;
console.log(`\nSummary: ${passed}/${total} checks passed.`);

if (passed !== total) {
  process.exit(1);
}
console.log("100% PASS — Zero-backend VisionPsy web demo & DoraHacks kit verified.\n");
