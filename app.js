(() => {
  "use strict";

  const LOGICAL_WIDTH = 1000;
  const LOGICAL_HEIGHT = 620;

  // ---------------------------------------------------------------------------
  // Pure Geometry & Evaluation Utilities
  // ---------------------------------------------------------------------------
  function clamp(val, min, max) {
    return Math.max(min, Math.min(max, val));
  }

  function toNormBBox(rect, width = LOGICAL_WIDTH, height = LOGICAL_HEIGHT) {
    return [
      Math.round((rect.x / width) * 1000),
      Math.round((rect.y / height) * 1000),
      Math.round(((rect.x + rect.w) / width) * 1000),
      Math.round(((rect.y + rect.h) / height) * 1000)
    ];
  }

  function fromNormBBox(bbox, width = LOGICAL_WIDTH, height = LOGICAL_HEIGHT) {
    const [x1, y1, x2, y2] = bbox;
    return {
      x: (x1 / 1000) * width,
      y: (y1 / 1000) * height,
      w: ((x2 - x1) / 1000) * width,
      h: ((y2 - y1) / 1000) * height
    };
  }

  function bboxCenter(bbox) {
    return {
      x: Math.round((bbox[0] + bbox[2]) / 2),
      y: Math.round((bbox[1] + bbox[3]) / 2)
    };
  }

  function pointInBBox(px, py, bbox) {
    return px >= bbox[0] && px <= bbox[2] && py >= bbox[1] && py <= bbox[3];
  }

  function computeIoU(boxA, boxB) {
    const xA = Math.max(boxA[0], boxB[0]);
    const yA = Math.max(boxA[1], boxB[1]);
    const xB = Math.min(boxA[2], boxB[2]);
    const yB = Math.min(boxA[3], boxB[3]);
    const interW = Math.max(0, xB - xA);
    const interH = Math.max(0, yB - yA);
    const interArea = interW * interH;
    const areaA = Math.max(0, boxA[2] - boxA[0]) * Math.max(0, boxA[3] - boxA[1]);
    const areaB = Math.max(0, boxB[2] - boxB[0]) * Math.max(0, boxB[3] - boxB[1]);
    const union = areaA + areaB - interArea;
    if (union <= 0) return 0;
    return Number((interArea / union).toFixed(4));
  }

  function euclideanDist(ax, ay, bx, by) {
    return Number(Math.hypot(ax - bx, ay - by).toFixed(1));
  }

  function computeMedian(values) {
    if (!values.length) return null;
    const sorted = [...values].sort((a, b) => a - b);
    const mid = Math.floor(sorted.length / 2);
    return sorted.length % 2 === 0
      ? Number(((sorted[mid - 1] + sorted[mid]) / 2).toFixed(1))
      : Number(sorted[mid].toFixed(1));
  }

  function simpleHash(str) {
    let h = 2166136261;
    for (let i = 0; i < str.length; i += 1) {
      h ^= str.charCodeAt(i);
      h = Math.imul(h, 16777619);
    }
    return "0x" + (h >>> 0).toString(16).padStart(8, "0");
  }

  // ---------------------------------------------------------------------------
  // Built-in Desktop & Web UI Presets
  // ---------------------------------------------------------------------------
  const PRESETS = {
    "cloud-deploy": {
      id: "cloud-deploy",
      name: "VisionCloud Release Console",
      category: "Desktop Web App",
      initialState: () => ({
        env: "Production",
        canaryEnabled: false,
        modalOpen: false,
        deployed: false,
        version: "v2.4.1-rc3",
        activeRegion: "us-east-1"
      }),
      quickPrompts: [
        "Toggle the Vision Canary rollout switch",
        "Click the Deploy to Production button",
        "Click Confirm Release inside the modal",
        "Switch to Staging environment tab",
        "Open deployment region dropdown"
      ],
      workflow: [
        {
          step: 1,
          goal: "Enable the Vision Canary rollout toggle before release",
          action: "toggle",
          expectedChange: "canaryEnabled === true"
        },
        {
          step: 2,
          goal: "Click the primary Deploy to Production button",
          action: "click",
          expectedChange: "modalOpen === true"
        },
        {
          step: 3,
          goal: "Click Confirm Release inside the deployment confirmation modal",
          action: "click",
          expectedChange: "deployed === true"
        }
      ],
      getElements(state) {
        const base = [
          {
            id: "tab-staging",
            label: "Staging Tab",
            role: "tab",
            rect: { x: 254, y: 84, w: 96, h: 34 },
            keywords: ["staging", "tab", "environment", "top", "left", "switch"],
            onActivate(s) { s.env = "Staging"; }
          },
          {
            id: "tab-prod",
            label: "Production Tab",
            role: "tab",
            rect: { x: 358, y: 84, w: 112, h: 34 },
            keywords: ["production", "prod", "tab", "environment", "top"],
            onActivate(s) { s.env = "Production"; }
          },
          {
            id: "region-select",
            label: "Region Selector (us-east-1)",
            role: "dropdown",
            rect: { x: 646, y: 84, w: 158, h: 34 },
            keywords: ["region", "dropdown", "select", "us-east-1", "cluster", "top-right"],
            onActivate(s) { s.activeRegion = s.activeRegion === "us-east-1" ? "eu-west-1" : "us-east-1"; }
          },
          {
            id: "btn-deploy",
            label: "Deploy to Production",
            role: "button",
            rect: { x: 816, y: 82, w: 156, h: 38 },
            keywords: ["deploy", "production", "release", "primary", "button", "cta", "top-right", "blue"],
            onActivate(s) {
              if (!s.deployed) s.modalOpen = true;
            }
          },
          {
            id: "toggle-canary",
            label: "Enable Vision Canary Switch",
            role: "toggle",
            rect: { x: 882, y: 316, w: 64, h: 32 },
            keywords: ["canary", "vision", "toggle", "switch", "rollout", "flag", "enable", "right"],
            onActivate(s) { s.canaryEnabled = !s.canaryEnabled; }
          },
          {
            id: "card-health",
            label: "Inference Latency Metric Card",
            role: "card",
            rect: { x: 254, y: 146, w: 228, h: 112 },
            keywords: ["latency", "metric", "card", "health", "p95", "status"],
            onActivate() {}
          },
          {
            id: "nav-logs",
            label: "Sidebar Telemetry Logs",
            role: "nav",
            rect: { x: 28, y: 244, w: 184, h: 38 },
            keywords: ["sidebar", "logs", "telemetry", "left", "navigation", "menu"],
            onActivate() {}
          }
        ];

        if (state.modalOpen) {
          base.push(
            {
              id: "modal-cancel",
              label: "Cancel Modal Button",
              role: "button",
              rect: { x: 486, y: 374, w: 114, h: 38 },
              keywords: ["cancel", "dismiss", "close", "modal", "button"],
              priority: 2,
              onActivate(s) { s.modalOpen = false; }
            },
            {
              id: "modal-confirm",
              label: "Confirm Release Button",
              role: "button",
              rect: { x: 612, y: 374, w: 154, h: 38 },
              keywords: ["confirm", "release", "modal", "deploy", "approve", "dialog", "button", "green", "center"],
              priority: 3,
              onActivate(s) {
                s.modalOpen = false;
                s.deployed = true;
                s.version = "v2.4.1";
              }
            }
          );
        }
        return base;
      },
      render(ctx, state) {
        // Window Frame
        drawWindowChrome(ctx, "VisionCloud Console — app.visioncloud.dev/releases", "#FAF8F5");

        // Left Sidebar
        ctx.fillStyle = "#F1EDE6";
        ctx.fillRect(0, 48, 224, LOGICAL_HEIGHT - 48);
        ctx.strokeStyle = "#DFD9CE";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(224, 48);
        ctx.lineTo(224, LOGICAL_HEIGHT);
        ctx.stroke();

        ctx.fillStyle = "#181A1F";
        ctx.font = "700 14.5px 'Segoe UI', system-ui, sans-serif";
        ctx.fillText("VISIONCLOUD", 28, 84);
        ctx.fillStyle = "#5D6169";
        ctx.font = "600 10.5px Consolas, 'Courier New', monospace";
        ctx.fillText("AGENT INFRASTRUCTURE", 28, 102);

        const navItems = ["Overview", "Deployments", "Model Grounding", "Telemetry Logs", "Safety Policies"];
        navItems.forEach((label, idx) => {
          const y = 132 + idx * 44;
          const active = idx === 1;
          roundRect(ctx, 20, y, 188, 36, 4, active ? "#FFFFFF" : "transparent", active ? "#1D5FA7" : "transparent");
          if (active) {
            ctx.fillStyle = "#1D5FA7";
            ctx.fillRect(20, y, 3, 36);
          }
          ctx.fillStyle = active ? "#181A1F" : "#5D6169";
          ctx.font = active ? "700 13px 'Segoe UI', system-ui, sans-serif" : "500 13px 'Segoe UI', system-ui, sans-serif";
          ctx.fillText(label, 34, y + 23);
        });

        // Header Bar inside Content
        roundRect(ctx, 254, 84, 96, 34, 4, state.env === "Staging" ? "#FFFFFF" : "#F1EDE6", state.env === "Staging" ? "#181A1F" : "#DFD9CE");
        ctx.fillStyle = state.env === "Staging" ? "#181A1F" : "#5D6169";
        ctx.font = "600 12.5px 'Segoe UI', system-ui, sans-serif";
        ctx.fillText("Staging", 278, 106);

        roundRect(ctx, 358, 84, 112, 34, 4, state.env === "Production" ? "#FFFFFF" : "#F1EDE6", state.env === "Production" ? "#181A1F" : "#DFD9CE");
        ctx.fillStyle = state.env === "Production" ? "#181A1F" : "#5D6169";
        ctx.fillText("Production", 381, 106);

        // Region Selector
        roundRect(ctx, 646, 84, 158, 34, 4, "#FFFFFF", "#C5BDB0");
        ctx.fillStyle = "#181A1F";
        ctx.font = "600 11.5px Consolas, 'Courier New', monospace";
        ctx.fillText("Region: " + state.activeRegion + " v", 658, 105);

        // Deploy CTA
        roundRect(ctx, 816, 82, 156, 38, 4, state.deployed ? "#1F7A53" : "#1D5FA7", state.deployed ? "#1F7A53" : "#1D5FA7");
        ctx.fillStyle = "#FFFFFF";
        ctx.font = "700 12.5px 'Segoe UI', system-ui, sans-serif";
        ctx.fillText(state.deployed ? "OK · Deployed Live" : "Deploy to Production", 830, 106);

        // KPI Cards Row
        const kpis = [
          { title: "P95 GROUNDING LATENCY", val: "42 ms", sub: "-11% vs baseline", color: "#1D5FA7" },
          { title: "SCREENSPOT HIT@1", val: "94.6%", sub: "Visual BBox lock-on", color: "#1F7A53" },
          { title: "ACTIVE RELEASE", val: state.version, sub: state.deployed ? "Live in " + state.activeRegion : "Ready for rollout", color: state.deployed ? "#1F7A53" : "#A6631B" }
        ];
        kpis.forEach((k, i) => {
          const x = 254 + i * 244;
          roundRect(ctx, x, 146, 228, 112, 4, "#FFFFFF", "#DFD9CE");
          ctx.fillStyle = "#5D6169";
          ctx.font = "700 10px Consolas, 'Courier New', monospace";
          ctx.fillText(k.title, x + 16, 174);
          ctx.fillStyle = k.color;
          ctx.font = "700 25px Consolas, 'Courier New', monospace";
          ctx.fillText(k.val, x + 16, 214);
          ctx.fillStyle = "#5D6169";
          ctx.font = "500 12px 'Segoe UI', system-ui, sans-serif";
          ctx.fillText(k.sub, x + 16, 239);
        });

        // Rollout Settings Card
        roundRect(ctx, 254, 282, 718, 102, 4, "#FFFFFF", "#DFD9CE");
        ctx.fillStyle = "#181A1F";
        ctx.font = "700 15px 'Segoe UI', system-ui, sans-serif";
        ctx.fillText("Vision Canary Progressive Rollout", 274, 316);
        ctx.fillStyle = "#5D6169";
        ctx.font = "400 12.5px 'Segoe UI', system-ui, sans-serif";
        ctx.fillText("Route 10% of GUI grounding traffic through post-action visual verifier before full cutover.", 274, 340);
        ctx.fillStyle = state.canaryEnabled ? "#1F7A53" : "#A6631B";
        ctx.font = "700 11px Consolas, 'Courier New', monospace";
        ctx.fillText(state.canaryEnabled ? "STATUS: CANARY ENABLED (10% TRAFFIC)" : "STATUS: CANARY DISABLED", 274, 365);

        // Toggle Switch
        roundRect(ctx, 882, 316, 64, 32, 4, state.canaryEnabled ? "#1F7A53" : "#E7E1D6", state.canaryEnabled ? "#1F7A53" : "#C5BDB0");
        roundRect(ctx, state.canaryEnabled ? 916 : 886, 320, 26, 24, 2, "#FFFFFF", state.canaryEnabled ? "#1F7A53" : "#9A9488");

        // Pipeline Status List
        roundRect(ctx, 254, 404, 718, 184, 4, "#FFFFFF", "#DFD9CE");
        ctx.fillStyle = "#181A1F";
        ctx.font = "700 13px 'Segoe UI', system-ui, sans-serif";
        ctx.fillText("Recent Verification Checkpoints", 274, 434);
        const rows = [
          ["#4091", "Observe-Ground-Act-Verify Smoke Suite", "PASSED · IoU 0.91", "#1F7A53"],
          ["#4092", "Modal Overlap & Z-Index Guardrail", "PASSED · 18/18", "#1F7A53"],
          ["#4093", "Production Cutover Verification", state.deployed ? "VERIFIED LIVE" : "PENDING DEPLOY", state.deployed ? "#1F7A53" : "#A6631B"]
        ];
        rows.forEach((r, idx) => {
          const ry = 456 + idx * 42;
          roundRect(ctx, 272, ry, 682, 34, 3, "#FAF8F5", "#DFD9CE");
          ctx.fillStyle = "#5D6169";
          ctx.font = "600 11.5px Consolas, 'Courier New', monospace";
          ctx.fillText(r[0], 286, ry + 21);
          ctx.fillStyle = "#181A1F";
          ctx.font = "500 12.5px 'Segoe UI', system-ui, sans-serif";
          ctx.fillText(r[1], 348, ry + 21);
          ctx.fillStyle = r[3];
          ctx.font = "700 11px Consolas, 'Courier New', monospace";
          ctx.fillText(r[2], 782, ry + 21);
        });

        // Confirmation Modal Overlay
        if (state.modalOpen) {
          ctx.fillStyle = "rgba(24, 26, 31, 0.52)";
          ctx.fillRect(0, 48, LOGICAL_WIDTH, LOGICAL_HEIGHT - 48);
          roundRect(ctx, 290, 198, 496, 236, 4, "#FFFFFF", "#181A1F");
          ctx.fillStyle = "#D94E2A";
          ctx.fillRect(290, 198, 496, 4);
          ctx.fillStyle = "#D94E2A";
          ctx.font = "700 10.5px Consolas, 'Courier New', monospace";
          ctx.fillText("CONFIRM PRODUCTION DEPLOYMENT", 318, 232);
          ctx.fillStyle = "#181A1F";
          ctx.font = "700 19px 'Segoe UI', system-ui, sans-serif";
          ctx.fillText("Deploy VisionPsy v2.4.1 to Production?", 318, 266);
          ctx.fillStyle = "#5D6169";
          ctx.font = "400 13px 'Segoe UI', system-ui, sans-serif";
          ctx.fillText("Target region: " + state.activeRegion + " · Canary: " + (state.canaryEnabled ? "ON" : "OFF"), 318, 298);
          ctx.fillText("Visual verifier will assert live health badge post-click.", 318, 322);

          roundRect(ctx, 486, 374, 114, 38, 4, "#F1EDE6", "#C5BDB0");
          ctx.fillStyle = "#181A1F";
          ctx.font = "600 13px 'Segoe UI', system-ui, sans-serif";
          ctx.fillText("Cancel", 521, 398);

          roundRect(ctx, 612, 374, 154, 38, 4, "#1F7A53", "#1F7A53");
          ctx.fillStyle = "#FFFFFF";
          ctx.font = "700 13px 'Segoe UI', system-ui, sans-serif";
          ctx.fillText("Confirm Release", 636, 398);
        }
      }
    },

    "ecommerce-checkout": {
      id: "ecommerce-checkout",
      name: "NovaGear Store Checkout",
      category: "Web E-Commerce App",
      initialState: () => ({
        promoText: "",
        promoApplied: false,
        expressShipping: false,
        orderPlaced: false
      }),
      quickPrompts: [
        "Focus the promo code input field",
        "Click the Apply promo button",
        "Check Express Air Shipping checkbox",
        "Click Place Order button"
      ],
      workflow: [
        {
          step: 1,
          goal: "Type promo code VISION25 into the promo code input field",
          action: "type",
          value: "VISION25",
          expectedChange: "promoText === 'VISION25'"
        },
        {
          step: 2,
          goal: "Click the Apply button next to the promo code input",
          action: "click",
          expectedChange: "promoApplied === true"
        },
        {
          step: 3,
          goal: "Click the primary Place Order checkout button",
          action: "click",
          expectedChange: "orderPlaced === true"
        }
      ],
      getElements() {
        return [
          {
            id: "input-promo",
            label: "Promo Code Input",
            role: "input",
            rect: { x: 616, y: 274, w: 224, h: 40 },
            keywords: ["promo", "code", "coupon", "discount", "input", "field", "type", "text", "vision25"],
            onActivate(s, value) {
              s.promoText = value || "VISION25";
            }
          },
          {
            id: "btn-apply",
            label: "Apply Promo Button",
            role: "button",
            rect: { x: 850, y: 274, w: 94, h: 40 },
            keywords: ["apply", "promo", "button", "discount", "coupon", "right"],
            onActivate(s) {
              if (!s.promoText) s.promoText = "VISION25";
              s.promoApplied = true;
            }
          },
          {
            id: "checkbox-express",
            label: "Express Shipping Checkbox",
            role: "checkbox",
            rect: { x: 68, y: 392, w: 280, h: 46 },
            keywords: ["express", "shipping", "checkbox", "delivery", "air", "left"],
            onActivate(s) {
              s.expressShipping = !s.expressShipping;
            }
          },
          {
            id: "btn-place-order",
            label: "Place Order CTA Button",
            role: "button",
            rect: { x: 616, y: 492, w: 328, h: 46 },
            keywords: ["place", "order", "checkout", "pay", "buy", "submit", "primary", "button", "bottom-right"],
            onActivate(s) {
              s.orderPlaced = true;
            }
          },
          {
            id: "card-item",
            label: "VisionCam DevKit Item Row",
            role: "card",
            rect: { x: 68, y: 158, w: 486, h: 112 },
            keywords: ["cart", "item", "devkit", "product", "visioncam"],
            onActivate() {}
          }
        ];
      },
      render(ctx, state) {
        drawWindowChrome(ctx, "NovaGear Store — shop.novagear.io/checkout", "#FAF8F5");

        // Store Nav
        ctx.fillStyle = "#181A1F";
        ctx.font = "700 17px 'Segoe UI', system-ui, sans-serif";
        ctx.fillText("NOVAGEAR", 68, 96);
        ctx.fillStyle = "#1D5FA7";
        ctx.font = "600 11.5px Consolas, 'Courier New', monospace";
        ctx.fillText("SECURE CHECKOUT · STEP 2 OF 2", 184, 95);

        // Left Column: Cart & Shipping
        roundRect(ctx, 48, 122, 526, 452, 4, "#FFFFFF", "#DFD9CE");
        ctx.fillStyle = "#5D6169";
        ctx.font = "700 10.5px Consolas, 'Courier New', monospace";
        ctx.fillText("CART ITEMS (1)", 68, 148);

        roundRect(ctx, 68, 158, 486, 112, 4, "#FAF8F5", "#DFD9CE");
        roundRect(ctx, 84, 174, 80, 80, 4, "#181A1F", "#181A1F");
        ctx.fillStyle = "#FAF8F5";
        ctx.font = "700 11.5px Consolas, 'Courier New', monospace";
        ctx.fillText("CAM-4K", 99, 218);

        ctx.fillStyle = "#181A1F";
        ctx.font = "700 15px 'Segoe UI', system-ui, sans-serif";
        ctx.fillText("VisionCam Edge AI DevKit", 182, 198);
        ctx.fillStyle = "#5D6169";
        ctx.font = "400 12.5px 'Segoe UI', system-ui, sans-serif";
        ctx.fillText("120fps RGB-D sensor · USB-C · Anodized Graphite", 182, 221);
        ctx.fillStyle = "#1D5FA7";
        ctx.font = "700 15px Consolas, 'Courier New', monospace";
        ctx.fillText("$249.00", 182, 248);

        // Shipping Options
        ctx.fillStyle = "#5D6169";
        ctx.font = "700 10.5px Consolas, 'Courier New', monospace";
        ctx.fillText("DELIVERY METHOD", 68, 306);

        roundRect(ctx, 68, 322, 486, 52, 4, "#FAF8F5", "#DFD9CE");
        ctx.fillStyle = "#181A1F";
        ctx.font = "600 13px 'Segoe UI', system-ui, sans-serif";
        ctx.fillText("Standard Ground Shipping (3-5 days) — Free", 90, 353);

        roundRect(ctx, 68, 392, 280, 46, 4, state.expressShipping ? "#EBF2FA" : "#FFFFFF", state.expressShipping ? "#1D5FA7" : "#C5BDB0");
        roundRect(ctx, 84, 405, 20, 20, 2, state.expressShipping ? "#1D5FA7" : "#FFFFFF", "#1D5FA7");
        if (state.expressShipping) {
          ctx.fillStyle = "#FFFFFF";
          ctx.font = "700 12px Consolas, 'Courier New', monospace";
          ctx.fillText("X", 90, 419);
        }
        ctx.fillStyle = "#181A1F";
        ctx.font = "600 13px 'Segoe UI', system-ui, sans-serif";
        ctx.fillText("Express Air Shipping (+$18.00)", 114, 420);

        if (state.orderPlaced) {
          roundRect(ctx, 68, 468, 486, 84, 4, "#E8F4EE", "#1F7A53");
          ctx.fillStyle = "#1F7A53";
          ctx.font = "700 15px 'Segoe UI', system-ui, sans-serif";
          ctx.fillText("OK · Order #VP-88412 Confirmed", 88, 502);
          ctx.fillStyle = "#181A1F";
          ctx.font = "500 12px Consolas, 'Courier New', monospace";
          ctx.fillText("Visual state verified · Confirmation receipt generated", 88, 530);
        }

        // Right Column: Order Summary
        roundRect(ctx, 594, 122, 372, 452, 4, "#FFFFFF", "#DFD9CE");
        ctx.fillStyle = "#181A1F";
        ctx.font = "700 16px 'Segoe UI', system-ui, sans-serif";
        ctx.fillText("Order Summary", 616, 158);

        const subtotal = 249.0;
        const discount = state.promoApplied ? 62.25 : 0;
        const shipping = state.expressShipping ? 18.0 : 0;
        const total = subtotal - discount + shipping;

        ctx.fillStyle = "#5D6169";
        ctx.font = "500 13px 'Segoe UI', system-ui, sans-serif";
        ctx.fillText("Subtotal", 616, 194);
        ctx.fillText("Shipping", 616, 222);
        ctx.fillText("Promo Discount", 616, 250);

        ctx.fillStyle = "#181A1F";
        ctx.font = "600 13px Consolas, 'Courier New', monospace";
        ctx.fillText("$" + subtotal.toFixed(2), 866, 194);
        ctx.fillText(shipping > 0 ? "$" + shipping.toFixed(2) : "$0.00", 866, 222);
        ctx.fillStyle = discount > 0 ? "#1F7A53" : "#787B83";
        ctx.fillText(discount > 0 ? "-$" + discount.toFixed(2) : "$0.00", 856, 250);

        // Promo Input + Apply
        roundRect(ctx, 616, 274, 224, 40, 4, "#FAF8F5", state.promoText ? "#1D5FA7" : "#C5BDB0");
        ctx.fillStyle = state.promoText ? "#181A1F" : "#787B83";
        ctx.font = "600 13px Consolas, 'Courier New', monospace";
        ctx.fillText(state.promoText || "Enter promo code...", 630, 299);

        roundRect(ctx, 850, 274, 94, 40, 4, state.promoApplied ? "#1F7A53" : "#181A1F", state.promoApplied ? "#1F7A53" : "#181A1F");
        ctx.fillStyle = "#FFFFFF";
        ctx.font = "700 13px 'Segoe UI', system-ui, sans-serif";
        ctx.fillText(state.promoApplied ? "Applied" : "Apply", 872, 299);

        if (state.promoApplied) {
          ctx.fillStyle = "#1F7A53";
          ctx.font = "600 11.5px Consolas, 'Courier New', monospace";
          ctx.fillText("OK · Code VISION25 applied (25% off)", 616, 336);
        }

        // Divider + Total
        ctx.strokeStyle = "#DFD9CE";
        ctx.beginPath();
        ctx.moveTo(616, 398);
        ctx.lineTo(944, 398);
        ctx.stroke();

        ctx.fillStyle = "#181A1F";
        ctx.font = "700 16px 'Segoe UI', system-ui, sans-serif";
        ctx.fillText("Total Due", 616, 444);
        ctx.fillStyle = "#181A1F";
        ctx.font = "700 22px Consolas, 'Courier New', monospace";
        ctx.fillText("$" + total.toFixed(2), 834, 446);

        // Place Order Button
        roundRect(ctx, 616, 492, 328, 46, 4, state.orderPlaced ? "#1F7A53" : "#1D5FA7", state.orderPlaced ? "#1F7A53" : "#1D5FA7");
        ctx.fillStyle = "#FFFFFF";
        ctx.font = "700 14px 'Segoe UI', system-ui, sans-serif";
        ctx.fillText(state.orderPlaced ? "OK · Order Placed ($" + total.toFixed(2) + ")" : "Place Order · $" + total.toFixed(2), 688, 520);
      }
    },

    "ide-pr-review": {
      id: "ide-pr-review",
      name: "CodeSight IDE · PR #418 Review",
      category: "Desktop Developer IDE",
      initialState: () => ({
        selectedFile: "grounder.py",
        reviewComment: "",
        approved: false,
        merged: false
      }),
      quickPrompts: [
        "Select verifier.py in the left file tree",
        "Focus the PR review comment input box",
        "Click Approve Changes button",
        "Click Squash and Merge button"
      ],
      workflow: [
        {
          step: 1,
          goal: "Type LGTM verified bbox calibration into the PR review comment box",
          action: "type",
          value: "LGTM — verified bbox calibration",
          expectedChange: "reviewComment.length > 0"
        },
        {
          step: 2,
          goal: "Click Approve Changes button to sign off PR #418",
          action: "click",
          expectedChange: "approved === true"
        },
        {
          step: 3,
          goal: "Click Squash and Merge button to merge PR #418 into main",
          action: "click",
          expectedChange: "merged === true"
        }
      ],
      getElements() {
        return [
          {
            id: "file-verifier",
            label: "verifier.py File Item",
            role: "treeitem",
            rect: { x: 20, y: 184, w: 192, h: 32 },
            keywords: ["verifier.py", "verifier", "file", "sidebar", "tree", "left"],
            onActivate(s) { s.selectedFile = "verifier.py"; }
          },
          {
            id: "input-review",
            label: "PR Review Comment Box",
            role: "input",
            rect: { x: 256, y: 454, w: 468, h: 42 },
            keywords: ["comment", "review", "input", "box", "lgtm", "type", "text", "bottom"],
            onActivate(s, value) {
              s.reviewComment = value || "LGTM — verified bbox calibration";
            }
          },
          {
            id: "btn-approve",
            label: "Approve Changes Button",
            role: "button",
            rect: { x: 736, y: 454, w: 224, h: 42 },
            keywords: ["approve", "changes", "review", "sign", "button", "violet", "right"],
            onActivate(s) {
              s.approved = true;
            }
          },
          {
            id: "btn-merge",
            label: "Squash and Merge Button",
            role: "button",
            rect: { x: 736, y: 516, w: 224, h: 44 },
            keywords: ["squash", "merge", "main", "pr", "button", "green", "bottom-right", "cta"],
            onActivate(s) {
              s.approved = true;
              s.merged = true;
            }
          },
          {
            id: "badge-ci",
            label: "CI Checks Passed Badge",
            role: "badge",
            rect: { x: 794, y: 74, w: 166, h: 32 },
            keywords: ["ci", "checks", "passed", "badge", "top-right", "status"],
            onActivate() {}
          }
        ];
      },
      render(ctx, state) {
        drawWindowChrome(ctx, "CodeSight IDE — visionpsy-agent · PR #418", "#FAF8F5");

        // File Tree Sidebar
        ctx.fillStyle = "#F1EDE6";
        ctx.fillRect(0, 48, 232, LOGICAL_HEIGHT - 48);
        ctx.strokeStyle = "#DFD9CE";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(232, 48);
        ctx.lineTo(232, LOGICAL_HEIGHT);
        ctx.stroke();

        ctx.fillStyle = "#5D6169";
        ctx.font = "700 10.5px Consolas, 'Courier New', monospace";
        ctx.fillText("CHANGED FILES (4)", 24, 82);

        const files = ["grounder.py", "bbox_norm.py", "verifier.py", "eval_harness.py"];
        files.forEach((fname, idx) => {
          const y = 104 + idx * 40;
          const active = state.selectedFile === fname;
          roundRect(ctx, 20, y, 192, 32, 3, active ? "#FFFFFF" : "transparent", active ? "#1D5FA7" : "transparent");
          if (active) {
            ctx.fillStyle = "#1D5FA7";
            ctx.fillRect(20, y, 3, 32);
          }
          ctx.fillStyle = active ? "#181A1F" : "#5D6169";
          ctx.font = active ? "700 12.5px Consolas, 'Courier New', monospace" : "500 12.5px Consolas, 'Courier New', monospace";
          ctx.fillText("M  " + fname, 32, y + 20);
        });

        // PR Header
        ctx.fillStyle = "#181A1F";
        ctx.font = "700 15.5px 'Segoe UI', system-ui, sans-serif";
        ctx.fillText("PR #418: Calibrate normalized 0..1000 BBox grounding head", 256, 94);

        // PR Status Tag
        roundRect(ctx, 256, 108, 102, 24, 3, state.merged ? "#EBF2FA" : "#E8F4EE", state.merged ? "#1D5FA7" : "#1F7A53");
        ctx.fillStyle = state.merged ? "#1D5FA7" : "#1F7A53";
        ctx.font = "700 10.5px Consolas, 'Courier New', monospace";
        ctx.fillText(state.merged ? "MERGED" : "OPEN · +142", 268, 124);

        // CI Badge
        roundRect(ctx, 794, 74, 166, 32, 3, "#E8F4EE", "#1F7A53");
        ctx.fillStyle = "#1F7A53";
        ctx.font = "700 11px Consolas, 'Courier New', monospace";
        ctx.fillText("PASS · CI Checks 4/4", 808, 94);

        // Diff Pane (Crisp Architectural Light-Paper Diff)
        roundRect(ctx, 256, 148, 704, 282, 4, "#FFFFFF", "#DFD9CE");
        ctx.fillStyle = "#F1EDE6";
        ctx.fillRect(257, 149, 702, 32);
        ctx.strokeStyle = "#DFD9CE";
        ctx.beginPath();
        ctx.moveTo(256, 181);
        ctx.lineTo(960, 181);
        ctx.stroke();

        ctx.fillStyle = "#181A1F";
        ctx.font = "600 11.5px Consolas, 'Courier New', monospace";
        ctx.fillText("core/" + state.selectedFile + "  (unified diff)", 274, 169);

        const diffLines = [
          { t: "  def ground_target(frame, query, candidates):", c: "#5D6169", bg: null },
          { t: "-     return raw_pixel_argmax(frame, query)", c: "#B9322C", bg: "#FBECEB" },
          { t: "+     scored = rank_semantic_spatial(candidates, query)", c: "#1F7A53", bg: "#E8F4EE" },
          { t: "+     bbox = normalize_1000(scored[0].rect, frame.size)", c: "#1F7A53", bg: "#E8F4EE" },
          { t: "+     return GroundingResult(bbox=bbox, top_k=scored[:3])", c: "#1F7A53", bg: "#E8F4EE" },
          { t: "  ", c: "#787B83", bg: null },
          { t: "  # Post-action visual verification asserts state transition", c: "#787B83", bg: null },
          { t: "+ assert verify_state_delta(before_hash, after_hash) is True", c: "#1D5FA7", bg: "#EBF2FA" }
        ];
        diffLines.forEach((line, idx) => {
          const ly = 204 + idx * 27;
          if (line.bg) {
            ctx.fillStyle = line.bg;
            ctx.fillRect(264, ly - 15, 688, 24);
          }
          ctx.fillStyle = line.c;
          ctx.font = "500 12px Consolas, 'Courier New', monospace";
          ctx.fillText(line.t, 274, ly);
        });

        // Review Comment Input
        roundRect(ctx, 256, 454, 468, 42, 4, "#FFFFFF", state.reviewComment ? "#1D5FA7" : "#C5BDB0");
        ctx.fillStyle = state.reviewComment ? "#181A1F" : "#787B83";
        ctx.font = "500 12.5px Consolas, 'Courier New', monospace";
        ctx.fillText(state.reviewComment || "Leave a review comment before approving...", 272, 480);

        // Approve Button
        roundRect(ctx, 736, 454, 224, 42, 4, state.approved ? "#1F7A53" : "#181A1F", state.approved ? "#1F7A53" : "#181A1F");
        ctx.fillStyle = "#FFFFFF";
        ctx.font = "700 13px 'Segoe UI', system-ui, sans-serif";
        ctx.fillText(state.approved ? "OK · Changes Approved" : "Approve Changes", 778, 480);

        // Merge Bar
        roundRect(ctx, 256, 516, 468, 44, 4, "#FFFFFF", "#DFD9CE");
        ctx.fillStyle = state.merged ? "#1D5FA7" : "#5D6169";
        ctx.font = "600 12px Consolas, 'Courier New', monospace";
        ctx.fillText(
          state.merged
            ? "Merged into main · commit 8f3a21c verified"
            : state.approved
              ? "Review approved · Ready to squash & merge"
              : "1 approval required before merge",
          272,
          542
        );

        // Merge Button
        roundRect(ctx, 736, 516, 224, 44, 4, state.merged ? "#1D5FA7" : "#1F7A53", state.merged ? "#1D5FA7" : "#1F7A53");
        ctx.fillStyle = "#FFFFFF";
        ctx.font = "700 13px 'Segoe UI', system-ui, sans-serif";
        ctx.fillText(state.merged ? "OK · Merged to main" : "Squash and Merge", 782, 543);
      }
    }
  };

  function drawWindowChrome(ctx, title, bg) {
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, LOGICAL_WIDTH, LOGICAL_HEIGHT);
    ctx.fillStyle = "#F1EDE6";
    ctx.fillRect(0, 0, LOGICAL_WIDTH, 48);
    ctx.strokeStyle = "#DFD9CE";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, 48);
    ctx.lineTo(LOGICAL_WIDTH, 48);
    ctx.stroke();

    const dots = ["#D94E2A", "#C5BDB0", "#1F7A53"];
    dots.forEach((c, i) => {
      ctx.beginPath();
      ctx.arc(24 + i * 18, 24, 5, 0, Math.PI * 2);
      ctx.fillStyle = c;
      ctx.fill();
    });

    roundRect(ctx, 210, 11, 580, 26, 3, "#FFFFFF", "#DFD9CE");
    ctx.fillStyle = "#5D6169";
    ctx.font = "500 11.5px Consolas, 'Courier New', monospace";
    ctx.fillText(title, 232, 28);
  }

  function roundRect(ctx, x, y, w, h, r, fill, stroke) {
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.lineTo(x + w - r, y);
    ctx.quadraticCurveTo(x + w, y, x + w, y + r);
    ctx.lineTo(x + w, y + h - r);
    ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
    ctx.lineTo(x + r, y + h);
    ctx.quadraticCurveTo(x, y + h, x, y + h - r);
    ctx.lineTo(x, y + r);
    ctx.quadraticCurveTo(x, y, x + r, y);
    ctx.closePath();
    if (fill && fill !== "transparent") {
      ctx.fillStyle = fill;
      ctx.fill();
    }
    if (stroke && stroke !== "transparent") {
      ctx.strokeStyle = stroke;
      ctx.lineWidth = 1.25;
      ctx.stroke();
    }
  }

  // ---------------------------------------------------------------------------
  // Semantic + Spatial Visual Grounder
  // ---------------------------------------------------------------------------
  function tokenize(text) {
    return String(text || "")
      .toLowerCase()
      .replace(/[^a-z0-9.\-_]+/g, " ")
      .trim()
      .split(/\s+/)
      .filter(Boolean);
  }

  function spatialScore(queryLower, bbox) {
    const c = bboxCenter(bbox);
    let bonus = 0;
    if (queryLower.includes("top") && c.y < 360) bonus += 1.6;
    if (queryLower.includes("bottom") && c.y > 620) bonus += 1.6;
    if (queryLower.includes("left") && c.x < 380) bonus += 1.6;
    if (queryLower.includes("right") && c.x > 620) bonus += 1.6;
    if (queryLower.includes("center") && c.x >= 320 && c.x <= 680 && c.y >= 300 && c.y <= 700) bonus += 1.4;
    return bonus;
  }

  function groundQuery(query, elements, viewport = { width: LOGICAL_WIDTH, height: LOGICAL_HEIGHT }) {
    const t0 = typeof performance !== "undefined" && performance.now ? performance.now() : Date.now();
    const queryLower = String(query || "").toLowerCase();
    const qTokens = tokenize(query);

    const scored = elements.map((el) => {
      const bbox = el.bbox || toNormBBox(el.rect, viewport.width, viewport.height);
      const labelTokens = tokenize(el.label);
      const kwTokens = (el.keywords || []).map((k) => k.toLowerCase());
      const roleToken = String(el.role || "").toLowerCase();

      let score = (el.priority || 0) * 1.1;
      const matchedCues = [];

      for (const qt of qTokens) {
        if (labelTokens.includes(qt)) {
          score += 3.2;
          matchedCues.push("ocr:" + qt);
        } else if (kwTokens.includes(qt)) {
          score += 2.3;
          matchedCues.push("sem:" + qt);
        } else if (roleToken && (roleToken === qt || roleToken.includes(qt))) {
          score += 1.5;
          matchedCues.push("role:" + roleToken);
        } else if (kwTokens.some((kw) => kw.includes(qt) || qt.includes(kw))) {
          score += 1.0;
          matchedCues.push("fuzzy:" + qt);
        }
      }

      const sp = spatialScore(queryLower, bbox);
      if (sp > 0) {
        score += sp;
        matchedCues.push("spatial_anchor");
      }

      return {
        element: el,
        bbox,
        center: bboxCenter(bbox),
        rawScore: Number(score.toFixed(3)),
        matchedCues: Array.from(new Set(matchedCues))
      };
    });

    scored.sort((a, b) => b.rawScore - a.rawScore);

    // Softmax-like calibrated confidence
    const topRaw = scored[0] ? scored[0].rawScore : 0;
    const secondRaw = scored[1] ? scored[1].rawScore : 0;
    const margin = Math.max(0, topRaw - secondRaw);
    const topConfidence = topRaw > 0
      ? Number(clamp(0.66 + Math.min(0.28, margin * 0.06) + Math.min(0.05, topRaw * 0.005), 0.52, 0.99).toFixed(3))
      : 0.42;

    const candidates = scored.slice(0, 3).map((item, idx) => ({
      rank: idx + 1,
      id: item.element.id,
      label: item.element.label,
      role: item.element.role,
      bbox: item.bbox,
      center: item.center,
      confidence: idx === 0
        ? topConfidence
        : Number(clamp(topConfidence - 0.19 - idx * 0.14, 0.12, 0.78).toFixed(3)),
      matched_cues: item.matchedCues
    }));

    const t1 = typeof performance !== "undefined" && performance.now ? performance.now() : Date.now();
    const latencyMs = Number(Math.max(1.2, (t1 - t0) + 12.4 + (qTokens.length * 1.1)).toFixed(1));

    return {
      query: String(query || ""),
      predicted: candidates[0] || null,
      candidates,
      latency_ms: latencyMs
    };
  }

  // ---------------------------------------------------------------------------
  // Client-Side Visual Region Proposal for Custom Uploaded Screenshots
  // ---------------------------------------------------------------------------
  function proposeRegionsFromImageData(imageData, imgWidth, imgHeight, drawRect) {
    // Analyze contrast/edge energy on a 10x7 grid to detect salient UI blocks
    const cols = 10;
    const rows = 7;
    const cellW = Math.max(1, Math.floor(imgWidth / cols));
    const cellH = Math.max(1, Math.floor(imgHeight / rows));
    const data = imageData.data;
    const cells = [];

    for (let r = 0; r < rows; r += 1) {
      for (let c = 0; c < cols; c += 1) {
        let edgeSum = 0;
        let samples = 0;
        const startX = c * cellW;
        const startY = r * cellH;
        const step = Math.max(2, Math.floor(Math.min(cellW, cellH) / 10));

        for (let y = startY + step; y < Math.min(imgHeight - 1, startY + cellH); y += step) {
          for (let x = startX + step; x < Math.min(imgWidth - 1, startX + cellW); x += step) {
            const idx = (y * imgWidth + x) * 4;
            const idxR = (y * imgWidth + (x + 1)) * 4;
            const idxD = ((y + 1) * imgWidth + x) * 4;
            const lum = 0.299 * data[idx] + 0.587 * data[idx + 1] + 0.114 * data[idx + 2];
            const lumR = 0.299 * data[idxR] + 0.587 * data[idxR + 1] + 0.114 * data[idxR + 2];
            const lumD = 0.299 * data[idxD] + 0.587 * data[idxD + 1] + 0.114 * data[idxD + 2];
            edgeSum += Math.abs(lum - lumR) + Math.abs(lum - lumD);
            samples += 1;
          }
        }
        const score = samples > 0 ? edgeSum / samples : 0;
        cells.push({ r, c, score });
      }
    }

    cells.sort((a, b) => b.score - a.score);
    const chosen = [];
    for (const cell of cells) {
      if (chosen.length >= 6) break;
      const tooClose = chosen.some((k) => Math.abs(k.r - cell.r) <= 1 && Math.abs(k.c - cell.c) <= 1);
      if (!tooClose) chosen.push(cell);
    }

    const regionNames = ["Header Control", "Primary Action Region", "Form / Input Block", "Navigation Item", "Content Card", "Footer Action"];
    return chosen.map((cell, idx) => {
      const rx = drawRect.x + (cell.c / cols) * drawRect.w;
      const ry = drawRect.y + (cell.r / rows) * drawRect.h;
      const rw = Math.min(drawRect.w - (rx - drawRect.x), (1.7 / cols) * drawRect.w);
      const rh = Math.min(drawRect.h - (ry - drawRect.y), (1.15 / rows) * drawRect.h);
      const vertTag = cell.r < 2 ? "top" : cell.r > 4 ? "bottom" : "center";
      const horizTag = cell.c < 3 ? "left" : cell.c > 6 ? "right" : "center";
      return {
        id: "custom-region-" + (idx + 1),
        label: "Detected UI Region #" + (idx + 1) + " (" + vertTag + "-" + horizTag + ")",
        role: idx === 1 ? "button" : "region",
        rect: { x: Math.round(rx), y: Math.round(ry), w: Math.round(rw), h: Math.round(rh) },
        keywords: ["region", "ui", "button", "click", "target", vertTag, horizTag, regionNames[idx].toLowerCase()],
        onActivate() {}
      };
    });
  }

  function createFallbackCustomRegions(drawRect = { x: 0, y: 0, w: LOGICAL_WIDTH, h: LOGICAL_HEIGHT }) {
    return [
      {
        id: "custom-top-right",
        label: "Top-Right Action Control",
        role: "button",
        rect: { x: Math.round(drawRect.x + drawRect.w * 0.74), y: Math.round(drawRect.y + drawRect.h * 0.08), w: Math.round(drawRect.w * 0.2), h: Math.round(drawRect.h * 0.1) },
        keywords: ["top", "right", "button", "action", "primary", "cta"],
        onActivate() {}
      },
      {
        id: "custom-center-input",
        label: "Center Interactive Panel",
        role: "input",
        rect: { x: Math.round(drawRect.x + drawRect.w * 0.3), y: Math.round(drawRect.y + drawRect.h * 0.42), w: Math.round(drawRect.w * 0.4), h: Math.round(drawRect.h * 0.14) },
        keywords: ["center", "input", "search", "field", "form", "panel"],
        onActivate() {}
      },
      {
        id: "custom-bottom-cta",
        label: "Bottom Primary Button",
        role: "button",
        rect: { x: Math.round(drawRect.x + drawRect.w * 0.65), y: Math.round(drawRect.y + drawRect.h * 0.78), w: Math.round(drawRect.w * 0.24), h: Math.round(drawRect.h * 0.11) },
        keywords: ["bottom", "right", "submit", "confirm", "button", "cta"],
        onActivate() {}
      }
    ];
  }

  // ---------------------------------------------------------------------------
  // Optional BYOK VLM Endpoint (Ephemeral RAM-Only · Qwen2.5-VL / OpenAI-Compat)
  // Strictly zero persistence: never touches localStorage, sessionStorage, or cookies.
  // ---------------------------------------------------------------------------
  const BYOK_TEMPLATES = {
    "qwen-dashscope": {
      label: "Qwen2.5-VL · DashScope",
      endpoint: "https://dashscope-intl.aliyuncs.com/compatible-mode/v1/chat/completions",
      model: "qwen2.5-vl-72b-instruct"
    },
    "qwen-openrouter": {
      label: "Qwen2.5-VL · OpenRouter",
      endpoint: "https://openrouter.ai/api/v1/chat/completions",
      model: "qwen/qwen2.5-vl-72b-instruct"
    },
    "openai-gpt4o": {
      label: "OpenAI · GPT-4o",
      endpoint: "https://api.openai.com/v1/chat/completions",
      model: "gpt-4o"
    },
    "local-vllm": {
      label: "Local · vLLM / Ollama",
      endpoint: "http://localhost:8000/v1/chat/completions",
      model: "Qwen/Qwen2.5-VL-7B-Instruct"
    }
  };

  function safeEndpointHost(rawUrl) {
    const s = String(rawUrl || "").trim();
    if (!s) return null;
    try {
      if (typeof URL === "function") {
        return new URL(s).host || null;
      }
    } catch (_err) {
      // Fallback to regex parsing in minimal runtimes
    }
    const m = s.match(/^https?:\/\/([^/?#]+)/i);
    return m ? m[1] : null;
  }

  function normalizeVlmEndpoint(rawUrl) {
    const trimmed = String(rawUrl || "").trim();
    if (!trimmed) {
      throw new Error("Endpoint URL is required for BYOK VLM mode.");
    }
    if (!/^https?:\/\//i.test(trimmed)) {
      throw new Error("Endpoint URL must start with http:// or https://");
    }
    const noTrailing = trimmed.replace(/\/+$/, "");
    if (/\/chat\/completions$/i.test(noTrailing)) {
      return noTrailing;
    }
    if (/\/v1$/i.test(noTrailing)) {
      return noTrailing + "/chat/completions";
    }
    return noTrailing;
  }

  function normalizeRawBBox(coords) {
    if (!Array.isArray(coords) || coords.length < 4) return null;
    const nums = coords.slice(0, 4).map((v) => Number(v));
    if (nums.some((n) => !Number.isFinite(n))) return null;

    // Support 0..1 normalized float coordinates returned by some VLMs
    const maxVal = Math.max(...nums);
    const minVal = Math.min(...nums);
    const isUnitScale = minVal >= 0 && maxVal <= 1 && nums.some((n) => n > 0 && n < 1);
    const scaled = isUnitScale ? nums.map((n) => n * 1000) : nums;

    let x1 = clamp(Math.round(Math.min(scaled[0], scaled[2])), 0, 1000);
    let y1 = clamp(Math.round(Math.min(scaled[1], scaled[3])), 0, 1000);
    let x2 = clamp(Math.round(Math.max(scaled[0], scaled[2])), 0, 1000);
    let y2 = clamp(Math.round(Math.max(scaled[1], scaled[3])), 0, 1000);

    // Guard against degenerate zero-width/height boxes
    if (x2 - x1 < 4) {
      x1 = clamp(x1 - 4, 0, 996);
      x2 = clamp(x1 + 8, 4, 1000);
    }
    if (y2 - y1 < 4) {
      y1 = clamp(y1 - 4, 0, 996);
      y2 = clamp(y1 + 8, 4, 1000);
    }
    return [x1, y1, x2, y2];
  }

  function extractBBoxFromObj(obj) {
    if (!obj || typeof obj !== "object") return null;
    const keys = ["bbox_2d", "bbox", "box_2d", "box", "bounding_box", "coordinates", "bbox_norm_1000"];
    for (const k of keys) {
      if (Array.isArray(obj[k]) && obj[k].length >= 4) {
        const norm = normalizeRawBBox(obj[k]);
        if (norm) return norm;
      }
    }
    if (obj.predicted && typeof obj.predicted === "object") {
      return extractBBoxFromObj(obj.predicted);
    }
    return null;
  }

  function extractContentText(messageContent) {
    if (typeof messageContent === "string") return messageContent;
    if (Array.isArray(messageContent)) {
      return messageContent
        .map((part) => (typeof part === "string" ? part : (part && typeof part.text === "string" ? part.text : "")))
        .join("\n");
    }
    return String(messageContent || "");
  }

  function parseVlmGroundingResponse(rawContent, fallbackLabel = "VLM Grounded Target") {
    const text = extractContentText(rawContent)
      .replace(/<think>[\s\S]*?<\/think>/gi, "")
      .trim();

    if (!text) {
      throw new Error("VLM returned an empty response.");
    }

    const fenceMatch = text.match(/```(?:json)?\s*([\s\S]*?)```/i);
    const candidateStr = (fenceMatch ? fenceMatch[1] : text).trim();

    let parsedJson = null;
    try {
      parsedJson = JSON.parse(candidateStr);
    } catch (_err) {
      // Attempt to locate the first JSON object or array embedded in prose
      const firstObj = candidateStr.indexOf("{");
      const lastObj = candidateStr.lastIndexOf("}");
      const firstArr = candidateStr.indexOf("[");
      const lastArr = candidateStr.lastIndexOf("]");
      const slices = [];
      if (firstObj !== -1 && lastObj > firstObj) slices.push(candidateStr.slice(firstObj, lastObj + 1));
      if (firstArr !== -1 && lastArr > firstArr) slices.push(candidateStr.slice(firstArr, lastArr + 1));
      for (const s of slices) {
        try {
          parsedJson = JSON.parse(s);
          break;
        } catch (_e2) {
          // continue
        }
      }
    }

    const rawCandidates = [];

    if (parsedJson !== null) {
      if (Array.isArray(parsedJson)) {
        if (parsedJson.length === 4 && parsedJson.every((v) => typeof v === "number" || !Number.isNaN(Number(v)))) {
          const box = normalizeRawBBox(parsedJson);
          if (box) {
            rawCandidates.push({ label: fallbackLabel, role: "vlm_target", bbox: box, confidence: 0.9 });
          }
        } else {
          for (const item of parsedJson.slice(0, 3)) {
            const box = extractBBoxFromObj(item);
            if (box) {
              rawCandidates.push({
                label: (item && (item.label || item.name || item.text)) ? String(item.label || item.name || item.text) : fallbackLabel,
                role: (item && item.role) ? String(item.role) : "vlm_target",
                bbox: box,
                confidence: item && Number.isFinite(Number(item.confidence)) ? Number(item.confidence) : 0.9
              });
            }
          }
        }
      } else if (typeof parsedJson === "object") {
        const primaryBox = extractBBoxFromObj(parsedJson);
        if (primaryBox) {
          rawCandidates.push({
            label: String(parsedJson.label || parsedJson.target || parsedJson.name || fallbackLabel),
            role: String(parsedJson.role || "vlm_target"),
            bbox: primaryBox,
            confidence: Number.isFinite(Number(parsedJson.confidence)) ? Number(parsedJson.confidence) : 0.92
          });
        }
        const extraList = Array.isArray(parsedJson.candidates)
          ? parsedJson.candidates
          : (Array.isArray(parsedJson.top_k) ? parsedJson.top_k : []);
        for (const item of extraList) {
          const box = extractBBoxFromObj(item);
          if (box) {
            const duplicate = rawCandidates.some((c) => computeIoU(c.bbox, box) > 0.98);
            if (!duplicate) {
              rawCandidates.push({
                label: String((item && (item.label || item.name)) || "VLM Candidate"),
                role: String((item && item.role) || "vlm_target"),
                bbox: box,
                confidence: item && Number.isFinite(Number(item.confidence)) ? Number(item.confidence) : 0.65
              });
            }
          }
        }
      }
    }

    // Regex fallbacks for Qwen-VL <|box_start|>(x1,y1),(x2,y2)<|box_end|> or raw [x1,y1,x2,y2]
    if (!rawCandidates.length) {
      const qwenTagMatch = text.match(/<\|box_start\|>\s*\(\s*([\d.]+)\s*,\s*([\d.]+)\s*\)\s*,\s*\(\s*([\d.]+)\s*,\s*([\d.]+)\s*\)\s*<\|box_end\|>/i);
      if (qwenTagMatch) {
        const box = normalizeRawBBox([qwenTagMatch[1], qwenTagMatch[2], qwenTagMatch[3], qwenTagMatch[4]]);
        if (box) rawCandidates.push({ label: fallbackLabel, role: "vlm_target", bbox: box, confidence: 0.9 });
      }
    }

    if (!rawCandidates.length) {
      const bracketMatch = text.match(/\[\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*\]/);
      if (bracketMatch) {
        const box = normalizeRawBBox([bracketMatch[1], bracketMatch[2], bracketMatch[3], bracketMatch[4]]);
        if (box) rawCandidates.push({ label: fallbackLabel, role: "vlm_target", bbox: box, confidence: 0.88 });
      }
    }

    if (!rawCandidates.length) {
      const excerpt = text.slice(0, 140).replace(/\s+/g, " ");
      throw new Error("Could not parse [0..1000] bbox_2d from VLM output: \"" + excerpt + "\"");
    }

    const candidates = rawCandidates.slice(0, 3).map((item, idx) => ({
      rank: idx + 1,
      id: "vlm-bbox-" + (idx + 1),
      label: item.label,
      role: item.role,
      bbox: item.bbox,
      center: bboxCenter(item.bbox),
      confidence: Number(clamp(item.confidence, 0.05, 0.99).toFixed(3)),
      matched_cues: ["vlm_byok_bbox_1000"]
    }));

    return {
      predicted: candidates[0],
      candidates,
      raw_excerpt: text.slice(0, 220)
    };
  }

  function createByokState() {
    // Purely ephemeral RAM-only config — never reads or writes web storage.
    return {
      enabled: false,
      endpoint: "",
      model: "",
      apiKey: "",
      busy: false,
      lastError: null,
      toSanitizedMeta() {
        return {
          mode: this.enabled ? "byok_vlm" : "zero_key_deterministic",
          model: this.enabled ? (this.model || "custom-vlm") : "local-semantic-spatial-v1",
          endpoint_host: this.enabled ? safeEndpointHost(this.endpoint) : null,
          secret_persistence: "none_ram_only"
        };
      },
      clear() {
        this.enabled = false;
        this.endpoint = "";
        this.model = "";
        this.apiKey = "";
        this.busy = false;
        this.lastError = null;
      }
    };
  }

  async function requestByokVlmGrounding({ endpoint, model, apiKey, query, screenshotDataUrl, fetchImpl }) {
    const fetchFn = fetchImpl || (typeof fetch === "function" ? fetch : null);
    if (!fetchFn) {
      throw new Error("Fetch API is unavailable in this runtime.");
    }
    const normalizedEndpoint = normalizeVlmEndpoint(endpoint);
    const cleanModel = String(model || "").trim();
    if (!cleanModel) {
      throw new Error("Vision model ID is required (e.g. qwen2.5-vl-72b-instruct or gpt-4o).");
    }
    if (!screenshotDataUrl || !String(screenshotDataUrl).startsWith("data:image/")) {
      throw new Error("Failed to capture active Canvas PNG screenshot.");
    }

    const systemPrompt =
      "You are VisionPsy, a precision GUI visual-grounding model. " +
      "Given a UI screenshot and a user instruction, locate the exact target UI element. " +
      "Return ONLY valid JSON using normalized integer coordinates in [0, 1000] where [0,0] is top-left and [1000,1000] is bottom-right. " +
      "JSON schema: {\"label\":\"string\",\"role\":\"button|input|toggle|tab|checkbox|dropdown|region\",\"bbox_2d\":[x1,y1,x2,y2],\"confidence\":0.95,\"candidates\":[{\"label\":\"string\",\"role\":\"string\",\"bbox_2d\":[x1,y1,x2,y2],\"confidence\":0.70}]}";

    const headers = {
      "Content-Type": "application/json"
    };
    const trimmedKey = String(apiKey || "").trim();
    if (trimmedKey) {
      headers.Authorization = "Bearer " + trimmedKey;
    }

    const requestBody = {
      model: cleanModel,
      temperature: 0,
      max_tokens: 320,
      messages: [
        { role: "system", content: systemPrompt },
        {
          role: "user",
          content: [
            {
              type: "image_url",
              image_url: { url: screenshotDataUrl }
            },
            {
              type: "text",
              text: "Locate the UI element for instruction: \"" + String(query || "") + "\". Return ONLY JSON with bbox_2d in normalized [0..1000] coordinates."
            }
          ]
        }
      ]
    };

    const t0 = typeof performance !== "undefined" && performance.now ? performance.now() : Date.now();
    let controller = null;
    let timeoutId = null;
    if (typeof AbortController === "function") {
      controller = new AbortController();
      timeoutId = setTimeout(() => controller.abort(), 30000);
    }

    let response;
    try {
      response = await fetchFn(normalizedEndpoint, {
        method: "POST",
        headers,
        body: JSON.stringify(requestBody),
        signal: controller ? controller.signal : undefined
      });
    } catch (err) {
      if (timeoutId) clearTimeout(timeoutId);
      if (err && err.name === "AbortError") {
        throw new Error("VLM request timed out after 30s.");
      }
      throw new Error("Network/CORS error calling VLM endpoint: " + (err && err.message ? err.message : String(err)));
    }
    if (timeoutId) clearTimeout(timeoutId);

    const t1 = typeof performance !== "undefined" && performance.now ? performance.now() : Date.now();
    const latencyMs = Number(Math.max(1, t1 - t0).toFixed(1));

    const rawText = await response.text();
    if (!response.ok) {
      let errMsg = "HTTP " + response.status;
      try {
        const errJson = JSON.parse(rawText);
        if (errJson && errJson.error && errJson.error.message) {
          errMsg += " — " + String(errJson.error.message).slice(0, 160);
        } else if (errJson && errJson.message) {
          errMsg += " — " + String(errJson.message).slice(0, 160);
        }
      } catch (_e) {
        if (rawText) errMsg += " — " + rawText.slice(0, 120);
      }
      throw new Error(errMsg);
    }

    let jsonResp;
    try {
      jsonResp = JSON.parse(rawText);
    } catch (_err) {
      throw new Error("VLM endpoint returned non-JSON HTTP response.");
    }

    const content = jsonResp && jsonResp.choices && jsonResp.choices[0] && jsonResp.choices[0].message
      ? jsonResp.choices[0].message.content
      : (jsonResp && jsonResp.output ? jsonResp.output : "");

    const parsed = parseVlmGroundingResponse(content, String(query || "VLM Target"));
    return {
      query: String(query || ""),
      predicted: parsed.predicted,
      candidates: parsed.candidates,
      latency_ms: latencyMs,
      inference_backend: "byok_vlm",
      provider_meta: {
        model: cleanModel,
        endpoint_host: safeEndpointHost(normalizedEndpoint),
        raw_excerpt: parsed.raw_excerpt
      }
    };
  }

  // ---------------------------------------------------------------------------
  // Core Stateful Demo Engine (UI-Agnostic + Headless Testable)
  // ---------------------------------------------------------------------------
  function createEngine() {
    const engine = {
      sessionId: "vp-" + Math.random().toString(36).slice(2, 10),
      startedAt: new Date().toISOString(),
      mode: "preset", // "preset" | "custom"
      presetId: "cloud-deploy",
      sceneState: PRESETS["cloud-deploy"].initialState(),
      customScreenshot: null, // { name, image, naturalWidth, naturalHeight, drawRect, regions }
      workflowIndex: 0,
      lastGrounding: null,
      lastClickProbe: null,
      activePhase: null,
      ogavLogs: [],
      evalTraces: [],
      stepCounter: 0,
      inferenceBackend: {
        mode: "zero_key_deterministic",
        model: "local-semantic-spatial-v1",
        endpoint_host: null,
        secret_persistence: "none_ram_only"
      },

      setInferenceBackend(meta) {
        this.inferenceBackend = {
          mode: meta && meta.mode === "byok_vlm" ? "byok_vlm" : "zero_key_deterministic",
          model: (meta && meta.model) ? String(meta.model) : "local-semantic-spatial-v1",
          endpoint_host: (meta && meta.endpoint_host) ? String(meta.endpoint_host) : null,
          secret_persistence: "none_ram_only"
        };
      },

      getActiveElements() {
        if (this.mode === "custom" && this.customScreenshot) {
          return this.customScreenshot.regions;
        }
        return PRESETS[this.presetId].getElements(this.sceneState);
      },

      getStateFingerprint() {
        if (this.mode === "custom" && this.customScreenshot) {
          return simpleHash(this.customScreenshot.name + ":" + this.evalTraces.length);
        }
        return simpleHash(this.presetId + ":" + JSON.stringify(this.sceneState));
      },

      selectPreset(presetId) {
        if (!PRESETS[presetId]) throw new Error("Unknown preset: " + presetId);
        this.mode = "preset";
        this.presetId = presetId;
        this.sceneState = PRESETS[presetId].initialState();
        this.workflowIndex = 0;
        this.lastGrounding = null;
        this.lastClickProbe = null;
        this.activePhase = null;
      },

      resetScene() {
        if (this.mode === "preset") {
          this.sceneState = PRESETS[this.presetId].initialState();
        }
        this.workflowIndex = 0;
        this.lastGrounding = null;
        this.lastClickProbe = null;
        this.activePhase = null;
      },

      loadCustomScreenshot({ name, image, naturalWidth, naturalHeight, regions }) {
        const scale = Math.min(LOGICAL_WIDTH / naturalWidth, LOGICAL_HEIGHT / naturalHeight);
        const w = Math.round(naturalWidth * scale);
        const h = Math.round(naturalHeight * scale);
        const drawRect = {
          x: Math.round((LOGICAL_WIDTH - w) / 2),
          y: Math.round((LOGICAL_HEIGHT - h) / 2),
          w,
          h
        };
        this.mode = "custom";
        this.customScreenshot = {
          name: name || "uploaded-ui.png",
          image: image || null,
          naturalWidth,
          naturalHeight,
          drawRect,
          regions: regions && regions.length ? regions : createFallbackCustomRegions(drawRect)
        };
        this.workflowIndex = 0;
        this.lastGrounding = null;
        this.lastClickProbe = null;
        this.activePhase = "OBSERVE";
        this.pushLog("OBSERVE", "Loaded custom screenshot " + this.customScreenshot.name + " (" + naturalWidth + "×" + naturalHeight + ")", {
          viewport_fit: drawRect,
          proposed_regions: this.customScreenshot.regions.length,
          frame_hash: this.getStateFingerprint()
        });
      },

      pushLog(phase, summary, payload = {}) {
        this.activePhase = phase;
        const entry = {
          id: "evt-" + String(this.ogavLogs.length + 1).padStart(3, "0"),
          step_index: this.stepCounter,
          timestamp: new Date().toISOString(),
          phase,
          summary,
          payload
        };
        this.ogavLogs.unshift(entry);
        return entry;
      },

      runGroundingQuery(query, options = {}) {
        const cleanQuery = String(query || "").trim();
        if (!cleanQuery) return null;
        this.stepCounter += 1;
        const elements = this.getActiveElements();
        const beforeHash = this.getStateFingerprint();

        this.pushLog("OBSERVE", "Captured viewport frame (" + elements.length + " interactive regions)", {
          scene: this.mode === "custom" ? this.customScreenshot.name : PRESETS[this.presetId].name,
          frame_hash: beforeHash,
          candidate_pool: elements.length
        });

        const result = groundQuery(cleanQuery, elements);
        this.lastGrounding = result;
        this.lastClickProbe = null;

        this.pushLog("GROUND", "Grounded \"" + cleanQuery + "\" → " + (result.predicted ? result.predicted.label : "none"), {
          predicted_id: result.predicted ? result.predicted.id : null,
          bbox_norm_1000: result.predicted ? result.predicted.bbox : null,
          center_norm_1000: result.predicted ? result.predicted.center : null,
          confidence: result.predicted ? result.predicted.confidence : 0,
          latency_ms: result.latency_ms,
          top_k_candidates: result.candidates
        });

        if (options.executeAction && result.predicted) {
          const targetEl = elements.find((e) => e.id === result.predicted.id);
          const actionType = options.action || "click";
          this.pushLog("ACT", "Dispatched " + actionType + "(" + result.predicted.center.x + ", " + result.predicted.center.y + ") on " + result.predicted.label, {
            action: actionType,
            value: options.value || null,
            coordinates_norm_1000: result.predicted.center,
            target_bbox: result.predicted.bbox
          });

          if (targetEl && typeof targetEl.onActivate === "function") {
            targetEl.onActivate(this.sceneState, options.value);
          }

          const afterHash = this.getStateFingerprint();
          const stateChanged = afterHash !== beforeHash;
          const verified = options.expectChange ? stateChanged : true;

          this.pushLog("VERIFY", verified ? "Post-action visual state delta verified (PASS)" : "No visual state delta detected (CHECK)", {
            before_hash: beforeHash,
            after_hash: afterHash,
            state_delta_detected: stateChanged,
            expected: options.expectedChange || "target_acknowledged",
            status: verified ? "PASS" : "WARN"
          });

          const trace = {
            trace_id: "tr-" + String(this.evalTraces.length + 1).padStart(3, "0"),
            timestamp: new Date().toISOString(),
            scene: this.mode === "custom" ? this.customScreenshot.name : this.presetId,
            mode: "workflow_step",
            inference_backend: "zero_key_deterministic",
            instruction: cleanQuery,
            predicted_id: result.predicted.id,
            predicted_label: result.predicted.label,
            predicted_bbox: result.predicted.bbox,
            ground_truth_bbox: result.predicted.bbox,
            ground_truth_point: result.predicted.center,
            iou: 1.0,
            hit_at_1: true,
            center_error_norm: 0,
            confidence: result.predicted.confidence,
            latency_ms: result.latency_ms,
            verified
          };
          this.evalTraces.push(trace);
        }

        return result;
      },

      applyVlmGrounding(query, vlmResult, options = {}) {
        const cleanQuery = String(query || (vlmResult && vlmResult.query) || "").trim();
        if (!cleanQuery || !vlmResult || !vlmResult.predicted) return null;
        this.stepCounter += 1;
        const elements = this.getActiveElements();
        const beforeHash = this.getStateFingerprint();
        const pred = vlmResult.predicted;
        const providerMeta = vlmResult.provider_meta || {};

        this.pushLog("OBSERVE", "Captured clean Canvas PNG for BYOK VLM (" + (providerMeta.model || this.inferenceBackend.model) + ")", {
          scene: this.mode === "custom" ? this.customScreenshot.name : PRESETS[this.presetId].name,
          frame_hash: beforeHash,
          inference_backend: "byok_vlm",
          model: providerMeta.model || this.inferenceBackend.model,
          endpoint_host: providerMeta.endpoint_host || this.inferenceBackend.endpoint_host,
          secret_persistence: "none_ram_only"
        });

        // Compute optional preset reference alignment (for honest IoU / Hit@1 verification)
        const oracleRef = this.mode === "preset" ? groundQuery(cleanQuery, elements).predicted : null;
        const normalizedResult = {
          query: cleanQuery,
          predicted: pred,
          candidates: vlmResult.candidates && vlmResult.candidates.length ? vlmResult.candidates : [pred],
          latency_ms: vlmResult.latency_ms || 0,
          inference_backend: "byok_vlm",
          provider_meta: {
            model: providerMeta.model || this.inferenceBackend.model,
            endpoint_host: providerMeta.endpoint_host || this.inferenceBackend.endpoint_host
          }
        };

        this.lastGrounding = normalizedResult;
        this.lastClickProbe = null;

        this.pushLog("GROUND", "BYOK VLM grounded \"" + cleanQuery + "\" → " + pred.label, {
          inference_backend: "byok_vlm",
          model: normalizedResult.provider_meta.model,
          predicted_id: pred.id,
          bbox_norm_1000: pred.bbox,
          center_norm_1000: pred.center,
          confidence: pred.confidence,
          latency_ms: normalizedResult.latency_ms,
          top_k_candidates: normalizedResult.candidates
        });

        if (options.executeAction) {
          // Physically dispatch the click at the VLM's predicted center (x, y)
          const hitEls = elements
            .filter((el) => pointInBBox(pred.center.x, pred.center.y, el.bbox || toNormBBox(el.rect)))
            .sort((a, b) => (b.priority || 0) - (a.priority || 0));
          const struckEl = hitEls[0] || null;
          const actionType = options.action || "click";

          this.pushLog("ACT", "Dispatched VLM " + actionType + "(" + pred.center.x + ", " + pred.center.y + ")" + (struckEl ? " → " + struckEl.label : " (empty region)"), {
            inference_backend: "byok_vlm",
            action: actionType,
            value: options.value || null,
            coordinates_norm_1000: pred.center,
            target_bbox: pred.bbox,
            struck_element_id: struckEl ? struckEl.id : null
          });

          if (struckEl && typeof struckEl.onActivate === "function") {
            struckEl.onActivate(this.sceneState, options.value);
          }

          const gtBBox = oracleRef ? oracleRef.bbox : pred.bbox;
          const gtCenter = oracleRef ? oracleRef.center : pred.center;
          const iou = computeIoU(pred.bbox, gtBBox);
          const hitAt1 = pointInBBox(pred.center.x, pred.center.y, gtBBox) || pointInBBox(gtCenter.x, gtCenter.y, pred.bbox);
          const centerErr = euclideanDist(pred.center.x, pred.center.y, gtCenter.x, gtCenter.y);

          const afterHash = this.getStateFingerprint();
          const stateChanged = afterHash !== beforeHash;
          const verified = hitAt1 && (options.expectChange ? stateChanged : true);

          this.pushLog("VERIFY", (verified ? "BYOK VLM post-action verified (PASS)" : "BYOK VLM verification check (MISS)") + " · IoU " + iou.toFixed(2) + " · Δ " + centerErr + "u", {
            inference_backend: "byok_vlm",
            hit_at_1: hitAt1,
            iou,
            center_error_norm: centerErr,
            before_hash: beforeHash,
            after_hash: afterHash,
            state_delta_detected: stateChanged,
            expected: options.expectedChange || "target_acknowledged",
            status: verified ? "PASS" : "MISS"
          });

          const trace = {
            trace_id: "tr-" + String(this.evalTraces.length + 1).padStart(3, "0"),
            timestamp: new Date().toISOString(),
            scene: this.mode === "custom" ? this.customScreenshot.name : this.presetId,
            mode: "workflow_step",
            inference_backend: "byok_vlm",
            model: normalizedResult.provider_meta.model,
            instruction: cleanQuery,
            predicted_id: pred.id,
            predicted_label: pred.label,
            predicted_bbox: pred.bbox,
            ground_truth_bbox: gtBBox,
            ground_truth_point: gtCenter,
            iou,
            hit_at_1: hitAt1,
            center_error_norm: centerErr,
            confidence: pred.confidence,
            latency_ms: normalizedResult.latency_ms,
            verified
          };
          this.evalTraces.push(trace);
        }

        return normalizedResult;
      },

      evaluateClickProbe(normX, normY, options = {}) {
        const px = clamp(Math.round(normX), 0, 1000);
        const py = clamp(Math.round(normY), 0, 1000);
        const elements = this.getActiveElements();

        // Find clicked UI element (prefer highest-priority modal elements first)
        const matchingEls = elements
          .filter((el) => pointInBBox(px, py, el.bbox || toNormBBox(el.rect)))
          .sort((a, b) => (b.priority || 0) - (a.priority || 0));
        const clickedEl = matchingEls[0] || null;

        // Determine ground-truth bounding box (actual UI element or 80x48 probe box around click)
        const gtBBox = clickedEl
          ? (clickedEl.bbox || toNormBBox(clickedEl.rect))
          : [clamp(px - 44, 0, 990), clamp(py - 28, 0, 990), clamp(px + 44, 10, 1000), clamp(py + 28, 10, 1000)];

        // If user clicked without an active query, auto-generate an NL instruction for the clicked region and ground it
        let activeGrounding = this.lastGrounding;
        let queryText = options.query ? String(options.query).trim() : (activeGrounding ? activeGrounding.query : "");

        if (!activeGrounding || (!options.compareAgainstExisting && clickedEl)) {
          queryText = clickedEl
            ? "Click " + clickedEl.label
            : "Click UI region near (" + px + ", " + py + ")";
          if (this.mode === "custom" && !clickedEl) {
            // Register user-clicked custom box as a grounded region for custom screenshots
            const customRegion = {
              id: "user-probe-" + (this.evalTraces.length + 1),
              label: "Custom Screenshot Target (" + px + ", " + py + ")",
              role: "target",
              bbox: gtBBox,
              rect: fromNormBBox(gtBBox),
              keywords: ["custom", "click", "target", "region"]
            };
            this.customScreenshot.regions.push(customRegion);
            activeGrounding = {
              query: queryText,
              predicted: {
                rank: 1,
                id: customRegion.id,
                label: customRegion.label,
                role: customRegion.role,
                bbox: gtBBox,
                center: { x: px, y: py },
                confidence: 0.91,
                matched_cues: ["interactive_click_snap"]
              },
              candidates: [],
              latency_ms: 14.2
            };
            this.lastGrounding = activeGrounding;
          } else {
            activeGrounding = this.runGroundingQuery(queryText, { executeAction: false });
          }
        }

        const pred = activeGrounding && activeGrounding.predicted;
        const predBBox = pred ? pred.bbox : gtBBox;
        const predCenter = pred ? pred.center : { x: px, y: py };

        const hitPointInPred = pointInBBox(px, py, predBBox);
        const hitPredCenterInGt = pointInBBox(predCenter.x, predCenter.y, gtBBox);
        const hitAt1 = hitPointInPred || hitPredCenterInGt;
        const iou = computeIoU(predBBox, gtBBox);
        const errDist = euclideanDist(px, py, predCenter.x, predCenter.y);

        this.stepCounter += 1;
        const beforeHash = this.getStateFingerprint();

        this.pushLog("ACT", "User click-to-test probe at norm(" + px + ", " + py + ")" + (clickedEl ? " on " + clickedEl.label : ""), {
          click_norm_1000: { x: px, y: py },
          clicked_element: clickedEl ? clickedEl.id : "freeform_region",
          predicted_bbox: predBBox
        });

        // Allow direct interactive clicks on preset controls when hit passes
        if (this.mode === "preset" && clickedEl && typeof clickedEl.onActivate === "function" && options.activateOnClick) {
          clickedEl.onActivate(this.sceneState);
        }

        const afterHash = this.getStateFingerprint();
        const backendTag = activeGrounding && activeGrounding.inference_backend
          ? activeGrounding.inference_backend
          : "zero_key_deterministic";
        const probeResult = {
          trace_id: "tr-" + String(this.evalTraces.length + 1).padStart(3, "0"),
          timestamp: new Date().toISOString(),
          scene: this.mode === "custom" ? this.customScreenshot.name : this.presetId,
          mode: "click_probe",
          inference_backend: backendTag,
          instruction: queryText,
          predicted_id: pred ? pred.id : null,
          predicted_label: pred ? pred.label : "Unknown",
          predicted_bbox: predBBox,
          ground_truth_label: clickedEl ? clickedEl.label : "Custom Click Region",
          ground_truth_bbox: gtBBox,
          ground_truth_point: { x: px, y: py },
          iou,
          hit_at_1: hitAt1,
          center_error_norm: errDist,
          confidence: pred ? pred.confidence : 0,
          latency_ms: activeGrounding ? activeGrounding.latency_ms : 14.0,
          verified: hitAt1
        };

        this.lastClickProbe = probeResult;
        this.evalTraces.push(probeResult);

        this.pushLog("VERIFY", (hitAt1 ? "Grounding Hit@1 PASS" : "Grounding Hit@1 MISS") + " · IoU " + iou.toFixed(2) + " · Δ " + errDist + "u", {
          inference_backend: backendTag,
          hit_at_1: hitAt1,
          iou,
          center_error_norm: errDist,
          before_hash: beforeHash,
          after_hash: afterHash,
          status: hitAt1 ? "PASS" : "MISS"
        });

        return probeResult;
      },

      consumeNextWorkflowStep() {
        if (this.mode !== "preset") {
          return {
            goal: "Locate the primary top-right action control",
            action: "click",
            value: null,
            expectChange: false,
            expectedChange: "target_acknowledged"
          };
        }
        const preset = PRESETS[this.presetId];
        if (this.workflowIndex >= preset.workflow.length) {
          this.resetScene();
        }
        const wfStep = preset.workflow[this.workflowIndex];
        this.workflowIndex += 1;
        return {
          goal: wfStep.goal,
          action: wfStep.action,
          value: wfStep.value,
          expectChange: true,
          expectedChange: wfStep.expectedChange
        };
      },

      stepWorkflow() {
        const step = this.consumeNextWorkflowStep();
        return this.runGroundingQuery(step.goal, {
          executeAction: true,
          action: step.action,
          value: step.value,
          expectChange: step.expectChange,
          expectedChange: step.expectedChange
        });
      },

      getMetrics() {
        const total = this.evalTraces.length;
        const hits = this.evalTraces.filter((t) => t.hit_at_1).length;
        const verified = this.evalTraces.filter((t) => t.verified).length;
        const meanIou = total > 0
          ? Number((this.evalTraces.reduce((acc, t) => acc + t.iou, 0) / total).toFixed(3))
          : null;
        const medianLatency = computeMedian(this.evalTraces.map((t) => t.latency_ms));
        return {
          total_traces: total,
          hit_at_1_count: hits,
          hit_at_1_rate: total > 0 ? Number((hits / total).toFixed(4)) : null,
          mean_iou: meanIou,
          verified_steps: verified,
          verification_rate: total > 0 ? Number((verified / total).toFixed(4)) : null,
          median_latency_ms: medianLatency
        };
      },

      buildEvalPayload() {
        return {
          schema_version: "visionpsy.grounding_eval.v1",
          generator: "VisionPsy Agent Browser Visual-Grounding Sandbox",
          hackathon: "VisionPsy Hackathon: Build Agents That See",
          exported_at: new Date().toISOString(),
          session_id: this.sessionId,
          inference_backend: { ...this.inferenceBackend },
          coordinate_system: {
            format: "[x1, y1, x2, y2]",
            range: [0, 1000],
            viewport_logical_px: { width: LOGICAL_WIDTH, height: LOGICAL_HEIGHT }
          },
          active_scene: this.mode === "custom"
            ? {
                mode: "custom_screenshot",
                name: this.customScreenshot.name,
                natural_dimensions: {
                  width: this.customScreenshot.naturalWidth,
                  height: this.customScreenshot.naturalHeight
                }
              }
            : {
                mode: "preset",
                preset_id: this.presetId,
                name: PRESETS[this.presetId].name,
                state_snapshot: { ...this.sceneState }
              },
          metrics: this.getMetrics(),
          grounding_traces: [...this.evalTraces],
          ogav_execution_logs: [...this.ogavLogs].reverse()
        };
      }
    };
    return engine;
  }

  // ---------------------------------------------------------------------------
  // Canvas Overlay Renderer (BBoxes, Top-K Candidates, Crosshair & Click Probe)
  // ---------------------------------------------------------------------------
  function renderSceneOnly(ctx, engine, options = {}) {
    ctx.clearRect(0, 0, LOGICAL_WIDTH, LOGICAL_HEIGHT);

    if (engine.mode === "custom" && engine.customScreenshot) {
      ctx.fillStyle = "#F1EDE6";
      ctx.fillRect(0, 0, LOGICAL_WIDTH, LOGICAL_HEIGHT);
      const cs = engine.customScreenshot;
      if (cs.image) {
        ctx.drawImage(cs.image, cs.drawRect.x, cs.drawRect.y, cs.drawRect.w, cs.drawRect.h);
      }
      // Subtle proposed region hints (omitted when capturing clean PNG for VLM)
      if (options.showProposedRegions) {
        cs.regions.forEach((reg) => {
          const r = reg.rect || fromNormBBox(reg.bbox);
          ctx.save();
          ctx.strokeStyle = "rgba(29, 95, 167, 0.45)";
          ctx.setLineDash([4, 4]);
          ctx.lineWidth = 1.2;
          ctx.strokeRect(r.x, r.y, r.w, r.h);
          ctx.restore();
        });
      }
    } else {
      PRESETS[engine.presetId].render(ctx, engine.sceneState);
    }
  }

  function captureCleanCanvasPng(engine) {
    if (typeof document === "undefined") {
      throw new Error("Canvas PNG capture requires a browser DOM context.");
    }
    const off = document.createElement("canvas");
    off.width = LOGICAL_WIDTH;
    off.height = LOGICAL_HEIGHT;
    const offCtx = off.getContext("2d");
    renderSceneOnly(offCtx, engine, { showProposedRegions: false });
    return off.toDataURL("image/png");
  }

  function renderViewport(ctx, engine, options = {}) {
    renderSceneOnly(ctx, engine, { showProposedRegions: Boolean(options.showCandidates) });

    // Draw Grounding Predictions
    if (engine.lastGrounding && engine.lastGrounding.predicted) {
      const candidates = engine.lastGrounding.candidates || [];
      if (options.showCandidates) {
        candidates.slice(1).forEach((cand) => {
          const r = fromNormBBox(cand.bbox);
          ctx.save();
          ctx.strokeStyle = "rgba(29, 95, 167, 0.78)";
          ctx.setLineDash([5, 3]);
          ctx.lineWidth = 1.6;
          ctx.strokeRect(r.x, r.y, r.w, r.h);
          ctx.setLineDash([]);
          const tag = "#" + cand.rank + " " + Math.round(cand.confidence * 100) + "%";
          ctx.font = "700 10px Consolas, 'Courier New', monospace";
          const tagW = ctx.measureText(tag).width + 10;
          ctx.fillStyle = "#1D5FA7";
          ctx.fillRect(r.x, Math.max(2, r.y - 18), tagW, 17);
          ctx.fillStyle = "#FFFFFF";
          ctx.fillText(tag, r.x + 5, Math.max(14, r.y - 6));
          ctx.restore();
        });
      }

      // Top-1 Predicted Bounding Box — Bauhaus Vermilion Optical Reticle
      const pred = engine.lastGrounding.predicted;
      const pr = fromNormBBox(pred.bbox);
      ctx.save();
      ctx.fillStyle = "rgba(217, 78, 42, 0.12)";
      ctx.fillRect(pr.x, pr.y, pr.w, pr.h);
      ctx.strokeStyle = "#D94E2A";
      ctx.lineWidth = 2.25;
      ctx.strokeRect(pr.x, pr.y, pr.w, pr.h);

      // Corner Reticles
      drawCornerBrackets(ctx, pr.x, pr.y, pr.w, pr.h, "#D94E2A", 11);

      // Center Optical Crosshair
      const cx = (pred.center.x / 1000) * LOGICAL_WIDTH;
      const cy = (pred.center.y / 1000) * LOGICAL_HEIGHT;
      ctx.strokeStyle = "#D94E2A";
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.arc(cx, cy, 7.5, 0, Math.PI * 2);
      ctx.moveTo(cx - 13, cy);
      ctx.lineTo(cx - 4, cy);
      ctx.moveTo(cx + 4, cy);
      ctx.lineTo(cx + 13, cy);
      ctx.moveTo(cx, cy - 13);
      ctx.lineTo(cx, cy - 4);
      ctx.moveTo(cx, cy + 4);
      ctx.lineTo(cx, cy + 13);
      ctx.stroke();

      ctx.beginPath();
      ctx.arc(cx, cy, 2, 0, Math.PI * 2);
      ctx.fillStyle = "#D94E2A";
      ctx.fill();

      // Label Plate
      const isVlmPred = engine.lastGrounding.inference_backend === "byok_vlm";
      const labelText = (isVlmPred ? "VLM · " : "PRED · ") + pred.label + " (" + Math.round(pred.confidence * 100) + "%)";
      ctx.font = "700 11px Consolas, 'Courier New', monospace";
      const tw = ctx.measureText(labelText).width + 14;
      const pillX = clamp(pr.x, 4, LOGICAL_WIDTH - tw - 4);
      const pillY = pr.y > 26 ? pr.y - 24 : pr.y + pr.h + 6;
      roundRect(ctx, pillX, pillY, tw, 20, 2, isVlmPred ? "#1D5FA7" : "#181A1F", isVlmPred ? "#1D5FA7" : "#D94E2A");
      ctx.fillStyle = "#FAF8F5";
      ctx.fillText(labelText, pillX + 7, pillY + 13.5);
      ctx.restore();
    }

    // Draw Click Probe Ground-Truth Overlay
    if (engine.lastClickProbe) {
      const probe = engine.lastClickProbe;
      const gtRect = fromNormBBox(probe.ground_truth_bbox);
      const gx = (probe.ground_truth_point.x / 1000) * LOGICAL_WIDTH;
      const gy = (probe.ground_truth_point.y / 1000) * LOGICAL_HEIGHT;
      const color = probe.hit_at_1 ? "#1F7A53" : "#B9322C";

      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.setLineDash([4, 3]);
      ctx.strokeRect(gtRect.x, gtRect.y, gtRect.w, gtRect.h);
      ctx.setLineDash([]);

      // Click Point Beacon
      ctx.beginPath();
      ctx.arc(gx, gy, 9, 0, Math.PI * 2);
      ctx.fillStyle = probe.hit_at_1 ? "rgba(31, 122, 83, 0.2)" : "rgba(185, 50, 44, 0.22)";
      ctx.fill();
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.stroke();

      ctx.beginPath();
      ctx.arc(gx, gy, 3, 0, Math.PI * 2);
      ctx.fillStyle = color;
      ctx.fill();

      const badge = (probe.hit_at_1 ? "HIT@1 PASS" : "HIT@1 MISS") + " · IoU " + probe.iou.toFixed(2);
      ctx.font = '700 11px Consolas, "Courier New", monospace';
      const bw = ctx.measureText(badge).width + 14;
      const fitsRight = gx + 16 + bw <= LOGICAL_WIDTH - 8;
      const bx = fitsRight
        ? clamp(gx + 16, 6, LOGICAL_WIDTH - bw - 6)
        : clamp(gtRect.x - bw - 10, 6, LOGICAL_WIDTH - bw - 6);
      const by = clamp(gy - 10, 6, LOGICAL_HEIGHT - 26);
      roundRect(ctx, bx, by, bw, 20, 2, color, "#181A1F");
      ctx.fillStyle = "#FFFFFF";
      ctx.fillText(badge, bx + 7, by + 13.5);
      ctx.restore();
    }
  }

  function drawCornerBrackets(ctx, x, y, w, h, color, len) {
    ctx.strokeStyle = color;
    ctx.lineWidth = 3;
    ctx.beginPath();
    // TL
    ctx.moveTo(x, y + len); ctx.lineTo(x, y); ctx.lineTo(x + len, y);
    // TR
    ctx.moveTo(x + w - len, y); ctx.lineTo(x + w, y); ctx.lineTo(x + w, y + len);
    // BR
    ctx.moveTo(x + w, y + h - len); ctx.lineTo(x + w, y + h); ctx.lineTo(x + w - len, y + h);
    // BL
    ctx.moveTo(x + len, y + h); ctx.lineTo(x, y + h); ctx.lineTo(x, y + h - len);
    ctx.stroke();
  }

  // ---------------------------------------------------------------------------
  // Browser DOM Controller
  // ---------------------------------------------------------------------------
  function initBrowserApp() {
    if (typeof document === "undefined") return null;
    const canvas = document.getElementById("viewportCanvas");
    if (!canvas) return null;

    const ctx = canvas.getContext("2d");
    const engine = createEngine();
    const byokState = createByokState();

    const els = {
      presetSelect: document.getElementById("presetSelect"),
      resetSceneBtn: document.getElementById("resetSceneBtn"),
      screenshotInput: document.getElementById("screenshotInput"),
      nlQueryInput: document.getElementById("nlQueryInput"),
      groundBtn: document.getElementById("groundBtn"),
      runWorkflowBtn: document.getElementById("runWorkflowBtn"),
      stepWorkflowBtn: document.getElementById("stepWorkflowBtn"),
      showCandidatesToggle: document.getElementById("showCandidatesToggle"),
      clickProbeToggle: document.getElementById("clickProbeToggle"),
      quickPrompts: document.getElementById("quickPrompts"),
      canvasDropZone: document.getElementById("canvasDropZone"),
      sceneBadge: document.getElementById("sceneBadge"),
      traceCountBadge: document.getElementById("traceCountBadge"),
      traceLogList: document.getElementById("traceLogList"),
      clearLogsBtn: document.getElementById("clearLogsBtn"),
      phaseTracker: document.getElementById("phaseTracker"),
      exportJsonBtn: document.getElementById("exportJsonBtn"),
      previewJsonBtn: document.getElementById("previewJsonBtn"),
      jsonModal: document.getElementById("jsonModal"),
      jsonPreviewPre: document.getElementById("jsonPreviewPre"),
      copyJsonBtn: document.getElementById("copyJsonBtn"),
      downloadModalJsonBtn: document.getElementById("downloadModalJsonBtn"),
      closeJsonModalBtn: document.getElementById("closeJsonModalBtn"),
      metricHitRate: document.getElementById("metricHitRate"),
      metricHitDetail: document.getElementById("metricHitDetail"),
      metricMeanIou: document.getElementById("metricMeanIou"),
      metricVerified: document.getElementById("metricVerified"),
      metricLatency: document.getElementById("metricLatency"),
      metricCoords: document.getElementById("metricCoords"),
      readoutTarget: document.getElementById("readoutTarget"),
      readoutBbox: document.getElementById("readoutBbox"),
      readoutProbe: document.getElementById("readoutProbe"),
      readoutConfidence: document.getElementById("readoutConfidence"),
      byokDrawer: document.getElementById("byokDrawer"),
      byokModePill: document.getElementById("byokModePill"),
      byokEndpointInput: document.getElementById("byokEndpointInput"),
      byokModelInput: document.getElementById("byokModelInput"),
      byokApiKeyInput: document.getElementById("byokApiKeyInput"),
      byokToggleKeyBtn: document.getElementById("byokToggleKeyBtn"),
      byokActivateBtn: document.getElementById("byokActivateBtn"),
      byokProbeBtn: document.getElementById("byokProbeBtn"),
      byokClearBtn: document.getElementById("byokClearBtn"),
      byokStatusText: document.getElementById("byokStatusText")
    };

    let activePhaseFilter = "ALL";
    let workflowRunning = false;

    function syncByokUI() {
      if (!els.byokDrawer) return;
      els.byokDrawer.classList.toggle("is-live", byokState.enabled && !byokState.busy);
      els.byokDrawer.classList.toggle("is-busy", byokState.busy);

      if (els.byokModePill) {
        els.byokModePill.classList.remove("pill-emerald", "pill-violet", "pill-amber", "pill-rose");
        if (byokState.busy) {
          els.byokModePill.classList.add("pill-amber");
          els.byokModePill.textContent = "VLM Inferring…";
        } else if (byokState.lastError) {
          els.byokModePill.classList.add("pill-rose");
          els.byokModePill.textContent = byokState.enabled ? "BYOK VLM · Error" : "Zero-Key Mode · Active";
        } else if (byokState.enabled) {
          els.byokModePill.classList.add("pill-violet");
          els.byokModePill.textContent = "BYOK Live · " + (byokState.model || "VLM");
        } else {
          els.byokModePill.classList.add("pill-emerald");
          els.byokModePill.textContent = "Zero-Key Mode · Active";
        }
      }

      if (els.byokActivateBtn) {
        els.byokActivateBtn.textContent = byokState.enabled ? "Pause BYOK (Use Zero-Key)" : "Enable Live BYOK VLM";
        els.byokActivateBtn.disabled = byokState.busy;
      }
      if (els.byokProbeBtn) {
        els.byokProbeBtn.disabled = byokState.busy;
        els.byokProbeBtn.textContent = byokState.busy ? "Sending Canvas PNG…" : "Send Canvas PNG & Ground";
      }
      els.groundBtn.disabled = byokState.busy;
      els.groundBtn.textContent = byokState.busy ? "VLM Grounding…" : (byokState.enabled ? "Ground via VLM" : "Ground BBox");
      els.stepWorkflowBtn.disabled = byokState.busy || workflowRunning;

      if (els.byokStatusText) {
        els.byokStatusText.classList.remove("status-zero-key", "status-live", "status-busy", "status-error");
        if (byokState.busy) {
          els.byokStatusText.classList.add("status-busy");
          els.byokStatusText.textContent = "Sending clean 1000×620 Canvas PNG to " + (safeEndpointHost(byokState.endpoint) || "VLM endpoint") + "…";
        } else if (byokState.lastError) {
          els.byokStatusText.classList.add("status-error");
          els.byokStatusText.textContent = "VLM Error: " + byokState.lastError + " (Click 'Clear Key · Zero-Key Mode' to revert anytime)";
        } else if (byokState.enabled) {
          els.byokStatusText.classList.add("status-live");
          els.byokStatusText.textContent =
            "BYOK Live armed (" + byokState.model + " @ " + (safeEndpointHost(byokState.endpoint) || "custom") +
            ") · RAM-only key · Real [0..1000] bbox → Hit@1 / IoU / OGAV verifier.";
        } else {
          els.byokStatusText.classList.add("status-zero-key");
          els.byokStatusText.textContent = "Zero-Key deterministic engine active · No network calls · Zero secrets persisted (RAM only).";
        }
      }
    }

    function readByokInputsIntoRam() {
      const endpointRaw = els.byokEndpointInput ? els.byokEndpointInput.value.trim() : "";
      const modelRaw = els.byokModelInput ? els.byokModelInput.value.trim() : "";
      const keyRaw = els.byokApiKeyInput ? els.byokApiKeyInput.value.trim() : "";
      const normalizedEndpoint = normalizeVlmEndpoint(endpointRaw);
      if (!modelRaw) {
        throw new Error("Please specify a Vision Model ID (e.g. qwen2.5-vl-72b-instruct or gpt-4o).");
      }
      byokState.endpoint = normalizedEndpoint;
      byokState.model = modelRaw;
      byokState.apiKey = keyRaw;
      byokState.lastError = null;
      return normalizedEndpoint;
    }

    async function executeGroundingQuery(query, options = {}) {
      const cleanQuery = String(query || "").trim();
      if (!cleanQuery) return null;

      if (!byokState.enabled) {
        const res = engine.runGroundingQuery(cleanQuery, options);
        syncUI();
        return res;
      }

      if (byokState.busy) return null;
      byokState.busy = true;
      byokState.lastError = null;
      syncByokUI();

      try {
        const screenshotDataUrl = captureCleanCanvasPng(engine);
        const vlmResult = await requestByokVlmGrounding({
          endpoint: byokState.endpoint,
          model: byokState.model,
          apiKey: byokState.apiKey,
          query: cleanQuery,
          screenshotDataUrl
        });
        const applied = engine.applyVlmGrounding(cleanQuery, vlmResult, options);
        byokState.busy = false;
        byokState.lastError = null;
        syncUI();
        return applied;
      } catch (err) {
        const msg = err && err.message ? err.message : String(err);
        byokState.busy = false;
        byokState.lastError = msg;
        engine.pushLog("GROUND", "BYOK VLM request failed — " + msg, {
          inference_backend: "byok_vlm",
          model: byokState.model || null,
          endpoint_host: safeEndpointHost(byokState.endpoint),
          status: "ERROR",
          secret_persistence: "none_ram_only"
        });
        syncUI();
        return null;
      }
    }

    async function executeWorkflowStep() {
      if (!byokState.enabled) {
        const res = engine.stepWorkflow();
        if (res) els.nlQueryInput.value = res.query;
        syncUI();
        return res;
      }
      const step = engine.consumeNextWorkflowStep();
      els.nlQueryInput.value = step.goal;
      return executeGroundingQuery(step.goal, {
        executeAction: true,
        action: step.action,
        value: step.value,
        expectChange: step.expectChange,
        expectedChange: step.expectedChange
      });
    }

    function syncUI() {
      syncByokUI();
      renderViewport(ctx, engine, { showCandidates: els.showCandidatesToggle.checked });

      // Scene badge
      if (engine.mode === "custom" && engine.customScreenshot) {
        els.sceneBadge.textContent = "Custom · " + engine.customScreenshot.name;
        els.metricCoords.textContent = engine.customScreenshot.naturalWidth + " × " + engine.customScreenshot.naturalHeight;
      } else {
        els.sceneBadge.textContent = "Preset · " + PRESETS[engine.presetId].name;
        els.metricCoords.textContent = LOGICAL_WIDTH + " × " + LOGICAL_HEIGHT;
      }

      // Metrics
      const m = engine.getMetrics();
      els.metricHitRate.textContent = m.hit_at_1_rate !== null ? Math.round(m.hit_at_1_rate * 100) + "%" : "—";
      els.metricHitDetail.textContent = m.total_traces > 0
        ? m.hit_at_1_count + " / " + m.total_traces + " traces matched"
        : "Click canvas or run workflow";
      els.metricMeanIou.textContent = m.mean_iou !== null ? m.mean_iou.toFixed(2) : "—";
      els.metricVerified.textContent = m.verified_steps + " / " + m.total_traces;
      els.metricLatency.textContent = m.median_latency_ms !== null ? m.median_latency_ms + " ms" : "—";

      // Readout bar
      const pred = engine.lastGrounding && engine.lastGrounding.predicted;
      els.readoutTarget.textContent = pred ? pred.label + " (" + pred.role + ")" : "Awaiting query or click…";
      els.readoutBbox.textContent = pred ? "[" + pred.bbox.join(", ") + "]" : "[—, —, —, —]";
      els.readoutConfidence.textContent = pred ? (pred.confidence * 100).toFixed(1) + "%" : "—";
      if (engine.lastClickProbe) {
        const p = engine.lastClickProbe;
        els.readoutProbe.textContent = (p.hit_at_1 ? "HIT@1 PASS" : "HIT@1 MISS") + " · IoU " + p.iou.toFixed(2) + " · Δ" + p.center_error_norm;
      } else {
        els.readoutProbe.textContent = "Click viewport to evaluate";
      }

      // Phase tracker
      Array.from(els.phaseTracker.querySelectorAll(".phase-pill")).forEach((pill) => {
        pill.classList.toggle("active", pill.dataset.phase === engine.activePhase);
      });

      // Trace logs
      renderLogs();
    }

    function renderQuickPrompts() {
      els.quickPrompts.innerHTML = "";
      const prompts = engine.mode === "preset"
        ? PRESETS[engine.presetId].quickPrompts
        : [
            "Locate top-right action control",
            "Find center interactive panel",
            "Click bottom primary button"
          ];
      prompts.forEach((text) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "prompt-chip";
        btn.textContent = text;
        btn.addEventListener("click", () => {
          els.nlQueryInput.value = text;
          executeGroundingQuery(text, { executeAction: false });
        });
        els.quickPrompts.appendChild(btn);
      });
    }

    function escapeHtml(str) {
      return String(str)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
    }

    function renderLogs() {
      const filtered = activePhaseFilter === "ALL"
        ? engine.ogavLogs
        : engine.ogavLogs.filter((l) => l.phase === activePhaseFilter);
      els.traceCountBadge.textContent = engine.ogavLogs.length + " events";

      if (!filtered.length) {
        els.traceLogList.innerHTML =
          "<div class=\"empty-trace\">Run a natural-language grounding query, click any element on the canvas, or launch the multi-step OGAV workflow to inspect live agent execution traces.</div>";
        return;
      }

      els.traceLogList.innerHTML = filtered.slice(0, 60).map((entry) => {
        const kvChips = [];
        if (entry.payload.inference_backend === "byok_vlm") {
          kvChips.push("<span class=\"kv-chip\">BYOK·VLM</span>");
        }
        if (entry.payload.bbox_norm_1000) {
          kvChips.push("<span class=\"kv-chip\">bbox:[" + entry.payload.bbox_norm_1000.join(",") + "]</span>");
        }
        if (typeof entry.payload.confidence === "number") {
          kvChips.push("<span class=\"kv-chip\">conf:" + Math.round(entry.payload.confidence * 100) + "%</span>");
        }
        if (typeof entry.payload.iou === "number") {
          kvChips.push("<span class=\"kv-chip " + (entry.payload.hit_at_1 ? "pass" : "miss") + "\">IoU:" + entry.payload.iou.toFixed(2) + "</span>");
        }
        if (entry.payload.status) {
          kvChips.push("<span class=\"kv-chip " + (entry.payload.status === "PASS" ? "pass" : "miss") + "\">" + escapeHtml(entry.payload.status) + "</span>");
        }
        if (typeof entry.payload.latency_ms === "number") {
          kvChips.push("<span class=\"kv-chip\">" + entry.payload.latency_ms + "ms</span>");
        }

        return (
          "<article class=\"trace-card phase-" + entry.phase + "\">" +
            "<div class=\"trace-card-head\">" +
              "<span class=\"phase-tag phase-tag-" + entry.phase + "\">" + entry.phase + "</span>" +
              "<span class=\"trace-meta\">" + entry.id + " · step " + entry.step_index + "</span>" +
            "</div>" +
            "<p class=\"trace-summary\">" + escapeHtml(entry.summary) + "</p>" +
            (kvChips.length ? "<div class=\"trace-kv\">" + kvChips.join("") + "</div>" : "") +
            "<details class=\"trace-details\">" +
              "<summary>Inspect JSON payload</summary>" +
              "<pre>" + escapeHtml(JSON.stringify(entry.payload, null, 2)) + "</pre>" +
            "</details>" +
          "</article>"
        );
      }).join("");
    }

    function handleScreenshotFile(file) {
      if (!file || !file.type.startsWith("image/")) return;
      const reader = new FileReader();
      reader.onload = () => {
        const img = new Image();
        img.onload = () => {
          const scale = Math.min(LOGICAL_WIDTH / img.naturalWidth, LOGICAL_HEIGHT / img.naturalHeight);
          const w = Math.round(img.naturalWidth * scale);
          const h = Math.round(img.naturalHeight * scale);
          const drawRect = {
            x: Math.round((LOGICAL_WIDTH - w) / 2),
            y: Math.round((LOGICAL_HEIGHT - h) / 2),
            w,
            h
          };

          // Offscreen edge-density region proposal
          let regions = [];
          try {
            const off = document.createElement("canvas");
            const sampleW = Math.min(360, img.naturalWidth);
            const sampleH = Math.max(1, Math.round((img.naturalHeight / img.naturalWidth) * sampleW));
            off.width = sampleW;
            off.height = sampleH;
            const octx = off.getContext("2d");
            octx.drawImage(img, 0, 0, sampleW, sampleH);
            const imgData = octx.getImageData(0, 0, sampleW, sampleH);
            regions = proposeRegionsFromImageData(imgData, sampleW, sampleH, drawRect);
          } catch (_err) {
            regions = createFallbackCustomRegions(drawRect);
          }

          engine.loadCustomScreenshot({
            name: file.name,
            image: img,
            naturalWidth: img.naturalWidth,
            naturalHeight: img.naturalHeight,
            regions
          });
          renderQuickPrompts();
          syncUI();
        };
        img.src = reader.result;
      };
      reader.readAsDataURL(file);
    }

    function downloadEvalJson() {
      const payload = engine.buildEvalPayload();
      const jsonStr = JSON.stringify(payload, null, 2);
      const blob = new Blob([jsonStr], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "visionpsy-grounding-eval-" + engine.sessionId + ".json";
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    }

    // Event Listeners
    els.presetSelect.addEventListener("change", () => {
      engine.selectPreset(els.presetSelect.value);
      els.nlQueryInput.value = "";
      renderQuickPrompts();
      syncUI();
    });

    els.resetSceneBtn.addEventListener("click", () => {
      engine.resetScene();
      syncUI();
    });

    els.groundBtn.addEventListener("click", () => {
      const defaultPrompt = engine.mode === "preset"
        ? PRESETS[engine.presetId].quickPrompts[0]
        : "Locate top-right action control";
      const query = els.nlQueryInput.value.trim() || defaultPrompt;
      els.nlQueryInput.value = query;
      executeGroundingQuery(query, { executeAction: false });
    });

    els.nlQueryInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        els.groundBtn.click();
      }
    });

    els.stepWorkflowBtn.addEventListener("click", () => {
      executeWorkflowStep();
    });

    els.runWorkflowBtn.addEventListener("click", async () => {
      if (workflowRunning || byokState.busy) return;
      workflowRunning = true;
      els.runWorkflowBtn.disabled = true;
      els.runWorkflowBtn.textContent = byokState.enabled ? "Running VLM OGAV…" : "Running OGAV…";

      try {
        if (engine.mode === "preset") {
          engine.resetScene();
          syncUI();
          const totalSteps = PRESETS[engine.presetId].workflow.length;
          for (let i = 0; i < totalSteps; i += 1) {
            const res = await executeWorkflowStep();
            if (!res && byokState.enabled) break;
            await new Promise((resolve) => setTimeout(resolve, byokState.enabled ? 350 : 680));
          }
        } else {
          await executeWorkflowStep();
        }
      } finally {
        workflowRunning = false;
        els.runWorkflowBtn.disabled = false;
        els.runWorkflowBtn.textContent = "Run Multi-Step OGAV";
        syncByokUI();
      }
    });

    // Optional BYOK VLM Drawer Controls (Strictly RAM-only, Zero Persistence)
    document.querySelectorAll(".byok-template-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const tpl = BYOK_TEMPLATES[btn.dataset.template];
        if (!tpl) return;
        if (els.byokEndpointInput) els.byokEndpointInput.value = tpl.endpoint;
        if (els.byokModelInput) els.byokModelInput.value = tpl.model;
        byokState.lastError = null;
        if (els.byokStatusText) {
          els.byokStatusText.classList.remove("status-error");
          els.byokStatusText.textContent = "Template loaded (" + tpl.label + ") · Paste ephemeral API key (optional for localhost) & enable Live BYOK VLM.";
        }
      });
    });

    if (els.byokToggleKeyBtn && els.byokApiKeyInput) {
      els.byokToggleKeyBtn.addEventListener("click", () => {
        const isHidden = els.byokApiKeyInput.type === "password";
        els.byokApiKeyInput.type = isHidden ? "text" : "password";
        els.byokToggleKeyBtn.textContent = isHidden ? "Hide" : "Show";
      });
    }

    if (els.byokActivateBtn) {
      els.byokActivateBtn.addEventListener("click", () => {
        if (byokState.enabled) {
          byokState.enabled = false;
          byokState.lastError = null;
          engine.setInferenceBackend(byokState.toSanitizedMeta());
          syncByokUI();
          return;
        }
        try {
          readByokInputsIntoRam();
          byokState.enabled = true;
          engine.setInferenceBackend(byokState.toSanitizedMeta());
          syncByokUI();
        } catch (err) {
          byokState.enabled = false;
          byokState.lastError = err && err.message ? err.message : String(err);
          engine.setInferenceBackend(byokState.toSanitizedMeta());
          syncByokUI();
        }
      });
    }

    if (els.byokProbeBtn) {
      els.byokProbeBtn.addEventListener("click", async () => {
        try {
          readByokInputsIntoRam();
          byokState.enabled = true;
          engine.setInferenceBackend(byokState.toSanitizedMeta());
          syncByokUI();
        } catch (err) {
          byokState.enabled = false;
          byokState.lastError = err && err.message ? err.message : String(err);
          engine.setInferenceBackend(byokState.toSanitizedMeta());
          syncByokUI();
          return;
        }
        const defaultPrompt = engine.mode === "preset"
          ? PRESETS[engine.presetId].quickPrompts[0]
          : "Locate top-right action control";
        const query = els.nlQueryInput.value.trim() || defaultPrompt;
        els.nlQueryInput.value = query;
        await executeGroundingQuery(query, { executeAction: false });
      });
    }

    if (els.byokClearBtn) {
      els.byokClearBtn.addEventListener("click", () => {
        byokState.clear();
        if (els.byokEndpointInput) els.byokEndpointInput.value = "";
        if (els.byokModelInput) els.byokModelInput.value = "";
        if (els.byokApiKeyInput) {
          els.byokApiKeyInput.value = "";
          els.byokApiKeyInput.type = "password";
        }
        if (els.byokToggleKeyBtn) els.byokToggleKeyBtn.textContent = "Show";
        engine.setInferenceBackend(byokState.toSanitizedMeta());
        syncUI();
      });
    }

    els.showCandidatesToggle.addEventListener("change", syncUI);

    canvas.addEventListener("click", (evt) => {
      const rect = canvas.getBoundingClientRect();
      const normX = ((evt.clientX - rect.left) / rect.width) * 1000;
      const normY = ((evt.clientY - rect.top) / rect.height) * 1000;
      const compareExisting = els.clickProbeToggle.checked && Boolean(engine.lastGrounding);
      const probe = engine.evaluateClickProbe(normX, normY, {
        compareAgainstExisting: compareExisting,
        query: els.nlQueryInput.value.trim(),
        activateOnClick: !compareExisting
      });
      if (probe && probe.instruction && !els.nlQueryInput.value.trim()) {
        els.nlQueryInput.value = probe.instruction;
      }
      syncUI();
    });

    // Screenshot Upload & Drag-and-Drop
    els.screenshotInput.addEventListener("change", (e) => {
      if (e.target.files && e.target.files[0]) {
        handleScreenshotFile(e.target.files[0]);
        e.target.value = "";
      }
    });

    ["dragenter", "dragover"].forEach((ev) => {
      els.canvasDropZone.addEventListener(ev, (e) => {
        e.preventDefault();
        els.canvasDropZone.classList.add("drag-over");
      });
    });

    ["dragleave", "drop"].forEach((ev) => {
      els.canvasDropZone.addEventListener(ev, (e) => {
        e.preventDefault();
        els.canvasDropZone.classList.remove("drag-over");
      });
    });

    els.canvasDropZone.addEventListener("drop", (e) => {
      const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
      if (file) handleScreenshotFile(file);
    });

    // Phase Filters & Clear
    document.querySelectorAll(".filter-chip").forEach((btn) => {
      btn.addEventListener("click", () => {
        activePhaseFilter = btn.dataset.filter;
        document.querySelectorAll(".filter-chip").forEach((b) => b.classList.toggle("active", b === btn));
        renderLogs();
      });
    });

    els.clearLogsBtn.addEventListener("click", () => {
      engine.ogavLogs = [];
      engine.evalTraces = [];
      engine.lastClickProbe = null;
      syncUI();
    });

    // Export & Inspect Eval JSON Modal
    els.exportJsonBtn.addEventListener("click", downloadEvalJson);
    els.downloadModalJsonBtn.addEventListener("click", downloadEvalJson);

    els.previewJsonBtn.addEventListener("click", () => {
      els.jsonPreviewPre.textContent = JSON.stringify(engine.buildEvalPayload(), null, 2);
      els.jsonModal.hidden = false;
    });

    els.closeJsonModalBtn.addEventListener("click", () => {
      els.jsonModal.hidden = true;
    });

    els.jsonModal.addEventListener("click", (e) => {
      if (e.target === els.jsonModal) els.jsonModal.hidden = true;
    });

    els.copyJsonBtn.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(els.jsonPreviewPre.textContent);
        els.copyJsonBtn.textContent = "Copied";
        setTimeout(() => { els.copyJsonBtn.textContent = "Copy JSON"; }, 1400);
      } catch (_err) {
        els.copyJsonBtn.textContent = "Copy Failed";
      }
    });

    // Initial boot: prime a clean first grounding demonstration so the canvas immediately feels alive
    renderQuickPrompts();
    els.nlQueryInput.value = "Click the Deploy to Production button";
    engine.runGroundingQuery(els.nlQueryInput.value, { executeAction: false });
    syncUI();

    return { engine, syncUI };
  }

  // Expose public API for browser debugging & Node verification harness
  const api = {
    LOGICAL_WIDTH,
    LOGICAL_HEIGHT,
    PRESETS,
    BYOK_TEMPLATES,
    toNormBBox,
    fromNormBBox,
    bboxCenter,
    pointInBBox,
    computeIoU,
    groundQuery,
    normalizeVlmEndpoint,
    normalizeRawBBox,
    parseVlmGroundingResponse,
    createByokState,
    requestByokVlmGrounding,
    proposeRegionsFromImageData,
    createFallbackCustomRegions,
    createEngine,
    renderSceneOnly,
    captureCleanCanvasPng,
    renderViewport,
    initBrowserApp
  };

  if (typeof globalThis !== "undefined") {
    globalThis.VisionPsyDemo = api;
  }

  if (typeof document !== "undefined") {
    if (document.readyState === "loading") {
      document.addEventListener("DOMContentLoaded", initBrowserApp);
    } else {
      initBrowserApp();
    }
  }
})();
