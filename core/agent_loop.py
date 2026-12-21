"""Closed-Loop Vision Agent (Observe -> Ground -> Plan -> Verify) with Safety Gates.

Implements the core VisionPsy execution engine:
1. Observe: capture screenshot + parse multi-scale grid/ROI/OCR elements via `ScreenParser`
2. Ground: map natural-language intent to pixel bounding box & click coordinates
   (local `HeuristicVisionGrounder` + optional Qwen2.5-VL / VLM adapter)
3. Plan: produce structured next action with expected screen transition
4. SafetyGate: classify risk level (SAFE..CRITICAL) and enforce allow/confirm/deny
   gates for destructive, financial, credential, admin, or dangerous-hotkey actions
5. Execute + Verify: perform action in a pluggable `ScreenEnvironment`, capture
   post-action frame, verify visual diff / expected element state, and retry on failure
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple

import numpy as np
from PIL import Image

try:
    from .eval_grounding import parse_grounding_prediction
    from .screen_parser import BBox, ParsedScreen, ScreenParser, UIElement, load_image_rgb
except ImportError:  # pragma: no cover
    import sys
    from pathlib import Path

    _core_dir = str(Path(__file__).resolve().parent)
    if _core_dir not in sys.path:
        sys.path.insert(0, _core_dir)
    from eval_grounding import parse_grounding_prediction
    from screen_parser import BBox, ParsedScreen, ScreenParser, UIElement, load_image_rgb

logger = logging.getLogger(__name__)


class ActionType(str, Enum):
    CLICK = "click"
    DOUBLE_CLICK = "double_click"
    RIGHT_CLICK = "right_click"
    TYPE = "type"
    HOTKEY = "hotkey"
    SCROLL = "scroll"
    DRAG = "drag"
    WAIT = "wait"
    NAVIGATE = "navigate"
    TERMINATE = "terminate"
    NOOP = "noop"


class RiskLevel(int, Enum):
    SAFE = 0
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    CRITICAL = 4


class SafetyDecision(str, Enum):
    ALLOW = "allow"
    REQUIRE_CONFIRMATION = "require_confirmation"
    DENY = "deny"


@dataclass
class GroundedTarget:
    """Resolved on-screen target produced by the Ground phase."""

    query: str
    bbox: BBox
    click_point: Tuple[float, float]
    confidence: float
    element_id: Optional[str] = None
    element_text: str = ""
    element_type: str = "unknown"
    source: str = "heuristic"
    reasoning: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "bbox": self.bbox.as_list(),
            "click_point": [round(self.click_point[0], 2), round(self.click_point[1], 2)],
            "confidence": round(self.confidence, 4),
            "element_id": self.element_id,
            "element_text": self.element_text,
            "element_type": self.element_type,
            "source": self.source,
            "reasoning": self.reasoning,
        }


@dataclass
class PlannedAction:
    """Structured action proposed by the Plan phase."""

    action_type: ActionType
    target: Optional[GroundedTarget] = None
    text: Optional[str] = None
    keys: Optional[List[str]] = None
    scroll_delta: int = 0
    rationale: str = ""
    expected_text: Optional[str] = None
    expect_visual_change: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)

    def summary(self) -> str:
        parts = [self.action_type.value.upper()]
        if self.target:
            label = self.target.element_text or self.target.query
            cx, cy = self.target.click_point
            parts.append(f"'{label}' @ ({cx:.0f}, {cy:.0f})")
        if self.text:
            parts.append(f"text={self.text!r}")
        if self.keys:
            parts.append(f"keys={'+'.join(self.keys)}")
        return " ".join(parts)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "action_type": self.action_type.value,
            "target": self.target.to_dict() if self.target else None,
            "text": self.text,
            "keys": self.keys,
            "scroll_delta": self.scroll_delta,
            "rationale": self.rationale,
            "expected_text": self.expected_text,
            "expect_visual_change": self.expect_visual_change,
            "metadata": self.metadata,
        }


@dataclass
class SafetyAssessment:
    """Result of evaluating a PlannedAction through the SafetyGate."""

    risk_level: RiskLevel
    decision: SafetyDecision
    approved: bool
    reasons: List[str] = field(default_factory=list)
    confirmation_requested: bool = False
    confirmation_granted: Optional[bool] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "risk_level": self.risk_level.name,
            "decision": self.decision.value,
            "approved": self.approved,
            "reasons": self.reasons,
            "confirmation_requested": self.confirmation_requested,
            "confirmation_granted": self.confirmation_granted,
        }


@dataclass
class VerificationResult:
    """Post-action verification outcome produced by the Verify phase."""

    passed: bool
    visual_diff_ratio: float
    roi_diff_ratio: float
    expected_text_found: Optional[bool]
    confidence: float
    notes: str = ""
    retry_recommended: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class LoopStepTrace:
    """Full audit record for a single Observe -> Ground -> Plan -> Verify iteration."""

    step_index: int
    observe_ms: float
    ground_ms: float
    plan_ms: float
    act_ms: float
    verify_ms: float
    element_count: int
    action: PlannedAction
    safety: SafetyAssessment
    executed: bool
    verification: Optional[VerificationResult] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step_index": self.step_index,
            "timings_ms": {
                "observe": round(self.observe_ms, 2),
                "ground": round(self.ground_ms, 2),
                "plan": round(self.plan_ms, 2),
                "act": round(self.act_ms, 2),
                "verify": round(self.verify_ms, 2),
            },
            "element_count": self.element_count,
            "action": self.action.to_dict(),
            "safety": self.safety.to_dict(),
            "executed": self.executed,
            "verification": self.verification.to_dict() if self.verification else None,
        }


@dataclass
class AgentRunResult:
    """Final output of a closed-loop VisionPsyAgent run."""

    goal: str
    completed: bool
    termination_reason: str
    steps: List[LoopStepTrace]
    total_ms: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "goal": self.goal,
            "completed": self.completed,
            "termination_reason": self.termination_reason,
            "step_count": len(self.steps),
            "total_ms": round(self.total_ms, 2),
            "steps": [s.to_dict() for s in self.steps],
        }


# ---------------------------------------------------------------------------
# Safety Confirmation Gate
# ---------------------------------------------------------------------------


@dataclass
class SafetyPolicy:
    """Configurable safety thresholds and pattern rules."""

    auto_approve_max_risk: RiskLevel = RiskLevel.LOW
    hard_deny_min_risk: RiskLevel = RiskLevel.CRITICAL
    dry_run: bool = False
    require_confirm_for_unknown_target: bool = False
    allowed_keywords: List[str] = field(default_factory=list)
    denied_keywords: List[str] = field(default_factory=list)


class SafetyGate:
    """Risk classifier and human-in-the-loop confirmation gate for GUI actions."""

    _CRITICAL_PATTERNS = [
        r"\brm\s+-rf\b",
        r"\bformat\s+[a-z]:",
        r"\bdrop\s+table\b",
        r"\bdrop\s+database\b",
        r"\bwipe\s+(?:disk|drive|system)\b",
        r"\bfactory\s+reset\b",
        r"\bseed\s+phrase\b",
        r"\bprivate\s+key\b",
        r"\bsudo\s+rm\b",
    ]
    _HIGH_RISK_PATTERNS = [
        r"\bdelete\b",
        r"\bremove\s+all\b",
        r"\bpurge\b",
        r"\berase\b",
        r"\buninstall\b",
        r"\bpayment\b",
        r"\bpay\s+now\b",
        r"\bcheckout\b",
        r"\btransfer\b",
        r"\bwithdraw\b",
        r"\bsign\s+transaction\b",
        r"\bapprove\s+spend\b",
        r"\bsend\s+money\b",
        r"\bwire\b",
        r"\bshutdown\b",
        r"\breboot\b",
        r"\bterminate\s+account\b",
        r"\brevoke\b",
    ]
    _MEDIUM_RISK_PATTERNS = [
        r"\bsubmit\b",
        r"\bpublish\b",
        r"\bdeploy\b",
        r"\bsend\b",
        r"\bconfirm\b",
        r"\boverwrite\b",
        r"\bpassword\b",
        r"\bapi[_\s-]?key\b",
        r"\btoken\b",
        r"\bpermission\b",
        r"\bsettings\b",
    ]
    _DANGEROUS_HOTKEYS = {
        ("alt", "f4"),
        ("ctrl", "alt", "del"),
        ("ctrl", "alt", "delete"),
        ("win", "r"),
        ("cmd", "q"),
    }

    def __init__(
        self,
        policy: Optional[SafetyPolicy] = None,
        confirm_callback: Optional[Callable[[PlannedAction, SafetyAssessment], bool]] = None,
    ) -> None:
        self.policy = policy or SafetyPolicy()
        self.confirm_callback = confirm_callback
        self.audit_log: List[Dict[str, Any]] = []

    def assess(
        self,
        action: PlannedAction,
        screen_context: Optional[ParsedScreen] = None,
    ) -> SafetyAssessment:
        if action.action_type in (ActionType.WAIT, ActionType.TERMINATE, ActionType.NOOP):
            return SafetyAssessment(
                risk_level=RiskLevel.SAFE,
                decision=SafetyDecision.ALLOW,
                approved=True,
                reasons=["Non-mutating control action"],
            )

        risk = RiskLevel.SAFE
        reasons: List[str] = []

        # Aggregate textual signals from target label, query, typed text, rationale
        signal_parts: List[str] = []
        if action.target:
            signal_parts.extend([action.target.element_text, action.target.query])
        if action.text:
            signal_parts.append(action.text)
        if action.rationale:
            signal_parts.append(action.rationale)
        combined = " ".join(p for p in signal_parts if p).lower()

        # Explicit policy denylist
        for kw in self.policy.denied_keywords:
            if kw.lower() in combined:
                risk = RiskLevel.CRITICAL
                reasons.append(f"Matched policy denylist keyword: {kw!r}")

        # Pattern checks
        for pat in self._CRITICAL_PATTERNS:
            if re.search(pat, combined, re.IGNORECASE):
                risk = max(risk, RiskLevel.CRITICAL)
                reasons.append(f"Matched critical-risk pattern: {pat}")

        for pat in self._HIGH_RISK_PATTERNS:
            if re.search(pat, combined, re.IGNORECASE):
                risk = max(risk, RiskLevel.HIGH)
                reasons.append(f"Matched high-risk pattern: {pat}")

        for pat in self._MEDIUM_RISK_PATTERNS:
            if re.search(pat, combined, re.IGNORECASE):
                risk = max(risk, RiskLevel.MEDIUM)
                reasons.append(f"Matched medium-risk pattern: {pat}")

        # Hotkey risk check
        if action.action_type == ActionType.HOTKEY and action.keys:
            norm_keys = tuple(k.strip().lower() for k in action.keys)
            if norm_keys in self._DANGEROUS_HOTKEYS:
                risk = max(risk, RiskLevel.HIGH)
                reasons.append(f"Dangerous system hotkey: {'+'.join(action.keys)}")

        # Low-confidence or ungrounded click check
        if action.action_type in (
            ActionType.CLICK,
            ActionType.DOUBLE_CLICK,
            ActionType.RIGHT_CLICK,
        ):
            if action.target is None:
                risk = max(risk, RiskLevel.HIGH)
                reasons.append("Click action has no grounded target")
            elif action.target.confidence < 0.35 and self.policy.require_confirm_for_unknown_target:
                risk = max(risk, RiskLevel.MEDIUM)
                reasons.append(
                    f"Low grounding confidence ({action.target.confidence:.2f})"
                )

        # Allowlist downgrade only if not CRITICAL
        if risk < RiskLevel.CRITICAL and self.policy.allowed_keywords:
            if any(kw.lower() in combined for kw in self.policy.allowed_keywords):
                risk = RiskLevel.LOW
                reasons.append("Downgraded via policy allowlist")

        if risk == RiskLevel.SAFE and action.action_type in (
            ActionType.CLICK,
            ActionType.TYPE,
            ActionType.SCROLL,
            ActionType.NAVIGATE,
        ):
            risk = RiskLevel.LOW
            if not reasons:
                reasons.append("Standard interactive UI action")

        # Decide gate action
        if self.policy.dry_run:
            decision = SafetyDecision.DENY
            approved = False
            reasons.append("Blocked by dry_run mode")
            assessment = SafetyAssessment(
                risk_level=risk,
                decision=decision,
                approved=approved,
                reasons=reasons,
            )
        elif risk >= self.policy.hard_deny_min_risk:
            assessment = SafetyAssessment(
                risk_level=risk,
                decision=SafetyDecision.DENY,
                approved=False,
                reasons=reasons or ["Exceeds maximum allowable risk threshold"],
            )
        elif risk <= self.policy.auto_approve_max_risk:
            assessment = SafetyAssessment(
                risk_level=risk,
                decision=SafetyDecision.ALLOW,
                approved=True,
                reasons=reasons or ["Within auto-approval risk budget"],
            )
        else:
            assessment = SafetyAssessment(
                risk_level=risk,
                decision=SafetyDecision.REQUIRE_CONFIRMATION,
                approved=False,
                reasons=reasons or ["Requires explicit user confirmation"],
                confirmation_requested=True,
                confirmation_granted=None,
            )
            if self.confirm_callback is not None:
                granted = bool(self.confirm_callback(action, assessment))
                assessment.confirmation_granted = granted
                assessment.approved = granted
                if granted:
                    assessment.reasons.append("Approved by confirmation callback")
                else:
                    assessment.reasons.append("Denied by confirmation callback")
            else:
                assessment.confirmation_granted = False
                assessment.approved = False
                assessment.reasons.append("No confirmation callback registered; defaulting to deny")

        self.audit_log.append(
            {
                "action": action.summary(),
                "assessment": assessment.to_dict(),
                "screen_elements": len(screen_context.elements) if screen_context else 0,
            }
        )
        return assessment


# ---------------------------------------------------------------------------
# Pluggable Environment, Grounder, Planner & Verifier
# ---------------------------------------------------------------------------


class ScreenEnvironment(Protocol):
    """Abstract GUI environment consumed by VisionPsyAgent."""

    def capture(self) -> Image.Image:
        ...

    def execute(self, action: PlannedAction) -> bool:
        ...


class GrounderBackend(Protocol):
    def ground(
        self,
        query: str,
        image: Image.Image,
        parsed: ParsedScreen,
    ) -> Optional[GroundedTarget]:
        ...


class PlannerBackend(Protocol):
    def plan(
        self,
        goal: str,
        image: Image.Image,
        parsed: ParsedScreen,
        grounder: GrounderBackend,
        history: Sequence[LoopStepTrace],
    ) -> PlannedAction:
        ...


class HeuristicVisionGrounder:
    """Fast local vision grounder combining text, role, grid cell, and spatial anchors.

    Also supports parsing raw Qwen2.5-VL coordinate responses when paired with a
    VLM callable (`vlm_fn(image, prompt) -> str`).
    """

    def __init__(
        self,
        vlm_fn: Optional[Callable[[Image.Image, str], str]] = None,
        vlm_coord_space: str = "norm1000",
    ) -> None:
        self.vlm_fn = vlm_fn
        self.vlm_coord_space = vlm_coord_space

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return re.findall(r"[a-z0-9]+", text.lower())

    @staticmethod
    def _spatial_bonus(query_lower: str, elem: UIElement, width: int, height: int) -> float:
        cx, cy = elem.bbox.center
        nx = cx / max(1.0, float(width))
        ny = cy / max(1.0, float(height))
        bonus = 0.0
        if "top" in query_lower and ny < 0.35:
            bonus += 0.12
        if "bottom" in query_lower and ny > 0.65:
            bonus += 0.12
        if "left" in query_lower and nx < 0.35:
            bonus += 0.12
        if "right" in query_lower and nx > 0.65:
            bonus += 0.12
        if elem.grid_cell and elem.grid_cell.lower() in query_lower.split():
            bonus += 0.25
        return bonus

    def _ground_via_vlm(
        self, query: str, image: Image.Image, parsed: ParsedScreen
    ) -> Optional[GroundedTarget]:
        if self.vlm_fn is None:
            return None
        prompt = (
            f"Locate the UI element matching: {query}\n"
            f"Return bounding box in <|box_start|>(x1,y1),(x2,y2)<|box_end|> format.\n"
            f"{parsed.to_prompt_context(max_elements=40)}"
        )
        raw = self.vlm_fn(image, prompt)
        box, click = parse_grounding_prediction(
            raw, parsed.width, parsed.height, coord_space=self.vlm_coord_space
        )
        if box is None and click is None:
            return None
        if box is None and click is not None:
            box = BBox(click[0] - 12, click[1] - 12, click[0] + 12, click[1] + 12).clamp(
                parsed.width, parsed.height
            )
        assert box is not None
        point = click if click is not None else box.center
        matched = parsed.element_at(point[0], point[1])
        return GroundedTarget(
            query=query,
            bbox=box,
            click_point=point,
            confidence=0.90,
            element_id=matched.element_id if matched else None,
            element_text=matched.text if matched else query,
            element_type=matched.element_type if matched else "vlm_target",
            source="vlm",
            reasoning=f"Grounded via VLM output: {raw[:120]}",
        )

    def ground(
        self,
        query: str,
        image: Image.Image,
        parsed: ParsedScreen,
    ) -> Optional[GroundedTarget]:
        if self.vlm_fn is not None:
            vlm_hit = self._ground_via_vlm(query, image, parsed)
            if vlm_hit is not None:
                return vlm_hit

        if not parsed.elements:
            return None

        q_lower = query.strip().lower()
        q_tokens = set(self._tokenize(query))
        role_hints = {"button", "input", "search", "icon", "panel", "text"}

        best_elem: Optional[UIElement] = None
        best_score = -1.0

        for elem in parsed.elements:
            e_text = elem.text.strip().lower()
            e_tokens = set(self._tokenize(elem.text))

            score = 0.0
            if e_text and e_text == q_lower:
                score += 1.0
            elif e_text and (e_text in q_lower or q_lower in e_text):
                overlap_ratio = min(len(e_text), len(q_lower)) / max(1, max(len(e_text), len(q_lower)))
                score += 0.65 + 0.25 * overlap_ratio

            if q_tokens and e_tokens:
                inter = len(q_tokens & e_tokens)
                if inter > 0:
                    jaccard = inter / len(q_tokens | e_tokens)
                    recall = inter / len(q_tokens)
                    score += 0.45 * recall + 0.30 * jaccard

            # Role match bonus (e.g. "click settings button", "type into search input")
            if elem.element_type in q_tokens and elem.element_type in role_hints:
                score += 0.15
            if "search" in q_tokens and elem.element_type == "input":
                score += 0.12

            score += self._spatial_bonus(q_lower, elem, parsed.width, parsed.height)
            score += 0.08 * elem.confidence

            # Avoid matching giant background panels unless explicitly requested
            if elem.element_type == "panel" and "panel" not in q_tokens and "status" not in q_tokens:
                score -= 0.25

            if score > best_score:
                best_score = score
                best_elem = elem

        if best_elem is None or best_score < 0.25:
            return None

        conf = max(0.05, min(0.99, best_score / 1.45))
        return GroundedTarget(
            query=query,
            bbox=best_elem.bbox,
            click_point=best_elem.bbox.center,
            confidence=conf,
            element_id=best_elem.element_id,
            element_text=best_elem.text,
            element_type=best_elem.element_type,
            source="heuristic",
            reasoning=f"Matched {best_elem.element_id} ({best_elem.text!r}) score={best_score:.2f}",
        )


class RuleBasedPlanner:
    """Deterministic multi-step planner for scripted goals or offline agent verification."""

    def __init__(
        self,
        goal_steps: Optional[Sequence[Dict[str, Any]]] = None,
        completion_text: Optional[str] = None,
    ) -> None:
        self.goal_steps = list(goal_steps) if goal_steps else []
        self.completion_text = completion_text

    def _completed_step_count(self, history: Sequence[LoopStepTrace]) -> int:
        return sum(
            1
            for h in history
            if h.executed and (h.verification is None or h.verification.passed)
        )

    def plan(
        self,
        goal: str,
        image: Image.Image,
        parsed: ParsedScreen,
        grounder: GrounderBackend,
        history: Sequence[LoopStepTrace],
    ) -> PlannedAction:
        # Check completion condition on screen
        if self.completion_text and parsed.find_by_text(self.completion_text):
            return PlannedAction(
                action_type=ActionType.TERMINATE,
                rationale=f"Observed completion text {self.completion_text!r} on screen.",
                expect_visual_change=False,
            )

        # Follow explicit scripted plan steps if provided
        if self.goal_steps:
            idx = self._completed_step_count(history)
            if idx >= len(self.goal_steps):
                return PlannedAction(
                    action_type=ActionType.TERMINATE,
                    rationale="All planned goal steps verified complete.",
                    expect_visual_change=False,
                )
            spec = self.goal_steps[idx]
            action_type = ActionType(spec.get("action_type", "click"))
            target_query = spec.get("target")
            target = (
                grounder.ground(str(target_query), image, parsed)
                if target_query
                else None
            )
            return PlannedAction(
                action_type=action_type,
                target=target,
                text=spec.get("text"),
                keys=spec.get("keys"),
                scroll_delta=int(spec.get("scroll_delta", 0)),
                rationale=str(spec.get("rationale", f"Step {idx + 1}: {goal}")),
                expected_text=spec.get("expected_text"),
                expect_visual_change=bool(spec.get("expect_visual_change", True)),
            )

        # Single-shot natural language fallback (e.g., "Click Save Report")
        if self._completed_step_count(history) >= 1:
            return PlannedAction(
                action_type=ActionType.TERMINATE,
                rationale="Primary grounded action executed and verified.",
                expect_visual_change=False,
            )

        m_type = re.search(r"type\s+['\"]([^'\"]+)['\"]\s+(?:in|into)\s+(.+)", goal, re.IGNORECASE)
        if m_type:
            typed_text, query = m_type.group(1), m_type.group(2).strip()
            target = grounder.ground(query, image, parsed)
            return PlannedAction(
                action_type=ActionType.TYPE,
                target=target,
                text=typed_text,
                rationale=f"Type {typed_text!r} into {query!r}",
            )

        target = grounder.ground(goal, image, parsed)
        if target is None:
            return PlannedAction(
                action_type=ActionType.NOOP,
                rationale=f"Could not ground target for goal: {goal}",
                expect_visual_change=False,
            )
        return PlannedAction(
            action_type=ActionType.CLICK,
            target=target,
            rationale=f"Click grounded element {target.element_text or target.element_id}",
        )


class VisualDiffVerifier:
    """Verifies action execution via global/ROI pixel diff and expected screen text."""

    def __init__(
        self,
        min_global_diff_ratio: float = 0.001,
        min_roi_diff_ratio: float = 0.008,
        pixel_delta_threshold: int = 12,
    ) -> None:
        self.min_global_diff_ratio = min_global_diff_ratio
        self.min_roi_diff_ratio = min_roi_diff_ratio
        self.pixel_delta_threshold = pixel_delta_threshold

    def verify(
        self,
        before_image: Image.Image,
        after_image: Image.Image,
        after_parsed: ParsedScreen,
        action: PlannedAction,
    ) -> VerificationResult:
        if action.action_type in (ActionType.WAIT, ActionType.TERMINATE, ActionType.NOOP):
            return VerificationResult(
                passed=True,
                visual_diff_ratio=0.0,
                roi_diff_ratio=0.0,
                expected_text_found=None,
                confidence=1.0,
                notes="Control action requires no visual transition.",
                retry_recommended=False,
            )

        arr_before = np.asarray(load_image_rgb(before_image), dtype=np.int16)
        arr_after = np.asarray(load_image_rgb(after_image), dtype=np.int16)

        if arr_before.shape != arr_after.shape:
            global_diff = 1.0
            roi_diff = 1.0
        else:
            delta = np.abs(arr_after - arr_before).max(axis=2)
            changed_mask = delta >= self.pixel_delta_threshold
            global_diff = float(changed_mask.mean())

            if action.target is not None:
                h, w = changed_mask.shape
                roi = action.target.bbox.expand(24.0, 24.0).clamp(w, h)
                x1, y1, x2, y2 = roi.as_int_tuple()
                if x2 > x1 and y2 > y1:
                    roi_diff = float(changed_mask[y1:y2, x1:x2].mean())
                else:
                    roi_diff = global_diff
            else:
                roi_diff = global_diff

        expected_found: Optional[bool] = None
        if action.expected_text:
            expected_found = len(after_parsed.find_by_text(action.expected_text)) > 0

        visual_changed = (
            global_diff >= self.min_global_diff_ratio
            or roi_diff >= self.min_roi_diff_ratio
        )

        if expected_found is True:
            passed = True
            conf = 0.96
            notes = f"Expected text {action.expected_text!r} verified on screen."
        elif expected_found is False:
            passed = False
            conf = 0.25
            notes = (
                f"Expected text {action.expected_text!r} not found "
                f"(global_diff={global_diff:.4f}, roi_diff={roi_diff:.4f})."
            )
        elif not action.expect_visual_change:
            passed = True
            conf = 0.85
            notes = "Visual change not required for this action."
        else:
            passed = visual_changed
            conf = 0.88 if passed else 0.20
            notes = (
                f"Visual state changed (global={global_diff:.4f}, roi={roi_diff:.4f})."
                if passed
                else f"No visual state change detected (global={global_diff:.4f}, roi={roi_diff:.4f})."
            )

        return VerificationResult(
            passed=passed,
            visual_diff_ratio=round(global_diff, 6),
            roi_diff_ratio=round(roi_diff, 6),
            expected_text_found=expected_found,
            confidence=conf,
            notes=notes,
            retry_recommended=not passed,
        )


# ---------------------------------------------------------------------------
# Closed-Loop Agent Orchestrator
# ---------------------------------------------------------------------------


class VisionPsyAgent:
    """Observe -> Ground -> Plan -> SafetyGate -> Execute -> Verify closed-loop agent."""

    def __init__(
        self,
        environment: ScreenEnvironment,
        parser: Optional[ScreenParser] = None,
        grounder: Optional[GrounderBackend] = None,
        planner: Optional[PlannerBackend] = None,
        verifier: Optional[VisualDiffVerifier] = None,
        safety_gate: Optional[SafetyGate] = None,
        max_steps: int = 8,
        max_consecutive_failures: int = 3,
    ) -> None:
        self.environment = environment
        self.parser = parser or ScreenParser()
        self.grounder = grounder or HeuristicVisionGrounder()
        self.planner = planner or RuleBasedPlanner()
        self.verifier = verifier or VisualDiffVerifier()
        self.safety_gate = safety_gate or SafetyGate()
        self.max_steps = max_steps
        self.max_consecutive_failures = max_consecutive_failures

    def run(
        self,
        goal: str,
        extra_elements_fn: Optional[Callable[[], Sequence[UIElement]]] = None,
    ) -> AgentRunResult:
        run_t0 = time.perf_counter()
        traces: List[LoopStepTrace] = []
        consecutive_failures = 0
        focus_regions: Optional[List[BBox]] = None

        for step_idx in range(1, self.max_steps + 1):
            # 1) OBSERVE
            t_obs = time.perf_counter()
            before_img = self.environment.capture()
            extra = extra_elements_fn() if extra_elements_fn else None
            parsed = self.parser.parse(
                before_img,
                focus_regions=focus_regions,
                extra_elements=extra,
            )
            observe_ms = (time.perf_counter() - t_obs) * 1000.0

            # 2 & 3) GROUND + PLAN
            t_plan = time.perf_counter()
            ground_time_holder = [0.0]

            class _TimedGrounder:
                def __init__(self, inner: GrounderBackend) -> None:
                    self._inner = inner

                def ground(
                    self, query: str, image: Image.Image, screen: ParsedScreen
                ) -> Optional[GroundedTarget]:
                    tg = time.perf_counter()
                    res = self._inner.ground(query, image, screen)
                    ground_time_holder[0] += (time.perf_counter() - tg) * 1000.0
                    return res

            timed_grounder = _TimedGrounder(self.grounder)
            action = self.planner.plan(goal, before_img, parsed, timed_grounder, traces)
            total_plan_ms = (time.perf_counter() - t_plan) * 1000.0
            ground_ms = ground_time_holder[0]
            plan_ms = max(0.0, total_plan_ms - ground_ms)

            # 4) SAFETY GATE
            safety = self.safety_gate.assess(action, screen_context=parsed)

            if action.action_type == ActionType.TERMINATE:
                traces.append(
                    LoopStepTrace(
                        step_index=step_idx,
                        observe_ms=observe_ms,
                        ground_ms=ground_ms,
                        plan_ms=plan_ms,
                        act_ms=0.0,
                        verify_ms=0.0,
                        element_count=len(parsed.elements),
                        action=action,
                        safety=safety,
                        executed=True,
                        verification=VerificationResult(
                            passed=True,
                            visual_diff_ratio=0.0,
                            roi_diff_ratio=0.0,
                            expected_text_found=None,
                            confidence=1.0,
                            notes="Agent terminated cleanly.",
                        ),
                    )
                )
                return AgentRunResult(
                    goal=goal,
                    completed=True,
                    termination_reason=action.rationale or "goal_completed",
                    steps=traces,
                    total_ms=(time.perf_counter() - run_t0) * 1000.0,
                )

            if not safety.approved:
                traces.append(
                    LoopStepTrace(
                        step_index=step_idx,
                        observe_ms=observe_ms,
                        ground_ms=ground_ms,
                        plan_ms=plan_ms,
                        act_ms=0.0,
                        verify_ms=0.0,
                        element_count=len(parsed.elements),
                        action=action,
                        safety=safety,
                        executed=False,
                        verification=None,
                    )
                )
                return AgentRunResult(
                    goal=goal,
                    completed=False,
                    termination_reason=f"blocked_by_safety_gate:{safety.decision.value}",
                    steps=traces,
                    total_ms=(time.perf_counter() - run_t0) * 1000.0,
                )

            # 5) EXECUTE
            t_act = time.perf_counter()
            exec_ok = self.environment.execute(action)
            act_ms = (time.perf_counter() - t_act) * 1000.0

            # 6) VERIFY
            t_ver = time.perf_counter()
            after_img = self.environment.capture()
            after_extra = extra_elements_fn() if extra_elements_fn else None
            after_parsed = self.parser.parse(after_img, extra_elements=after_extra)
            verification = self.verifier.verify(
                before_img, after_img, after_parsed, action
            )
            if not exec_ok:
                verification.passed = False
                verification.retry_recommended = True
                verification.notes = "Environment reported action execution failure."
            verify_ms = (time.perf_counter() - t_ver) * 1000.0

            traces.append(
                LoopStepTrace(
                    step_index=step_idx,
                    observe_ms=observe_ms,
                    ground_ms=ground_ms,
                    plan_ms=plan_ms,
                    act_ms=act_ms,
                    verify_ms=verify_ms,
                    element_count=len(parsed.elements),
                    action=action,
                    safety=safety,
                    executed=exec_ok,
                    verification=verification,
                )
            )

            if verification.passed:
                consecutive_failures = 0
                focus_regions = None
            else:
                consecutive_failures += 1
                # Zoom in around the failed target ROI on next retry
                focus_regions = [action.target.bbox] if action.target else None
                if consecutive_failures >= self.max_consecutive_failures:
                    return AgentRunResult(
                        goal=goal,
                        completed=False,
                        termination_reason="max_consecutive_verification_failures",
                        steps=traces,
                        total_ms=(time.perf_counter() - run_t0) * 1000.0,
                    )

        return AgentRunResult(
            goal=goal,
            completed=False,
            termination_reason="max_steps_reached",
            steps=traces,
            total_ms=(time.perf_counter() - run_t0) * 1000.0,
        )


__all__ = [
    "ActionType",
    "AgentRunResult",
    "GroundedTarget",
    "GrounderBackend",
    "HeuristicVisionGrounder",
    "LoopStepTrace",
    "PlannedAction",
    "PlannerBackend",
    "RiskLevel",
    "RuleBasedPlanner",
    "SafetyAssessment",
    "SafetyDecision",
    "SafetyGate",
    "SafetyPolicy",
    "ScreenEnvironment",
    "VerificationResult",
    "VisionPsyAgent",
    "VisualDiffVerifier",
]
