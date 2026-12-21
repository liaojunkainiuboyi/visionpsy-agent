"""VisionPsy Agent Core Package.

DoraHacks VisionPsy Hackathon: Build Agents That See (Jan 11-17, 2027).
Provides multi-scale screenshot parsing, closed-loop vision agent execution
with safety confirmation gates, RTX 5060 Ti 16GB QLoRA fine-tuning for
Qwen2.5-VL grounding, and IoU/click-in-bbox evaluation.
"""

from .screen_parser import (
    BBox,
    GridCell,
    MultiScaleGridPlanner,
    ParsedScreen,
    ROICrop,
    ScreenParser,
    UIElement,
    create_synthetic_ui_screenshot,
)
from .eval_grounding import (
    BenchmarkReport,
    CategoryMetrics,
    GroundingEvaluator,
    GroundingEvalSample,
    SampleEvalResult,
    compute_giou,
    compute_iou,
    is_click_in_bbox,
    normalized_center_distance,
    parse_grounding_prediction,
)
from .agent_loop import (
    ActionType,
    AgentRunResult,
    GroundedTarget,
    HeuristicVisionGrounder,
    LoopStepTrace,
    PlannedAction,
    RiskLevel,
    RuleBasedPlanner,
    SafetyAssessment,
    SafetyDecision,
    SafetyGate,
    SafetyPolicy,
    VerificationResult,
    VisionPsyAgent,
    VisualDiffVerifier,
)
from .train_lora import (
    GroundingDatasetBuilder,
    GroundingSample,
    RTX5060TiQLoRAConfig,
    VRAMBudgetEstimate,
    estimate_vram_budget,
)

__all__ = [
    "ActionType",
    "AgentRunResult",
    "BBox",
    "BenchmarkReport",
    "CategoryMetrics",
    "GridCell",
    "GroundedTarget",
    "GroundingDatasetBuilder",
    "GroundingEvalSample",
    "GroundingEvaluator",
    "GroundingSample",
    "HeuristicVisionGrounder",
    "LoopStepTrace",
    "MultiScaleGridPlanner",
    "ParsedScreen",
    "PlannedAction",
    "ROICrop",
    "RTX5060TiQLoRAConfig",
    "RiskLevel",
    "RuleBasedPlanner",
    "SafetyAssessment",
    "SafetyDecision",
    "SafetyGate",
    "SafetyPolicy",
    "SampleEvalResult",
    "ScreenParser",
    "UIElement",
    "VRAMBudgetEstimate",
    "VerificationResult",
    "VisionPsyAgent",
    "VisualDiffVerifier",
    "compute_giou",
    "compute_iou",
    "create_synthetic_ui_screenshot",
    "estimate_vram_budget",
    "is_click_in_bbox",
    "normalized_center_distance",
    "parse_grounding_prediction",
]
