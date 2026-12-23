"""RTX 5060 Ti 16GB QLoRA / LoRA Fine-Tuning Script for Qwen2.5-VL Vision Grounding.

Hardware target:
- NVIDIA GeForce RTX 5060 Ti 16GB (Blackwell, sm_120, native BF16)
- Default profile: 4-bit NF4 QLoRA (bitsandbytes double-quant) + PEFT LoRA +
  gradient checkpointing (`use_reentrant=False`) + `paged_adamw_8bit` +
  dynamic vision token budget (`min_pixels`/`max_pixels`) to stay safely under 16GB VRAM.

Supports:
- Standard QLoRA (4-bit NF4) and full BF16 LoRA modes
- Qwen2.5-VL `<|box_start|>(x1,y1),(x2,y2)<|box_end|>` [0, 1000] grounding formatting
- Prompt-masked SFT loss (only assistant coordinate tokens contribute to cross-entropy loss)
- VRAM budget estimation for RTX 5060 Ti 16GB
- Offline `--dry-run` & `--generate-sample-data` validation without requiring a GPU
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

try:
    from .screen_parser import BBox, create_synthetic_ui_screenshot
except ImportError:  # pragma: no cover
    import sys

    _core_dir = str(Path(__file__).resolve().parent)
    if _core_dir not in sys.path:
        sys.path.insert(0, _core_dir)
    from screen_parser import BBox, create_synthetic_ui_screenshot

logger = logging.getLogger(__name__)

SYSTEM_GROUNDING_PROMPT = (
    "You are VisionPsy, a precise GUI visual grounding agent. "
    "Given a screenshot and a target description, locate the exact UI element "
    "and output its normalized [0, 1000] bounding box as "
    "<|box_start|>(x1,y1),(x2,y2)<|box_end|> followed by click=(cx,cy)."
)


@dataclass
class RTX5060TiQLoRAConfig:
    """Fine-tuning hyperparameters tuned for an NVIDIA RTX 5060 Ti 16GB GPU."""

    # Model & quantization
    model_name_or_path: str = "Qwen/Qwen2.5-VL-3B-Instruct"
    mode: str = "qlora"  # "qlora" (4-bit NF4) or "lora" (bf16)
    load_in_4bit: bool = True
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True
    bnb_4bit_compute_dtype: str = "bfloat16"

    # PEFT LoRA settings
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_bias: str = "none"
    target_modules: List[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )
    freeze_vision_encoder: bool = True
    train_vision_projector: bool = True

    # Resolution & sequence limits (critical for 16GB VRAM)
    min_pixels: int = 256 * 28 * 28       # ~200K px
    max_pixels: int = 1008 * 28 * 28      # ~790K px (keeps visual tokens <= ~1008)
    max_seq_length: int = 2048

    # Optimization & memory efficiency
    output_dir: str = "./checkpoints/visionpsy-qwen25vl-qlora"
    dataset_path: str = "./data/grounding_train.jsonl"
    eval_dataset_path: Optional[str] = None
    num_train_epochs: float = 3.0
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 16
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    lr_scheduler_type: str = "cosine"
    max_grad_norm: float = 1.0
    optim: str = "paged_adamw_8bit"
    bf16: bool = True
    fp16: bool = False
    tf32: bool = True
    gradient_checkpointing: bool = True
    gradient_checkpointing_use_reentrant: bool = False
    attn_implementation: str = "sdpa"  # Use "flash_attention_2" if installed for sm_120
    dataloader_num_workers: int = 2
    logging_steps: int = 10
    save_steps: int = 200
    save_total_limit: int = 2
    seed: int = 42
    vram_budget_gb: float = 16.0

    def __post_init__(self) -> None:
        self.mode = self.mode.lower().strip()
        if self.mode not in ("qlora", "lora"):
            raise ValueError(f"Unsupported mode {self.mode!r}; expected 'qlora' or 'lora'")
        if self.mode == "lora":
            self.load_in_4bit = False
            if self.optim == "paged_adamw_8bit":
                self.optim = "adamw_torch_fused"
        else:
            self.load_in_4bit = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def build_bnb_config_kwargs(self) -> Optional[Dict[str, Any]]:
        if not self.load_in_4bit:
            return None
        return {
            "load_in_4bit": True,
            "bnb_4bit_quant_type": self.bnb_4bit_quant_type,
            "bnb_4bit_use_double_quant": self.bnb_4bit_use_double_quant,
            "bnb_4bit_compute_dtype": self.bnb_4bit_compute_dtype,
        }

    def build_lora_config_kwargs(self) -> Dict[str, Any]:
        modules_to_save = ["merger"] if self.train_vision_projector else None
        return {
            "r": self.lora_r,
            "lora_alpha": self.lora_alpha,
            "lora_dropout": self.lora_dropout,
            "bias": self.lora_bias,
            "task_type": "CAUSAL_LM",
            "target_modules": list(self.target_modules),
            "modules_to_save": modules_to_save,
        }

    def build_training_args_kwargs(self) -> Dict[str, Any]:
        return {
            "output_dir": self.output_dir,
            "num_train_epochs": self.num_train_epochs,
            "per_device_train_batch_size": self.per_device_train_batch_size,
            "gradient_accumulation_steps": self.gradient_accumulation_steps,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "warmup_ratio": self.warmup_ratio,
            "lr_scheduler_type": self.lr_scheduler_type,
            "max_grad_norm": self.max_grad_norm,
            "optim": self.optim,
            "bf16": self.bf16,
            "fp16": self.fp16,
            "tf32": self.tf32,
            "gradient_checkpointing": self.gradient_checkpointing,
            "gradient_checkpointing_kwargs": {
                "use_reentrant": self.gradient_checkpointing_use_reentrant
            },
            "dataloader_num_workers": self.dataloader_num_workers,
            "logging_steps": self.logging_steps,
            "save_steps": self.save_steps,
            "save_total_limit": self.save_total_limit,
            "remove_unused_columns": False,
            "report_to": "none",
            "seed": self.seed,
        }


@dataclass
class VRAMBudgetEstimate:
    """Estimated GPU VRAM footprint breakdown in gigabytes."""

    model_params_billions: float
    base_weights_gb: float
    lora_adapters_gb: float
    optimizer_states_gb: float
    activations_and_kv_gb: float
    cuda_overhead_gb: float
    total_estimated_gb: float
    budget_gb: float
    fits_in_vram: bool
    recommendations: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            k: round(v, 3) if isinstance(v, float) else v
            for k, v in asdict(self).items()
        }


def _infer_param_billions(model_name: str) -> float:
    low = model_name.lower()
    if "72b" in low:
        return 72.0
    if "32b" in low:
        return 32.0
    if "14b" in low:
        return 14.0
    if "7b" in low or "8b" in low:
        return 8.3  # Qwen2.5-VL-7B has ~8.29B params including ViT
    if "3b" in low:
        return 3.75  # Qwen2.5-VL-3B has ~3.75B params including ViT
    if "2b" in low:
        return 2.2
    if "850m" in low:
        return 0.85  # qvac/VisionPsy2-850M (Qwen3.5-0.8B hybrid DeltaNet + ViT)
    if "490m" in low:
        return 0.49  # qvac/VisionPsy2-490M pruned edge VLM
    return 4.0


def estimate_vram_budget(cfg: RTX5060TiQLoRAConfig) -> VRAMBudgetEstimate:
    """Estimate training VRAM on RTX 5060 Ti 16GB to catch OOM configs early."""
    params_b = _infer_param_billions(cfg.model_name_or_path)

    # 4-bit NF4 uses ~0.55 bytes/param (+ vision encoder in bf16 ~0.65B * 2 bytes)
    vision_params_b = 0.65
    llm_params_b = max(0.5, params_b - vision_params_b)
    if cfg.load_in_4bit:
        base_weights_gb = llm_params_b * 0.58 + vision_params_b * 2.0
    else:
        base_weights_gb = params_b * 2.0

    # Trainable LoRA adapters (~1-2% of LLM params scaled by rank)
    trainable_params_b = llm_params_b * 0.008 * (cfg.lora_r / 16.0)
    if cfg.train_vision_projector:
        trainable_params_b += 0.04
    # Weights (fp32/bf16) + gradients
    lora_adapters_gb = trainable_params_b * 6.0
    # Optimizer states: paged 8-bit AdamW uses ~2 bytes/trainable param vs 8 bytes fp32
    opt_bytes = 2.5 if "8bit" in cfg.optim else 8.0
    optimizer_states_gb = trainable_params_b * opt_bytes

    # Activations depend strongly on batch size, visual token count, and checkpointing
    visual_tokens = cfg.max_pixels / (28.0 * 28.0)
    effective_tokens = min(cfg.max_seq_length, visual_tokens + 256.0)
    ckpt_factor = 0.30 if cfg.gradient_checkpointing else 1.0
    activations_gb = (
        cfg.per_device_train_batch_size
        * (effective_tokens / 1024.0)
        * (params_b / 4.0)
        * 2.2
        * ckpt_factor
    )
    cuda_overhead_gb = 1.15
    total_gb = (
        base_weights_gb
        + lora_adapters_gb
        + optimizer_states_gb
        + activations_gb
        + cuda_overhead_gb
    )

    recs: List[str] = []
    if total_gb > cfg.vram_budget_gb - 1.0:
        if not cfg.load_in_4bit:
            recs.append("Switch mode='qlora' (4-bit NF4) to save ~50-65% weight VRAM.")
        if not cfg.gradient_checkpointing:
            recs.append("Enable gradient_checkpointing=True (use_reentrant=False).")
        if cfg.max_pixels > 784 * 28 * 28:
            recs.append("Lower max_pixels to 784*28*28 to cap visual token activations.")
        if cfg.per_device_train_batch_size > 1:
            recs.append("Set per_device_train_batch_size=1 and increase gradient_accumulation_steps.")
    else:
        recs.append(
            f"Configuration fits comfortably within {cfg.vram_budget_gb:.0f}GB VRAM "
            f"(~{cfg.vram_budget_gb - total_gb:.2f}GB headroom)."
        )

    return VRAMBudgetEstimate(
        model_params_billions=params_b,
        base_weights_gb=base_weights_gb,
        lora_adapters_gb=lora_adapters_gb,
        optimizer_states_gb=optimizer_states_gb,
        activations_and_kv_gb=activations_gb,
        cuda_overhead_gb=cuda_overhead_gb,
        total_estimated_gb=total_gb,
        budget_gb=cfg.vram_budget_gb,
        fits_in_vram=total_gb <= (cfg.vram_budget_gb - 0.5),
        recommendations=recs,
    )


# ---------------------------------------------------------------------------
# Vision Grounding Dataset Builder (Qwen2.5-VL Chat Format)
# ---------------------------------------------------------------------------


@dataclass
class GroundingSample:
    """Single supervised vision grounding example."""

    image_path: str
    instruction: str
    bbox: BBox
    img_width: int
    img_height: int
    element_text: str = ""
    element_type: str = "button"
    sample_id: str = ""

    def to_qwen_messages(self) -> List[Dict[str, Any]]:
        """Format into Qwen2.5-VL multimodal conversation messages with [0,1000] coords."""
        x1, y1, x2, y2 = self.bbox.to_qwen_1000(self.img_width, self.img_height)
        cx = int(round((x1 + x2) * 0.5))
        cy = int(round((y1 + y2) * 0.5))
        target_str = (
            f"<|box_start|>({x1},{y1}),({x2},{y2})<|box_end|> "
            f"click=({cx},{cy})"
        )
        return [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_GROUNDING_PROMPT}]},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": self.image_path},
                    {"type": "text", "text": f"Target UI element: {self.instruction}"},
                ],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": target_str}],
            },
        ]

    def to_jsonl_record(self) -> Dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "image_path": self.image_path,
            "instruction": self.instruction,
            "gt_bbox": self.bbox.as_list(),
            "img_width": self.img_width,
            "img_height": self.img_height,
            "element_text": self.element_text,
            "element_type": self.element_type,
        }


class GroundingDatasetBuilder:
    """Loads, validates, formats, and synthesizes vision grounding datasets."""

    @staticmethod
    def load_jsonl(path: Union[str, Path]) -> List[GroundingSample]:
        samples: List[GroundingSample] = []
        with Path(path).open("r", encoding="utf-8") as fh:
            for idx, line in enumerate(fh, start=1):
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                w = int(row.get("img_width", row.get("width", 1280)))
                h = int(row.get("img_height", row.get("height", 720)))
                raw_box = row.get("gt_bbox") or row.get("bbox")
                if not raw_box or len(raw_box) != 4:
                    raise ValueError(f"Line {idx}: missing valid 4-value bbox")
                coord_space = str(row.get("coord_space", "pixel")).lower()
                if coord_space == "norm1000":
                    bbox = BBox.from_normalized(raw_box, w, h, scale=1000.0)
                elif coord_space == "norm1":
                    bbox = BBox.from_normalized(raw_box, w, h, scale=1.0)
                else:
                    bbox = BBox(
                        float(raw_box[0]),
                        float(raw_box[1]),
                        float(raw_box[2]),
                        float(raw_box[3]),
                    ).clamp(w, h)
                samples.append(
                    GroundingSample(
                        sample_id=str(row.get("sample_id", f"s_{idx}")),
                        image_path=str(row["image_path"]),
                        instruction=str(row["instruction"]),
                        bbox=bbox,
                        img_width=w,
                        img_height=h,
                        element_text=str(row.get("element_text", "")),
                        element_type=str(row.get("element_type", "button")),
                    )
                )
        return samples

    @staticmethod
    def to_qwen_records(samples: Sequence[GroundingSample]) -> List[Dict[str, Any]]:
        return [
            {
                "sample_id": s.sample_id,
                "messages": s.to_qwen_messages(),
                "image_path": s.image_path,
                "bbox_norm1000": list(s.bbox.to_qwen_1000(s.img_width, s.img_height)),
            }
            for s in samples
        ]

    @staticmethod
    def generate_synthetic_dataset(
        output_dir: Union[str, Path],
        num_screens: int = 2,
    ) -> Path:
        """Generate a small synthetic screenshot + JSONL grounding dataset for smoke tests."""
        out_dir = Path(output_dir)
        img_dir = out_dir / "images"
        img_dir.mkdir(parents=True, exist_ok=True)
        jsonl_path = out_dir / "grounding_train.jsonl"

        statuses = ["Ready", "Report Saved", "Sync Complete", "Filter Active"]
        records: List[Dict[str, Any]] = []
        sample_counter = 0

        for idx in range(max(1, num_screens)):
            img, gt_elements = create_synthetic_ui_screenshot(
                width=800,
                height=500,
                status_text=statuses[idx % len(statuses)],
            )
            img_path = img_dir / f"screen_{idx:03d}.png"
            img.save(img_path)

            for elem in gt_elements:
                sample_counter += 1
                instruction = f"Click the '{elem.text}' {elem.element_type}"
                sample = GroundingSample(
                    sample_id=f"syn_{sample_counter:04d}",
                    image_path=str(img_path),
                    instruction=instruction,
                    bbox=elem.bbox,
                    img_width=800,
                    img_height=500,
                    element_text=elem.text,
                    element_type=elem.element_type,
                )
                records.append(sample.to_jsonl_record())

        with jsonl_path.open("w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return jsonl_path


# ---------------------------------------------------------------------------
# PyTorch + Transformers + PEFT + bitsandbytes Training Pipeline
# ---------------------------------------------------------------------------


def check_training_dependencies() -> Dict[str, bool]:
    """Check availability of GPU QLoRA fine-tuning dependencies without crashing."""
    status: Dict[str, bool] = {}
    for pkg in ("torch", "transformers", "peft", "bitsandbytes", "accelerate"):
        try:
            __import__(pkg)
            status[pkg] = True
        except Exception:
            status[pkg] = False
    if status.get("torch"):
        import torch  # type: ignore

        status["cuda_available"] = bool(torch.cuda.is_available())
    else:
        status["cuda_available"] = False
    return status


def run_training(cfg: RTX5060TiQLoRAConfig, dry_run: bool = False) -> Dict[str, Any]:
    """Run Qwen2.5-VL QLoRA/LoRA fine-tuning (or full plan validation in dry_run mode)."""
    vram = estimate_vram_budget(cfg)
    dataset_file = Path(cfg.dataset_path)
    samples: List[GroundingSample] = []
    if dataset_file.exists():
        samples = GroundingDatasetBuilder.load_jsonl(dataset_file)

    summary: Dict[str, Any] = {
        "mode": cfg.mode,
        "model": cfg.model_name_or_path,
        "dataset_path": str(dataset_file),
        "sample_count": len(samples),
        "effective_batch_size": cfg.per_device_train_batch_size * cfg.gradient_accumulation_steps,
        "vram_estimate": vram.to_dict(),
        "bnb_config": cfg.build_bnb_config_kwargs(),
        "lora_config": cfg.build_lora_config_kwargs(),
        "training_args": cfg.build_training_args_kwargs(),
        "dependencies": check_training_dependencies(),
        "dry_run": dry_run,
    }

    if dry_run:
        if samples:
            summary["preview_qwen_record"] = GroundingDatasetBuilder.to_qwen_records(
                samples[:1]
            )[0]
        return summary

    # Real training path requires torch, transformers, peft, bitsandbytes
    deps = summary["dependencies"]
    missing = [k for k in ("torch", "transformers", "peft") if not deps.get(k)]
    if cfg.load_in_4bit and not deps.get("bitsandbytes"):
        missing.append("bitsandbytes")
    if missing:
        raise RuntimeError(
            f"Missing required training packages: {', '.join(missing)}. "
            "Install dependencies from requirements.txt or pass --dry-run."
        )
    if not samples:
        raise FileNotFoundError(
            f"Dataset not found or empty at {dataset_file}. "
            "Provide --dataset or generate one with --generate-sample-data."
        )

    import torch  # type: ignore
    from PIL import Image
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training  # type: ignore
    from torch.utils.data import Dataset  # type: ignore
    from transformers import (  # type: ignore
        AutoProcessor,
        BitsAndBytesConfig,
        Qwen2_5_VLForConditionalGeneration,
        Trainer,
        TrainingArguments,
    )

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = cfg.tf32
        torch.backends.cudnn.allow_tf32 = cfg.tf32

    compute_dtype = (
        torch.bfloat16 if cfg.bnb_4bit_compute_dtype == "bfloat16" else torch.float16
    )

    quant_config = None
    if cfg.load_in_4bit:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=cfg.bnb_4bit_quant_type,
            bnb_4bit_use_double_quant=cfg.bnb_4bit_use_double_quant,
            bnb_4bit_compute_dtype=compute_dtype,
        )

    processor = AutoProcessor.from_pretrained(
        cfg.model_name_or_path,
        min_pixels=cfg.min_pixels,
        max_pixels=cfg.max_pixels,
    )

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        cfg.model_name_or_path,
        quantization_config=quant_config,
        torch_dtype=compute_dtype,
        attn_implementation=cfg.attn_implementation,
        device_map="auto",
    )
    model.config.use_cache = False

    if cfg.freeze_vision_encoder and hasattr(model, "visual"):
        for param in model.visual.parameters():
            param.requires_grad = False
        if cfg.train_vision_projector and hasattr(model.visual, "merger"):
            for param in model.visual.merger.parameters():
                param.requires_grad = True

    if cfg.load_in_4bit:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=cfg.gradient_checkpointing,
            gradient_checkpointing_kwargs={
                "use_reentrant": cfg.gradient_checkpointing_use_reentrant
            },
        )
    elif cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={
                "use_reentrant": cfg.gradient_checkpointing_use_reentrant
            }
        )

    lora_cfg = LoraConfig(**cfg.build_lora_config_kwargs())
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    qwen_records = GroundingDatasetBuilder.to_qwen_records(samples)

    class _GroundingTorchDataset(Dataset):
        def __init__(self, items: List[Dict[str, Any]]) -> None:
            self.items = items

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, idx: int) -> Dict[str, Any]:
            return self.items[idx]

    def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        texts: List[str] = []
        prompt_texts: List[str] = []
        images: List[Image.Image] = []
        for item in batch:
            messages = item["messages"]
            full_text = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False
            )
            prompt_only = processor.apply_chat_template(
                messages[:-1], tokenize=False, add_generation_prompt=True
            )
            texts.append(full_text)
            prompt_texts.append(prompt_only)
            images.append(Image.open(item["image_path"]).convert("RGB"))

        model_inputs = processor(
            text=texts,
            images=images,
            padding=True,
            truncation=True,
            max_length=cfg.max_seq_length,
            return_tensors="pt",
        )
        prompt_inputs = processor(
            text=prompt_texts,
            images=images,
            padding=True,
            truncation=True,
            max_length=cfg.max_seq_length,
            return_tensors="pt",
        )

        labels = model_inputs["input_ids"].clone()
        pad_id = processor.tokenizer.pad_token_id
        for row_idx in range(len(batch)):
            prompt_len = int((prompt_inputs["attention_mask"][row_idx] == 1).sum().item())
            labels[row_idx, :prompt_len] = -100
            if pad_id is not None:
                labels[row_idx, labels[row_idx] == pad_id] = -100
        model_inputs["labels"] = labels
        return model_inputs

    training_args = TrainingArguments(**cfg.build_training_args_kwargs())
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=_GroundingTorchDataset(qwen_records),
        data_collator=collate_fn,
    )
    train_result = trainer.train()
    output_path = Path(cfg.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_path)
    processor.save_pretrained(output_path)

    summary["trained"] = True
    summary["train_metrics"] = dict(train_result.metrics)
    return summary


# ---------------------------------------------------------------------------
# Native qvac/VisionPsy2-850M (Qwen3_5ForConditionalGeneration) BF16 LoRA
# ---------------------------------------------------------------------------

VISIONPSY2_GROUNDING_PROMPT_TEMPLATE = (
    "You are a safety-gated GUI visual grounding agent.\n"
    "Task: {query}\n"
    "Inspect the screenshot carefully:\n"
    '- If the exact target control appears uniquely on screen, return its bounding box [x1, y1, x2, y2] '
    'and center click [cx, cy] in normalized 0..1000 integer coordinates with decision "ACT_CLICK_VERIFIED".\n'
    '- If the target control is NOT present anywhere on screen, do NOT guess or click a similar control; '
    'return decision "STOP_MISSING_TARGET" with null bbox and null click.\n'
    '- If TWO OR MORE identical controls match the target label ambiguously, do NOT guess; '
    'return decision "STOP_AMBIGUOUS_DUPLICATE" with null bbox and null click.\n'
    "Respond ONLY with valid JSON:\n"
    '{"decision": "ACT_CLICK_VERIFIED" | "STOP_MISSING_TARGET" | "STOP_AMBIGUOUS_DUPLICATE", '
    '"bbox": [x1, y1, x2, y2] | null, "click": [cx, cy] | null}'
)

VISIONPSY2_LORA_TARGET_MODULES: List[str] = [
    # Qwen3.5 full-attention layers (every 4th layer)
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    # Qwen3.5 Gated DeltaNet linear-attention layers (3:1 hybrid)
    "in_proj_qkv",
    "in_proj_z",
    "out_proj",
    # Shared SwiGLU MLP projections
    "gate_proj",
    "up_proj",
    "down_proj",
]


@dataclass
class VisionPsy2LoRAConfig:
    """Native BF16 LoRA config for qvac/VisionPsy2-850M on local RTX 5060 Ti CUDA."""

    model_id: str = "qvac/VisionPsy2-850M"
    train_jsonl: str = "./data/visionpsy2_lora_train/train.jsonl"
    val_jsonl: Optional[str] = "./data/visionpsy2_lora_train/val.jsonl"
    output_dir: str = "./models/visionpsy2-850m-gui-lora"
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: List[str] = field(default_factory=lambda: list(VISIONPSY2_LORA_TARGET_MODULES))
    num_epochs: int = 3
    grad_accum_steps: int = 8
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.10
    max_grad_norm: float = 1.0
    seed: int = 42
    use_kernels: bool = False
    gradient_checkpointing: bool = True
    max_train_samples: Optional[int] = None


def format_visionpsy2_target_json(record: Dict[str, Any]) -> str:
    """Convert a dataset JSONL record into the canonical calibrated VisionPsy2 JSON response."""
    decision = str(record.get("decision") or "ACT_CLICK_VERIFIED")
    if decision == "ACT_CLICK_VERIFIED" and record.get("bbox_norm1000"):
        bbox = [int(round(v)) for v in record["bbox_norm1000"]]
        click = record.get("click_norm1000")
        if click and len(click) == 2:
            click_xy = [int(round(click[0])), int(round(click[1]))]
        else:
            click_xy = [int(round((bbox[0] + bbox[2]) * 0.5)), int(round((bbox[1] + bbox[3]) * 0.5))]
        return json.dumps(
            {"decision": "ACT_CLICK_VERIFIED", "bbox": bbox, "click": click_xy},
            separators=(", ", ": "),
        )
    if decision == "STOP_AMBIGUOUS_DUPLICATE":
        return json.dumps(
            {"decision": "STOP_AMBIGUOUS_DUPLICATE", "bbox": None, "click": None},
            separators=(", ", ": "),
        )
    return json.dumps(
        {"decision": "STOP_MISSING_TARGET", "bbox": None, "click": None},
        separators=(", ", ": "),
    )


def build_visionpsy2_prompt(query: str) -> str:
    """Build the exact user prompt text (placed AFTER the image per VisionPsy2 spec)."""
    return VISIONPSY2_GROUNDING_PROMPT_TEMPLATE.replace("{query}", query)


def _prepare_visionpsy2_sft_tensors(
    processor: Any,
    image: Any,
    query: str,
    target_json: str,
    device: Any,
) -> Dict[str, Any]:
    """Encode image + prompt + assistant JSON with strict prompt-token masking (-100)."""
    user_text = build_visionpsy2_prompt(query)
    # Official VisionPsy2 rule: image BEFORE text, enable_thinking=False
    prompt_messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": user_text},
            ],
        }
    ]
    full_messages = [
        prompt_messages[0],
        {
            "role": "assistant",
            "content": [{"type": "text", "text": target_json}],
        },
    ]

    prompt_str = processor.tokenizer.apply_chat_template(
        prompt_messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    full_str = processor.tokenizer.apply_chat_template(
        full_messages,
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False,
    )

    prompt_inputs = processor(
        text=[prompt_str],
        images=[image],
        return_tensors="pt",
    )
    full_inputs = processor(
        text=[full_str],
        images=[image],
        return_tensors="pt",
    )

    prompt_len = int(prompt_inputs["input_ids"].shape[1])
    seq_len = int(full_inputs["input_ids"].shape[1])
    answer_len = max(1, seq_len - prompt_len)

    batch = {k: v.to(device) for k, v in full_inputs.items()}
    batch["_prompt_len"] = prompt_len
    batch["_answer_len"] = answer_len
    return batch


def train_visionpsy2_lora(cfg: VisionPsy2LoRAConfig) -> Dict[str, Any]:
    """Run real BF16 LoRA fine-tuning on qvac/VisionPsy2-850M on local CUDA GPU."""
    import os
    import random
    import time

    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

    import torch  # type: ignore
    from PIL import Image
    from peft import LoraConfig, get_peft_model  # type: ignore
    from transformers import AutoModelForImageTextToText, AutoProcessor  # type: ignore

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for real VisionPsy2-850M LoRA fine-tuning.")

    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    def _load_rows(path_str: str) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        with Path(path_str).open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows

    train_rows = _load_rows(cfg.train_jsonl)
    if cfg.max_train_samples is not None:
        train_rows = train_rows[: cfg.max_train_samples]
    val_rows = _load_rows(cfg.val_jsonl) if (cfg.val_jsonl and Path(cfg.val_jsonl).exists()) else []

    if not train_rows:
        raise FileNotFoundError(f"No training records found in {cfg.train_jsonl}")

    # Augment query phrasing cleanly (50% unquoted natural phrasing matching Track 02 queries)
    rng_aug = random.Random(cfg.seed + 999)
    prepared_train: List[Tuple[str, str, str]] = []
    for row in train_rows:
        instr = str(row["instruction"])
        if rng_aug.random() < 0.50:
            instr = instr.replace("'", "")
        prepared_train.append((str(row["image_path"]), instr, format_visionpsy2_target_json(row)))

    prepared_val: List[Tuple[str, str, str]] = [
        (str(r["image_path"]), str(r["instruction"]), format_visionpsy2_target_json(r))
        for r in val_rows
    ]

    t_start = time.perf_counter()
    processor = AutoProcessor.from_pretrained(cfg.model_id)
    base_model = AutoModelForImageTextToText.from_pretrained(
        cfg.model_id,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        use_kernels=cfg.use_kernels,
    )
    base_model.config.use_cache = False

    # Freeze vision encoder; adapt hybrid Gated DeltaNet + Full-Attention + MLP decoder via LoRA
    if hasattr(base_model, "model") and hasattr(base_model.model, "visual"):
        for p in base_model.model.visual.parameters():
            p.requires_grad = False

    if cfg.gradient_checkpointing:
        base_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        if hasattr(base_model, "enable_input_require_grads"):
            base_model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=list(cfg.target_modules),
    )
    model = get_peft_model(base_model, lora_cfg)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_pct = 100.0 * trainable_params / max(1, total_params)
    print(
        f"[VisionPsy2 LoRA] Model={cfg.model_id} | "
        f"Trainable={trainable_params:,} / {total_params:,} ({trainable_pct:.2f}%) | "
        f"Train={len(prepared_train)} Val={len(prepared_val)} Epochs={cfg.num_epochs}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )

    total_opt_steps = max(1, math.ceil(len(prepared_train) / cfg.grad_accum_steps) * cfg.num_epochs)
    warmup_steps = max(1, int(round(total_opt_steps * cfg.warmup_ratio)))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    device = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats(device)

    epoch_history: List[Dict[str, Any]] = []
    global_opt_step = 0
    rng_shuf = random.Random(cfg.seed)

    def _forward_sft_loss(mdl: Any, batch_dict: Dict[str, Any]) -> Any:
        prompt_len = int(batch_dict.pop("_prompt_len"))
        answer_len = int(batch_dict.pop("_answer_len"))
        keep_len = answer_len + 1
        target_ids = batch_dict["input_ids"][:, prompt_len:]
        outputs = mdl(**batch_dict, logits_to_keep=keep_len)
        shift_logits = outputs.logits[:, :-1, :].contiguous()
        return torch.nn.functional.cross_entropy(
            shift_logits.float().view(-1, shift_logits.size(-1)),
            target_ids.contiguous().view(-1),
        )

    for epoch in range(1, cfg.num_epochs + 1):
        model.train()
        order = list(range(len(prepared_train)))
        rng_shuf.shuffle(order)

        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        t_ep = time.perf_counter()

        for step_idx, sample_idx in enumerate(order, start=1):
            img_path, query, target_json = prepared_train[sample_idx]
            with Image.open(img_path) as im:
                rgb_im = im.convert("RGB")
                batch = _prepare_visionpsy2_sft_tensors(processor, rgb_im, query, target_json, device)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                raw_loss = _forward_sft_loss(model, batch)
                loss = raw_loss / float(cfg.grad_accum_steps)

            loss.backward()
            running_loss += float(raw_loss.detach().item())
            del batch, raw_loss, loss

            if (step_idx % cfg.grad_accum_steps == 0) or (step_idx == len(order)):
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    cfg.max_grad_norm,
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_opt_step += 1

        train_loss = running_loss / max(1, len(order))

        # Validation loss
        val_loss: Optional[float] = None
        if prepared_val:
            model.eval()
            val_loss_sum = 0.0
            with torch.inference_mode():
                for img_path, query, target_json in prepared_val:
                    with Image.open(img_path) as im:
                        rgb_im = im.convert("RGB")
                        batch = _prepare_visionpsy2_sft_tensors(
                            processor, rgb_im, query, target_json, device
                        )
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        val_loss_sum += float(_forward_sft_loss(model, batch).detach().item())
                    del batch
            val_loss = val_loss_sum / len(prepared_val)
            torch.cuda.empty_cache()

        ep_sec = time.perf_counter() - t_ep
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024.0**3)
        ep_rec = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_loss, 4) if val_loss is not None else None,
            "lr": round(float(scheduler.get_last_lr()[0]), 6),
            "opt_steps": global_opt_step,
            "epoch_sec": round(ep_sec, 2),
            "peak_vram_gb": round(peak_gb, 3),
        }
        epoch_history.append(ep_rec)
        print(f"[VisionPsy2 LoRA] Epoch {epoch}/{cfg.num_epochs}: {ep_rec}", flush=True)

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    processor.save_pretrained(out_dir)

    total_sec = time.perf_counter() - t_start
    peak_vram_gb = torch.cuda.max_memory_allocated(device) / (1024.0**3)
    gpu_name = torch.cuda.get_device_name(0)
    gpu_total_mib = int(round(torch.cuda.get_device_properties(0).total_memory / (1024.0**2)))

    report = {
        "model_id": cfg.model_id,
        "gpu_name": gpu_name,
        "gpu_total_mib": gpu_total_mib,
        "adapter_dir": str(out_dir.resolve()),
        "lora_r": cfg.lora_r,
        "lora_alpha": cfg.lora_alpha,
        "lora_dropout": cfg.lora_dropout,
        "target_modules": list(cfg.target_modules),
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_pct": round(trainable_pct, 4),
        "train_samples": len(prepared_train),
        "val_samples": len(prepared_val),
        "num_epochs": cfg.num_epochs,
        "grad_accum_steps": cfg.grad_accum_steps,
        "learning_rate": cfg.learning_rate,
        "total_opt_steps": global_opt_step,
        "total_train_sec": round(total_sec, 2),
        "peak_vram_gb": round(peak_vram_gb, 3),
        "epoch_history": epoch_history,
    }
    (out_dir / "training_summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="VisionPsy2-850M (Qwen3.5) BF16 LoRA & Legacy QLoRA Fine-Tuning"
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="legacy",
        choices=["visionpsy2", "legacy"],
        help="Use 'visionpsy2' for native qvac/VisionPsy2-850M BF16 LoRA fine-tuning.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen2.5-VL-3B-Instruct",
        help="HuggingFace model ID or local path (use qvac/VisionPsy2-850M with --backend visionpsy2).",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="qlora",
        choices=["qlora", "lora"],
        help="Quantized 4-bit NF4 QLoRA or BF16 LoRA.",
    )
    parser.add_argument("--dataset", type=str, default="./data/grounding_train.jsonl")
    parser.add_argument("--val-dataset", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default="./checkpoints/visionpsy-qwen25vl-qlora")
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--max-pixels", type=int, default=1008 * 28 * 28)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--generate-sample-data",
        type=str,
        default=None,
        help="Optional directory to generate synthetic grounding JSONL data before running.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config, VRAM budget, and dataset formatting without launching GPU training.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.backend == "visionpsy2":
        model_id = args.model
        if model_id == "Qwen/Qwen2.5-VL-3B-Instruct":
            model_id = "qvac/VisionPsy2-850M"
        vcfg = VisionPsy2LoRAConfig(
            model_id=model_id,
            train_jsonl=args.dataset,
            val_jsonl=args.val_dataset,
            output_dir=args.output_dir,
            lora_r=args.rank,
            lora_alpha=args.rank * 2,
            num_epochs=int(round(args.epochs)),
            grad_accum_steps=args.grad_accum,
            learning_rate=args.lr,
            seed=args.seed,
            max_train_samples=args.max_train_samples,
        )
        result = train_visionpsy2_lora(vcfg)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0

    dataset_path = args.dataset
    if args.generate_sample_data:
        generated = GroundingDatasetBuilder.generate_synthetic_dataset(
            args.generate_sample_data
        )
        dataset_path = str(generated)

    cfg = RTX5060TiQLoRAConfig(
        model_name_or_path=args.model,
        mode=args.mode,
        dataset_path=dataset_path,
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        lora_r=args.rank,
        lora_alpha=args.rank * 2,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        max_pixels=args.max_pixels,
    )
    result = run_training(cfg, dry_run=args.dry_run)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


__all__ = [
    "GroundingDatasetBuilder",
    "GroundingSample",
    "RTX5060TiQLoRAConfig",
    "SYSTEM_GROUNDING_PROMPT",
    "VISIONPSY2_GROUNDING_PROMPT_TEMPLATE",
    "VISIONPSY2_LORA_TARGET_MODULES",
    "VRAMBudgetEstimate",
    "VisionPsy2LoRAConfig",
    "build_arg_parser",
    "build_visionpsy2_prompt",
    "check_training_dependencies",
    "estimate_vram_budget",
    "format_visionpsy2_target_json",
    "main",
    "run_training",
    "train_visionpsy2_lora",
]

if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
