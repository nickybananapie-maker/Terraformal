"""
Qwen 2.5 7B floor plan fine-tuning model.

Replaces the custom transformer with Qwen2.5-7B-Instruct + QLoRA.
Training uses 4-bit quantization (bitsandbytes) so it fits in 16 GB VRAM.

Why Qwen 2.5 7B:
  - Best structured JSON output of any sub-10B model (2025)
  - Superior spatial/mathematical reasoning (critical for coordinates)
  - 32K context window vs Llama's 16K
  - Needs only 200-500 fine-tuning examples to specialise
"""

from __future__ import annotations

from typing import Any

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from peft import (
    LoraConfig,
    TaskType,
    get_peft_model,
    prepare_model_for_kbit_training,
    PeftModel,
)

# ──────────────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────────────

BASE_MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"

# QLoRA targets — the attention projection layers in Qwen2 architecture
LORA_TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]

SYSTEM_PROMPT = """You are an expert architectural AI. Given building requirements, \
output a valid JSON floor plan with rooms, dimensions, doors, and windows.
Always respond with ONLY valid JSON matching the schema. No markdown, no explanation."""

PLAN_SCHEMA_DESCRIPTION = """{
  "rooms": [
    {
      "label": "<room type>",
      "bbox": [x0_mm, y0_mm, x1_mm, y1_mm],
      "area_m2": <float>,
      "elements": [
        {"type": "door"|"window", "bbox": [x0_mm, y0_mm, x1_mm, y1_mm], "attr1": 0, "attr2": 0}
      ]
    }
  ],
  "metadata": {
    "total_area_m2": <float>,
    "style": "<style>",
    "floors": <int>
  }
}"""


# ──────────────────────────────────────────────────────────────────────────────
# 4-bit quantisation config (QLoRA)
# ──────────────────────────────────────────────────────────────────────────────

def get_bnb_config() -> BitsAndBytesConfig:
    """4-bit NF4 quantisation — fits Qwen2.5-7B in ~6.5 GB VRAM."""
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )


# ──────────────────────────────────────────────────────────────────────────────
# LoRA config
# ──────────────────────────────────────────────────────────────────────────────

def get_lora_config(
    r: int = 16,
    alpha: int = 32,
    dropout: float = 0.05,
) -> LoraConfig:
    """
    LoRA configuration.

    r=16 / alpha=32 is a good balance for structured output fine-tuning.
    Larger r = more capacity but more memory. r=8 is minimum, r=32 for best quality.
    """
    return LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=LORA_TARGET_MODULES,
        bias="none",
        inference_mode=False,
    )


# ──────────────────────────────────────────────────────────────────────────────
# Model loader
# ──────────────────────────────────────────────────────────────────────────────

def load_base_model(
    model_id: str = BASE_MODEL_ID,
    use_4bit: bool = True,
    device_map: str = "auto",
) -> tuple[AutoModelForCausalLM, AutoTokenizer]:
    """
    Load Qwen2.5-7B-Instruct with optional 4-bit quantisation.

    Args:
        model_id:   HuggingFace model ID (default: Qwen/Qwen2.5-7B-Instruct)
        use_4bit:   Use QLoRA 4-bit quantisation (recommended for <24GB VRAM)
        device_map: "auto" lets HF distribute across available GPUs

    Returns:
        (model, tokenizer)
    """
    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        trust_remote_code=True,
        padding_side="right",    # required for training
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = get_bnb_config() if use_4bit else None

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map=device_map,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16 if not use_4bit else None,
        attn_implementation="flash_attention_2" if _flash_attn_available() else "eager",
    )

    if use_4bit:
        model = prepare_model_for_kbit_training(model)

    return model, tokenizer


def load_for_training(
    model_id: str = BASE_MODEL_ID,
    lora_r: int = 16,
    lora_alpha: int = 32,
) -> tuple[Any, AutoTokenizer]:
    """Load model + apply LoRA adapters ready for fine-tuning."""
    model, tokenizer = load_base_model(model_id, use_4bit=True)
    lora_cfg = get_lora_config(r=lora_r, alpha=lora_alpha)
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
    return model, tokenizer


def load_from_checkpoint(
    checkpoint_path: str,
    base_model_id: str = BASE_MODEL_ID,
    device: str = "auto",
) -> tuple[Any, AutoTokenizer]:
    """Load fine-tuned LoRA checkpoint on top of the base model."""
    model, tokenizer = load_base_model(base_model_id, use_4bit=True, device_map=device)
    model = PeftModel.from_pretrained(model, checkpoint_path)
    model.eval()
    return model, tokenizer


def _flash_attn_available() -> bool:
    try:
        import flash_attn  # noqa: F401
        return True
    except ImportError:
        return False


# ──────────────────────────────────────────────────────────────────────────────
# Prompt formatting
# ──────────────────────────────────────────────────────────────────────────────

def format_training_prompt(
    requirements: dict[str, Any],
    plan: dict[str, Any],
    tokenizer: AutoTokenizer,
) -> str:
    """
    Format a (requirements, plan) pair as a Qwen2.5 chat training sample.
    Uses the standard ChatML format that Qwen2.5-Instruct expects.
    """
    user_msg = _requirements_to_prompt(requirements)
    assistant_msg = _plan_to_json_string(plan)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": user_msg},
        {"role": "assistant", "content": assistant_msg},
    ]

    # apply_chat_template adds the correct <|im_start|> / <|im_end|> tokens
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )


def format_inference_prompt(
    requirements: dict[str, Any],
    tokenizer: AutoTokenizer,
) -> str:
    """Format a requirements dict as an inference prompt (no assistant turn)."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": _requirements_to_prompt(requirements)},
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,    # adds the assistant start token
    )


def _requirements_to_prompt(req: dict[str, Any]) -> str:
    """Convert a requirements dict to a natural language prompt."""
    parts = [f"Generate a floor plan with the following requirements:"]
    if "num_bedrooms" in req:
        parts.append(f"- {req['num_bedrooms']} bedroom(s)")
    if "num_bathrooms" in req:
        parts.append(f"- {req['num_bathrooms']} bathroom(s)")
    if req.get("has_garage"):
        parts.append("- Include a garage")
    if req.get("has_balcony"):
        parts.append("- Include a balcony")
    if "total_area_m2" in req:
        parts.append(f"- Total area: approximately {req['total_area_m2']} m²")
    if "style" in req:
        parts.append(f"- Architectural style: {req['style']}")
    if "floors" in req:
        parts.append(f"- Number of floors: {req['floors']}")
    if "country" in req:
        parts.append(f"- Location: {req['country']}")
    parts.append(f"\nOutput ONLY valid JSON matching this schema:\n{PLAN_SCHEMA_DESCRIPTION}")
    return "\n".join(parts)


def _plan_to_json_string(plan: dict[str, Any]) -> str:
    import json
    # Only include the keys the model should learn to generate
    output = {
        "rooms": plan.get("rooms", []),
        "metadata": plan.get("metadata", {}),
    }
    return json.dumps(output, indent=2)
