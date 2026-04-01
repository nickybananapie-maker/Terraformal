"""
High-level inference interface.
Takes a structured requirements dict → runs Qwen2.5-7B fine-tune → returns a floor plan dict.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch


@dataclass
class GenerationRequest:
    num_bedrooms: int = 3
    num_bathrooms: int = 2
    has_garage: bool = False
    has_balcony: bool = False
    total_area_m2: float = 120.0
    style: str = "modern"
    floors: int = 1
    country: str = "US"
    extra_notes: str = ""


class FloorPlanGenerator:
    """
    Wraps the fine-tuned Qwen2.5-7B model for end-to-end plan generation.

    Usage:
        gen = FloorPlanGenerator.from_checkpoint("checkpoints/qwen-lora")
        plan = gen.generate(GenerationRequest(num_bedrooms=3, total_area_m2=150))
    """

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        device: str = "cuda",
        temperature: float = 0.7,
        top_p: float = 0.9,
        max_new_tokens: int = 2048,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.temperature = temperature
        self.top_p = top_p
        self.max_new_tokens = max_new_tokens

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        base_model_id: str | None = None,
        device: str | None = None,
        **kwargs: Any,
    ) -> "FloorPlanGenerator":
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        from model.architecture.qwen_model import (
            BASE_MODEL_ID,
            load_from_checkpoint,
            load_base_model,
        )

        checkpoint_path = Path(checkpoint_path)
        use_base_id = base_model_id or BASE_MODEL_ID

        if checkpoint_path.exists() and any(checkpoint_path.iterdir()):
            # Load fine-tuned LoRA checkpoint
            model, tokenizer = load_from_checkpoint(str(checkpoint_path), use_base_id, device)
        else:
            # No checkpoint yet — load base model for zero-shot (useful for testing)
            print(f"[WARNING] Checkpoint not found at {checkpoint_path}. Loading base model.")
            model, tokenizer = load_base_model(use_base_id, use_4bit=True, device_map=device)

        return cls(model=model, tokenizer=tokenizer, device=device, **kwargs)

    @torch.no_grad()
    def generate(self, request: GenerationRequest) -> dict[str, Any]:
        """
        Generate a floor plan from requirements.

        Returns:
            Floor plan dict with rooms, elements, and metadata.
        """
        from model.architecture.qwen_model import format_inference_prompt

        req_dict = {
            "num_bedrooms": request.num_bedrooms,
            "num_bathrooms": request.num_bathrooms,
            "has_garage": request.has_garage,
            "has_balcony": request.has_balcony,
            "total_area_m2": request.total_area_m2,
            "style": request.style,
            "floors": request.floors,
            "country": request.country,
        }

        prompt = format_inference_prompt(req_dict, self.tokenizer)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
            do_sample=True,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            repetition_penalty=1.1,
        )

        # Decode only the newly generated tokens (not the prompt)
        new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
        raw_text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)

        plan = self._parse_json_response(raw_text, req_dict)
        return plan

    def _parse_json_response(
        self,
        raw_text: str,
        req_dict: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Extract and validate JSON from the model's text output.
        Falls back to a minimal valid plan if parsing fails.
        """
        # Try to extract JSON block
        text = raw_text.strip()

        # Strip markdown code fences if present
        text = re.sub(r"^```(?:json)?\n?", "", text)
        text = re.sub(r"\n?```$", "", text)

        try:
            plan = json.loads(text)
            if "rooms" not in plan:
                raise ValueError("Missing 'rooms' key")
            # Attach metadata
            plan.setdefault("metadata", {}).update(req_dict)
            return plan
        except (json.JSONDecodeError, ValueError):
            pass

        # Try to find the first {...} block
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                plan = json.loads(match.group())
                plan.setdefault("metadata", {}).update(req_dict)
                return plan
            except json.JSONDecodeError:
                pass

        # Fallback: return an empty but valid plan structure
        return {
            "rooms": [],
            "metadata": req_dict,
            "_warning": "Model output could not be parsed as JSON. More fine-tuning data needed.",
        }
