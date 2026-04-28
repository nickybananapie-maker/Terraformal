"""
Floor plan generation.
Supports two backends — pick one via env var or constructor:

  GENERATOR_BACKEND=openrouter   (default — no GPU needed, uses DeepSeek V3)
  GENERATOR_BACKEND=local        (fine-tuned Qwen2.5-7B on local GPU)

OpenRouter is the recommended default. DeepSeek V3 is the best model
available right now for structured JSON output at very low cost.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


# ── Request schema ────────────────────────────────────────────────────────────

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


# ── Shared prompt / parser ────────────────────────────────────────────────────

_SYSTEM_PROMPT = """\
You are an expert architectural floor plan generator.
Output ONLY valid JSON — no markdown, no explanation, no code fences.
The JSON must match this schema exactly:
{
  "rooms": [
    {
      "label": "<room name>",
      "bbox": [x1_mm, y1_mm, x2_mm, y2_mm],
      "area_m2": <float>,
      "elements": [
        {"type": "door"|"window", "bbox": [x1,y1,x2,y2]}
      ]
    }
  ],
  "metadata": {
    "total_area_m2": <float>,
    "floors": <int>,
    "style": "<string>"
  }
}
Make room bboxes spatially coherent — rooms should not overlap and should
fit within the total footprint implied by total_area_m2.
"""


def _build_user_prompt(req: GenerationRequest | dict[str, Any]) -> str:
    if isinstance(req, dict):
        d = req
    else:
        d = {
            "num_bedrooms": req.num_bedrooms,
            "num_bathrooms": req.num_bathrooms,
            "has_garage": req.has_garage,
            "has_balcony": req.has_balcony,
            "total_area_m2": req.total_area_m2,
            "style": req.style,
            "floors": req.floors,
            "country": req.country,
            "extra_notes": req.extra_notes if hasattr(req, "extra_notes") else "",
        }

    lines = [
        f"Bedrooms: {d.get('num_bedrooms', 3)}",
        f"Bathrooms: {d.get('num_bathrooms', 2)}",
        f"Total area: {d.get('total_area_m2', 120)} m²",
        f"Style: {d.get('style', 'modern')}",
        f"Floors: {d.get('floors', 1)}",
        f"Garage: {'yes' if d.get('has_garage') else 'no'}",
        f"Balcony: {'yes' if d.get('has_balcony') else 'no'}",
        f"Country: {d.get('country', 'US')}",
    ]
    if d.get("extra_notes"):
        lines.append(f"Notes: {d['extra_notes']}")
    return "Generate a complete floor plan JSON for:\n" + "\n".join(lines)


def _parse_json_response(
    raw_text: str,
    req: GenerationRequest | dict[str, Any],
) -> dict[str, Any]:
    """Extract and validate JSON from model output with multiple fallback strategies."""
    meta = req if isinstance(req, dict) else {
        "total_area_m2": req.total_area_m2,
        "floors": req.floors,
        "style": req.style,
    }
    text = raw_text.strip()
    text = re.sub(r"^```(?:json)?\n?", "", text)
    text = re.sub(r"\n?```\s*$", "", text)

    for candidate in [text, re.search(r"\{.*\}", text, re.DOTALL)]:
        if candidate is None:
            continue
        s = candidate if isinstance(candidate, str) else candidate.group()
        try:
            plan = json.loads(s)
            if "rooms" in plan:
                plan.setdefault("metadata", {}).update(meta)
                return plan
        except (json.JSONDecodeError, ValueError):
            pass

    return {
        "rooms": [],
        "metadata": meta,
        "_warning": "Model output could not be parsed as JSON.",
    }


# ── OpenRouter backend (recommended) ─────────────────────────────────────────

class OpenRouterGenerator:
    """
    Generates floor plans via OpenRouter's OpenAI-compatible API.

    Default model: deepseek/deepseek-chat-v3-0324
    (DeepSeek V3 — best-in-class structured JSON output, ~$0.27/M input tokens)

    Alternative strong options:
      - qwen/qwen-2.5-72b-instruct       ($0.13/M — same family, 10x bigger than local)
      - anthropic/claude-sonnet-4-5      (highest quality, ~$3/M)
      - google/gemini-2.0-flash-001      ($0.10/M — very fast)
    """

    DEFAULT_MODEL = "deepseek/deepseek-chat-v3-0324"

    def __init__(
        self,
        api_key: str | None = None,
        model: str = DEFAULT_MODEL,
        temperature: float = 0.7,
        max_tokens: int = 3000,
    ) -> None:
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY", "")
        if not self.api_key:
            raise ValueError(
                "OpenRouter API key required. "
                "Set OPENROUTER_API_KEY env var or pass api_key= to the constructor."
            )
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def generate(self, request: GenerationRequest | dict[str, Any]) -> dict[str, Any]:
        from openai import OpenAI

        client = OpenAI(
            api_key=self.api_key,
            base_url="https://openrouter.ai/api/v1",
            default_headers={
                "HTTP-Referer": "https://terraformal.app",
                "X-Title": "Terraformal",
            },
        )

        response = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user",   "content": _build_user_prompt(request)},
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            response_format={"type": "json_object"},
        )

        raw = response.choices[0].message.content or ""
        return _parse_json_response(raw, request)


# ── Local Qwen backend (after fine-tuning on AWS) ─────────────────────────────

class LocalQwenGenerator:
    """
    Generates floor plans using a fine-tuned Qwen2.5-7B LoRA checkpoint.
    Requires GPU + the training pipeline to have been run first.
    """

    def __init__(self, model: Any, tokenizer: Any) -> None:
        self._model = model
        self._tokenizer = tokenizer

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        base_model_id: str | None = None,
        device: str = "auto",
    ) -> "LocalQwenGenerator":
        try:
            import torch
        except ImportError as exc:
            raise ImportError(
                "torch is required for local generation. "
                "Install it with: pip install torch"
            ) from exc

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"

        from model.architecture.qwen_model import (
            BASE_MODEL_ID,
            load_from_checkpoint,
            load_base_model,
        )

        path = Path(checkpoint_path)
        bid  = base_model_id or BASE_MODEL_ID

        if path.exists() and any(path.iterdir()):
            model, tokenizer = load_from_checkpoint(str(path), bid, device)
        else:
            print(f"[WARNING] Checkpoint not found at {path}. Loading base model.")
            model, tokenizer = load_base_model(bid, use_4bit=True, device_map=device)

        return cls(model=model, tokenizer=tokenizer)

    def generate(self, request: GenerationRequest | dict[str, Any]) -> dict[str, Any]:
        try:
            import torch
        except ImportError as exc:
            raise ImportError("torch required for local generation") from exc

        from model.architecture.qwen_model import format_inference_prompt

        req_dict = (
            request if isinstance(request, dict) else {
                "num_bedrooms": request.num_bedrooms,
                "num_bathrooms": request.num_bathrooms,
                "has_garage": request.has_garage,
                "has_balcony": request.has_balcony,
                "total_area_m2": request.total_area_m2,
                "style": request.style,
                "floors": request.floors,
                "country": request.country,
            }
        )

        prompt  = format_inference_prompt(req_dict, self._tokenizer)
        inputs  = self._tokenizer(prompt, return_tensors="pt").to(self._model.device)

        with torch.no_grad():
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=2048,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                pad_token_id=self._tokenizer.pad_token_id,
                eos_token_id=self._tokenizer.eos_token_id,
                repetition_penalty=1.1,
            )

        new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
        raw_text   = self._tokenizer.decode(new_tokens, skip_special_tokens=True)
        return _parse_json_response(raw_text, req_dict)


# ── Unified FloorPlanGenerator (backwards-compatible façade) ─────────────────

class FloorPlanGenerator:
    """
    Backwards-compatible wrapper. Delegates to whichever backend is active.

    Backend selection order:
      1. Explicit backend= kwarg
      2. GENERATOR_BACKEND env var ("openrouter" or "local")
      3. Defaults to OpenRouter
    """

    def __init__(self, backend: OpenRouterGenerator | LocalQwenGenerator) -> None:
        self._backend = backend

    @classmethod
    def from_openrouter(
        cls,
        api_key: str | None = None,
        model: str = OpenRouterGenerator.DEFAULT_MODEL,
    ) -> "FloorPlanGenerator":
        return cls(OpenRouterGenerator(api_key=api_key, model=model))

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        base_model_id: str | None = None,
        device: str = "auto",
        **_: Any,
    ) -> "FloorPlanGenerator":
        return cls(LocalQwenGenerator.from_checkpoint(
            checkpoint_path=checkpoint_path,
            base_model_id=base_model_id,
            device=device,
        ))

    @classmethod
    def auto(cls) -> "FloorPlanGenerator":
        """
        Pick backend automatically:
        - If OPENROUTER_API_KEY is set → OpenRouter (DeepSeek V3)
        - If MODEL_CHECKPOINT_PATH is set → local Qwen
        - Otherwise → raise
        """
        if os.getenv("OPENROUTER_API_KEY"):
            return cls.from_openrouter()
        checkpoint = os.getenv("MODEL_CHECKPOINT_PATH", "")
        if checkpoint and Path(checkpoint).exists():
            return cls.from_checkpoint(checkpoint)
        raise RuntimeError(
            "No generator backend configured. "
            "Set OPENROUTER_API_KEY (recommended) or MODEL_CHECKPOINT_PATH."
        )

    def generate(self, request: GenerationRequest | dict[str, Any]) -> dict[str, Any]:
        return self._backend.generate(request)
