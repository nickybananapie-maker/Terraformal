"""
High-level inference interface.
Takes a structured requirements dict → runs the model → returns a floor plan dict.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import yaml

from data.preprocessing.tokenizer import FloorPlanTokenizer, TokenType, TOKEN_DIM
from model.architecture.layout_transformer import LayoutTransformer, build_model_from_config


@dataclass
class GenerationRequest:
    num_bedrooms: int = 3
    num_bathrooms: int = 2
    has_garage: bool = False
    has_balcony: bool = False
    total_area_m2: float = 120.0
    style: str = "modern"           # modern | traditional | minimal
    floors: int = 1
    country: str = "US"
    extra_notes: str = ""


class FloorPlanGenerator:
    """
    Wraps LayoutTransformer for end-to-end plan generation.

    Usage:
        gen = FloorPlanGenerator.from_checkpoint("checkpoints/best.ckpt")
        plan = gen.generate(GenerationRequest(num_bedrooms=3, total_area_m2=150))
    """

    def __init__(
        self,
        model: LayoutTransformer,
        tokenizer: FloorPlanTokenizer,
        device: str = "cpu",
        temperature: float = 0.8,
        top_p: float = 0.95,
        top_k: int = 50,
        max_new_tokens: int = 256,
    ) -> None:
        self.model = model.to(device)
        self.model.eval()
        self.tokenizer = tokenizer
        self.device = device
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.max_new_tokens = max_new_tokens

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        config_path: str | Path | None = None,
        device: str | None = None,
        **kwargs: Any,
    ) -> "FloorPlanGenerator":
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        cfg: dict[str, Any] = {}
        if config_path is not None:
            with open(config_path) as f:
                cfg = yaml.safe_load(f)

        model = build_model_from_config(cfg)
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)

        # Support both raw state_dicts and Lightning checkpoints
        state = checkpoint.get("state_dict", checkpoint)
        # Strip "model." prefix added by Lightning
        state = {k.replace("model.", "", 1): v for k, v in state.items()}
        model.load_state_dict(state, strict=False)

        return cls(model=model, tokenizer=FloorPlanTokenizer(), device=device, **kwargs)

    def _build_prompt(self, req: GenerationRequest) -> torch.Tensor:
        """
        Construct a seed token sequence that encodes the user's requirements.
        The model will continue from this prompt.
        """
        # Build a minimal plan skeleton as the conditioning prompt
        prompt_plan: dict[str, Any] = {"rooms": []}

        # Add requirement tokens for each requested room type
        for _ in range(req.num_bedrooms):
            prompt_plan["rooms"].append({
                "label": "bedroom",
                "bbox": [0, 0, 0, 0],
                "elements": [],
            })
        for _ in range(req.num_bathrooms):
            prompt_plan["rooms"].append({
                "label": "bathroom",
                "bbox": [0, 0, 0, 0],
                "elements": [],
            })
        if req.has_garage:
            prompt_plan["rooms"].append({"label": "garage", "bbox": [0, 0, 0, 0], "elements": []})
        if req.has_balcony:
            prompt_plan["rooms"].append({"label": "balcony", "bbox": [0, 0, 0, 0], "elements": []})

        tokens = self.tokenizer.encode(prompt_plan)
        # Remove EOS from prompt so the model can continue
        tokens = [t for t in tokens if t[0] != int(TokenType.EOS)]
        arr = torch.tensor([tokens], dtype=torch.long, device=self.device)
        return arr

    @torch.no_grad()
    def generate(self, request: GenerationRequest) -> dict[str, Any]:
        """
        Generate a floor plan for the given requirements.

        Returns:
            Floor plan dict compatible with the 3D generation engine and cost engine.
        """
        prompt = self._build_prompt(request)
        output_ids = self.model.generate(
            prompt_ids=prompt,
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
            top_k=self.top_k,
        )

        token_list = self.tokenizer.array_to_tokens(output_ids[0])
        plan = self.tokenizer.decode(token_list)

        # Attach metadata
        plan["metadata"] = {
            "num_bedrooms": request.num_bedrooms,
            "num_bathrooms": request.num_bathrooms,
            "has_garage": request.has_garage,
            "has_balcony": request.has_balcony,
            "total_area_m2": request.total_area_m2,
            "style": request.style,
            "floors": request.floors,
            "country": request.country,
        }
        return plan
