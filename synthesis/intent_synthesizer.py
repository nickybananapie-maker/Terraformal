"""
Design intent synthesizer + quality gate.

Claude Opus 4.6 (with adaptive thinking) does two jobs here:

  1. SYNTHESIZE — blend all signals (image analyses + text inputs) into a
     coherent DesignIntent, inferring what the user wants even when information
     is partial or contradictory.

  2. QUALITY GATE — decide if the synthesis is complete enough to hand off
     to the Qwen floor plan generator.  Returns a confidence score (0.0-1.0)
     and a list of what's still missing.  Generation is auto-triggered only
     when confidence >= CONFIDENCE_THRESHOLD.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

import anthropic

from synthesis.design_intent import DesignIntent, SiteContext, ArchitecturalStyle, SpatialProgram

CONFIDENCE_THRESHOLD = 0.65   # minimum confidence to auto-trigger generation

_SYNTHESIS_SYSTEM = """You are an expert architectural design interpreter working for a house design AI system.
Your job is to analyze all available information about a building project — text descriptions, site photos, reference images, and sketches — and synthesize them into a coherent design intent.

You must:
1. Blend partial, sometimes contradictory signals into a unified design direction
2. Infer unstated preferences from context (e.g. mountain location + wood references → log cabin aesthetic)
3. Fill gaps intelligently based on climate, vernacular, and program
4. Be honest about confidence: if critical info is missing, say so

Always respond with valid JSON only. No markdown, no explanation outside the JSON."""

_SYNTHESIS_PROMPT_TEMPLATE = """Given the following information about a house building project, synthesize a complete design intent.

=== USER TEXT DESCRIPTION ===
{user_text}

=== LOCATION / SITE INFORMATION ===
{location_text}

=== LOT PHOTO ANALYSIS (signals extracted by vision AI) ===
{lot_signals}

=== REFERENCE HOUSE PHOTO ANALYSIS ===
{reference_signals}

=== ARCHITECT SKETCH ANALYSIS ===
{sketch_signals}

=== TASK ===
Synthesize all the above into a unified design intent. Infer what the user really wants.
Return a single JSON object with this exact structure:

{{
  "site": {{
    "location_description": "",
    "country": "",
    "climate_zone": "",
    "topography": "",
    "orientation_hint": "",
    "vegetation": "",
    "lot_shape": "",
    "lot_width_m": null,
    "lot_depth_m": null,
    "surroundings": ""
  }},
  "style": {{
    "primary_style": "",
    "vernacular_elements": [],
    "material_palette": [],
    "roof_type": "",
    "aesthetic_keywords": [],
    "window_style": "",
    "indoor_outdoor_relationship": ""
  }},
  "program": {{
    "num_bedrooms": 0,
    "num_bathrooms": 0,
    "has_garage": false,
    "has_balcony": false,
    "has_basement": false,
    "special_spaces": [],
    "total_area_m2": 0,
    "floors": 1,
    "footprint_shape": "",
    "circulation": ""
  }},
  "confidence_score": 0.0,
  "missing_info": [],
  "synthesis_notes": ""
}}

Rules:
- confidence_score: 0.0 (nothing useful) to 1.0 (complete picture). Be honest.
- missing_info: list what would significantly improve the design if provided
- synthesis_notes: 2-3 sentences explaining your interpretation of what the user wants
- If num_bedrooms is unknown, estimate from area or description; minimum 1
- If total_area_m2 is unknown, estimate from program (bedrooms, style, lot)"""


def synthesize(
    intent: DesignIntent,
    client: anthropic.Anthropic | None = None,
) -> DesignIntent:
    """
    Run Claude synthesis on the current DesignIntent.
    Updates and returns the intent with populated fields and quality gate results.

    This is the core intelligence step — Claude reads everything the user provided
    and infers a coherent design direction.
    """
    if client is None:
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY not set")
        client = anthropic.Anthropic(api_key=api_key)

    prompt = _SYNTHESIS_PROMPT_TEMPLATE.format(
        user_text=intent.user_text_description or "(not provided)",
        location_text=intent.location_text or "(not provided)",
        lot_signals=_format_signals(intent.lot_photo_signals, "Lot Photos"),
        reference_signals=_format_signals(intent.reference_photo_signals, "Reference Photos"),
        sketch_signals=_format_signals(intent.sketch_signals, "Sketches"),
    )

    try:
        with client.messages.stream(
            model="claude-opus-4-6",
            max_tokens=4096,
            thinking={"type": "adaptive"},
            system=_SYNTHESIS_SYSTEM,
            messages=[{"role": "user", "content": prompt}],
        ) as stream:
            response = stream.get_final_message()

        raw = next((b.text for b in response.content if b.type == "text"), "")
        data = _parse_json(raw)

        # Merge synthesized data into the intent
        if "site" in data:
            site_data = data["site"]
            for k, v in site_data.items():
                if v is not None and v != "" and hasattr(intent.site, k):
                    setattr(intent.site, k, v)

        if "style" in data:
            style_data = data["style"]
            for k, v in style_data.items():
                if v is not None and v != [] and v != "" and hasattr(intent.style, k):
                    setattr(intent.style, k, v)

        if "program" in data:
            prog_data = data["program"]
            for k, v in prog_data.items():
                if v is not None and hasattr(intent.program, k):
                    # Don't overwrite user-provided values with 0
                    current = getattr(intent.program, k)
                    if isinstance(current, int) and current > 0:
                        continue
                    if isinstance(current, float) and current > 0:
                        continue
                    setattr(intent.program, k, v)

        intent.confidence_score = float(data.get("confidence_score", 0.0))
        intent.missing_info = data.get("missing_info", [])
        intent.synthesis_notes = data.get("synthesis_notes", "")
        intent.ready_to_generate = intent.confidence_score >= CONFIDENCE_THRESHOLD

    except Exception as exc:
        # Synthesis failed — mark low confidence, don't crash
        intent.confidence_score = 0.0
        intent.missing_info = [f"Synthesis error: {exc}"]
        intent.ready_to_generate = False

    return intent


def _format_signals(signals: list[dict], label: str) -> str:
    if not signals:
        return f"(no {label.lower()} provided)"
    parts = []
    for i, s in enumerate(signals, 1):
        parts.append(f"[{label} {i}]: {json.dumps(s, indent=2)}")
    return "\n".join(parts)


def _parse_json(text: str) -> dict[str, Any]:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\n?", "", text)
    text = re.sub(r"\n?```$", "", text.strip())
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass
    return {}
