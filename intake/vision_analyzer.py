"""
Vision analyzer — Claude Opus 4.6 image understanding.

Analyzes every uploaded image and extracts architectural design signals:
  - Lot photos       → site topography, orientation, vegetation, dimensions
  - Reference photos → vernacular style, materials, roof type, aesthetic keywords
  - Architect sketches → spatial layout hints, room relationships, dimensions

Uses the Claude Files API so each image is uploaded once per session
and reused across multiple analysis calls — saves cost and latency.

Model: claude-opus-4-6 with adaptive thinking.
"""

from __future__ import annotations

import base64
import mimetypes
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import anthropic

# ──────────────────────────────────────────────────────────────────────────────
# Client (singleton per process)
# ──────────────────────────────────────────────────────────────────────────────

def _get_client() -> anthropic.Anthropic:
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError(
            "ANTHROPIC_API_KEY environment variable is not set. "
            "Add it to your .env file."
        )
    return anthropic.Anthropic(api_key=api_key)


# ──────────────────────────────────────────────────────────────────────────────
# Image type classifier
# ──────────────────────────────────────────────────────────────────────────────

IMAGE_TYPE_PROMPTS: dict[str, str] = {
    "lot_photo": """Analyze this photo of a building lot/property. Extract:
1. Topography: flat / gently sloped / steep hillside / terraced
2. Orientation clues: sun direction, shadows, compass hints
3. Vegetation: sparse / moderate trees / dense forest / open field / scrubland
4. Lot shape estimate: rectangular / irregular / narrow / wide
5. Surroundings: neighboring buildings visible? Their style/scale/material
6. Climate hints: snow, desert, tropical, temperate
7. Any visible lot boundaries or dimensions
Return as a JSON object with keys: topography, orientation_hint, vegetation, lot_shape, surroundings, climate_hint, dimensions_visible, notable_features""",

    "reference_photo": """Analyze this photo of a house the client likes as a reference.
Extract architectural design signals:
1. Primary style: mountain cabin / contemporary / traditional / mediterranean / industrial / other
2. Materials visible: wood / stone / concrete / brick / metal / glass / stucco
3. Roof type: gabled / shed / flat / hip / butterfly / complex pitched
4. Key aesthetic keywords (3-5): rustic / minimal / warm / monolithic / playful / etc.
5. Window style: large / small / floor-to-ceiling / punched openings / corner windows
6. Indoor/outdoor relationship: strong (large glazing, decks) / moderate / minimal
7. Scale: small (under 100m²) / medium (100-200m²) / large (over 200m²)
8. Vernacular elements: any locally specific features
Return as JSON with keys: style, materials, roof_type, aesthetic_keywords, window_style, indoor_outdoor, scale_estimate, vernacular_elements""",

    "sketch": """Analyze this architectural sketch or drawing.
Extract spatial and programmatic information:
1. Visible room types and their rough locations (north/south/east/west, or relative: front/back/left/right)
2. Approximate room count
3. Floor count if discernible
4. Any dimension annotations visible (transcribe them)
5. Circulation patterns: central hall, open plan, cellular rooms
6. Any special spaces: garage, terrace, balcony, basement
7. Overall footprint shape: linear / L-shaped / U-shaped / compact / elongated
8. Any written annotations on the sketch
Return as JSON with keys: rooms, floor_count, dimensions_noted, circulation, special_spaces, footprint_shape, annotations""",

    "unknown": """Analyze this image in the context of residential architecture and house design.
What design-relevant information can you extract? Focus on:
- Any spatial, material, or stylistic signals
- Anything relevant to designing a house
Return as JSON with key 'signals' (array of strings).""",
}


# ──────────────────────────────────────────────────────────────────────────────
# Result types
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class ImageAnalysis:
    image_type: str
    file_id: str | None        # Claude Files API ID (if uploaded)
    signals: dict[str, Any]    # extracted design signals
    raw_text: str              # Claude's full analysis text
    error: str | None = None


# ──────────────────────────────────────────────────────────────────────────────
# Files API helpers
# ──────────────────────────────────────────────────────────────────────────────

SUPPORTED_MIME = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".pdf": "application/pdf",
}


def upload_file_to_claude(client: anthropic.Anthropic, path: Path) -> str | None:
    """
    Upload an image to the Claude Files API.
    Returns the file_id, or None if the file type isn't supported.
    """
    suffix = path.suffix.lower()
    mime = SUPPORTED_MIME.get(suffix)
    if mime is None:
        return None

    with open(path, "rb") as f:
        uploaded = client.beta.files.upload(
            file=(path.name, f, mime),
        )
    return uploaded.id


def delete_claude_file(client: anthropic.Anthropic, file_id: str) -> None:
    """Delete a file from the Claude Files API (cleanup after session)."""
    try:
        client.beta.files.delete(file_id)
    except Exception:
        pass


# ──────────────────────────────────────────────────────────────────────────────
# Main analyzer
# ──────────────────────────────────────────────────────────────────────────────

def analyze_image(
    image_path: str | Path,
    image_type: str = "unknown",
    file_id: str | None = None,
    client: anthropic.Anthropic | None = None,
) -> ImageAnalysis:
    """
    Analyze a single image using Claude Opus 4.6 vision.

    Args:
        image_path:  Path to the image file.
        image_type:  "lot_photo" | "reference_photo" | "sketch" | "unknown"
        file_id:     Pre-uploaded Claude Files API ID (avoids re-upload).
        client:      Anthropic client (creates one if not provided).

    Returns:
        ImageAnalysis with extracted design signals.
    """
    if client is None:
        client = _get_client()

    path = Path(image_path)
    prompt = IMAGE_TYPE_PROMPTS.get(image_type, IMAGE_TYPE_PROMPTS["unknown"])

    # Build image content block
    if file_id:
        # Reuse already-uploaded file
        image_block: dict[str, Any] = {
            "type": "image",
            "source": {"type": "file", "file_id": file_id},
        }
    else:
        # Read and base64-encode locally
        suffix = path.suffix.lower()
        mime = SUPPORTED_MIME.get(suffix, "image/jpeg")
        with open(path, "rb") as f:
            data = base64.standard_b64encode(f.read()).decode("utf-8")
        image_block = {
            "type": "image",
            "source": {"type": "base64", "media_type": mime, "data": data},
        }

    try:
        with client.messages.stream(
            model="claude-opus-4-6",
            max_tokens=1024,
            thinking={"type": "adaptive"},
            messages=[{
                "role": "user",
                "content": [
                    image_block,
                    {"type": "text", "text": prompt},
                ],
            }],
            betas=["files-api-2025-04-14"],
        ) as stream:
            response = stream.get_final_message()

        raw_text = next(
            (b.text for b in response.content if b.type == "text"), ""
        )
        signals = _parse_json_from_text(raw_text)

        return ImageAnalysis(
            image_type=image_type,
            file_id=file_id,
            signals=signals,
            raw_text=raw_text,
        )

    except Exception as exc:
        return ImageAnalysis(
            image_type=image_type,
            file_id=file_id,
            signals={},
            raw_text="",
            error=str(exc),
        )


def analyze_images_batch(
    images: list[dict[str, Any]],
    client: anthropic.Anthropic | None = None,
) -> list[ImageAnalysis]:
    """
    Analyze multiple images.

    Args:
        images: List of dicts with keys:
            - "path": str | Path
            - "type": "lot_photo" | "reference_photo" | "sketch" | "unknown"
            - "file_id": optional pre-uploaded Files API ID

    Returns:
        List of ImageAnalysis results.
    """
    if client is None:
        client = _get_client()

    results = []
    for img in images:
        result = analyze_image(
            image_path=img["path"],
            image_type=img.get("type", "unknown"),
            file_id=img.get("file_id"),
            client=client,
        )
        results.append(result)

    return results


def upload_session_images(
    image_paths: list[tuple[Path, str]],
    client: anthropic.Anthropic | None = None,
) -> list[dict[str, Any]]:
    """
    Upload images to Claude Files API for session reuse.

    Args:
        image_paths: List of (path, image_type) tuples.
        client:      Anthropic client.

    Returns:
        List of dicts with "path", "type", "file_id" ready for analyze_images_batch.
    """
    if client is None:
        client = _get_client()

    result = []
    for path, image_type in image_paths:
        file_id = upload_file_to_claude(client, Path(path))
        result.append({
            "path": str(path),
            "type": image_type,
            "file_id": file_id,
        })
    return result


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _parse_json_from_text(text: str) -> dict[str, Any]:
    """Extract a JSON object from Claude's response text."""
    import json, re

    text = text.strip()
    # Strip markdown code fences
    text = re.sub(r"^```(?:json)?\n?", "", text)
    text = re.sub(r"\n?```$", "", text.strip())

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    return {"signals": [text]}
