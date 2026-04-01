"""
DesignIntent — the central data model for a design session.

Everything the system learns about what the user wants lives here.
It is built incrementally as files are uploaded and text is provided,
then frozen when the quality gate passes.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any


@dataclass
class SiteContext:
    location_description: str = ""
    country: str = ""
    climate_zone: str = ""          # mountain / coastal / arid / temperate / tropical
    topography: str = ""            # flat / gently_sloped / steep_hillside / terraced
    orientation_hint: str = ""      # north-facing / south-facing / unclear
    vegetation: str = ""            # sparse / moderate_trees / dense_forest / open_field
    lot_shape: str = ""             # rectangular / irregular / narrow / wide
    lot_width_m: float | None = None
    lot_depth_m: float | None = None
    surroundings: str = ""          # description of neighboring context


@dataclass
class ArchitecturalStyle:
    primary_style: str = ""         # mountain_cabin / contemporary / traditional / etc.
    vernacular_elements: list[str] = field(default_factory=list)
    material_palette: list[str] = field(default_factory=list)   # wood / stone / concrete
    roof_type: str = ""             # gabled / shed / flat / hip / butterfly
    aesthetic_keywords: list[str] = field(default_factory=list)
    window_style: str = ""          # large / punched / floor-to-ceiling / corner
    indoor_outdoor_relationship: str = ""   # strong / moderate / minimal


@dataclass
class SpatialProgram:
    num_bedrooms: int = 0
    num_bathrooms: int = 0
    has_garage: bool = False
    has_balcony: bool = False
    has_basement: bool = False
    special_spaces: list[str] = field(default_factory=list)   # studio / workshop / etc.
    total_area_m2: float = 0.0
    floors: int = 1
    footprint_shape: str = ""       # compact / linear / L-shaped / U-shaped
    circulation: str = ""           # open_plan / central_hall / cellular


@dataclass
class DesignIntent:
    """
    The full design intent for a house project.
    Populated incrementally from user inputs and image analysis.
    """
    session_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    site: SiteContext = field(default_factory=SiteContext)
    style: ArchitecturalStyle = field(default_factory=ArchitecturalStyle)
    program: SpatialProgram = field(default_factory=SpatialProgram)

    # Raw user inputs
    user_text_description: str = ""
    location_text: str = ""

    # Signals extracted from uploaded files
    lot_photo_signals: list[dict[str, Any]] = field(default_factory=list)
    reference_photo_signals: list[dict[str, Any]] = field(default_factory=list)
    sketch_signals: list[dict[str, Any]] = field(default_factory=list)
    unknown_image_signals: list[dict[str, Any]] = field(default_factory=list)

    # Claude quality gate output
    confidence_score: float = 0.0   # 0.0 → 1.0
    missing_info: list[str] = field(default_factory=list)
    synthesis_notes: str = ""       # Claude's reasoning about the design
    ready_to_generate: bool = False

    # Tracking
    uploaded_file_ids: list[str] = field(default_factory=list)  # Claude Files API IDs

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    def to_generation_request(self) -> dict[str, Any]:
        """
        Convert to the format expected by the Qwen floor plan generator.
        """
        return {
            "num_bedrooms": max(self.program.num_bedrooms, 1),
            "num_bathrooms": max(self.program.num_bathrooms, 1),
            "has_garage": self.program.has_garage,
            "has_balcony": self.program.has_balcony,
            "total_area_m2": self.program.total_area_m2 or 120.0,
            "style": self.style.primary_style or "modern",
            "floors": self.program.floors or 1,
            "country": self.site.country or "US",
            "material_palette": self.style.material_palette,
            "aesthetic_keywords": self.style.aesthetic_keywords,
            "site_context": {
                "topography": self.site.topography,
                "climate_zone": self.site.climate_zone,
                "orientation": self.site.orientation_hint,
                "lot_width_m": self.site.lot_width_m,
                "lot_depth_m": self.site.lot_depth_m,
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DesignIntent":
        di = cls()
        for k, v in data.items():
            if k == "site":
                di.site = SiteContext(**v)
            elif k == "style":
                di.style = ArchitecturalStyle(**v)
            elif k == "program":
                di.program = SpatialProgram(**v)
            elif hasattr(di, k):
                setattr(di, k, v)
        return di

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.to_json())

    @classmethod
    def load(cls, path: str | Path) -> "DesignIntent":
        data = json.loads(Path(path).read_text())
        return cls.from_dict(data)


# ──────────────────────────────────────────────────────────────────────────────
# Minimum information threshold
# ──────────────────────────────────────────────────────────────────────────────

MINIMUM_THRESHOLD = {
    "needs_location": True,          # some location description
    "needs_program": True,           # at least bedroom count OR area
    "needs_image_or_text": True,     # at least 1 image OR a text description
}


def check_threshold(intent: DesignIntent) -> tuple[bool, list[str]]:
    """
    Check if the DesignIntent has enough information to trigger generation.

    Returns:
        (threshold_met, list_of_missing_items)
    """
    missing = []

    has_location = bool(
        intent.location_text.strip()
        or intent.site.location_description.strip()
        or intent.site.country.strip()
    )
    if not has_location:
        missing.append("Location or property address")

    has_program = bool(
        intent.program.num_bedrooms > 0
        or intent.program.total_area_m2 > 0
        or intent.user_text_description.strip()
    )
    if not has_program:
        missing.append("Basic program (number of rooms or approximate size)")

    has_visual_or_text = bool(
        intent.lot_photo_signals
        or intent.reference_photo_signals
        or intent.sketch_signals
        or intent.user_text_description.strip()
    )
    if not has_visual_or_text:
        missing.append("At least one image or a text description of what you want")

    return len(missing) == 0, missing
