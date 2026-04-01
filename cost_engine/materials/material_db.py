"""
Materials pricing database.
Stores unit costs for construction materials in USD/unit.
Supports regional adjustments and currency conversion.

Prices are baseline USD values (mid-2024 reference).
Regional cost multipliers adjust for local market conditions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class MaterialSpec:
    name: str
    category: str           # structure | finish | openings | electrical | plumbing | hvac
    unit: str               # m2 | m3 | m | unit | kg
    base_price_usd: float   # per unit, USD
    description: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


# ──────────────────────────────────────────────────────────────────────────────
# Material database (baseline USD prices)
# ──────────────────────────────────────────────────────────────────────────────
# Sources: RSMeans, HomeAdvisor, industry averages (2024)

MATERIALS: dict[str, MaterialSpec] = {
    # ── Structural ────────────────────────────────────────────────────────────
    "concrete_slab":      MaterialSpec("Concrete Slab",      "structure", "m2",   85.0,  "150mm reinforced slab"),
    "concrete_footing":   MaterialSpec("Concrete Footing",   "structure", "m3",  250.0,  "Strip footing"),
    "brick_wall":         MaterialSpec("Brick Wall",         "structure", "m2",   95.0,  "Single skin brick"),
    "cmu_block":          MaterialSpec("CMU Block Wall",     "structure", "m2",   75.0,  "200mm concrete block"),
    "timber_frame":       MaterialSpec("Timber Frame",       "structure", "m2",   65.0,  "Stud wall framing"),
    "steel_beam":         MaterialSpec("Steel Beam",         "structure", "m",    55.0,  "Per metre of structural beam"),
    "roof_truss":         MaterialSpec("Roof Truss",         "structure", "m2",   45.0,  "Prefab timber truss per m² of roof"),

    # ── Roofing ───────────────────────────────────────────────────────────────
    "roof_tiles_clay":    MaterialSpec("Clay Roof Tiles",    "roofing",   "m2",   55.0),
    "roof_metal":         MaterialSpec("Metal Roofing",      "roofing",   "m2",   35.0),
    "roof_asphalt":       MaterialSpec("Asphalt Shingles",   "roofing",   "m2",   25.0),
    "roof_flat":          MaterialSpec("Flat Roof (TPO)",    "roofing",   "m2",   40.0),

    # ── Insulation ────────────────────────────────────────────────────────────
    "insulation_batt":    MaterialSpec("Batt Insulation",    "insulation","m2",   12.0),
    "insulation_spray":   MaterialSpec("Spray Foam",         "insulation","m2",   28.0),
    "insulation_rigid":   MaterialSpec("Rigid Board Foam",   "insulation","m2",   18.0),

    # ── Finishes ──────────────────────────────────────────────────────────────
    "drywall":            MaterialSpec("Drywall / Plasterboard", "finish","m2",   15.0),
    "plaster_skim":       MaterialSpec("Plaster Skim Coat",  "finish",   "m2",    8.0),
    "floor_tile_ceramic": MaterialSpec("Ceramic Floor Tile", "finish",   "m2",   35.0),
    "floor_tile_porcelain":MaterialSpec("Porcelain Floor Tile","finish", "m2",   55.0),
    "floor_hardwood":     MaterialSpec("Hardwood Flooring",  "finish",   "m2",   75.0),
    "floor_laminate":     MaterialSpec("Laminate Flooring",  "finish",   "m2",   25.0),
    "floor_vinyl":        MaterialSpec("Luxury Vinyl Plank", "finish",   "m2",   28.0),
    "paint_interior":     MaterialSpec("Interior Paint",     "finish",   "m2",    6.0,  "Two coats, standard latex"),
    "paint_exterior":     MaterialSpec("Exterior Paint",     "finish",   "m2",    9.0,  "Two coats, weatherproof"),
    "wall_tile":          MaterialSpec("Wall Tile",          "finish",   "m2",   40.0),
    "kitchen_cabinet":    MaterialSpec("Kitchen Cabinets",   "finish",   "m",   350.0, "Per linear metre, semi-custom"),
    "countertop_granite": MaterialSpec("Granite Countertop", "finish",   "m2",  180.0),
    "countertop_quartz":  MaterialSpec("Quartz Countertop",  "finish",   "m2",  160.0),
    "countertop_laminate":MaterialSpec("Laminate Countertop","finish",   "m2",   60.0),

    # ── Openings ──────────────────────────────────────────────────────────────
    "door_interior":      MaterialSpec("Interior Door",      "openings", "unit", 250.0, "Pre-hung, solid core"),
    "door_exterior":      MaterialSpec("Exterior Door",      "openings", "unit", 650.0, "Solid, weatherstripped"),
    "door_garage":        MaterialSpec("Garage Door",        "openings", "unit",1200.0, "Single, insulated"),
    "window_standard":    MaterialSpec("Standard Window",    "openings", "unit", 450.0, "Double-pane, vinyl"),
    "window_large":       MaterialSpec("Large Window",       "openings", "unit", 900.0, "≥1.5m wide, double-pane"),
    "window_sliding_door":MaterialSpec("Sliding Glass Door", "openings", "unit",1500.0, "Double-pane, 1.8m wide"),
    "skylight":           MaterialSpec("Skylight",           "openings", "unit",1800.0, "Fixed, double-pane"),

    # ── Plumbing ──────────────────────────────────────────────────────────────
    "rough_plumbing":     MaterialSpec("Rough Plumbing",     "plumbing",  "unit",3500.0, "Per bathroom, supply+drain"),
    "toilet":             MaterialSpec("Toilet",             "plumbing",  "unit", 350.0),
    "sink_bathroom":      MaterialSpec("Bathroom Sink",      "plumbing",  "unit", 250.0),
    "sink_kitchen":       MaterialSpec("Kitchen Sink",       "plumbing",  "unit", 300.0),
    "shower":             MaterialSpec("Shower Unit",        "plumbing",  "unit", 900.0),
    "bathtub":            MaterialSpec("Bathtub",            "plumbing",  "unit", 600.0),
    "water_heater":       MaterialSpec("Water Heater",       "plumbing",  "unit", 950.0),

    # ── Electrical ────────────────────────────────────────────────────────────
    "rough_electrical":   MaterialSpec("Rough Electrical",   "electrical","m2",   18.0,  "Per m² of floor area"),
    "electrical_panel":   MaterialSpec("Electrical Panel",   "electrical","unit",1800.0, "200A service"),
    "outlets_switches":   MaterialSpec("Outlets & Switches", "electrical","unit",  25.0, "Per point"),
    "lighting_fixture":   MaterialSpec("Lighting Fixture",   "electrical","unit", 120.0, "Average installed"),

    # ── HVAC ──────────────────────────────────────────────────────────────────
    "hvac_system":        MaterialSpec("HVAC System",        "hvac",      "m2",   45.0,  "Split system, installed"),
    "ductwork":           MaterialSpec("Ductwork",           "hvac",      "m2",   18.0),
    "radiator":           MaterialSpec("Radiator",           "hvac",      "unit", 220.0),
}


# ──────────────────────────────────────────────────────────────────────────────
# Regional cost multipliers (relative to US national average = 1.0)
# ──────────────────────────────────────────────────────────────────────────────

REGIONAL_MULTIPLIERS: dict[str, float] = {
    # United States
    "US": 1.00, "US-CA": 1.35, "US-NY": 1.40, "US-TX": 0.90,
    "US-FL": 0.95, "US-WA": 1.20, "US-IL": 1.10,
    # Canada
    "CA": 1.05, "CA-BC": 1.25, "CA-ON": 1.10, "CA-QC": 1.00,
    # Europe
    "GB": 1.15, "DE": 1.10, "FR": 1.05, "NL": 1.10,
    "SE": 1.20, "NO": 1.30, "CH": 1.45, "IT": 0.95, "ES": 0.85,
    # Asia-Pacific
    "AU": 1.20, "NZ": 1.10, "JP": 1.15, "SG": 1.25,
    "IN": 0.30, "CN": 0.45,
    # Latin America
    "MX": 0.45, "BR": 0.50, "AR": 0.35, "CL": 0.55,
    # Africa / Middle East
    "ZA": 0.40, "AE": 0.80, "SA": 0.70, "NG": 0.25,
}


def get_material(key: str) -> MaterialSpec | None:
    return MATERIALS.get(key)


def get_price(
    material_key: str,
    quantity: float,
    region: str = "US",
    currency_rate: float = 1.0,
) -> float:
    """
    Calculate the total cost for a material.

    Args:
        material_key:  Key into MATERIALS dict.
        quantity:      Amount in the material's unit.
        region:        ISO region code (e.g. "US", "GB", "AU").
        currency_rate: USD → target currency conversion rate.

    Returns:
        Total cost in target currency.
    """
    spec = MATERIALS.get(material_key)
    if spec is None:
        return 0.0

    multiplier = REGIONAL_MULTIPLIERS.get(region, 1.0)
    usd_cost = spec.base_price_usd * quantity * multiplier
    return round(usd_cost * currency_rate, 2)


def list_categories() -> list[str]:
    return sorted({m.category for m in MATERIALS.values()})
