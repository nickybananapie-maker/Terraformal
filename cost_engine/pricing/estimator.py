"""
Full cost and timeline estimator.
Takes a ResolvedLayout and returns a detailed CostEstimate covering materials,
labour, sub-totals by category, total cost, and projected build timeline.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from cost_engine.materials.material_db import get_price, MATERIALS
from cost_engine.labor.labor_db import labor_cost, LABOR_REGIONAL_MULTIPLIERS


@dataclass
class LineItem:
    category: str
    description: str
    quantity: float
    unit: str
    unit_cost: float
    total_cost: float
    hours: float = 0.0


@dataclass
class CostEstimate:
    currency: str
    region: str
    line_items: list[LineItem]
    subtotals: dict[str, float]         # category → total
    materials_total: float
    labor_total: float
    contingency: float
    grand_total: float
    build_time_weeks: float
    build_time_breakdown: dict[str, float]   # phase → weeks
    total_area_m2: float
    cost_per_m2: float


# ──────────────────────────────────────────────────────────────────────────────
# Currency conversion (simple lookup; replace with live API in production)
# ──────────────────────────────────────────────────────────────────────────────

_CURRENCY_RATES_VS_USD: dict[str, float] = {
    "USD": 1.00, "CAD": 1.37, "GBP": 0.79, "EUR": 0.92,
    "AUD": 1.53, "NZD": 1.65, "CHF": 0.90, "SEK": 10.50,
    "NOK": 10.70, "JPY": 155.0, "SGD": 1.34, "INR": 83.0,
    "CNY": 7.25, "MXN": 17.2, "BRL": 5.05, "ZAR": 18.6,
    "AED": 3.67, "SAR": 3.75,
}

COUNTRY_DEFAULT_CURRENCY: dict[str, str] = {
    "US": "USD", "CA": "CAD", "GB": "GBP", "DE": "EUR", "FR": "EUR",
    "NL": "EUR", "ES": "EUR", "IT": "EUR", "SE": "SEK", "NO": "NOK",
    "CH": "CHF", "AU": "AUD", "NZ": "NZD", "JP": "JPY", "SG": "SGD",
    "IN": "INR", "CN": "CNY", "MX": "MXN", "BR": "BRL", "ZA": "ZAR",
    "AE": "AED", "SA": "SAR",
}


def _currency_rate(currency: str) -> float:
    return _CURRENCY_RATES_VS_USD.get(currency.upper(), 1.0)


def _resolve_currency(region: str, currency: str | None) -> str:
    if currency:
        return currency.upper()
    country = region.split("-")[0]
    return COUNTRY_DEFAULT_CURRENCY.get(country, "USD")


# ──────────────────────────────────────────────────────────────────────────────
# Build timeline estimation
# ──────────────────────────────────────────────────────────────────────────────

def _estimate_build_time(area_m2: float, num_floors: int) -> dict[str, float]:
    """
    Rough construction phase durations in weeks for a residential build.
    Based on industry averages; complexity scales with area.
    """
    scale = area_m2 / 100.0   # normalise to 100m² baseline

    phases = {
        "site_preparation":   round(1.0 * scale, 1),
        "foundation":         round(2.5 * scale, 1),
        "framing":            round(3.0 * scale * num_floors, 1),
        "roofing":            round(1.5 * scale, 1),
        "rough_mep":          round(3.0 * scale, 1),   # mechanical, electrical, plumbing
        "insulation":         round(1.0 * scale, 1),
        "drywall":            round(2.0 * scale, 1),
        "finishes":           round(4.0 * scale, 1),
        "fixtures":           round(2.0 * scale, 1),
        "landscaping":        round(1.0 * scale, 1),
        "inspections_buffer": round(2.0, 1),
    }
    return phases


# ──────────────────────────────────────────────────────────────────────────────
# Main estimator
# ──────────────────────────────────────────────────────────────────────────────

def estimate(
    layout,   # ResolvedLayout — avoid circular import with string type
    region: str = "US",
    currency: str | None = None,
    contingency_factor: float = 0.10,
    labor_overhead: float = 1.25,
) -> CostEstimate:
    """
    Produce a full cost and timeline estimate for a ResolvedLayout.

    Args:
        layout:             ResolvedLayout from the generation engine.
        region:             ISO region code (e.g. "US", "GB-ENG", "AU").
        currency:           Target currency code. Defaults to region currency.
        contingency_factor: Fractional contingency on top of base cost.
        labor_overhead:     Overhead + profit multiplier on raw labour.

    Returns:
        CostEstimate dataclass.
    """
    cur = _resolve_currency(region, currency)
    rate = _currency_rate(cur)

    line_items: list[LineItem] = []
    total_area = sum(r.area_m2 for r in layout.rooms)
    num_floors = layout.num_floors

    # ── Foundation / slab ────────────────────────────────────────────────────
    _add_material(line_items, "concrete_slab", total_area, region, rate, "structure")
    _add_labor(line_items, "concrete_pour", total_area / 3, region, rate, labor_overhead, "structure")

    # ── Walls ────────────────────────────────────────────────────────────────
    wall_area = sum(
        e.width * e.height
        for e in layout.elements
        if e.element_type == "wall"
    )
    _add_material(line_items, "timber_frame", wall_area, region, rate, "structure")
    _add_material(line_items, "drywall", wall_area * 2, region, rate, "finish")    # both sides
    _add_labor(line_items, "framing", wall_area, region, rate, labor_overhead, "structure")
    _add_labor(line_items, "drywall_hang", wall_area * 2, region, rate, labor_overhead, "finish")
    _add_labor(line_items, "drywall_finish", wall_area * 2, region, rate, labor_overhead, "finish")

    # ── Roof ─────────────────────────────────────────────────────────────────
    roof_area = total_area / num_floors * 1.15   # 15% pitch factor
    _add_material(line_items, "roof_truss", roof_area, region, rate, "structure")
    _add_material(line_items, "roof_asphalt", roof_area, region, rate, "roofing")
    _add_labor(line_items, "roofing", roof_area, region, rate, labor_overhead, "roofing")

    # ── Insulation ───────────────────────────────────────────────────────────
    _add_material(line_items, "insulation_batt", wall_area + roof_area, region, rate, "insulation")

    # ── Flooring ─────────────────────────────────────────────────────────────
    _add_material(line_items, "floor_laminate", total_area * 0.6, region, rate, "finish")
    _add_material(line_items, "floor_tile_ceramic", total_area * 0.2, region, rate, "finish")
    _add_labor(line_items, "vinyl_install", total_area * 0.6, region, rate, labor_overhead, "finish")
    _add_labor(line_items, "tile_install", total_area * 0.2, region, rate, labor_overhead, "finish")

    # ── Paint ────────────────────────────────────────────────────────────────
    paintable_wall_area = wall_area * 0.85   # deduct openings
    _add_material(line_items, "paint_interior", paintable_wall_area, region, rate, "finish")
    _add_labor(line_items, "paint_interior", paintable_wall_area, region, rate, labor_overhead, "finish")
    exterior_area = (layout.total_width_m + layout.total_depth_m) * 2 * layout.ceiling_height_m * num_floors
    _add_material(line_items, "paint_exterior", exterior_area, region, rate, "finish")
    _add_labor(line_items, "paint_exterior", exterior_area, region, rate, labor_overhead, "finish")

    # ── Doors & windows ──────────────────────────────────────────────────────
    num_doors = sum(1 for e in layout.elements if e.element_type == "door")
    num_windows = sum(1 for e in layout.elements if e.element_type == "window")
    exterior_doors = max(1, num_doors // 4)
    interior_doors = num_doors - exterior_doors

    _add_material(line_items, "door_exterior", exterior_doors, region, rate, "openings")
    _add_material(line_items, "door_interior", interior_doors, region, rate, "openings")
    _add_material(line_items, "window_standard", num_windows, region, rate, "openings")
    _add_labor(line_items, "door_install", num_doors, region, rate, labor_overhead, "openings")
    _add_labor(line_items, "window_install", num_windows, region, rate, labor_overhead, "openings")

    # ── Kitchen ──────────────────────────────────────────────────────────────
    kitchens = sum(1 for r in layout.rooms if "kitchen" in r.label.lower())
    if kitchens:
        kitchen_run_m = math.sqrt(next(
            (r.area_m2 for r in layout.rooms if "kitchen" in r.label.lower()), 9
        )) * 1.5
        _add_material(line_items, "kitchen_cabinet", kitchen_run_m * kitchens, region, rate, "finish")
        _add_material(line_items, "countertop_laminate", kitchen_run_m * 0.6 * kitchens, region, rate, "finish")
        _add_material(line_items, "sink_kitchen", kitchens, region, rate, "plumbing")
        _add_labor(line_items, "finish_carpentry", kitchen_run_m * kitchens, region, rate, labor_overhead, "finish")

    # ── Bathrooms ────────────────────────────────────────────────────────────
    baths = sum(1 for r in layout.rooms if "bath" in r.label.lower() or "toilet" in r.label.lower())
    if baths:
        _add_material(line_items, "rough_plumbing", baths, region, rate, "plumbing")
        _add_material(line_items, "toilet", baths, region, rate, "plumbing")
        _add_material(line_items, "sink_bathroom", baths, region, rate, "plumbing")
        _add_material(line_items, "shower", max(1, baths - 1), region, rate, "plumbing")
        bath_tile_area = baths * 12.0   # ~12m² of tile per bath
        _add_material(line_items, "wall_tile", bath_tile_area, region, rate, "finish")
        _add_labor(line_items, "tile_install", bath_tile_area, region, rate, labor_overhead, "finish")
        _add_labor(line_items, "plumbing_rough", baths, region, rate, labor_overhead, "plumbing")
        _add_labor(line_items, "plumbing_finish", baths * 3, region, rate, labor_overhead, "plumbing")

    # ── Electrical ───────────────────────────────────────────────────────────
    _add_material(line_items, "rough_electrical", total_area, region, rate, "electrical")
    _add_material(line_items, "electrical_panel", 1, region, rate, "electrical")
    num_points = int(total_area * 1.5)
    _add_material(line_items, "outlets_switches", num_points, region, rate, "electrical")
    _add_labor(line_items, "electrical_rough", num_points // 3, region, rate, labor_overhead, "electrical")
    _add_labor(line_items, "electrical_finish", num_points, region, rate, labor_overhead, "electrical")

    # ── HVAC ─────────────────────────────────────────────────────────────────
    _add_material(line_items, "hvac_system", total_area, region, rate, "hvac")
    _add_labor(line_items, "hvac_install", 1, region, rate, labor_overhead, "hvac")
    _add_labor(line_items, "hvac_duct", total_area, region, rate, labor_overhead, "hvac")

    # ── Site work ────────────────────────────────────────────────────────────
    _add_labor(line_items, "excavation", total_area * 0.3, region, rate, labor_overhead, "site")
    _add_labor(line_items, "landscaping", total_area * 1.5, region, rate, labor_overhead, "site")

    # ── Aggregation ──────────────────────────────────────────────────────────
    subtotals: dict[str, float] = {}
    materials_total = 0.0
    labor_total = 0.0

    for item in line_items:
        subtotals[item.category] = subtotals.get(item.category, 0.0) + item.total_cost
        if item.hours > 0:
            labor_total += item.total_cost
        else:
            materials_total += item.total_cost

    base_total = materials_total + labor_total
    contingency = round(base_total * contingency_factor, 2)
    grand_total = round(base_total + contingency, 2)

    time_breakdown = _estimate_build_time(total_area, num_floors)
    build_weeks = round(sum(time_breakdown.values()), 1)

    cost_per_m2 = round(grand_total / total_area, 2) if total_area > 0 else 0.0

    return CostEstimate(
        currency=cur,
        region=region,
        line_items=line_items,
        subtotals=subtotals,
        materials_total=round(materials_total, 2),
        labor_total=round(labor_total, 2),
        contingency=contingency,
        grand_total=grand_total,
        build_time_weeks=build_weeks,
        build_time_breakdown=time_breakdown,
        total_area_m2=round(total_area, 2),
        cost_per_m2=cost_per_m2,
    )


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _add_material(
    items: list[LineItem],
    key: str,
    qty: float,
    region: str,
    rate: float,
    category: str,
) -> None:
    spec = MATERIALS.get(key)
    if spec is None or qty <= 0:
        return
    total = get_price(key, qty, region, rate)
    unit_cost = total / qty if qty else 0
    items.append(LineItem(
        category=category,
        description=spec.name,
        quantity=round(qty, 2),
        unit=spec.unit,
        unit_cost=round(unit_cost, 2),
        total_cost=total,
    ))


def _add_labor(
    items: list[LineItem],
    key: str,
    qty: float,
    region: str,
    rate: float,
    overhead: float,
    category: str,
) -> None:
    if qty <= 0:
        return
    from cost_engine.labor.labor_db import TRADES
    spec = TRADES.get(key)
    if spec is None:
        return
    total, hours = labor_cost(key, qty, region, overhead, rate)
    if total <= 0:
        return
    items.append(LineItem(
        category=category,
        description=f"{spec.name} (labour)",
        quantity=round(qty, 2),
        unit=spec.unit,
        unit_cost=round(total / qty if qty else 0, 2),
        total_cost=total,
        hours=hours,
    ))
