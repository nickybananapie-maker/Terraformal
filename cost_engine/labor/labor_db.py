"""
Labor cost database.
Hourly rates (USD) and productivity rates (units/hour) per trade.
Regional multipliers adjust for local wage conditions.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TradeSpec:
    name: str
    hourly_rate_usd: float      # journeyman rate, USD/hr
    productivity: float          # units produced per hour
    unit: str                    # m2 | m | unit | m3
    description: str = ""


TRADES: dict[str, TradeSpec] = {
    # Concrete / masonry
    "concrete_pour":      TradeSpec("Concrete Pour",      45.0, 4.0,  "m3",   "Place and finish concrete"),
    "masonry_brick":      TradeSpec("Bricklayer",         50.0, 1.0,  "m2",   "Lay brick walls"),
    "masonry_block":      TradeSpec("Block Layer",        48.0, 1.5,  "m2",   "Lay CMU block"),

    # Carpentry / framing
    "framing":            TradeSpec("Carpenter (Framing)",55.0, 8.0,  "m2",   "Stud wall framing"),
    "finish_carpentry":   TradeSpec("Finish Carpenter",   65.0, 3.0,  "m2",   "Trim, doors, cabinets"),
    "roofing":            TradeSpec("Roofer",             52.0, 6.0,  "m2",   "Install roofing material"),

    # Drywall / plaster
    "drywall_hang":       TradeSpec("Drywall (Hang)",     42.0, 10.0, "m2",   "Hang drywall sheets"),
    "drywall_finish":     TradeSpec("Drywall (Finish)",   45.0, 8.0,  "m2",   "Tape, mud, sand"),
    "plaster":            TradeSpec("Plasterer",          55.0, 4.0,  "m2",   "3-coat plaster system"),

    # Flooring
    "tile_install":       TradeSpec("Tile Setter",        55.0, 3.5,  "m2",   "Set ceramic/porcelain tile"),
    "hardwood_install":   TradeSpec("Hardwood Installer", 50.0, 5.0,  "m2",   "Install and finish hardwood"),
    "vinyl_install":      TradeSpec("Flooring Installer", 40.0, 8.0,  "m2",   "Install LVP/vinyl"),

    # Painting
    "paint_interior":     TradeSpec("Painter (Interior)", 45.0, 20.0, "m2",   "Prep + 2 coats"),
    "paint_exterior":     TradeSpec("Painter (Exterior)", 48.0, 14.0, "m2",   "Prep + 2 coats"),

    # Windows / doors
    "window_install":     TradeSpec("Window Installer",   55.0, 0.75, "unit", "Supply & install window"),
    "door_install":       TradeSpec("Door Installer",     55.0, 1.0,  "unit", "Hang pre-hung door"),

    # Plumbing
    "plumbing_rough":     TradeSpec("Plumber (Rough)",    85.0, 0.25, "unit", "Rough-in per fixture"),
    "plumbing_finish":    TradeSpec("Plumber (Finish)",   90.0, 0.5,  "unit", "Install fixture"),

    # Electrical
    "electrical_rough":   TradeSpec("Electrician (Rough)",80.0, 2.0,  "unit", "Per circuit rough-in"),
    "electrical_finish":  TradeSpec("Electrician (Finish)",85.0, 3.0, "unit", "Per device/fixture install"),

    # HVAC
    "hvac_install":       TradeSpec("HVAC Technician",    90.0, 0.08, "unit", "Install per system"),
    "hvac_duct":          TradeSpec("HVAC (Ductwork)",    75.0, 5.0,  "m2",   "Install ductwork"),

    # Site work
    "excavation":         TradeSpec("Excavator Operator", 75.0, 30.0, "m3",   "Machine excavation"),
    "landscaping":        TradeSpec("Landscaper",         40.0, 15.0, "m2",   "Basic grading and seeding"),
}

# Regional labour multipliers (relative to US national average = 1.0)
LABOR_REGIONAL_MULTIPLIERS: dict[str, float] = {
    "US": 1.00, "US-CA": 1.30, "US-NY": 1.35, "US-TX": 0.85,
    "US-FL": 0.90, "US-WA": 1.15,
    "CA": 1.00, "CA-BC": 1.20, "CA-ON": 1.05,
    "GB": 1.20, "DE": 1.15, "FR": 1.10, "NL": 1.15,
    "SE": 1.25, "NO": 1.35, "CH": 1.50, "IT": 0.90, "ES": 0.80,
    "AU": 1.30, "NZ": 1.15, "JP": 1.10, "SG": 1.10,
    "IN": 0.15, "CN": 0.25,
    "MX": 0.20, "BR": 0.25, "AR": 0.18, "CL": 0.30,
    "ZA": 0.20, "AE": 0.55, "SA": 0.45, "NG": 0.10,
}


def labor_cost(
    trade_key: str,
    quantity: float,
    region: str = "US",
    overhead_factor: float = 1.25,
    currency_rate: float = 1.0,
) -> tuple[float, float]:
    """
    Calculate labour cost and time for a trade task.

    Args:
        trade_key:       Key into TRADES dict.
        quantity:        Units of work (matching TradeSpec.unit).
        region:          ISO region code.
        overhead_factor: Multiplier for overhead + profit.
        currency_rate:   USD → target currency.

    Returns:
        (total_cost_in_currency, hours_required)
    """
    spec = TRADES.get(trade_key)
    if spec is None:
        return 0.0, 0.0

    multiplier = LABOR_REGIONAL_MULTIPLIERS.get(region, 1.0)
    hours = quantity / spec.productivity
    usd_cost = hours * spec.hourly_rate_usd * multiplier * overhead_factor
    return round(usd_cost * currency_rate, 2), round(hours, 2)
