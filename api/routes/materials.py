"""
/materials route — browse and query material prices.
"""

from __future__ import annotations

from fastapi import APIRouter, Query

from api.schemas.requests import MaterialPriceResponse

router = APIRouter(prefix="/materials", tags=["materials"])


@router.get("", response_model=list[MaterialPriceResponse])
async def list_materials(
    category: str | None = Query(default=None, description="Filter by category"),
    region: str = Query(default="US"),
    currency: str | None = Query(default=None),
) -> list[MaterialPriceResponse]:
    """List all materials with regional pricing."""
    from cost_engine.materials.material_db import MATERIALS, get_price, REGIONAL_MULTIPLIERS
    from cost_engine.pricing.estimator import _resolve_currency, _currency_rate
    cur = _resolve_currency(region, currency)
    rate = _currency_rate(cur)
    results = []
    for key, spec in MATERIALS.items():
        if category and spec.category != category:
            continue
        regional = get_price(key, 1.0, region, rate)
        results.append(MaterialPriceResponse(
            key=key,
            name=spec.name,
            category=spec.category,
            unit=spec.unit,
            base_price_usd=spec.base_price_usd,
            regional_price=regional,
            currency=cur,
            region=region,
        ))
    return results


@router.get("/regions", response_model=list[str])
async def list_regions() -> list[str]:
    """List all supported region codes."""
    from cost_engine.materials.material_db import REGIONAL_MULTIPLIERS
    return sorted(REGIONAL_MULTIPLIERS.keys())
