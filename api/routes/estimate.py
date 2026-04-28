"""
/estimate route — cost estimation for an existing plan.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from api.schemas.requests import CostEstimateRequest, CostEstimateResponse

router = APIRouter(prefix="/estimate", tags=["cost"])


@router.post("", response_model=CostEstimateResponse)
async def estimate_cost(body: CostEstimateRequest) -> CostEstimateResponse:
    """
    Estimate cost and build time for an existing plan dict.
    """
    try:
        from generation.floor_plan.layout_builder import resolve_layout
        from cost_engine.pricing.estimator import estimate
        layout = resolve_layout(body.plan)
        est = estimate(layout, region=body.region, currency=body.currency,
                       contingency_factor=body.contingency_factor)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return CostEstimateResponse(
        currency=est.currency,
        region=est.region,
        materials_total=est.materials_total,
        labor_total=est.labor_total,
        contingency=est.contingency,
        grand_total=est.grand_total,
        cost_per_m2=est.cost_per_m2,
        build_time_weeks=est.build_time_weeks,
        build_time_breakdown=est.build_time_breakdown,
        subtotals=est.subtotals,
        line_items=[
            {
                "category": li.category,
                "description": li.description,
                "quantity": li.quantity,
                "unit": li.unit,
                "unit_cost": li.unit_cost,
                "total_cost": li.total_cost,
                "hours": li.hours,
            }
            for li in est.line_items
        ],
    )
