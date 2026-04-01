"""
/generate route — core plan generation endpoint.
"""

from __future__ import annotations

import uuid
from typing import Any

from fastapi import APIRouter, HTTPException, Depends, Request

from api.schemas.requests import GenerateRequest, GenerateResponse
from model.inference.generator import FloorPlanGenerator, GenerationRequest
from generation.floor_plan.layout_builder import resolve_layout
from generation.gltf_export.gltf_builder import layout_to_gltf_base64
from cost_engine.pricing.estimator import estimate

router = APIRouter(prefix="/generate", tags=["generation"])


def _get_generator(request: Request) -> FloorPlanGenerator:
    gen = request.app.state.generator
    if gen is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Start the server with a valid checkpoint.")
    return gen


@router.post("", response_model=GenerateResponse)
async def generate_plan(body: GenerateRequest, request: Request) -> GenerateResponse:
    """
    Generate a house floor plan from requirements.

    Returns the structured plan, optional cost estimate, and a GLTF 3D model
    encoded as base64.
    """
    generator: FloorPlanGenerator = _get_generator(request)

    gen_request = GenerationRequest(
        num_bedrooms=body.num_bedrooms,
        num_bathrooms=body.num_bathrooms,
        has_garage=body.has_garage,
        has_balcony=body.has_balcony,
        total_area_m2=body.total_area_m2,
        style=body.style,
        floors=body.floors,
        country=body.country,
    )

    try:
        plan = generator.generate(gen_request)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Generation failed: {exc}") from exc

    # Build 3D layout and export GLTF
    layout = resolve_layout(plan)
    gltf_b64 = layout_to_gltf_base64(layout)

    cost_dict: dict[str, Any] | None = None
    if body.include_cost_estimate:
        est = estimate(layout, region=body.country, currency=body.currency)
        cost_dict = {
            "currency": est.currency,
            "region": est.region,
            "materials_total": est.materials_total,
            "labor_total": est.labor_total,
            "contingency": est.contingency,
            "grand_total": est.grand_total,
            "cost_per_m2": est.cost_per_m2,
            "build_time_weeks": est.build_time_weeks,
            "build_time_breakdown": est.build_time_breakdown,
            "subtotals": est.subtotals,
            "line_items": [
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
        }

    return GenerateResponse(
        job_id=str(uuid.uuid4()),
        plan=plan,
        cost_estimate=cost_dict,
        gltf_base64=gltf_b64,
        warnings=[],
    )
