"""
Generation routes.
POST /generate        — direct generation from structured requirements
POST /generate/session — session-based generation (uses synthesized DesignIntent)
"""

from __future__ import annotations

import base64
import uuid
from typing import Any

from fastapi import APIRouter, HTTPException, Request

from api.schemas.requests import (
    GenerateRequest,
    GenerateResponse,
    SessionGenerateRequest,
    SessionGenerateResponse,
)

router = APIRouter(prefix="/generate", tags=["generation"])

CONFIDENCE_THRESHOLD = 0.65


def _get_generator(request: Request) -> Any:
    gen = request.app.state.generator
    if gen is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Start the server with a valid checkpoint.",
        )
    return gen


# ── Direct generation (structured input) ──────────────────────────────────────

@router.post("", response_model=GenerateResponse,
             summary="Generate a floor plan from structured requirements")
async def generate_plan(body: GenerateRequest, request: Request) -> GenerateResponse:
    """
    Generate a house floor plan from explicit structured requirements.
    Does NOT require a session — use this for quick/programmatic access.
    """
    from model.inference.generator import GenerationRequest
    from generation.floor_plan.layout_builder import resolve_layout

    generator = _get_generator(request)
    warnings: list[str] = []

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

    layout = resolve_layout(plan)

    cost_dict: dict[str, Any] | None = None
    if body.include_cost_estimate:
        try:
            from cost_engine.pricing.estimator import estimate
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
        except Exception as exc:
            warnings.append(f"Cost estimate failed: {exc}")

    gltf_b64: str | None = None
    try:
        import tempfile
        from generation.gltf_export.gltf_builder import build_gltf
        with tempfile.NamedTemporaryFile(suffix=".glb", delete=False) as tmp:
            build_gltf(layout, tmp.name)
            gltf_b64 = base64.b64encode(open(tmp.name, "rb").read()).decode()
    except Exception as exc:
        warnings.append(f"GLTF build failed: {exc}")

    return GenerateResponse(
        job_id=str(uuid.uuid4()),
        plan=plan,
        cost_estimate=cost_dict,
        gltf_base64=gltf_b64,
        warnings=warnings,
    )


# ── Session-based generation (multimodal flow) ────────────────────────────────

@router.post("/session", response_model=SessionGenerateResponse,
             summary="Generate a floor plan from a completed design-intent session")
async def generate_from_session(
    request: Request,
    body: SessionGenerateRequest,
) -> SessionGenerateResponse:
    """
    Takes a session populated via /intake and runs Qwen generation.
    The session must have confidence_score >= 0.65 (or force=True).
    Stores the resolved plan + layout on the intent for /export to consume.
    """
    from api.routes.session import get_session_intent, save_session_intent
    from generation.floor_plan.layout_builder import resolve_layout

    intent = get_session_intent(body.session_id)
    warnings: list[str] = []

    if not body.force and intent.confidence_score < CONFIDENCE_THRESHOLD:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Design intent confidence too low "
                f"({intent.confidence_score:.2f} < {CONFIDENCE_THRESHOLD}). "
                f"Missing: {intent.missing_info}. Use force=true to override."
            ),
        )

    generator = _get_generator(request)
    gen_request = intent.to_generation_request()

    try:
        plan = generator.generate(gen_request)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Generation failed: {exc}") from exc

    layout = resolve_layout(plan)

    # Stash on intent so /export routes can access without re-generating
    intent._resolved_plan   = plan    # type: ignore[attr-defined]
    intent._resolved_layout = layout  # type: ignore[attr-defined]

    cost_dict: dict[str, Any] | None = None
    if body.include_cost_estimate:
        try:
            from cost_engine.pricing.estimator import estimate
            ce = estimate(layout, region=body.region, currency=body.currency)
            cost_dict = {
                "currency": ce.currency,
                "grand_total": ce.grand_total,
                "materials_total": ce.materials_total,
                "labor_total": ce.labor_total,
                "contingency": ce.contingency,
                "cost_per_m2": ce.cost_per_m2,
                "build_time_weeks": ce.build_time_weeks,
                "build_time_breakdown": ce.build_time_breakdown,
            }
        except Exception as exc:
            warnings.append(f"Cost estimate failed: {exc}")

    gltf_b64: str | None = None
    try:
        import tempfile
        from generation.gltf_export.gltf_builder import build_gltf
        with tempfile.NamedTemporaryFile(suffix=".glb", delete=False) as tmp:
            build_gltf(layout, tmp.name)
            gltf_b64 = base64.b64encode(open(tmp.name, "rb").read()).decode()
    except Exception as exc:
        warnings.append(f"GLTF build failed: {exc}")

    save_session_intent(body.session_id, intent)

    return SessionGenerateResponse(
        session_id=body.session_id,
        plan=plan,
        cost_estimate=cost_dict,
        gltf_base64=gltf_b64,
        confidence_score=intent.confidence_score,
        warnings=warnings,
    )
