"""
Export routes.
After generation has run, these endpoints produce downloadable artifacts:
  - PDF design brief
  - SVG / PNG floor plan blueprint
  - GLTF (.glb) 3D model
  - IFC file (Revit/ArchiCAD compatible)
"""

from __future__ import annotations

import base64
import os
import tempfile
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from api.routes.session import get_session_intent

router = APIRouter(prefix="/export", tags=["export"])


# ── Schemas ───────────────────────────────────────────────────────────────────

class ExportAllResponse(BaseModel):
    session_id: str
    pdf_base64: str | None = None
    svg: str | None = None
    gltf_base64: str | None = None
    ifc_base64: str | None = None
    warnings: list[str]


# ── Routes ────────────────────────────────────────────────────────────────────

@router.post("/{session_id}/all", response_model=ExportAllResponse,
             summary="Generate all exports for a session (PDF, SVG, GLTF, IFC)")
async def export_all(
    session_id: str,
    region: str = "US",
    currency: str | None = None,
) -> ExportAllResponse:
    """
    Run the full export pipeline for an already-generated plan.
    Requires the session to have gone through /generate first.
    The plan dict is expected to be stored on the DesignIntent
    under `intent._resolved_plan` (set by the /generate route).
    """
    intent = get_session_intent(session_id)
    warnings: list[str] = []

    plan = getattr(intent, "_resolved_plan", None)
    layout = getattr(intent, "_resolved_layout", None)

    if plan is None or layout is None:
        raise HTTPException(
            status_code=400,
            detail="No generated plan found for this session. Call POST /generate/{session_id} first.",
        )

    out_dir = Path("session_data") / session_id / "exports"
    out_dir.mkdir(parents=True, exist_ok=True)

    pdf_b64: str | None = None
    svg: str | None = None
    gltf_b64: str | None = None
    ifc_b64: str | None = None

    # ── Cost estimate ─────────────────────────────────────────────────────────
    cost_estimate = None
    try:
        from cost_engine.pricing.estimator import estimate
        cost_estimate = estimate(layout, region=region, currency=currency)
    except Exception as exc:
        warnings.append(f"Cost estimate failed: {exc}")

    # ── PDF ───────────────────────────────────────────────────────────────────
    try:
        from export.pdf_exporter import export_pdf
        from export.blueprint_renderer import render_svg

        svg_str = render_svg(layout, title="Floor Plan")
        pdf_path = out_dir / "design_brief.pdf"
        export_pdf(intent, cost_estimate, svg_str, pdf_path)
        pdf_b64 = base64.b64encode(pdf_path.read_bytes()).decode()
    except Exception as exc:
        warnings.append(f"PDF export failed: {exc}")

    # ── SVG blueprint ─────────────────────────────────────────────────────────
    try:
        from export.blueprint_renderer import render_svg
        svg = render_svg(layout, title="Floor Plan")
    except Exception as exc:
        warnings.append(f"SVG export failed: {exc}")

    # ── GLTF ──────────────────────────────────────────────────────────────────
    try:
        from generation.gltf_export.gltf_builder import build_gltf
        gltf_path = out_dir / "model.glb"
        build_gltf(layout, str(gltf_path))
        gltf_b64 = base64.b64encode(gltf_path.read_bytes()).decode()
    except Exception as exc:
        warnings.append(f"GLTF export failed: {exc}")

    # ── IFC ───────────────────────────────────────────────────────────────────
    try:
        from export.ifc_exporter import export_ifc
        ifc_path = out_dir / "model.ifc"
        export_ifc(layout, intent, ifc_path)
        ifc_b64 = base64.b64encode(ifc_path.read_bytes()).decode()
    except ImportError:
        warnings.append("IFC export skipped — ifcopenshell not installed.")
    except Exception as exc:
        warnings.append(f"IFC export failed: {exc}")

    return ExportAllResponse(
        session_id=session_id,
        pdf_base64=pdf_b64,
        svg=svg,
        gltf_base64=gltf_b64,
        ifc_base64=ifc_b64,
        warnings=warnings,
    )


@router.get("/{session_id}/pdf",
            summary="Download PDF design brief",
            response_class=FileResponse)
async def download_pdf(session_id: str, region: str = "US") -> FileResponse:
    """Download the PDF design brief directly as a file."""
    intent = get_session_intent(session_id)
    layout = getattr(intent, "_resolved_layout", None)
    if layout is None:
        raise HTTPException(status_code=400, detail="No generated plan for this session.")

    out_dir = Path("session_data") / session_id / "exports"
    pdf_path = out_dir / "design_brief.pdf"

    if not pdf_path.exists():
        from export.blueprint_renderer import render_svg
        from export.pdf_exporter import export_pdf
        from cost_engine.pricing.estimator import estimate

        cost_estimate = None
        try:
            cost_estimate = estimate(layout, region=region)
        except Exception:
            pass

        svg_str = render_svg(layout)
        out_dir.mkdir(parents=True, exist_ok=True)
        export_pdf(intent, cost_estimate, svg_str, pdf_path)

    return FileResponse(
        path=str(pdf_path),
        media_type="application/pdf",
        filename=f"terraformal_{session_id[:8]}_brief.pdf",
    )


@router.get("/{session_id}/svg",
            summary="Download SVG floor plan blueprint")
async def download_svg(session_id: str) -> dict[str, str]:
    """Return the SVG blueprint as a string."""
    intent = get_session_intent(session_id)
    layout = getattr(intent, "_resolved_layout", None)
    if layout is None:
        raise HTTPException(status_code=400, detail="No generated plan for this session.")

    from export.blueprint_renderer import render_svg
    svg = render_svg(layout, title="Floor Plan")
    return {"svg": svg}


@router.get("/{session_id}/ifc",
            summary="Download IFC file",
            response_class=FileResponse)
async def download_ifc(session_id: str) -> FileResponse:
    """Download the IFC (Revit-compatible) model file."""
    intent = get_session_intent(session_id)
    layout = getattr(intent, "_resolved_layout", None)
    if layout is None:
        raise HTTPException(status_code=400, detail="No generated plan for this session.")

    out_dir = Path("session_data") / session_id / "exports"
    ifc_path = out_dir / "model.ifc"

    if not ifc_path.exists():
        try:
            from export.ifc_exporter import export_ifc
            out_dir.mkdir(parents=True, exist_ok=True)
            export_ifc(layout, intent, ifc_path)
        except ImportError:
            raise HTTPException(
                status_code=501,
                detail="IFC export not available — ifcopenshell not installed.",
            )

    return FileResponse(
        path=str(ifc_path),
        media_type="application/octet-stream",
        filename=f"terraformal_{session_id[:8]}_model.ifc",
    )
