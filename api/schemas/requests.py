"""
Pydantic request/response schemas for the Terraformal API.
"""

from __future__ import annotations

from typing import Any, Optional
from pydantic import BaseModel, Field, field_validator


# ── Legacy direct-generate schemas (kept for backwards compat) ────────────────

class GenerateRequest(BaseModel):
    """
    Request body for POST /generate — creates a new house plan directly
    from structured requirements (bypasses the multimodal intake flow).
    """
    num_bedrooms: int = Field(default=3, ge=1, le=20)
    num_bathrooms: int = Field(default=2, ge=1, le=20)
    has_garage: bool = Field(default=False)
    has_balcony: bool = Field(default=False)
    total_area_m2: float = Field(default=120.0, gt=20.0, le=5000.0)
    style: str = Field(default="modern")
    floors: int = Field(default=1, ge=1, le=10)
    country: str = Field(default="US")
    currency: Optional[str] = None
    temperature: float = Field(default=0.8, ge=0.1, le=2.0)
    include_cost_estimate: bool = Field(default=True)

    @field_validator("style")
    @classmethod
    def validate_style(cls, v: str) -> str:
        allowed = {"modern", "traditional", "minimal", "colonial", "contemporary", "craftsman"}
        v = v.lower().strip()
        if v not in allowed:
            raise ValueError(f"style must be one of: {', '.join(sorted(allowed))}")
        return v

    @field_validator("country")
    @classmethod
    def validate_country(cls, v: str) -> str:
        return v.upper().strip()


class GenerateResponse(BaseModel):
    """Response body for POST /generate."""
    job_id: str
    plan: dict[str, Any]
    cost_estimate: Optional[dict[str, Any]] = None
    gltf_base64: Optional[str] = None
    warnings: list[str] = Field(default_factory=list)


# ── Session-based generate (multimodal flow) ──────────────────────────────────

class SessionGenerateRequest(BaseModel):
    """
    Generate a floor plan from a completed design-intent session.
    The session must have confidence_score >= 0.65 or force=True.
    """
    session_id: str
    force: bool = Field(default=False,
                        description="Generate even if confidence < threshold")
    temperature: float = Field(default=0.8, ge=0.1, le=2.0)
    include_cost_estimate: bool = Field(default=True)
    region: str = Field(default="US")
    currency: Optional[str] = None


class SessionGenerateResponse(BaseModel):
    session_id: str
    plan: dict[str, Any]
    cost_estimate: Optional[dict[str, Any]] = None
    gltf_base64: Optional[str] = None
    confidence_score: float
    warnings: list[str] = Field(default_factory=list)


# ── Upload ────────────────────────────────────────────────────────────────────

class UploadBlueprintResponse(BaseModel):
    """Response after uploading a training blueprint."""
    job_id: str
    filename: str
    format: str
    status: str
    message: str


# ── Cost estimate ─────────────────────────────────────────────────────────────

class CostEstimateRequest(BaseModel):
    plan: dict[str, Any]
    region: str = Field(default="US")
    currency: Optional[str] = None
    contingency_factor: float = Field(default=0.10, ge=0.0, le=0.5)


class CostEstimateResponse(BaseModel):
    currency: str
    region: str
    materials_total: float
    labor_total: float
    contingency: float
    grand_total: float
    cost_per_m2: float
    build_time_weeks: float
    build_time_breakdown: dict[str, float]
    subtotals: dict[str, float]
    line_items: list[dict[str, Any]]


# ── Materials ─────────────────────────────────────────────────────────────────

class MaterialPriceResponse(BaseModel):
    key: str
    name: str
    category: str
    unit: str
    base_price_usd: float
    regional_price: float
    currency: str
    region: str


# ── System ────────────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    version: str
