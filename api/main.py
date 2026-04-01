"""
Terraformal API — main FastAPI application entry point.
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncGenerator

import torch
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes import generate, estimate, upload, materials
from api.routes import session as session_routes
from api.routes import intake as intake_routes
from api.routes import export as export_routes
from api.schemas.requests import HealthResponse

# ──────────────────────────────────────────────────────────────────────────────
# App lifecycle
# ──────────────────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Load the model on startup; release on shutdown."""
    checkpoint_path = os.getenv("MODEL_CHECKPOINT_PATH", "")
    config_path = os.getenv("MODEL_CONFIG_PATH", "config/model_config.yaml")
    device = os.getenv("MODEL_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")

    app.state.generator = None

    if checkpoint_path and Path(checkpoint_path).exists():
        from model.inference.generator import FloorPlanGenerator
        app.state.generator = FloorPlanGenerator.from_checkpoint(
            checkpoint_path=checkpoint_path,
            config_path=config_path if Path(config_path).exists() else None,
            device=device,
        )
        print(f"[Terraformal] Model loaded from {checkpoint_path} on {device}")
    else:
        print("[Terraformal] WARNING: No model checkpoint found. /generate will return 503.")

    yield

    # Cleanup
    app.state.generator = None


# ──────────────────────────────────────────────────────────────────────────────
# App factory
# ──────────────────────────────────────────────────────────────────────────────

def create_app() -> FastAPI:
    app = FastAPI(
        title="Terraformal",
        description=(
            "AI-powered architectural plan generation.\n\n"
            "Generate house floor plans from requirements, get 3D GLTF models, "
            "and detailed international cost & labour estimates."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(generate.router)
    app.include_router(estimate.router)
    app.include_router(upload.router)
    app.include_router(materials.router)
    app.include_router(session_routes.router)
    app.include_router(intake_routes.router)
    app.include_router(export_routes.router)

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    async def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            model_loaded=app.state.generator is not None,
            version="0.1.0",
        )

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api.main:app",
        host=os.getenv("API_HOST", "0.0.0.0"),
        port=int(os.getenv("API_PORT", "8000")),
        reload=False,
    )
