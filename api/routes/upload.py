"""
/upload route — ingest blueprint files for training data.
Accepts PDF, DXF, DWG, OBJ, GLB, GLTF, FBX files.
Saves them to the raw data directory and queues preprocessing.
"""

from __future__ import annotations

import os
import shutil
import uuid
from pathlib import Path

from fastapi import APIRouter, UploadFile, File, HTTPException, BackgroundTasks

from api.schemas.requests import UploadBlueprintResponse

router = APIRouter(prefix="/upload", tags=["data"])

RAW_DATA_DIR = Path(os.getenv("TRAINING_DATA_DIR", "data/raw"))
PROCESSED_DIR = Path("data/processed")

SUPPORTED_FORMATS: dict[str, str] = {
    ".pdf": "pdf",
    ".dxf": "cad",
    ".dwg": "cad",
    ".obj": "3d",
    ".glb": "3d",
    ".gltf": "3d",
    ".fbx": "3d",
    ".stl": "3d",
    ".ply": "3d",
}


def _preprocess_and_save(file_path: Path, fmt: str, job_id: str) -> None:
    """Background task: parse uploaded file and save normalised JSON."""
    out_dir = PROCESSED_DIR / fmt
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{job_id}.json"

    try:
        import json
        if fmt == "pdf":
            from data.parsers.pdf_parser import parse_pdf
            blueprints = parse_pdf(file_path)
            data = [
                {
                    "source_path": bp.source_path,
                    "page_index": bp.page_index,
                    "rooms": [
                        {
                            "label": r.label,
                            "bbox": [
                                r.polygon[0][0] if r.polygon else 0,
                                r.polygon[0][1] if r.polygon else 0,
                                r.polygon[-1][0] if len(r.polygon) > 1 else 0,
                                r.polygon[-1][1] if len(r.polygon) > 1 else 0,
                            ],
                            "elements": [],
                            "area_m2": r.area_m2,
                        }
                        for r in bp.rooms
                    ],
                    "metadata": {
                        "total_area_m2": bp.total_area_m2,
                        "scale_factor": bp.scale_factor,
                    },
                }
                for bp in blueprints
            ]
        elif fmt == "cad":
            from data.parsers.cad_parser import parse_dxf
            bp = parse_dxf(file_path)
            data = {
                "source_path": bp.source_path,
                "units": bp.units,
                "rooms": [],
                "elements": [
                    {
                        "type": e.element_type,
                        "points": e.points,
                        "layer": e.layer,
                        "closed": e.closed,
                    }
                    for e in bp.elements
                ],
            }
        else:
            from data.parsers.model3d_parser import parse_3d_model
            model = parse_3d_model(file_path)
            data = {
                "source_path": model.source_path,
                "format": model.format,
                "semantic_summary": model.semantic_summary,
                "objects": [
                    {
                        "name": o.name,
                        "semantic_label": o.semantic_label,
                        "volume_m3": o.volume_m3,
                        "surface_area_m2": o.surface_area_m2,
                    }
                    for o in model.objects
                ],
            }

        with open(out_path, "w") as f:
            json.dump(data, f, indent=2, default=str)

    except Exception as exc:
        # Log but don't crash the background task
        import traceback
        error_path = out_dir / f"{job_id}.error"
        error_path.write_text(f"Processing failed: {exc}\n{traceback.format_exc()}")


@router.post("", response_model=UploadBlueprintResponse)
async def upload_blueprint(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
) -> UploadBlueprintResponse:
    """
    Upload a blueprint file for training data ingestion.

    Supported formats: PDF, DXF, DWG, OBJ, GLB, GLTF, FBX, STL, PLY
    """
    suffix = Path(file.filename or "").suffix.lower()
    fmt = SUPPORTED_FORMATS.get(suffix)
    if fmt is None:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file format '{suffix}'. Accepted: {', '.join(SUPPORTED_FORMATS)}"
        )

    job_id = str(uuid.uuid4())
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    dest = RAW_DATA_DIR / f"{job_id}{suffix}"

    with open(dest, "wb") as f:
        shutil.copyfileobj(file.file, f)

    background_tasks.add_task(_preprocess_and_save, dest, fmt, job_id)

    return UploadBlueprintResponse(
        job_id=job_id,
        filename=file.filename or "",
        format=fmt,
        status="queued",
        message=f"File received. Preprocessing in background. job_id={job_id}",
    )
