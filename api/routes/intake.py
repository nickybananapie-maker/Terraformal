"""
Intake routes.
Handles multimodal file uploads and text input for a design session.
After each upload, optionally runs Claude synthesis and triggers generation
if the confidence threshold is met.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from api.routes.session import get_session_intent, save_session_intent, session_dir

router = APIRouter(prefix="/intake", tags=["intake"])

MAX_FILE_SIZE = 20 * 1024 * 1024   # 20 MB per file


# ── Schemas ───────────────────────────────────────────────────────────────────

class IntakeTextResponse(BaseModel):
    session_id: str
    status: str
    synthesis_triggered: bool
    confidence_score: float
    ready_to_generate: bool
    missing_info: list[str]


class IntakeFileResponse(BaseModel):
    session_id: str
    file_id: str
    original_name: str
    file_category: str
    image_type: str | None
    claude_file_id: str | None
    synthesis_triggered: bool
    confidence_score: float
    ready_to_generate: bool
    missing_info: list[str]


# ── Routes ────────────────────────────────────────────────────────────────────

@router.post("/{session_id}/text", response_model=IntakeTextResponse,
             summary="Submit text description and/or location")
async def intake_text(
    session_id: str,
    description: Annotated[str | None, Form()] = None,
    location: Annotated[str | None, Form()] = None,
    auto_synthesize: Annotated[bool, Form()] = True,
) -> IntakeTextResponse:
    """
    Add a free-text description and/or location to the session.
    Optionally triggers Claude synthesis after updating the intent.
    """
    intent = get_session_intent(session_id)

    if description:
        intent.user_text_description = (
            (intent.user_text_description + "\n" + description).strip()
            if intent.user_text_description else description
        )
    if location:
        intent.location_text = location

    triggered = False
    if auto_synthesize and _should_synthesize(intent):
        intent = _run_synthesis(intent)
        triggered = True

    save_session_intent(session_id, intent)
    return IntakeTextResponse(
        session_id=session_id,
        status="updated",
        synthesis_triggered=triggered,
        confidence_score=intent.confidence_score,
        ready_to_generate=intent.ready_to_generate,
        missing_info=intent.missing_info,
    )


@router.post("/{session_id}/file", response_model=IntakeFileResponse,
             summary="Upload an image, PDF, CAD or 3D file")
async def intake_file(
    session_id: str,
    file: Annotated[UploadFile, File(description="Image (.jpg/.png/.webp), PDF, .dxf, .obj, etc.")],
    image_type: Annotated[str | None, Form(
        description="Override image role: lot_photo | reference_photo | sketch"
    )] = None,
    auto_synthesize: Annotated[bool, Form()] = True,
) -> IntakeFileResponse:
    """
    Upload any file for the session. Images are analyzed by Claude vision.
    After upload, optionally runs synthesis.
    """
    intent   = get_session_intent(session_id)
    sdir     = session_dir(session_id)
    raw_data = await file.read()

    if len(raw_data) > MAX_FILE_SIZE:
        raise HTTPException(status_code=413,
                            detail=f"File too large. Max size is {MAX_FILE_SIZE // (1024*1024)} MB.")

    # ── Process / classify the file ──────────────────────────────────────────
    from intake.file_processor import FileProcessor
    processor = FileProcessor(sdir)
    processed = processor.process(file.filename or "upload", raw_data, image_type)

    claude_file_id: str | None = None

    # ── Vision analysis for images ───────────────────────────────────────────
    if processed.file_category == "image":
        try:
            import anthropic
            from intake.vision_analyzer import upload_file_to_claude, analyze_image

            api_key = os.getenv("ANTHROPIC_API_KEY")
            if not api_key:
                raise RuntimeError("ANTHROPIC_API_KEY not set")
            client = anthropic.Anthropic(api_key=api_key)

            claude_file_id = upload_file_to_claude(processed.stored_path, client)
            processed.claude_file_id = claude_file_id

            analysis = analyze_image(
                image_path=processed.stored_path,
                image_type=processed.image_type or "unknown",
                file_id=claude_file_id,
                client=client,
            )

            if not analysis.error:
                _merge_signals(intent, analysis)
                intent.uploaded_file_ids.append(claude_file_id)

        except Exception as exc:
            # Vision analysis failing shouldn't block the upload
            pass

    # ── Synthesis ─────────────────────────────────────────────────────────────
    triggered = False
    if auto_synthesize and _should_synthesize(intent):
        intent = _run_synthesis(intent)
        triggered = True

    save_session_intent(session_id, intent)

    return IntakeFileResponse(
        session_id=session_id,
        file_id=processed.file_id,
        original_name=processed.original_name,
        file_category=processed.file_category,
        image_type=processed.image_type,
        claude_file_id=claude_file_id,
        synthesis_triggered=triggered,
        confidence_score=intent.confidence_score,
        ready_to_generate=intent.ready_to_generate,
        missing_info=intent.missing_info,
    )


@router.post("/{session_id}/synthesize",
             summary="Explicitly run Claude synthesis on the current session state")
async def synthesize(session_id: str) -> IntakeTextResponse:
    """Force a fresh synthesis pass regardless of current confidence."""
    intent = get_session_intent(session_id)
    intent = _run_synthesis(intent)
    save_session_intent(session_id, intent)
    return IntakeTextResponse(
        session_id=session_id,
        status="synthesized",
        synthesis_triggered=True,
        confidence_score=intent.confidence_score,
        ready_to_generate=intent.ready_to_generate,
        missing_info=intent.missing_info,
    )


# ── Helpers ───────────────────────────────────────────────────────────────────

def _should_synthesize(intent: "DesignIntent") -> bool:  # type: ignore[name-defined]
    """True if there's enough raw input to attempt synthesis."""
    from synthesis.design_intent import check_threshold
    met, _ = check_threshold(intent)
    return met


def _run_synthesis(intent: "DesignIntent") -> "DesignIntent":  # type: ignore[name-defined]
    import anthropic
    from synthesis.intent_synthesizer import synthesize

    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        return intent   # No key — skip silently
    client = anthropic.Anthropic(api_key=api_key)
    return synthesize(intent, client)


def _merge_signals(intent: "DesignIntent", analysis: "ImageAnalysis") -> None:  # type: ignore[name-defined]
    """Append vision analysis signals to the correct slot in the DesignIntent."""
    sig = analysis.signals
    if analysis.image_type == "lot_photo":
        intent.lot_photo_signals.append(sig)
    elif analysis.image_type == "reference_photo":
        intent.reference_photo_signals.append(sig)
    elif analysis.image_type == "sketch":
        intent.sketch_signals.append(sig)
    else:
        intent.unknown_image_signals.append(sig)
