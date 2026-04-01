"""
Session routes.
A "session" holds all uploaded files + synthesized design intent for one user project.
Sessions are stored in memory (prod: swap for Redis or DB-backed store).
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from synthesis.design_intent import DesignIntent

router = APIRouter(prefix="/sessions", tags=["sessions"])

# In-memory session store: session_id → DesignIntent
# The web app should pass the session_id on every subsequent request.
_SESSIONS: dict[str, DesignIntent] = {}

SESSION_DIR_ROOT = Path("session_data")


# ── Schemas ───────────────────────────────────────────────────────────────────

class NewSessionResponse(BaseModel):
    session_id: str
    message: str


class SessionStatusResponse(BaseModel):
    session_id: str
    confidence_score: float
    ready_to_generate: bool
    missing_info: list[str]
    synthesis_notes: str
    has_location: bool
    has_program: bool
    uploaded_files: int
    design_intent: dict[str, Any]


# ── Routes ────────────────────────────────────────────────────────────────────

@router.post("", response_model=NewSessionResponse, summary="Create a new design session")
async def create_session() -> NewSessionResponse:
    """
    Start a new design session. Returns a session_id the client should
    include in all subsequent /intake, /synthesize, and /export calls.
    """
    intent = DesignIntent()
    session_dir = SESSION_DIR_ROOT / intent.session_id
    session_dir.mkdir(parents=True, exist_ok=True)
    _SESSIONS[intent.session_id] = intent
    return NewSessionResponse(
        session_id=intent.session_id,
        message="Session created. Upload files or text via /intake/{session_id}.",
    )


@router.get("/{session_id}", response_model=SessionStatusResponse,
            summary="Get design intent status for a session")
async def get_session(session_id: str) -> SessionStatusResponse:
    intent = _get_or_404(session_id)
    from synthesis.design_intent import check_threshold
    threshold_met, _ = check_threshold(intent)
    return SessionStatusResponse(
        session_id=session_id,
        confidence_score=intent.confidence_score,
        ready_to_generate=intent.ready_to_generate,
        missing_info=intent.missing_info,
        synthesis_notes=intent.synthesis_notes,
        has_location=bool(intent.location_text or intent.site.location_description),
        has_program=bool(intent.program.num_bedrooms or intent.program.total_area_m2),
        uploaded_files=len(intent.uploaded_file_ids),
        design_intent=intent.to_dict(),
    )


@router.delete("/{session_id}", summary="Delete a session")
async def delete_session(session_id: str) -> dict[str, str]:
    if session_id not in _SESSIONS:
        raise HTTPException(status_code=404, detail="Session not found")
    _SESSIONS.pop(session_id)
    return {"status": "deleted", "session_id": session_id}


# ── Internal helpers (imported by other route modules) ────────────────────────

def get_session_intent(session_id: str) -> DesignIntent:
    """Get a DesignIntent by session_id, raising 404 if not found."""
    return _get_or_404(session_id)


def save_session_intent(session_id: str, intent: DesignIntent) -> None:
    """Persist an updated DesignIntent back to the store."""
    _SESSIONS[session_id] = intent


def session_dir(session_id: str) -> Path:
    """Return the file-upload directory for a session."""
    path = SESSION_DIR_ROOT / session_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def _get_or_404(session_id: str) -> DesignIntent:
    intent = _SESSIONS.get(session_id)
    if intent is None:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")
    return intent
