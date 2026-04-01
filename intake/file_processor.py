"""
File processor — routes uploaded files to the correct analyzer.

Accepts any file the user might upload:
  - Images (.jpg, .png, .webp, .gif)  → vision analyzer
  - PDFs                               → PDF parser (existing) or vision if scan
  - CAD files (.dxf, .dwg)            → CAD parser (existing)
  - 3D models (.obj, .glb, .fbx)      → 3D parser (existing)

Also classifies images by role (lot_photo / reference_photo / sketch)
based on filename hints and EXIF metadata where available.
"""

from __future__ import annotations

import os
import shutil
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ProcessedFile:
    file_id: str                    # internal session file ID
    original_name: str
    stored_path: Path
    file_category: str              # "image" | "pdf" | "cad" | "3d"
    image_type: str | None          # "lot_photo"|"reference_photo"|"sketch"|None
    claude_file_id: str | None = None   # Files API ID after upload
    metadata: dict[str, Any] = field(default_factory=dict)


# ──────────────────────────────────────────────────────────────────────────────
# Extension maps
# ──────────────────────────────────────────────────────────────────────────────

IMAGE_EXTS   = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".heic", ".heif"}
PDF_EXTS     = {".pdf"}
CAD_EXTS     = {".dxf", ".dwg"}
MODEL3D_EXTS = {".obj", ".glb", ".gltf", ".fbx", ".stl", ".ply"}

# Filename hint keywords → image role
_LOT_KEYWORDS   = {"lot", "site", "land", "plot", "terrain", "property",
                   "parcela", "terreno", "grundst", "finca"}
_REF_KEYWORDS   = {"ref", "reference", "inspo", "inspiration", "like",
                   "style", "example", "similar", "want", "goal"}
_SKETCH_KEYWORDS = {"sketch", "draft", "plan", "draw", "bluepr", "croquis",
                    "skizze", "esquema", "rough"}


def _classify_image_type(filename: str) -> str:
    """Guess the role of an image from its filename."""
    lower = filename.lower()
    if any(kw in lower for kw in _LOT_KEYWORDS):
        return "lot_photo"
    if any(kw in lower for kw in _SKETCH_KEYWORDS):
        return "sketch"
    if any(kw in lower for kw in _REF_KEYWORDS):
        return "reference_photo"
    return "unknown"


def _get_category(suffix: str) -> str:
    s = suffix.lower()
    if s in IMAGE_EXTS:
        return "image"
    if s in PDF_EXTS:
        return "pdf"
    if s in CAD_EXTS:
        return "cad"
    if s in MODEL3D_EXTS:
        return "3d"
    return "unknown"


# ──────────────────────────────────────────────────────────────────────────────
# Processor
# ──────────────────────────────────────────────────────────────────────────────

class FileProcessor:
    """
    Receives raw uploaded bytes + metadata, saves to session directory,
    and returns a ProcessedFile ready for analysis.
    """

    def __init__(self, session_dir: str | Path) -> None:
        self.session_dir = Path(session_dir)
        self.session_dir.mkdir(parents=True, exist_ok=True)

    def process(
        self,
        filename: str,
        data: bytes,
        declared_type: str | None = None,
    ) -> ProcessedFile:
        """
        Save an uploaded file and classify it.

        Args:
            filename:      Original filename from upload.
            data:          Raw file bytes.
            declared_type: Optional user-declared image role
                           ("lot_photo"|"reference_photo"|"sketch").
        """
        suffix = Path(filename).suffix.lower()
        category = _get_category(suffix)
        file_id = str(uuid.uuid4())
        stored_path = self.session_dir / f"{file_id}{suffix}"
        stored_path.write_bytes(data)

        image_type: str | None = None
        if category == "image":
            image_type = declared_type or _classify_image_type(filename)

        return ProcessedFile(
            file_id=file_id,
            original_name=filename,
            stored_path=stored_path,
            file_category=category,
            image_type=image_type,
        )

    def process_from_path(
        self,
        src: str | Path,
        declared_type: str | None = None,
    ) -> ProcessedFile:
        """Process an already-saved file (used by background tasks)."""
        src = Path(src)
        return self.process(src.name, src.read_bytes(), declared_type)
