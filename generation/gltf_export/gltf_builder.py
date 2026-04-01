"""
GLTF 3D model builder.
Converts a ResolvedLayout into a binary GLTF (.glb) file using trimesh and pygltflib.

Each architectural element (wall, floor, ceiling, door, window) becomes a
named mesh node in the GLTF scene.  Materials are assigned by element type.
"""

from __future__ import annotations

import io
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from trimesh.exchange.gltf import export_glb

from generation.floor_plan.layout_builder import ResolvedLayout, ResolvedElement, ResolvedRoom


# ──────────────────────────────────────────────────────────────────────────────
# Material palette (RGBA 0-1 floats)
# ──────────────────────────────────────────────────────────────────────────────

MATERIAL_COLORS: dict[str, tuple[float, float, float, float]] = {
    "wall":    (0.92, 0.90, 0.87, 1.0),
    "floor":   (0.76, 0.70, 0.60, 1.0),
    "ceiling": (0.98, 0.98, 0.97, 1.0),
    "door":    (0.55, 0.40, 0.25, 1.0),
    "window":  (0.60, 0.80, 0.95, 0.4),
    "stair":   (0.70, 0.65, 0.60, 1.0),
    "default": (0.80, 0.80, 0.80, 1.0),
}


def _make_material(element_type: str) -> trimesh.visual.material.PBRMaterial:
    rgba = MATERIAL_COLORS.get(element_type, MATERIAL_COLORS["default"])
    color = np.array([int(c * 255) for c in rgba], dtype=np.uint8)
    return trimesh.visual.material.PBRMaterial(
        baseColorFactor=rgba,
        metallicFactor=0.0,
        roughnessFactor=0.8,
        name=f"mat_{element_type}",
    )


# ──────────────────────────────────────────────────────────────────────────────
# Mesh primitives
# ──────────────────────────────────────────────────────────────────────────────

def _box_mesh(
    x: float, y: float, z: float,
    width: float, height: float, depth: float,
    rotation_deg: float = 0.0,
    material: trimesh.visual.material.PBRMaterial | None = None,
) -> trimesh.Trimesh:
    """Create a box mesh at position (x, y, z) with given dimensions."""
    box = trimesh.creation.box(extents=[width, depth, height])

    # Translate to position (centred on bottom face)
    cx = x + width / 2
    cy = y + depth / 2
    cz = z + height / 2
    transform = trimesh.transformations.translation_matrix([cx, cy, cz])

    if rotation_deg != 0.0:
        rot = trimesh.transformations.rotation_matrix(
            np.radians(rotation_deg), [0, 0, 1], [cx, cy, cz]
        )
        transform = rot @ transform

    box.apply_transform(transform)

    if material is not None:
        box.visual = trimesh.visual.TextureVisuals(material=material)

    return box


def _floor_mesh(room: ResolvedRoom, thickness: float = 0.15) -> trimesh.Trimesh:
    return _box_mesh(
        room.x, room.y, -thickness,
        room.width, thickness, room.depth,
        material=_make_material("floor"),
    )


def _ceiling_mesh(room: ResolvedRoom, ceiling_h: float, thickness: float = 0.15) -> trimesh.Trimesh:
    return _box_mesh(
        room.x, room.y, ceiling_h,
        room.width, thickness, room.depth,
        material=_make_material("ceiling"),
    )


def _element_mesh(elem: ResolvedElement) -> trimesh.Trimesh:
    mat = _make_material(elem.element_type)
    return _box_mesh(
        elem.x, elem.y, elem.z,
        elem.width, elem.height, elem.depth,
        rotation_deg=elem.rotation_deg,
        material=mat,
    )


# ──────────────────────────────────────────────────────────────────────────────
# Main builder
# ──────────────────────────────────────────────────────────────────────────────

def build_gltf(layout: ResolvedLayout) -> bytes:
    """
    Convert a ResolvedLayout into a binary GLB file (GLTF 2.0).

    Returns:
        Raw bytes of the .glb file.
    """
    meshes: list[trimesh.Trimesh] = []

    for room in layout.rooms:
        meshes.append(_floor_mesh(room))
        meshes.append(_ceiling_mesh(room, layout.ceiling_height_m))

    for elem in layout.elements:
        meshes.append(_element_mesh(elem))

    # Merge into a scene
    scene = trimesh.Scene()
    for i, mesh in enumerate(meshes):
        scene.add_geometry(mesh, node_name=f"element_{i:04d}")

    glb_bytes: bytes = export_glb(scene)
    return glb_bytes


def save_gltf(layout: ResolvedLayout, output_path: str | Path) -> Path:
    """
    Build and save a GLB file.

    Args:
        layout:      Resolved layout from the layout builder.
        output_path: Destination path (should end in .glb).

    Returns:
        Resolved Path to the saved file.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data = build_gltf(layout)
    output_path.write_bytes(data)
    return output_path


def layout_to_gltf_base64(layout: ResolvedLayout) -> str:
    """Return the GLB as a base64-encoded string (for API transport)."""
    import base64
    data = build_gltf(layout)
    return base64.b64encode(data).decode("utf-8")
