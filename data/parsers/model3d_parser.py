"""
3D model parser for training data.
Supports OBJ, FBX, GLTF/GLB, STL, PLY, and other trimesh-supported formats.
Extracts mesh geometry, materials, and semantic labels for training.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import trimesh


@dataclass
class MeshObject:
    name: str
    vertices: np.ndarray       # (N, 3) float32
    faces: np.ndarray          # (M, 3) int32
    bounds: tuple[np.ndarray, np.ndarray]   # (min_xyz, max_xyz)
    volume_m3: float
    surface_area_m2: float
    material_name: str = ""
    semantic_label: str = "unknown"   # wall, floor, ceiling, door, window, furniture
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Parsed3DModel:
    source_path: str
    format: str
    objects: list[MeshObject]
    overall_bounds: tuple[np.ndarray, np.ndarray]
    total_volume_m3: float
    semantic_summary: dict[str, int]   # {label: count}


_SEMANTIC_KEYWORDS: dict[str, list[str]] = {
    "wall": ["wall", "mur", "wand", "paroi"],
    "floor": ["floor", "sol", "boden", "slab", "ground"],
    "ceiling": ["ceiling", "plafond", "decke", "roof"],
    "door": ["door", "porte", "tür", "porta"],
    "window": ["window", "fenetre", "fenster", "finestra", "glazing"],
    "stair": ["stair", "escalier", "treppe", "step"],
    "column": ["column", "pillar", "colonne", "säule"],
    "beam": ["beam", "poutre", "träger"],
    "furniture": ["furniture", "chair", "table", "bed", "sofa", "cabinet", "shelf"],
    "kitchen": ["kitchen", "cuisine", "küche", "counter", "sink", "island"],
    "bathroom": ["bath", "toilet", "shower", "wc", "tub", "vanity"],
}


def _infer_semantic_label(name: str) -> str:
    lower = name.lower()
    for label, keywords in _SEMANTIC_KEYWORDS.items():
        if any(kw in lower for kw in keywords):
            return label
    return "unknown"


def _process_mesh(mesh: trimesh.Trimesh, name: str) -> MeshObject:
    # Convert to meters if bounds suggest mm or cm units
    scale = 1.0
    extents = mesh.extents
    max_extent = float(np.max(extents))
    if max_extent > 1000:      # likely in mm
        scale = 0.001
    elif max_extent > 100:     # likely in cm
        scale = 0.01

    if scale != 1.0:
        mesh = mesh.copy()
        mesh.apply_scale(scale)

    verts = np.array(mesh.vertices, dtype=np.float32)
    faces = np.array(mesh.faces, dtype=np.int32)
    bounds = (mesh.bounds[0], mesh.bounds[1])

    volume = float(mesh.volume) if mesh.is_watertight else 0.0
    area = float(mesh.area)

    mat_name = ""
    if hasattr(mesh, "visual") and hasattr(mesh.visual, "material"):
        mat = mesh.visual.material
        mat_name = getattr(mat, "name", "") or ""

    return MeshObject(
        name=name,
        vertices=verts,
        faces=faces,
        bounds=bounds,
        volume_m3=volume,
        surface_area_m2=area,
        material_name=mat_name,
        semantic_label=_infer_semantic_label(name),
    )


def parse_3d_model(path: str | Path) -> Parsed3DModel:
    """
    Load and parse a 3D model file.

    Supports: .obj, .glb, .gltf, .fbx, .stl, .ply, .off, .3mf, .dae

    Args:
        path: Path to the 3D model file.

    Returns:
        Parsed3DModel with all meshes and semantic labels.
    """
    path = Path(path)
    scene_or_mesh = trimesh.load(str(path), force="scene")

    objects: list[MeshObject] = []

    if isinstance(scene_or_mesh, trimesh.Scene):
        for name, geom in scene_or_mesh.geometry.items():
            if isinstance(geom, trimesh.Trimesh) and len(geom.faces) > 0:
                objects.append(_process_mesh(geom, name))
    elif isinstance(scene_or_mesh, trimesh.Trimesh):
        objects.append(_process_mesh(scene_or_mesh, path.stem))

    if not objects:
        raise ValueError(f"No usable mesh geometry found in {path}")

    all_mins = np.stack([o.bounds[0] for o in objects])
    all_maxs = np.stack([o.bounds[1] for o in objects])
    overall_bounds = (all_mins.min(axis=0), all_maxs.max(axis=0))
    total_volume = sum(o.volume_m3 for o in objects)

    summary: dict[str, int] = {}
    for o in objects:
        summary[o.semantic_label] = summary.get(o.semantic_label, 0) + 1

    return Parsed3DModel(
        source_path=str(path),
        format=path.suffix.lstrip(".").lower(),
        objects=objects,
        overall_bounds=overall_bounds,
        total_volume_m3=total_volume,
        semantic_summary=summary,
    )
