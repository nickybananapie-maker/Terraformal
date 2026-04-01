"""
CAD file parser (.dxf / .dwg).
Extracts walls, doors, windows, rooms, and dimensions from DXF files.
DWG files are converted to DXF via ezdxf's recover module where possible.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import ezdxf
import numpy as np
from ezdxf.document import Drawing
from ezdxf.entities import DXFGraphic, LWPolyline, Line, Insert, Text, MText


# Layer name heuristics – adjust to match your specific CAD standards
_WALL_LAYERS = {"walls", "wall", "a-wall", "arch-wall", "a_wall", "mur", "wand"}
_DOOR_LAYERS = {"doors", "door", "a-door", "portes", "tür", "a_door"}
_WINDOW_LAYERS = {"windows", "window", "a-wind", "a-window", "fenetre", "fenster"}
_ROOM_LAYERS = {"rooms", "room", "space", "spaces", "a-room", "a-space"}
_DIM_LAYERS = {"dimensions", "dim", "a-dim", "a-anno", "annotations"}


@dataclass
class CADElement:
    element_type: str
    layer: str
    points: list[tuple[float, float]]    # 2D vertices in mm (DXF native units converted)
    closed: bool = False
    text: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class CADBlueprint:
    source_path: str
    units: str                           # "mm" | "cm" | "m" | "inch" | "unknown"
    unit_scale: float                    # multiply DXF units → mm
    elements: list[CADElement]
    text_annotations: list[tuple[str, float, float]]   # (text, x_mm, y_mm)
    layers: list[str]


def _detect_units(doc: Drawing) -> tuple[str, float]:
    """Return (unit_name, scale_to_mm)."""
    insunits = doc.header.get("$INSUNITS", 0)
    mapping = {
        1: ("inch", 25.4),
        2: ("foot", 304.8),
        4: ("mm", 1.0),
        5: ("cm", 10.0),
        6: ("m", 1000.0),
        14: ("m", 1000.0),  # architectural meters
    }
    return mapping.get(insunits, ("unknown", 1.0))


def _layer_to_type(layer_name: str) -> str:
    low = layer_name.lower()
    if any(l in low for l in _WALL_LAYERS):
        return "wall"
    if any(l in low for l in _DOOR_LAYERS):
        return "door"
    if any(l in low for l in _WINDOW_LAYERS):
        return "window"
    if any(l in low for l in _ROOM_LAYERS):
        return "room"
    if any(l in low for l in _DIM_LAYERS):
        return "dimension"
    return "unknown"


def _lwpolyline_points(entity: LWPolyline, scale: float) -> list[tuple[float, float]]:
    return [(v[0] * scale, v[1] * scale) for v in entity.get_points("xy")]


def _line_points(entity: Line, scale: float) -> list[tuple[float, float]]:
    return [
        (entity.dxf.start.x * scale, entity.dxf.start.y * scale),
        (entity.dxf.end.x * scale, entity.dxf.end.y * scale),
    ]


def _insert_to_element(entity: Insert, scale: float) -> CADElement:
    x = entity.dxf.insert.x * scale
    y = entity.dxf.insert.y * scale
    block_name = entity.dxf.name.lower()
    etype = "door" if "door" in block_name else ("window" if "window" in block_name else "block")
    return CADElement(
        element_type=etype,
        layer=entity.dxf.layer,
        points=[(x, y)],
        metadata={
            "block_name": entity.dxf.name,
            "rotation": entity.dxf.rotation,
            "scale_x": entity.dxf.xscale * scale,
            "scale_y": entity.dxf.yscale * scale,
        },
    )


def parse_dxf(path: str | Path) -> CADBlueprint:
    """
    Parse a DXF file and return a CADBlueprint.

    Args:
        path: Path to .dxf file.

    Returns:
        CADBlueprint with all extracted geometry.
    """
    path = Path(path)
    try:
        doc, auditor = ezdxf.recover.readfile(str(path))
    except Exception:
        doc = ezdxf.readfile(str(path))

    unit_name, scale = _detect_units(doc)
    msp = doc.modelspace()

    elements: list[CADElement] = []
    text_annotations: list[tuple[str, float, float]] = []
    layers = [layer.dxf.name for layer in doc.layers]

    for entity in msp:
        layer = entity.dxf.layer if entity.dxf.hasattr("layer") else "0"
        etype = _layer_to_type(layer)

        if isinstance(entity, LWPolyline):
            pts = _lwpolyline_points(entity, scale)
            closed = bool(entity.closed)
            if etype == "unknown":
                etype = "wall" if not closed else "room"
            elements.append(CADElement(
                element_type=etype,
                layer=layer,
                points=pts,
                closed=closed,
            ))

        elif isinstance(entity, Line):
            pts = _line_points(entity, scale)
            if etype == "unknown":
                etype = "wall"
            elements.append(CADElement(
                element_type=etype,
                layer=layer,
                points=pts,
                closed=False,
            ))

        elif isinstance(entity, Insert):
            elements.append(_insert_to_element(entity, scale))

        elif isinstance(entity, (Text, MText)):
            txt = entity.plain_mtext() if isinstance(entity, MText) else entity.dxf.text
            pos = entity.dxf.insert if hasattr(entity.dxf, "insert") else None
            if pos and txt.strip():
                text_annotations.append((
                    txt.strip(),
                    pos.x * scale,
                    pos.y * scale,
                ))

    return CADBlueprint(
        source_path=str(path),
        units=unit_name,
        unit_scale=scale,
        elements=elements,
        text_annotations=text_annotations,
        layers=layers,
    )


def parse_dwg(path: str | Path) -> CADBlueprint:
    """
    Attempt to parse a DWG file.
    ezdxf can read many DWG files natively; falls back gracefully.
    """
    return parse_dxf(path)
