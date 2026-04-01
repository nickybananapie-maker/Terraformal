"""
PDF blueprint parser.
Extracts floor plan geometry, room labels, dimensions, and annotations
from PDF architectural drawings using PyMuPDF.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF
import numpy as np


@dataclass
class ParsedRoom:
    label: str
    polygon: list[tuple[float, float]]   # (x, y) vertices in mm
    area_m2: float = 0.0
    annotations: list[str] = field(default_factory=list)


@dataclass
class ParsedElement:
    element_type: str   # "door" | "window" | "wall" | "staircase"
    bbox: tuple[float, float, float, float]  # (x0, y0, x1, y1) in mm
    rotation_deg: float = 0.0
    width_mm: float = 0.0
    height_mm: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ParsedBlueprint:
    source_path: str
    page_index: int
    scale_factor: float          # pixels -> mm
    rooms: list[ParsedRoom]
    elements: list[ParsedElement]
    total_area_m2: float = 0.0
    raw_dimensions: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


# Regex patterns for dimension strings like "3.5m", "350cm", "12'-6\""
_DIM_PATTERNS = [
    (re.compile(r"(\d+\.?\d*)\s*m(?!m)"), "m"),
    (re.compile(r"(\d+\.?\d*)\s*cm"), "cm"),
    (re.compile(r"(\d+\.?\d*)\s*mm"), "mm"),
    (re.compile(r"""(\d+)['′]\s*(\d+)[\"″]"""), "ft_in"),
]

_ROOM_LABELS = {
    "bedroom", "living", "kitchen", "bathroom", "toilet", "wc",
    "dining", "garage", "laundry", "utility", "hall", "corridor",
    "study", "office", "balcony", "terrace", "storage", "pantry",
    "master", "en suite", "ensuite", "family", "lounge",
}


def _dim_to_mm(match: re.Match, unit: str) -> float:
    """Convert a regex match to millimetres."""
    if unit == "m":
        return float(match.group(1)) * 1000.0
    if unit == "cm":
        return float(match.group(1)) * 10.0
    if unit == "mm":
        return float(match.group(1))
    if unit == "ft_in":
        feet = int(match.group(1))
        inches = int(match.group(2))
        return (feet * 12 + inches) * 25.4
    return 0.0


def _extract_dimensions(text: str) -> dict[str, float]:
    """Pull all dimensional values from a text string."""
    dims: dict[str, float] = {}
    for pattern, unit in _DIM_PATTERNS:
        for i, m in enumerate(pattern.finditer(text)):
            key = f"{unit}_{i}"
            dims[key] = _dim_to_mm(m, unit)
    return dims


def _is_room_label(text: str) -> bool:
    lower = text.lower().strip()
    return any(label in lower for label in _ROOM_LABELS)


def _estimate_scale(page: fitz.Page) -> float:
    """
    Attempt to estimate the drawing scale by looking for explicit scale
    annotations like '1:100' or 'Scale 1/50'.  Falls back to 1px = 1mm.
    """
    text = page.get_text("text")
    scale_match = re.search(r"1\s*[:/]\s*(\d+)", text)
    if scale_match:
        ratio = int(scale_match.group(1))
        # 1 pt in PDF = 0.353 mm; at scale 1:ratio, 1pt represents ratio*0.353mm
        return ratio * 0.353
    # Default: assume A1 sheet at 1:100, rough approximation
    return 35.3


def _paths_to_polygons(page: fitz.Page, scale: float) -> list[list[tuple[float, float]]]:
    """Extract closed vector paths as coordinate polygons (in mm)."""
    polygons: list[list[tuple[float, float]]] = []
    paths = page.get_drawings()
    for path in paths:
        if not path.get("closePath"):
            continue
        pts = []
        for item in path.get("items", []):
            if item[0] == "l":   # line segment endpoint
                pts.append((item[1].x * scale, item[1].y * scale))
            elif item[0] == "m":  # move-to
                pts.append((item[1].x * scale, item[1].y * scale))
        if len(pts) >= 3:
            polygons.append(pts)
    return polygons


def _polygon_area(pts: list[tuple[float, float]]) -> float:
    """Shoelace formula → area in mm²."""
    n = len(pts)
    area = 0.0
    for i in range(n):
        j = (i + 1) % n
        area += pts[i][0] * pts[j][1]
        area -= pts[j][0] * pts[i][1]
    return abs(area) / 2.0


def parse_pdf(path: str | Path, pages: list[int] | None = None) -> list[ParsedBlueprint]:
    """
    Parse a PDF blueprint file.

    Args:
        path: Path to the PDF file.
        pages: List of 0-based page indices to parse. None means all pages.

    Returns:
        A list of ParsedBlueprint objects, one per parsed page.
    """
    path = Path(path)
    doc = fitz.open(str(path))
    results: list[ParsedBlueprint] = []
    target_pages = pages if pages is not None else list(range(len(doc)))

    for page_idx in target_pages:
        page: fitz.Page = doc[page_idx]
        scale = _estimate_scale(page)
        polygons = _paths_to_polygons(page, scale)

        # Extract text blocks for room labels and annotations
        blocks = page.get_text("blocks")  # [(x0,y0,x1,y1,text,block_no,block_type)]
        rooms: list[ParsedRoom] = []
        notes: list[str] = []
        all_dims: dict[str, float] = {}

        for block in blocks:
            text: str = block[4].strip()
            if not text:
                continue
            dims = _extract_dimensions(text)
            all_dims.update(dims)
            if _is_room_label(text):
                # Associate the nearest polygon
                bx = (block[0] + block[2]) / 2 * scale
                by = (block[1] + block[3]) / 2 * scale
                best_poly = _nearest_polygon(polygons, bx, by)
                area_mm2 = _polygon_area(best_poly) if best_poly else 0.0
                rooms.append(ParsedRoom(
                    label=text.splitlines()[0].strip(),
                    polygon=best_poly or [],
                    area_m2=round(area_mm2 / 1e6, 2),
                    annotations=text.splitlines()[1:],
                ))
            else:
                notes.append(text)

        # Everything that wasn't matched to a room is a generic element
        elements: list[ParsedElement] = []
        for poly in polygons:
            xs = [p[0] for p in poly]
            ys = [p[1] for p in poly]
            bbox = (min(xs), min(ys), max(xs), max(ys))
            w = bbox[2] - bbox[0]
            h = bbox[3] - bbox[1]
            etype = _classify_element(w, h)
            elements.append(ParsedElement(
                element_type=etype,
                bbox=bbox,
                width_mm=w,
                height_mm=h,
            ))

        total_area = sum(r.area_m2 for r in rooms)
        results.append(ParsedBlueprint(
            source_path=str(path),
            page_index=page_idx,
            scale_factor=scale,
            rooms=rooms,
            elements=elements,
            total_area_m2=total_area,
            raw_dimensions=all_dims,
            notes=notes,
        ))

    doc.close()
    return results


def _nearest_polygon(
    polygons: list[list[tuple[float, float]]],
    x: float,
    y: float,
) -> list[tuple[float, float]] | None:
    """Return the polygon whose centroid is closest to (x, y)."""
    if not polygons:
        return None
    best = None
    best_dist = float("inf")
    for poly in polygons:
        cx = sum(p[0] for p in poly) / len(poly)
        cy = sum(p[1] for p in poly) / len(poly)
        dist = (cx - x) ** 2 + (cy - y) ** 2
        if dist < best_dist:
            best_dist = dist
            best = poly
    return best


def _classify_element(width_mm: float, height_mm: float) -> str:
    """Heuristic element classification based on bounding-box aspect ratio and size."""
    aspect = max(width_mm, height_mm) / (min(width_mm, height_mm) + 1e-6)
    short = min(width_mm, height_mm)
    long_ = max(width_mm, height_mm)

    if short < 150 and long_ < 1200 and aspect > 3:
        return "window"
    if short < 200 and long_ < 1000 and aspect > 2:
        return "door"
    if short < 300 and aspect > 5:
        return "wall"
    return "room"
