"""
CubiCasa5K dataset parser.

CubiCasa5K provides SVG files with annotated floor plan elements.
Each SVG contains:
  - <g id="Rooms">     → room polygons with class labels
  - <g id="Walls">     → wall polylines
  - <g id="Doors">     → door arcs/paths
  - <g id="Windows">   → window rectangles

SVG coordinate units are pixels; viewBox gives the scale.
Standard CubiCasa scale: 1 pixel = 5mm (1:200 at 96dpi).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

# SVG namespace
SVG_NS = "http://www.w3.org/2000/svg"

# CubiCasa class → our label
ROOM_CLASS_MAP: dict[str, str] = {
    "bedroom":          "bedroom",
    "master bedroom":   "master bedroom",
    "bathroom":         "bathroom",
    "kitchen":          "kitchen",
    "living room":      "living",
    "dining room":      "dining",
    "corridor":         "hallway",
    "hallway":          "hallway",
    "garage":           "garage",
    "balcony":          "balcony",
    "laundry room":     "laundry",
    "storage":          "storage",
    "office":           "study",
    "study":            "study",
    "entrance hall":    "hallway",
    "staircase":        "staircase",
}

PIXEL_TO_MM = 5.0   # 1px = 5mm in CubiCasa standard


def _tag(name: str) -> str:
    return f"{{{SVG_NS}}}{name}"


def _parse_transform(transform_str: str) -> tuple[float, float]:
    """Extract tx, ty from a translate(tx, ty) transform string."""
    m = re.search(r"translate\(([^,]+),([^)]+)\)", transform_str or "")
    if m:
        return float(m.group(1)), float(m.group(2))
    return 0.0, 0.0


def _polygon_points(points_str: str, scale: float, tx: float, ty: float) -> list[tuple[float, float]]:
    """Parse SVG polygon/polyline points attribute to mm coordinates."""
    nums = re.findall(r"[-+]?\d*\.?\d+", points_str)
    pts = []
    for i in range(0, len(nums) - 1, 2):
        x = (float(nums[i]) + tx) * scale
        y = (float(nums[i + 1]) + ty) * scale
        pts.append((x, y))
    return pts


def _bbox(pts: list[tuple[float, float]]) -> list[float]:
    if not pts:
        return [0.0, 0.0, 0.0, 0.0]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return [min(xs), min(ys), max(xs), max(ys)]


def _rect_to_bbox(elem: ET.Element, scale: float, tx: float, ty: float) -> list[float]:
    x = (float(elem.get("x", 0)) + tx) * scale
    y = (float(elem.get("y", 0)) + ty) * scale
    w = float(elem.get("width", 0)) * scale
    h = float(elem.get("height", 0)) * scale
    return [x, y, x + w, y + h]


def _resolve_room_label(elem: ET.Element) -> str:
    cls = elem.get("class", "").lower().strip()
    for key, label in ROOM_CLASS_MAP.items():
        if key in cls:
            return label
    # Fall back to the class value itself
    return cls or "room"


def _find_group(root: ET.Element, group_id: str) -> ET.Element | None:
    for elem in root.iter(_tag("g")):
        if elem.get("id", "").lower() == group_id.lower():
            return elem
    return None


def parse_cubicasa_svg(path: str | Path) -> dict[str, Any] | None:
    """
    Parse a CubiCasa5K SVG file into Terraformal training format.

    Returns None if no room data can be extracted.
    """
    path = Path(path)
    try:
        tree = ET.parse(str(path))
        root = tree.getroot()
    except Exception:
        return None

    # Detect scale from viewBox
    viewbox = root.get("viewBox", "")
    scale = PIXEL_TO_MM
    if viewbox:
        parts = viewbox.split()
        if len(parts) == 4:
            vw = float(parts[2])
            width_attr = root.get("width", "").replace("px", "").strip()
            if width_attr:
                try:
                    # If SVG has explicit width in mm, compute scale
                    if "mm" in root.get("width", ""):
                        width_mm = float(width_attr.replace("mm", ""))
                        scale = width_mm / vw if vw else PIXEL_TO_MM
                except ValueError:
                    pass

    rooms_out: list[dict[str, Any]] = []
    door_bboxes: list[list[float]] = []
    window_bboxes: list[list[float]] = []

    # ── Parse doors ──────────────────────────────────────────────────────────
    doors_group = _find_group(root, "Doors")
    if doors_group is not None:
        for elem in doors_group.iter():
            tx, ty = _parse_transform(elem.get("transform", ""))
            if elem.tag == _tag("rect"):
                door_bboxes.append(_rect_to_bbox(elem, scale, tx, ty))
            elif elem.tag in (_tag("polygon"), _tag("polyline")):
                pts = _polygon_points(elem.get("points", ""), scale, tx, ty)
                if pts:
                    door_bboxes.append(_bbox(pts))

    # ── Parse windows ────────────────────────────────────────────────────────
    windows_group = _find_group(root, "Windows")
    if windows_group is not None:
        for elem in windows_group.iter():
            tx, ty = _parse_transform(elem.get("transform", ""))
            if elem.tag == _tag("rect"):
                window_bboxes.append(_rect_to_bbox(elem, scale, tx, ty))
            elif elem.tag in (_tag("polygon"), _tag("polyline")):
                pts = _polygon_points(elem.get("points", ""), scale, tx, ty)
                if pts:
                    window_bboxes.append(_bbox(pts))

    # ── Parse rooms ───────────────────────────────────────────────────────────
    rooms_group = _find_group(root, "Rooms")
    if rooms_group is None:
        # Some files use "Space" instead of "Rooms"
        rooms_group = _find_group(root, "Space")
    if rooms_group is None:
        return None

    for elem in rooms_group:
        if elem.tag not in (_tag("polygon"), _tag("polyline"), _tag("rect"), _tag("g")):
            continue

        tx, ty = _parse_transform(elem.get("transform", ""))
        label = _resolve_room_label(elem)

        if elem.tag in (_tag("polygon"), _tag("polyline")):
            pts = _polygon_points(elem.get("points", ""), scale, tx, ty)
        elif elem.tag == _tag("rect"):
            bbox = _rect_to_bbox(elem, scale, tx, ty)
            pts = [
                (bbox[0], bbox[1]), (bbox[2], bbox[1]),
                (bbox[2], bbox[3]), (bbox[0], bbox[3]),
            ]
        else:
            # Nested group — look for polygon children
            pts = []
            for child in elem.iter(_tag("polygon")):
                ctx, cty = _parse_transform(child.get("transform", ""))
                pts = _polygon_points(child.get("points", ""), scale, tx + ctx, ty + cty)
                label = _resolve_room_label(child) or label
                break

        if len(pts) < 3:
            continue

        room_bbox = _bbox(pts)
        w_m = (room_bbox[2] - room_bbox[0]) / 1000.0
        h_m = (room_bbox[3] - room_bbox[1]) / 1000.0
        area_m2 = round(w_m * h_m, 2)

        # Associate doors/windows that fall within this room's bbox
        elements = []
        for db in door_bboxes:
            if _bbox_inside(db, room_bbox):
                elements.append({"type": "door", "bbox": db, "attr1": 0, "attr2": 0})
        for wb in window_bboxes:
            if _bbox_inside(wb, room_bbox):
                elements.append({"type": "window", "bbox": wb, "attr1": 0, "attr2": 0})

        rooms_out.append({
            "label": label,
            "bbox": room_bbox,
            "area_m2": area_m2,
            "elements": elements,
        })

    if not rooms_out:
        return None

    total_area = sum(r["area_m2"] for r in rooms_out)
    return {
        "rooms": rooms_out,
        "metadata": {
            "source": str(path),
            "dataset": "cubicasa5k",
            "total_area_m2": round(total_area, 2),
        },
    }


def _bbox_inside(inner: list[float], outer: list[float], tolerance: float = 50.0) -> bool:
    """Check if inner bbox centre is within outer bbox (with tolerance in mm)."""
    cx = (inner[0] + inner[2]) / 2
    cy = (inner[1] + inner[3]) / 2
    return (
        outer[0] - tolerance <= cx <= outer[2] + tolerance and
        outer[1] - tolerance <= cy <= outer[3] + tolerance
    )


def convert_cubicasa_directory(
    input_dir: str | Path,
    output_dir: str | Path,
    limit: int | None = None,
) -> tuple[int, int]:
    """
    Convert all CubiCasa5K SVG files to Terraformal training format.

    Returns:
        (success_count, failure_count)
    """
    import json as _json
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(input_dir.rglob("*.svg"))
    if limit:
        files = files[:limit]

    ok, fail = 0, 0
    for path in files:
        result = parse_cubicasa_svg(path)
        if result is None:
            fail += 1
            continue
        # Use relative path as filename to avoid collisions
        rel_name = path.stem + ".json"
        out_path = output_dir / rel_name
        out_path.write_text(_json.dumps(result, indent=2))
        ok += 1

    return ok, fail
