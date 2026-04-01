"""
HouseExpo dataset parser.

HouseExpo JSON format:
{
  "vertices": [[x, y], ...],
  "edges": [[v0, v1, door/wall/opening], ...],
  "rooms": [
    {
      "id": 0,
      "type": "bedroom",
      "vertices": [0, 1, 2, 3]   <- indices into vertices list
    },
    ...
  ]
}
All coordinates are in pixels (1 pixel ~ 2.5cm at 1:40 scale).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# HouseExpo room type IDs → our label strings
ROOM_TYPE_MAP: dict[int, str] = {
    1:  "living",
    2:  "master bedroom",
    3:  "kitchen",
    4:  "bathroom",
    5:  "dining",
    6:  "child bedroom",
    7:  "study",
    8:  "secondary bedroom",
    9:  "guest bathroom",
    10: "balcony",
    11: "entrance",
    12: "storage",
    13: "hallway",
    14: "laundry",
    15: "garage",
}

# String labels that also appear in some versions
ROOM_LABEL_MAP: dict[str, str] = {
    "livingroom": "living",
    "living room": "living",
    "bedroom": "bedroom",
    "master bedroom": "master bedroom",
    "kitchen": "kitchen",
    "bathroom": "bathroom",
    "dining room": "dining",
    "dining": "dining",
    "study": "study",
    "office": "study",
    "balcony": "balcony",
    "entrance": "hallway",
    "storage": "storage",
    "hallway": "hallway",
    "corridor": "hallway",
    "laundry": "laundry",
    "garage": "garage",
}

# 1 HouseExpo pixel ≈ 25mm (at standard 1:40 scale)
PIXEL_TO_MM = 25.0

# Edge type codes in HouseExpo
EDGE_WALL = 0
EDGE_DOOR = 1
EDGE_OPENING = 2
EDGE_WINDOW = 3


def _bbox_from_vertices(
    pts: list[tuple[float, float]],
) -> list[float]:
    """Return [x0, y0, x1, y1] in mm."""
    xs = [p[0] * PIXEL_TO_MM for p in pts]
    ys = [p[1] * PIXEL_TO_MM for p in pts]
    return [min(xs), min(ys), max(xs), max(ys)]


def _resolve_label(room: dict[str, Any]) -> str:
    """Extract a normalised room label from a HouseExpo room dict."""
    # Type may be int ID or string
    rtype = room.get("type", room.get("room_type", ""))
    if isinstance(rtype, int):
        return ROOM_TYPE_MAP.get(rtype, "room")
    if isinstance(rtype, str):
        lower = rtype.lower().strip()
        for key, label in ROOM_LABEL_MAP.items():
            if key in lower:
                return label
        return lower or "room"
    return "room"


def parse_houseexpo(path: str | Path) -> dict[str, Any] | None:
    """
    Parse a single HouseExpo JSON file into Terraformal training format.

    Returns None if the file is empty or malformed.
    """
    path = Path(path)
    try:
        with open(path) as f:
            data = json.load(f)
    except Exception:
        return None

    vertices_raw: list[list[float]] = data.get("vertices", [])
    edges_raw: list[list] = data.get("edges", [])
    rooms_raw: list[dict] = data.get("rooms", [])

    if not vertices_raw or not rooms_raw:
        return None

    # Build vertex lookup
    vertices: list[tuple[float, float]] = [(v[0], v[1]) for v in vertices_raw]

    # Index edges by vertex pair for quick door/window lookup
    door_vertex_pairs: set[frozenset] = set()
    window_vertex_pairs: set[frozenset] = set()
    for edge in edges_raw:
        if len(edge) < 3:
            continue
        v0, v1, etype = edge[0], edge[1], edge[2]
        pair = frozenset([v0, v1])
        if etype == EDGE_DOOR:
            door_vertex_pairs.add(pair)
        elif etype == EDGE_WINDOW:
            window_vertex_pairs.add(pair)

    rooms_out: list[dict[str, Any]] = []
    total_area_m2 = 0.0

    for room in rooms_raw:
        vertex_indices: list[int] = room.get("vertices", [])
        if len(vertex_indices) < 3:
            continue

        room_pts = [vertices[i] for i in vertex_indices if i < len(vertices)]
        if not room_pts:
            continue

        bbox = _bbox_from_vertices(room_pts)
        w_mm = bbox[2] - bbox[0]
        h_mm = bbox[3] - bbox[1]
        area_m2 = round((w_mm / 1000) * (h_mm / 1000), 2)
        total_area_m2 += area_m2

        label = _resolve_label(room)

        # Find doors and windows on this room's boundary
        elements: list[dict[str, Any]] = []
        for i in range(len(vertex_indices)):
            v0 = vertex_indices[i]
            v1 = vertex_indices[(i + 1) % len(vertex_indices)]
            pair = frozenset([v0, v1])

            if pair in door_vertex_pairs:
                pt0 = vertices[v0]
                pt1 = vertices[v1]
                ex0 = min(pt0[0], pt1[0]) * PIXEL_TO_MM
                ey0 = min(pt0[1], pt1[1]) * PIXEL_TO_MM
                ex1 = max(pt0[0], pt1[0]) * PIXEL_TO_MM
                ey1 = max(pt0[1], pt1[1]) * PIXEL_TO_MM
                elements.append({
                    "type": "door",
                    "bbox": [ex0, ey0, ex1, ey1],
                    "attr1": 0,
                    "attr2": 0,
                })
            elif pair in window_vertex_pairs:
                pt0 = vertices[v0]
                pt1 = vertices[v1]
                ex0 = min(pt0[0], pt1[0]) * PIXEL_TO_MM
                ey0 = min(pt0[1], pt1[1]) * PIXEL_TO_MM
                ex1 = max(pt0[0], pt1[0]) * PIXEL_TO_MM
                ey1 = max(pt0[1], pt1[1]) * PIXEL_TO_MM
                elements.append({
                    "type": "window",
                    "bbox": [ex0, ey0, ex1, ey1],
                    "attr1": 0,
                    "attr2": 0,
                })

        rooms_out.append({
            "label": label,
            "bbox": bbox,
            "area_m2": area_m2,
            "elements": elements,
        })

    if not rooms_out:
        return None

    return {
        "rooms": rooms_out,
        "metadata": {
            "source": str(path),
            "dataset": "houseexpo",
            "total_area_m2": round(total_area_m2, 2),
        },
    }


def convert_houseexpo_directory(
    input_dir: str | Path,
    output_dir: str | Path,
    limit: int | None = None,
) -> tuple[int, int]:
    """
    Convert all HouseExpo JSON files in a directory to Terraformal training format.

    Returns:
        (success_count, failure_count)
    """
    import json as _json
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(input_dir.glob("*.json"))
    if limit:
        files = files[:limit]

    ok, fail = 0, 0
    for path in files:
        result = parse_houseexpo(path)
        if result is None:
            fail += 1
            continue
        out_path = output_dir / path.name
        out_path.write_text(_json.dumps(result, indent=2))
        ok += 1

    return ok, fail
