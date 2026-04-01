"""
Layout builder.
Takes a decoded floor plan dict and resolves room positions, wall geometry,
and element placements into a fully specified 3D-ready layout.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np


DEFAULT_CEILING_HEIGHT_M = 2.7
DEFAULT_WALL_THICKNESS_M = 0.2
DEFAULT_DOOR_WIDTH_M = 0.9
DEFAULT_DOOR_HEIGHT_M = 2.1
DEFAULT_WINDOW_WIDTH_M = 1.2
DEFAULT_WINDOW_HEIGHT_M = 1.2
DEFAULT_WINDOW_SILL_M = 0.9


@dataclass
class ResolvedRoom:
    label: str
    x: float        # metres from origin
    y: float
    width: float    # metres
    depth: float
    floor: int = 0
    area_m2: float = 0.0


@dataclass
class ResolvedElement:
    element_type: str      # wall | door | window | stair
    x: float
    y: float
    z: float               # height from floor
    width: float
    height: float
    depth: float
    rotation_deg: float = 0.0
    wall_normal: tuple[float, float] = (1.0, 0.0)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ResolvedLayout:
    rooms: list[ResolvedRoom]
    elements: list[ResolvedElement]
    total_width_m: float
    total_depth_m: float
    num_floors: int
    ceiling_height_m: float


def resolve_layout(
    plan: dict[str, Any],
    ceiling_height_m: float = DEFAULT_CEILING_HEIGHT_M,
) -> ResolvedLayout:
    """
    Convert a raw decoded floor plan dict into a spatially resolved layout.

    This does simple grid-based room packing when bbox values are [0,0,0,0]
    (i.e. model output that hasn't been spatially constrained) and uses
    the explicit bbox values when they're non-zero.
    """
    rooms_data = plan.get("rooms", [])
    meta = plan.get("metadata", {})
    target_area = meta.get("total_area_m2", 100.0)
    num_floors = meta.get("floors", 1)

    resolved_rooms: list[ResolvedRoom] = []
    resolved_elements: list[ResolvedElement] = []

    # Estimate approx dimensions from target area (square-ish layout)
    total_side = math.sqrt(target_area / num_floors)

    # Assign room sizes proportionally
    room_sizes = _estimate_room_sizes(rooms_data, target_area / num_floors)

    cursor_x = 0.0
    cursor_y = 0.0
    row_height = 0.0
    max_width = total_side * 1.2

    for i, room_data in enumerate(rooms_data):
        label = room_data.get("label", "room")
        bbox = room_data.get("bbox", [0, 0, 0, 0])
        w, d = room_sizes[i]

        if bbox[2] > bbox[0] and bbox[3] > bbox[1]:
            # Use tokenizer-provided coords (convert mm → m)
            rx = bbox[0] / 1000.0
            ry = bbox[1] / 1000.0
            rw = (bbox[2] - bbox[0]) / 1000.0
            rd = (bbox[3] - bbox[1]) / 1000.0
        else:
            # Pack into grid
            if cursor_x + w > max_width:
                cursor_x = 0.0
                cursor_y += row_height
                row_height = 0.0
            rx, ry, rw, rd = cursor_x, cursor_y, w, d
            cursor_x += w
            row_height = max(row_height, d)

        rr = ResolvedRoom(
            label=label,
            x=rx, y=ry,
            width=rw, depth=rd,
            area_m2=round(rw * rd, 2),
        )
        resolved_rooms.append(rr)

        # Add surrounding walls for this room
        resolved_elements.extend(_room_walls(rr, ceiling_height_m))

        # Add doors/windows from room elements
        for elem in room_data.get("elements", []):
            re = _resolve_element(elem, rr, ceiling_height_m)
            if re is not None:
                resolved_elements.append(re)

    total_width = max((r.x + r.width for r in resolved_rooms), default=total_side)
    total_depth = max((r.y + r.depth for r in resolved_rooms), default=total_side)

    return ResolvedLayout(
        rooms=resolved_rooms,
        elements=resolved_elements,
        total_width_m=total_width,
        total_depth_m=total_depth,
        num_floors=num_floors,
        ceiling_height_m=ceiling_height_m,
    )


def _estimate_room_sizes(
    rooms_data: list[dict],
    floor_area: float,
) -> list[tuple[float, float]]:
    """Assign width/depth to each room based on typical ratios."""
    type_ratios: dict[str, float] = {
        "bedroom": 0.15, "master": 0.18, "bathroom": 0.06, "kitchen": 0.10,
        "living": 0.22, "dining": 0.12, "garage": 0.14, "balcony": 0.05,
        "hallway": 0.04, "corridor": 0.03, "storage": 0.04,
    }
    labels = [r.get("label", "room").lower() for r in rooms_data]
    n = len(labels) or 1
    default_ratio = 1.0 / n

    raw_ratios = []
    for label in labels:
        ratio = default_ratio
        for key, r in type_ratios.items():
            if key in label:
                ratio = r
                break
        raw_ratios.append(ratio)

    total = sum(raw_ratios) or 1.0
    sizes = []
    for ratio in raw_ratios:
        area = (ratio / total) * floor_area
        side = math.sqrt(area)
        # Slight aspect ratio variation
        w = side * 1.1
        d = area / w
        sizes.append((round(w, 2), round(d, 2)))
    return sizes


def _room_walls(room: ResolvedRoom, ceiling_h: float) -> list[ResolvedElement]:
    """Generate 4 wall elements surrounding a room."""
    t = DEFAULT_WALL_THICKNESS_M
    h = ceiling_h
    x, y, w, d = room.x, room.y, room.width, room.depth
    return [
        # South wall
        ResolvedElement("wall", x, y, 0, w, h, t, 0.0, (0.0, -1.0)),
        # North wall
        ResolvedElement("wall", x, y + d, 0, w, h, t, 0.0, (0.0, 1.0)),
        # West wall
        ResolvedElement("wall", x, y, 0, t, h, d, 90.0, (-1.0, 0.0)),
        # East wall
        ResolvedElement("wall", x + w, y, 0, t, h, d, 90.0, (1.0, 0.0)),
    ]


def _resolve_element(
    elem: dict[str, Any],
    room: ResolvedRoom,
    ceiling_h: float,
) -> ResolvedElement | None:
    etype = elem.get("type", "").lower()
    bbox = elem.get("bbox", [0, 0, 0, 0])

    if etype == "door":
        w = DEFAULT_DOOR_WIDTH_M
        h = DEFAULT_DOOR_HEIGHT_M
        # Place on south wall of room by default
        x = room.x + room.width / 2 - w / 2
        y = room.y
        return ResolvedElement("door", x, y, 0.0, w, h, DEFAULT_WALL_THICKNESS_M,
                               rotation_deg=0.0)

    elif etype == "window":
        w = DEFAULT_WINDOW_WIDTH_M
        h = DEFAULT_WINDOW_HEIGHT_M
        x = room.x + room.width / 2 - w / 2
        y = room.y
        z = DEFAULT_WINDOW_SILL_M
        return ResolvedElement("window", x, y, z, w, h, 0.05, rotation_deg=0.0)

    return None
