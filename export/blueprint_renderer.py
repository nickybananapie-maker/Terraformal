"""
2D Blueprint renderer.
Generates a clean SVG floor plan from a ResolvedLayout.
Exports as SVG (scalable) and PNG (raster).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

SCALE = 40          # pixels per metre
MARGIN = 60         # px margin around drawing
WALL_COLOR = "#2c2c2c"
WALL_WIDTH = 3
ROOM_FILL_COLORS = {
    "bedroom":       "#EAF4FB",
    "master bedroom":"#D6EAF8",
    "bathroom":      "#EBF5FB",
    "kitchen":       "#FEF9E7",
    "living":        "#EAFAF1",
    "dining":        "#FDF2E9",
    "garage":        "#F2F3F4",
    "balcony":       "#E8F8F5",
    "hallway":       "#FDFEFE",
    "staircase":     "#F0F0F0",
    "storage":       "#FAFAFA",
    "default":       "#F7F9F9",
}
DOOR_COLOR  = "#8B4513"
WINDOW_COLOR = "#87CEEB"
TEXT_COLOR  = "#1a1a1a"


def _m_to_px(metres: float) -> float:
    return metres * SCALE


def _room_color(label: str) -> str:
    for key in ROOM_FILL_COLORS:
        if key in label.lower():
            return ROOM_FILL_COLORS[key]
    return ROOM_FILL_COLORS["default"]


def render_svg(layout: Any, title: str = "Floor Plan") -> str:
    """
    Render a ResolvedLayout to an SVG string.

    Args:
        layout: ResolvedLayout from generation.floor_plan.layout_builder
        title:  Title text to show on the drawing

    Returns:
        SVG markup as a string.
    """
    # Compute canvas size
    w_px = int(_m_to_px(layout.total_width_m)) + MARGIN * 2
    h_px = int(_m_to_px(layout.total_depth_m)) + MARGIN * 2 + 50  # +50 for title

    lines: list[str] = []
    lines.append(f'<svg xmlns="http://www.w3.org/2000/svg" '
                 f'width="{w_px}" height="{h_px}" '
                 f'viewBox="0 0 {w_px} {h_px}">')

    # Background
    lines.append(f'<rect width="{w_px}" height="{h_px}" fill="#ffffff"/>')

    # Title
    lines.append(f'<text x="{w_px//2}" y="30" '
                 f'font-family="Arial,sans-serif" font-size="18" '
                 f'font-weight="bold" text-anchor="middle" fill="{TEXT_COLOR}">'
                 f'{_escape(title)}</text>')

    # Scale bar
    scale_bar_m = 5
    scale_bar_px = _m_to_px(scale_bar_m)
    sb_x = w_px - MARGIN - scale_bar_px
    sb_y = h_px - 25
    lines.append(f'<line x1="{sb_x}" y1="{sb_y}" x2="{sb_x + scale_bar_px}" y2="{sb_y}" '
                 f'stroke="{WALL_COLOR}" stroke-width="2"/>')
    lines.append(f'<line x1="{sb_x}" y1="{sb_y-5}" x2="{sb_x}" y2="{sb_y+5}" '
                 f'stroke="{WALL_COLOR}" stroke-width="2"/>')
    lines.append(f'<line x1="{sb_x+scale_bar_px}" y1="{sb_y-5}" x2="{sb_x+scale_bar_px}" y2="{sb_y+5}" '
                 f'stroke="{WALL_COLOR}" stroke-width="2"/>')
    lines.append(f'<text x="{sb_x + scale_bar_px/2}" y="{sb_y - 8}" '
                 f'font-family="Arial,sans-serif" font-size="11" '
                 f'text-anchor="middle" fill="{TEXT_COLOR}">{scale_bar_m}m</text>')

    # North arrow
    na_x, na_y = MARGIN + 20, MARGIN + 20
    lines.append(f'<polygon points="{na_x},{na_y-15} {na_x-8},{na_y+10} {na_x+8},{na_y+10}" '
                 f'fill="{WALL_COLOR}"/>')
    lines.append(f'<text x="{na_x}" y="{na_y-18}" '
                 f'font-family="Arial,sans-serif" font-size="12" '
                 f'text-anchor="middle" fill="{TEXT_COLOR}">N</text>')

    # Draw rooms
    for room in layout.rooms:
        rx = int(MARGIN + _m_to_px(room.x))
        ry = int(MARGIN + 50 + _m_to_px(room.y))
        rw = int(_m_to_px(room.width))
        rh = int(_m_to_px(room.depth))
        fill = _room_color(room.label)

        lines.append(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" '
                     f'fill="{fill}" stroke="{WALL_COLOR}" stroke-width="{WALL_WIDTH}"/>')

        # Room label + area
        cx = rx + rw // 2
        cy = ry + rh // 2
        label = room.label.title()
        lines.append(f'<text x="{cx}" y="{cy - 6}" '
                     f'font-family="Arial,sans-serif" font-size="11" '
                     f'text-anchor="middle" fill="{TEXT_COLOR}">{_escape(label)}</text>')
        lines.append(f'<text x="{cx}" y="{cy + 10}" '
                     f'font-family="Arial,sans-serif" font-size="9" '
                     f'text-anchor="middle" fill="#666666">{room.area_m2:.1f} m²</text>')

    # Draw doors and windows
    for elem in layout.elements:
        ex = int(MARGIN + _m_to_px(elem.x))
        ey = int(MARGIN + 50 + _m_to_px(elem.y))
        ew = int(_m_to_px(elem.width))
        eh = int(_m_to_px(elem.height))

        if elem.element_type == "door":
            # Draw as a small filled rectangle
            lines.append(f'<rect x="{ex}" y="{ey}" width="{ew}" height="6" '
                         f'fill="{DOOR_COLOR}" stroke="{DOOR_COLOR}" stroke-width="1"/>')
            # Door swing arc
            lines.append(f'<path d="M{ex},{ey+3} Q{ex+ew},{ey+3} {ex+ew},{ey+3+ew}" '
                         f'fill="none" stroke="{DOOR_COLOR}" stroke-width="1" '
                         f'stroke-dasharray="4,2"/>')

        elif elem.element_type == "window":
            # Draw as a thin colored stripe on the wall
            lines.append(f'<rect x="{ex}" y="{ey}" width="{ew}" height="5" '
                         f'fill="{WINDOW_COLOR}" stroke="#4a9edd" stroke-width="1"/>')

    lines.append('</svg>')
    return "\n".join(lines)


def render_to_file(layout: Any, output_path: str | Path, title: str = "Floor Plan") -> Path:
    """Render and save as SVG file."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    svg = render_svg(layout, title)
    output_path.write_text(svg, encoding="utf-8")
    return output_path


def _escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
