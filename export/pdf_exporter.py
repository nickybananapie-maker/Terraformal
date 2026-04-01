"""
PDF exporter.
Generates a design brief PDF from a DesignIntent + cost estimate.
Uses reportlab (pure Python, no system dependencies).
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def export_pdf(
    design_intent: Any,          # DesignIntent
    cost_estimate: Any | None,   # CostEstimate or None
    floor_plan_svg: str | None,  # SVG string for the floor plan diagram
    output_path: str | Path,
) -> Path:
    """
    Generate a design brief PDF.

    Args:
        design_intent:   DesignIntent dataclass
        cost_estimate:   CostEstimate from cost_engine.pricing.estimator
        floor_plan_svg:  SVG string of the 2D blueprint (embedded as image if possible)
        output_path:     Where to write the PDF

    Returns:
        Path to the written PDF file.
    """
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.lib import colors
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
        HRFlowable, KeepTogether,
    )
    from reportlab.lib.enums import TA_LEFT, TA_CENTER

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        leftMargin=2*cm, rightMargin=2*cm,
        topMargin=2*cm, bottomMargin=2*cm,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("TTitle", parent=styles["Title"],
                                  fontSize=22, spaceAfter=6, textColor=colors.HexColor("#1a1a2e"))
    h2_style = ParagraphStyle("TH2", parent=styles["Heading2"],
                               fontSize=14, spaceBefore=14, spaceAfter=4,
                               textColor=colors.HexColor("#16213e"))
    body_style = ParagraphStyle("TBody", parent=styles["Normal"],
                                fontSize=10, leading=14)
    caption_style = ParagraphStyle("TCaption", parent=styles["Normal"],
                                   fontSize=9, textColor=colors.grey)

    story = []
    di = design_intent

    # ── Title ────────────────────────────────────────────────────────────────
    style_name = di.style.primary_style.replace("_", " ").title() or "Custom Design"
    story.append(Paragraph(f"Design Brief — {style_name}", title_style))
    story.append(Paragraph(
        f"Location: {di.site.location_description or di.location_text or 'Not specified'}",
        caption_style,
    ))
    story.append(Paragraph(f"Session ID: {di.session_id}", caption_style))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#cccccc")))
    story.append(Spacer(1, 0.4*cm))

    # ── Synthesis notes ───────────────────────────────────────────────────────
    if di.synthesis_notes:
        story.append(Paragraph("Design Vision", h2_style))
        story.append(Paragraph(di.synthesis_notes, body_style))
        story.append(Spacer(1, 0.3*cm))

    # ── Site ──────────────────────────────────────────────────────────────────
    story.append(Paragraph("Site & Location", h2_style))
    site_rows = [
        ["Climate Zone", di.site.climate_zone or "—"],
        ["Topography",   di.site.topography or "—"],
        ["Vegetation",   di.site.vegetation or "—"],
        ["Lot Shape",    di.site.lot_shape or "—"],
        ["Surroundings", di.site.surroundings or "—"],
    ]
    if di.site.lot_width_m:
        site_rows.append(["Lot Dimensions",
                          f"{di.site.lot_width_m}m × {di.site.lot_depth_m or '?'}m"])
    story.append(_make_table(site_rows))
    story.append(Spacer(1, 0.3*cm))

    # ── Architectural Style ───────────────────────────────────────────────────
    story.append(Paragraph("Architectural Style", h2_style))
    style_rows = [
        ["Primary Style",    di.style.primary_style.replace("_", " ").title() or "—"],
        ["Roof Type",        di.style.roof_type or "—"],
        ["Materials",        ", ".join(di.style.material_palette) or "—"],
        ["Windows",          di.style.window_style or "—"],
        ["Indoor/Outdoor",   di.style.indoor_outdoor_relationship or "—"],
        ["Keywords",         ", ".join(di.style.aesthetic_keywords) or "—"],
        ["Vernacular",       ", ".join(di.style.vernacular_elements) or "—"],
    ]
    story.append(_make_table(style_rows))
    story.append(Spacer(1, 0.3*cm))

    # ── Spatial Program ───────────────────────────────────────────────────────
    story.append(Paragraph("Spatial Program", h2_style))
    prog = di.program
    program_rows = [
        ["Bedrooms",       str(prog.num_bedrooms or "—")],
        ["Bathrooms",      str(prog.num_bathrooms or "—")],
        ["Total Area",     f"{prog.total_area_m2:.0f} m²" if prog.total_area_m2 else "—"],
        ["Floors",         str(prog.floors)],
        ["Garage",         "Yes" if prog.has_garage else "No"],
        ["Balcony",        "Yes" if prog.has_balcony else "No"],
        ["Basement",       "Yes" if prog.has_basement else "No"],
        ["Special Spaces", ", ".join(prog.special_spaces) or "—"],
        ["Layout Type",    prog.circulation.replace("_", " ").title() or "—"],
    ]
    story.append(_make_table(program_rows))
    story.append(Spacer(1, 0.3*cm))

    # ── Cost Estimate ─────────────────────────────────────────────────────────
    if cost_estimate:
        story.append(Paragraph("Cost Estimate", h2_style))
        ce = cost_estimate
        cost_rows = [
            ["Materials",     f"{ce.currency} {ce.materials_total:,.0f}"],
            ["Labour",        f"{ce.currency} {ce.labor_total:,.0f}"],
            ["Contingency",   f"{ce.currency} {ce.contingency:,.0f}"],
            ["TOTAL",         f"{ce.currency} {ce.grand_total:,.0f}"],
            ["Cost per m²",   f"{ce.currency} {ce.cost_per_m2:,.0f}"],
            ["Build Time",    f"{ce.build_time_weeks:.0f} weeks"],
        ]
        story.append(_make_table(cost_rows, highlight_last=True))

        # Phase breakdown
        story.append(Spacer(1, 0.3*cm))
        story.append(Paragraph("Build Timeline", h2_style))
        phase_rows = [
            [phase.replace("_", " ").title(), f"{weeks:.1f} weeks"]
            for phase, weeks in ce.build_time_breakdown.items()
        ]
        story.append(_make_table(phase_rows))

    # ── Confidence / Missing info ─────────────────────────────────────────────
    if di.missing_info:
        story.append(Spacer(1, 0.3*cm))
        story.append(Paragraph("Information to Refine This Design", h2_style))
        for item in di.missing_info:
            story.append(Paragraph(f"• {item}", body_style))

    # ── Footer ────────────────────────────────────────────────────────────────
    story.append(Spacer(1, 1*cm))
    story.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#cccccc")))
    story.append(Paragraph(
        "Generated by Terraformal AI · Design intent extracted from uploaded files and descriptions.",
        caption_style,
    ))

    doc.build(story)
    return output_path


def _make_table(rows: list[list[str]], highlight_last: bool = False):
    from reportlab.platypus import Table, TableStyle
    from reportlab.lib import colors

    t = Table(rows, colWidths=[5*cm, None])
    style = [
        ("FONTNAME",    (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME",    (1, 0), (1, -1), "Helvetica"),
        ("FONTSIZE",    (0, 0), (-1, -1), 10),
        ("ROWBACKGROUNDS", (0, 0), (-1, -1),
         [colors.HexColor("#f7f7f7"), colors.white]),
        ("GRID",        (0, 0), (-1, -1), 0.25, colors.HexColor("#dddddd")),
        ("TOPPADDING",  (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
    ]
    if highlight_last and rows:
        style += [
            ("FONTNAME",    (0, -1), (-1, -1), "Helvetica-Bold"),
            ("BACKGROUND",  (0, -1), (-1, -1), colors.HexColor("#1a1a2e")),
            ("TEXTCOLOR",   (0, -1), (-1, -1), colors.white),
        ]
    t.setStyle(TableStyle(style))
    return t
