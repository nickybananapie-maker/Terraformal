#!/usr/bin/env python3
"""
Data preparation script.
Recursively scans a raw data directory, parses all supported blueprint files,
and writes normalised JSON to the processed data directory.

Usage:
    python scripts/prepare_data.py --input data/raw --output data/processed
"""

from __future__ import annotations

import argparse
import json
import traceback
from pathlib import Path

from rich.console import Console
from rich.progress import track

console = Console()

PARSERS = {
    ".pdf": "pdf",
    ".dxf": "cad",
    ".dwg": "cad",
    ".obj": "3d",
    ".glb": "3d",
    ".gltf": "3d",
    ".fbx": "3d",
    ".stl": "3d",
    ".ply": "3d",
}


def parse_and_save(input_path: Path, output_path: Path, fmt: str) -> bool:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        if fmt == "pdf":
            from data.parsers.pdf_parser import parse_pdf
            blueprints = parse_pdf(input_path)
            for i, bp in enumerate(blueprints):
                out = output_path.parent / f"{output_path.stem}_page{i}.json"
                data = {
                    "rooms": [
                        {
                            "label": r.label,
                            "bbox": list(r.polygon[0] + r.polygon[-1]) if len(r.polygon) > 1 else [0,0,0,0],
                            "area_m2": r.area_m2,
                            "elements": [],
                        }
                        for r in bp.rooms
                    ],
                    "metadata": {
                        "source": str(input_path),
                        "total_area_m2": bp.total_area_m2,
                    },
                }
                out.write_text(json.dumps(data, indent=2))

        elif fmt == "cad":
            from data.parsers.cad_parser import parse_dxf
            bp = parse_dxf(input_path)
            data = {
                "rooms": [],
                "elements": [
                    {"type": e.element_type, "points": e.points, "layer": e.layer}
                    for e in bp.elements
                ],
                "metadata": {"source": str(input_path), "units": bp.units},
            }
            output_path.write_text(json.dumps(data, indent=2))

        elif fmt == "3d":
            from data.parsers.model3d_parser import parse_3d_model
            model = parse_3d_model(input_path)
            data = {
                "rooms": [],
                "objects": [
                    {
                        "name": o.name,
                        "semantic_label": o.semantic_label,
                        "volume_m3": o.volume_m3,
                        "surface_area_m2": o.surface_area_m2,
                    }
                    for o in model.objects
                ],
                "metadata": {"source": str(input_path), "format": model.format},
            }
            output_path.write_text(json.dumps(data, indent=2, default=str))

        return True
    except Exception:
        console.print(f"[red]Failed to parse {input_path}:[/red]")
        console.print(traceback.format_exc())
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Terraformal training data")
    parser.add_argument("--input", default="data/raw", help="Raw data directory")
    parser.add_argument("--output", default="data/processed", help="Output directory")
    args = parser.parse_args()

    input_dir = Path(args.input)
    output_dir = Path(args.output)

    files = [
        f for f in input_dir.rglob("*")
        if f.suffix.lower() in PARSERS
    ]

    if not files:
        console.print(f"[yellow]No supported files found in {input_dir}[/yellow]")
        return

    console.print(f"Found [bold]{len(files)}[/bold] files to process.")
    ok, fail = 0, 0

    for file in track(files, description="Processing blueprints..."):
        fmt = PARSERS[file.suffix.lower()]
        rel = file.relative_to(input_dir)
        out = output_dir / fmt / rel.with_suffix(".json")
        if parse_and_save(file, out, fmt):
            ok += 1
        else:
            fail += 1

    console.print(f"\n[green]Done.[/green] Success: {ok}  Failed: {fail}")


if __name__ == "__main__":
    main()
