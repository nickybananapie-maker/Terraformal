#!/usr/bin/env python3
"""
Data preparation script.
Handles all supported input formats including public datasets.

Usage:
    # Generic (PDF, DXF, DWG, OBJ, GLB, FBX, STL, PLY)
    python scripts/prepare_data.py --input data/raw --output data/processed

    # HouseExpo dataset directory
    python scripts/prepare_data.py --input data/raw/houseexpo --output data/processed --dataset houseexpo

    # CubiCasa5K dataset directory
    python scripts/prepare_data.py --input data/raw/cubicasa5k --output data/processed --dataset cubicasa

    # Process everything at once
    python scripts/prepare_data.py --input data/raw --output data/processed --dataset auto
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
                            "bbox": list(r.polygon[0] + r.polygon[-1]) if len(r.polygon) > 1 else [0, 0, 0, 0],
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


def process_houseexpo(input_dir: Path, output_dir: Path) -> tuple[int, int]:
    from data.parsers.houseexpo_parser import convert_houseexpo_directory
    out = output_dir / "houseexpo"
    console.print(f"[bold cyan]Processing HouseExpo dataset from {input_dir}...[/bold cyan]")
    ok, fail = convert_houseexpo_directory(input_dir, out)
    console.print(f"[green]HouseExpo: {ok} converted, {fail} failed → {out}[/green]")
    return ok, fail


def process_cubicasa(input_dir: Path, output_dir: Path) -> tuple[int, int]:
    from data.parsers.cubicasa_parser import convert_cubicasa_directory
    out = output_dir / "cubicasa"
    console.print(f"[bold cyan]Processing CubiCasa5K dataset from {input_dir}...[/bold cyan]")
    ok, fail = convert_cubicasa_directory(input_dir, out)
    console.print(f"[green]CubiCasa5K: {ok} converted, {fail} failed → {out}[/green]")
    return ok, fail


def process_generic(input_dir: Path, output_dir: Path) -> tuple[int, int]:
    files = [f for f in input_dir.rglob("*") if f.suffix.lower() in PARSERS]
    if not files:
        console.print(f"[yellow]No supported files found in {input_dir}[/yellow]")
        return 0, 0

    console.print(f"Found [bold]{len(files)}[/bold] blueprint files.")
    ok, fail = 0, 0
    for file in track(files, description="Processing..."):
        fmt = PARSERS[file.suffix.lower()]
        rel = file.relative_to(input_dir)
        out = output_dir / fmt / rel.with_suffix(".json")
        if parse_and_save(file, out, fmt):
            ok += 1
        else:
            fail += 1
    return ok, fail


def auto_detect_and_process(input_dir: Path, output_dir: Path) -> None:
    """
    Auto-detect which datasets are present in input_dir and process each.
    Detects HouseExpo (*.json files), CubiCasa (*.svg files), and generic blueprints.
    """
    total_ok, total_fail = 0, 0

    # HouseExpo: look for JSON files with "vertices"/"rooms" keys
    json_files = list(input_dir.rglob("*.json"))
    if json_files:
        # Check first file for HouseExpo signature
        try:
            with open(json_files[0]) as f:
                sample = json.load(f)
            if "vertices" in sample and "rooms" in sample:
                ok, fail = process_houseexpo(input_dir, output_dir)
                total_ok += ok
                total_fail += fail
        except Exception:
            pass

    # CubiCasa: look for SVG files
    svg_files = list(input_dir.rglob("*.svg"))
    if svg_files:
        # Check for CubiCasa structure (has Rooms group)
        try:
            content = svg_files[0].read_text(errors="ignore")
            if 'id="Rooms"' in content or 'id="Space"' in content:
                ok, fail = process_cubicasa(input_dir, output_dir)
                total_ok += ok
                total_fail += fail
        except Exception:
            pass

    # Generic formats
    generic_files = [f for f in input_dir.rglob("*") if f.suffix.lower() in PARSERS]
    if generic_files:
        ok, fail = process_generic(input_dir, output_dir)
        total_ok += ok
        total_fail += fail

    console.print(f"\n[bold green]Total: {total_ok} converted, {total_fail} failed.[/bold green]")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Terraformal training data")
    parser.add_argument("--input", default="data/raw", help="Raw data directory")
    parser.add_argument("--output", default="data/processed", help="Output directory")
    parser.add_argument(
        "--dataset",
        choices=["auto", "houseexpo", "cubicasa", "generic"],
        default="auto",
        help=(
            "Dataset format: auto=detect automatically, "
            "houseexpo=HouseExpo JSON, cubicasa=CubiCasa5K SVG, "
            "generic=PDF/CAD/3D files"
        ),
    )
    args = parser.parse_args()

    input_dir = Path(args.input)
    output_dir = Path(args.output)

    console.rule("[bold]Terraformal Data Preparation[/bold]")
    console.print(f"Input:   [bold]{input_dir}[/bold]")
    console.print(f"Output:  [bold]{output_dir}[/bold]")
    console.print(f"Mode:    [bold]{args.dataset}[/bold]\n")

    if args.dataset == "houseexpo":
        ok, fail = process_houseexpo(input_dir, output_dir)
    elif args.dataset == "cubicasa":
        ok, fail = process_cubicasa(input_dir, output_dir)
    elif args.dataset == "generic":
        ok, fail = process_generic(input_dir, output_dir)
    else:
        auto_detect_and_process(input_dir, output_dir)
        return

    console.print(f"\n[bold green]Done.[/bold green] Success: {ok}  Failed: {fail}")
    console.print(
        f"\nNext step — train the model:\n"
        f"  [bold]python scripts/train.py --config config/model_config.yaml "
        f"--data {output_dir}[/bold]"
    )


if __name__ == "__main__":
    main()
