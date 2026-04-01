#!/usr/bin/env python3
"""
Download free public floor plan datasets for Terraformal training.

Datasets:
  - HouseExpo   : 35,000+ floor plans as JSON polygons (GitHub)
  - CubiCasa5K  : 5,000 annotated floor plan images + SVG (GitHub via Kaggle)
  - HABS        : Historic American Buildings Survey PDFs (Library of Congress)
  - Wikimedia   : Public domain floor plan images

Usage:
    python scripts/download_datasets.py --datasets houseexpo cubicasa
    python scripts/download_datasets.py --datasets all
    python scripts/download_datasets.py --datasets habs --habs-limit 500
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tarfile
import zipfile
from pathlib import Path

import requests
from rich.console import Console
from rich.progress import (
    Progress, SpinnerColumn, BarColumn,
    DownloadColumn, TransferSpeedColumn, TimeRemainingColumn,
)

console = Console()

RAW_DIR = Path("data/raw")

# ──────────────────────────────────────────────────────────────────────────────
# HouseExpo
# ──────────────────────────────────────────────────────────────────────────────

HOUSEEXPO_REPO = "https://github.com/TeaganLi/HouseExpo/archive/refs/heads/master.zip"
HOUSEEXPO_JSON_SUBDIR = "HouseExpo-master/json"


def download_houseexpo(dest: Path) -> None:
    dest = dest / "houseexpo"
    if dest.exists() and any(dest.glob("*.json")):
        console.print(f"[yellow]HouseExpo already downloaded at {dest}, skipping.[/yellow]")
        return

    console.print("[bold cyan]Downloading HouseExpo (~35,000 floor plans)...[/bold cyan]")
    zip_path = dest.parent / "houseexpo.zip"
    _download_file(HOUSEEXPO_REPO, zip_path)

    console.print("Extracting...")
    with zipfile.ZipFile(zip_path) as zf:
        # Only extract the json/ subdirectory
        json_members = [m for m in zf.namelist() if HOUSEEXPO_JSON_SUBDIR in m]
        dest.mkdir(parents=True, exist_ok=True)
        for member in json_members:
            filename = Path(member).name
            if filename.endswith(".json"):
                with zf.open(member) as src, open(dest / filename, "wb") as dst:
                    shutil.copyfileobj(src, dst)

    zip_path.unlink(missing_ok=True)
    count = len(list(dest.glob("*.json")))
    console.print(f"[green]HouseExpo: {count} floor plan JSON files saved to {dest}[/green]")


# ──────────────────────────────────────────────────────────────────────────────
# CubiCasa5K
# ──────────────────────────────────────────────────────────────────────────────

CUBICASA_REPO = "https://github.com/CubiCasa/CubiCasa5k/archive/refs/heads/master.zip"
CUBICASA_DATA_SUBDIR = "CubiCasa5k-master/data"


def download_cubicasa(dest: Path) -> None:
    dest = dest / "cubicasa5k"
    if dest.exists() and any(dest.rglob("*.svg")):
        console.print(f"[yellow]CubiCasa5K already downloaded at {dest}, skipping.[/yellow]")
        return

    console.print("[bold cyan]Downloading CubiCasa5K (~5,000 annotated floor plans)...[/bold cyan]")
    console.print("[dim]Note: ~1.5GB download, this will take a few minutes.[/dim]")
    zip_path = dest.parent / "cubicasa.zip"
    _download_file(CUBICASA_REPO, zip_path)

    console.print("Extracting SVG annotation files...")
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        svg_members = [
            m for m in zf.namelist()
            if CUBICASA_DATA_SUBDIR in m and (m.endswith(".svg") or m.endswith(".png"))
        ]
        for member in svg_members:
            # Preserve relative path structure
            rel = Path(member).relative_to(CUBICASA_DATA_SUBDIR)
            out = dest / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member) as src, open(out, "wb") as dst:
                shutil.copyfileobj(src, dst)

    zip_path.unlink(missing_ok=True)
    count = len(list(dest.rglob("*.svg")))
    console.print(f"[green]CubiCasa5K: {count} SVG files saved to {dest}[/green]")


# ──────────────────────────────────────────────────────────────────────────────
# HABS — Historic American Buildings Survey (Library of Congress)
# ──────────────────────────────────────────────────────────────────────────────

HABS_SEARCH_URL = (
    "https://www.loc.gov/pictures/search/"
    "?q=floor+plan+house&fo=json&c=100&sp={page}&co=hh"
)


def download_habs(dest: Path, limit: int = 200) -> None:
    dest = dest / "habs"
    dest.mkdir(parents=True, exist_ok=True)
    existing = len(list(dest.glob("*.jpg")) + list(dest.glob("*.pdf")))
    if existing >= limit:
        console.print(f"[yellow]HABS: {existing} files already downloaded, skipping.[/yellow]")
        return

    console.print(f"[bold cyan]Downloading up to {limit} HABS floor plan images from Library of Congress...[/bold cyan]")

    downloaded = 0
    page = 1
    session = requests.Session()
    session.headers["User-Agent"] = "Terraformal-DataDownloader/1.0 (research)"

    while downloaded < limit:
        try:
            resp = session.get(HABS_SEARCH_URL.format(page=page), timeout=30)
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            console.print(f"[red]HABS search failed on page {page}: {exc}[/red]")
            break

        results = data.get("results", [])
        if not results:
            break

        for item in results:
            if downloaded >= limit:
                break
            # Get highest-res image URL available
            image_urls = item.get("image", {})
            url = (
                image_urls.get("full")
                or image_urls.get("large")
                or image_urls.get("medium")
            )
            if not url:
                continue
            item_id = item.get("id", f"habs_{downloaded}").replace("/", "_").strip("_")
            suffix = ".jpg" if ".jpg" in url else ".png"
            out_path = dest / f"{item_id}{suffix}"
            if out_path.exists():
                downloaded += 1
                continue
            try:
                r = session.get(url, timeout=30, stream=True)
                r.raise_for_status()
                with open(out_path, "wb") as f:
                    for chunk in r.iter_content(8192):
                        f.write(chunk)
                downloaded += 1
            except Exception as exc:
                console.print(f"[dim red]Skipped {url}: {exc}[/dim red]")

        page += 1

    console.print(f"[green]HABS: {downloaded} images saved to {dest}[/green]")


# ──────────────────────────────────────────────────────────────────────────────
# Wikimedia floor plan images (public domain)
# ──────────────────────────────────────────────────────────────────────────────

WIKIMEDIA_API = (
    "https://commons.wikimedia.org/w/api.php"
    "?action=query&list=search&srsearch=floor+plan+house+residential"
    "&srnamespace=6&srlimit=50&srprop=snippet&format=json&sroffset={offset}"
)
WIKIMEDIA_IMAGE_API = (
    "https://commons.wikimedia.org/w/api.php"
    "?action=query&titles={title}&prop=imageinfo&iiprop=url&format=json"
)


def download_wikimedia(dest: Path, limit: int = 100) -> None:
    dest = dest / "wikimedia"
    dest.mkdir(parents=True, exist_ok=True)
    existing = len(list(dest.glob("*.jpg")) + list(dest.glob("*.png")) + list(dest.glob("*.svg")))
    if existing >= limit:
        console.print(f"[yellow]Wikimedia: {existing} files already downloaded, skipping.[/yellow]")
        return

    console.print(f"[bold cyan]Downloading up to {limit} Wikimedia floor plan images...[/bold cyan]")
    session = requests.Session()
    session.headers["User-Agent"] = "Terraformal-DataDownloader/1.0 (research)"

    downloaded = 0
    offset = 0

    while downloaded < limit:
        try:
            resp = session.get(WIKIMEDIA_API.format(offset=offset), timeout=20)
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            console.print(f"[red]Wikimedia search error: {exc}[/red]")
            break

        results = data.get("query", {}).get("search", [])
        if not results:
            break

        for item in results:
            if downloaded >= limit:
                break
            title = item.get("title", "")
            if not title:
                continue
            try:
                r = session.get(WIKIMEDIA_IMAGE_API.format(title=requests.utils.quote(title)), timeout=20)
                r.raise_for_status()
                info = r.json()
                pages = info.get("query", {}).get("pages", {})
                for page in pages.values():
                    imageinfo = page.get("imageinfo", [])
                    if not imageinfo:
                        continue
                    url = imageinfo[0].get("url", "")
                    if not url:
                        continue
                    suffix = Path(url).suffix.lower()
                    if suffix not in {".jpg", ".jpeg", ".png", ".svg"}:
                        continue
                    filename = f"wiki_{downloaded:04d}{suffix}"
                    out_path = dest / filename
                    img_resp = session.get(url, timeout=30, stream=True)
                    img_resp.raise_for_status()
                    with open(out_path, "wb") as f:
                        for chunk in img_resp.iter_content(8192):
                            f.write(chunk)
                    downloaded += 1
            except Exception:
                pass

        offset += 50

    console.print(f"[green]Wikimedia: {downloaded} images saved to {dest}[/green]")


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        total = int(r.headers.get("Content-Length", 0))
        with Progress(
            SpinnerColumn(),
            "[progress.description]{task.description}",
            BarColumn(),
            DownloadColumn(),
            TransferSpeedColumn(),
            TimeRemainingColumn(),
        ) as progress:
            task = progress.add_task(f"Downloading {dest.name}", total=total or None)
            with open(dest, "wb") as f:
                for chunk in r.iter_content(65536):
                    f.write(chunk)
                    progress.update(task, advance=len(chunk))


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

DATASET_MAP = {
    "houseexpo": download_houseexpo,
    "cubicasa":  download_cubicasa,
    "habs":      None,   # needs limit arg
    "wikimedia": None,   # needs limit arg
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Download floor plan datasets")
    parser.add_argument(
        "--datasets", nargs="+",
        choices=["all", "houseexpo", "cubicasa", "habs", "wikimedia"],
        default=["houseexpo", "cubicasa"],
        help="Which datasets to download (default: houseexpo cubicasa)",
    )
    parser.add_argument("--dest", default=str(RAW_DIR), help="Destination directory")
    parser.add_argument("--habs-limit", type=int, default=300,
                        help="Max HABS images to download (default 300)")
    parser.add_argument("--wiki-limit", type=int, default=150,
                        help="Max Wikimedia images to download (default 150)")
    args = parser.parse_args()

    dest = Path(args.dest)
    selected = args.datasets
    if "all" in selected:
        selected = ["houseexpo", "cubicasa", "habs", "wikimedia"]

    console.rule("[bold]Terraformal Dataset Downloader[/bold]")
    console.print(f"Destination: [bold]{dest}[/bold]")
    console.print(f"Datasets:    [bold]{', '.join(selected)}[/bold]\n")

    for name in selected:
        if name == "houseexpo":
            download_houseexpo(dest)
        elif name == "cubicasa":
            download_cubicasa(dest)
        elif name == "habs":
            download_habs(dest, limit=args.habs_limit)
        elif name == "wikimedia":
            download_wikimedia(dest, limit=args.wiki_limit)

    console.rule()
    console.print("[bold green]All done.[/bold green]")
    console.print(
        "\nNext step — convert to training format:\n"
        "  [bold]python scripts/prepare_data.py "
        f"--input {dest} --output data/processed[/bold]"
    )


if __name__ == "__main__":
    main()
