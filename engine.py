"""
TerraformalEngine — unified entry point for the Terraformal AI model layer.

This is the single class your web app imports. It coordinates:
  1. Intake     — file upload, vision analysis (Claude Opus 4.6 + Files API)
  2. Synthesis  — design intent extraction + quality gate (Claude Opus 4.6)
  3. Generation — floor plan production (Qwen 2.5 7B LoRA)
  4. Exports    — PDF brief, SVG blueprint, GLTF 3D model, IFC/Revit file

Typical web-app usage:
    engine = TerraformalEngine.from_checkpoint("checkpoints/qwen-lora/final")
    session = engine.new_session()

    # As the user uploads files:
    session.add_file("lot_photo.jpg", raw_bytes)
    session.add_text("3 bedroom mountain cabin, open plan kitchen-living")
    session.add_text(location="Aspen, Colorado")

    # Check if we have enough to generate:
    status = session.status()   # { confidence, ready, missing_info, ... }

    # Generate when ready (auto-triggered if ready_to_generate == True):
    result = session.generate()

    # Export in any format:
    pdf_bytes  = result.pdf()
    svg_str    = result.svg()
    glb_bytes  = result.gltf()
    ifc_bytes  = result.ifc()
"""

from __future__ import annotations

import base64
import os
import tempfile
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


# ──────────────────────────────────────────────────────────────────────────────
# Result object returned by session.generate()
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class GenerationResult:
    """
    Holds everything produced by one generation run.
    Access exports via the .pdf(), .svg(), .gltf(), .ifc() helper methods.
    """
    plan: dict[str, Any]
    layout: Any                  # ResolvedLayout
    design_intent: Any           # DesignIntent
    cost_estimate: Any | None    # CostEstimate or None
    warnings: list[str] = field(default_factory=list)

    # ── Export helpers ─────────────────────────────────────────────────────────

    def svg(self) -> str:
        """Render a 2-D SVG floor plan blueprint (string)."""
        from export.blueprint_renderer import render_svg
        return render_svg(self.layout, title="Floor Plan")

    def pdf(self) -> bytes:
        """Generate and return a PDF design brief (bytes)."""
        from export.pdf_exporter import export_pdf
        svg_str = self.svg()
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            export_pdf(self.design_intent, self.cost_estimate, svg_str, tmp.name)
            return Path(tmp.name).read_bytes()

    def gltf(self) -> bytes:
        """Build and return a GLTF (.glb) 3D model (bytes)."""
        from generation.gltf_export.gltf_builder import build_gltf
        with tempfile.NamedTemporaryFile(suffix=".glb", delete=False) as tmp:
            build_gltf(self.layout, tmp.name)
            return Path(tmp.name).read_bytes()

    def ifc(self) -> bytes:
        """Export and return an IFC 4 file (bytes, Revit-compatible)."""
        from export.ifc_exporter import export_ifc
        with tempfile.NamedTemporaryFile(suffix=".ifc", delete=False) as tmp:
            export_ifc(self.layout, self.design_intent, tmp.name)
            return Path(tmp.name).read_bytes()

    def cost_dict(self) -> dict[str, Any] | None:
        """Cost estimate as a plain dict (None if not computed)."""
        if self.cost_estimate is None:
            return None
        from dataclasses import asdict
        return asdict(self.cost_estimate)


# ──────────────────────────────────────────────────────────────────────────────
# Design session (one per user project)
# ──────────────────────────────────────────────────────────────────────────────

class DesignSession:
    """
    Represents one user's design project.  Accumulates inputs incrementally,
    synthesizes them with Claude, then generates and exports on demand.

    Do not instantiate directly — use TerraformalEngine.new_session().
    """

    def __init__(
        self,
        engine: "TerraformalEngine",
        session_id: str | None = None,
        session_dir: str | Path | None = None,
    ) -> None:
        self._engine = engine
        self.session_id = session_id or str(uuid.uuid4())

        from synthesis.design_intent import DesignIntent
        self.intent = DesignIntent(session_id=self.session_id)

        self._session_dir = Path(session_dir or f"session_data/{self.session_id}")
        self._session_dir.mkdir(parents=True, exist_ok=True)

    # ── Input methods ─────────────────────────────────────────────────────────

    def add_text(
        self,
        description: str | None = None,
        location: str | None = None,
    ) -> "DesignSession":
        """
        Provide a free-text description and/or location.
        Can be called multiple times; descriptions are concatenated.
        """
        if description:
            sep = "\n" if self.intent.user_text_description else ""
            self.intent.user_text_description += sep + description
        if location:
            self.intent.location_text = location
        return self

    def add_file(
        self,
        filename: str,
        data: bytes,
        image_type: str | None = None,
    ) -> "DesignSession":
        """
        Upload a file (image, PDF, CAD, 3D model).
        Images are analyzed immediately with Claude vision.

        Args:
            filename:   Original filename (used for classification heuristics).
            data:       Raw file bytes.
            image_type: Override automatic classification:
                        "lot_photo" | "reference_photo" | "sketch"
        """
        from intake.file_processor import FileProcessor
        processor = FileProcessor(self._session_dir)
        processed = processor.process(filename, data, image_type)

        if processed.file_category == "image" and self._engine._anthropic_client:
            try:
                from intake.vision_analyzer import upload_file_to_claude, analyze_image
                claude_fid = upload_file_to_claude(
                    processed.stored_path, self._engine._anthropic_client
                )
                processed.claude_file_id = claude_fid

                analysis = analyze_image(
                    image_path=processed.stored_path,
                    image_type=processed.image_type or "unknown",
                    file_id=claude_fid,
                    client=self._engine._anthropic_client,
                )
                if not analysis.error:
                    self._merge_signals(analysis)
                    self.intent.uploaded_file_ids.append(claude_fid)
            except Exception:
                pass   # Vision failure doesn't block the flow

        return self

    # ── Synthesis ─────────────────────────────────────────────────────────────

    def synthesize(self) -> "DesignSession":
        """
        Run Claude Opus 4.6 synthesis on all accumulated inputs.
        Updates self.intent with confidence_score, missing_info, etc.
        Auto-called by generate() if not done yet.
        """
        if not self._engine._anthropic_client:
            return self
        from synthesis.intent_synthesizer import synthesize
        self.intent = synthesize(self.intent, self._engine._anthropic_client)
        return self

    # ── Status ────────────────────────────────────────────────────────────────

    def status(self) -> dict[str, Any]:
        """Return a dict describing the current session readiness."""
        from synthesis.design_intent import check_threshold
        threshold_met, missing = check_threshold(self.intent)
        return {
            "session_id": self.session_id,
            "confidence_score": self.intent.confidence_score,
            "ready_to_generate": self.intent.ready_to_generate,
            "threshold_met": threshold_met,
            "missing_info": self.intent.missing_info or missing,
            "synthesis_notes": self.intent.synthesis_notes,
            "uploaded_files": len(self.intent.uploaded_file_ids),
        }

    # ── Generation ────────────────────────────────────────────────────────────

    def generate(
        self,
        force: bool = False,
        include_cost_estimate: bool = True,
        region: str = "US",
        currency: str | None = None,
    ) -> GenerationResult:
        """
        Generate a floor plan from the accumulated design intent.

        Args:
            force:                  Generate even if confidence < threshold.
            include_cost_estimate:  Include material/labour cost breakdown.
            region:                 ISO country/region code for cost localisation.
            currency:               Currency override (defaults to region default).

        Returns:
            GenerationResult with .plan, .layout, .cost_estimate, and
            export helpers: .pdf(), .svg(), .gltf(), .ifc()
        """
        from synthesis.design_intent import MINIMUM_THRESHOLD, check_threshold
        from generation.floor_plan.layout_builder import resolve_layout

        threshold_met, missing = check_threshold(self.intent)
        if not threshold_met and not force:
            raise ValueError(
                f"Not enough information to generate. Missing: {missing}. "
                "Call add_text() / add_file() or use force=True."
            )

        # Synthesize if not done yet
        if self.intent.confidence_score == 0.0:
            self.synthesize()

        if self.intent.confidence_score < 0.65 and not force:
            raise ValueError(
                f"Confidence score too low ({self.intent.confidence_score:.2f}). "
                f"Missing: {self.intent.missing_info}. Use force=True to proceed anyway."
            )

        if self._engine._generator is None:
            raise RuntimeError(
                "Qwen model not loaded. "
                "Instantiate TerraformalEngine.from_checkpoint(path) with a valid checkpoint."
            )

        gen_req = self.intent.to_generation_request()
        plan    = self._engine._generator.generate(gen_req)
        layout  = resolve_layout(plan)

        cost_estimate = None
        if include_cost_estimate:
            try:
                from cost_engine.pricing.estimator import estimate
                cost_estimate = estimate(layout, region=region, currency=currency)
            except Exception:
                pass

        return GenerationResult(
            plan=plan,
            layout=layout,
            design_intent=self.intent,
            cost_estimate=cost_estimate,
        )

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, path: str | Path | None = None) -> Path:
        """Save the design intent to disk."""
        path = Path(path or self._session_dir / "design_intent.json")
        self.intent.save(path)
        return path

    @classmethod
    def load(
        cls,
        path: str | Path,
        engine: "TerraformalEngine",
    ) -> "DesignSession":
        """Restore a session from a saved design intent JSON."""
        from synthesis.design_intent import DesignIntent
        intent = DesignIntent.load(path)
        session = cls(engine=engine, session_id=intent.session_id)
        session.intent = intent
        return session

    # ── Internal ──────────────────────────────────────────────────────────────

    def _merge_signals(self, analysis: Any) -> None:
        if analysis.image_type == "lot_photo":
            self.intent.lot_photo_signals.append(analysis.signals)
        elif analysis.image_type == "reference_photo":
            self.intent.reference_photo_signals.append(analysis.signals)
        elif analysis.image_type == "sketch":
            self.intent.sketch_signals.append(analysis.signals)
        else:
            self.intent.unknown_image_signals.append(analysis.signals)


# ──────────────────────────────────────────────────────────────────────────────
# Main engine
# ──────────────────────────────────────────────────────────────────────────────

class TerraformalEngine:
    """
    The top-level engine.  Instantiate once per server process.

    Parameters
    ----------
    checkpoint_path : str | Path | None
        Path to the Qwen LoRA checkpoint directory.
        If None, the engine runs without generation capability
        (useful for testing intake/synthesis only).
    anthropic_api_key : str | None
        Anthropic API key. Defaults to ANTHROPIC_API_KEY env var.
    device : str
        "cuda", "cpu", or "auto" (auto-detects).
    """

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        anthropic_api_key: str | None = None,
        device: str = "auto",
    ) -> None:
        self._generator = None
        self._anthropic_client = None

        # ── Anthropic client (Claude vision + synthesis) ──────────────────────
        api_key = anthropic_api_key or os.getenv("ANTHROPIC_API_KEY")
        if api_key:
            import anthropic
            self._anthropic_client = anthropic.Anthropic(api_key=api_key)

        # ── Qwen model (floor plan generation) ───────────────────────────────
        if checkpoint_path is not None:
            self._load_generator(checkpoint_path, device)

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        anthropic_api_key: str | None = None,
        device: str = "auto",
    ) -> "TerraformalEngine":
        """
        Load a trained Qwen LoRA checkpoint and return a ready engine.

            engine = TerraformalEngine.from_checkpoint("checkpoints/qwen-lora/final")
        """
        return cls(
            checkpoint_path=checkpoint_path,
            anthropic_api_key=anthropic_api_key,
            device=device,
        )

    @classmethod
    def without_model(cls, anthropic_api_key: str | None = None) -> "TerraformalEngine":
        """
        Create an engine without a Qwen model — useful for running only
        the intake / vision analysis / synthesis pipeline.
        """
        return cls(checkpoint_path=None, anthropic_api_key=anthropic_api_key)

    # ── Session factory ───────────────────────────────────────────────────────

    def new_session(
        self,
        session_dir: str | Path | None = None,
    ) -> DesignSession:
        """Create and return a new DesignSession."""
        return DesignSession(engine=self, session_dir=session_dir)

    def load_session(self, path: str | Path) -> DesignSession:
        """Restore a previously saved DesignSession from JSON."""
        return DesignSession.load(path, engine=self)

    # ── Internal ──────────────────────────────────────────────────────────────

    def _load_generator(self, checkpoint_path: str | Path, device: str) -> None:
        from model.inference.generator import FloorPlanGenerator

        if device == "auto":
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self._generator = FloorPlanGenerator.from_checkpoint(
            checkpoint_path=str(checkpoint_path),
            device=device,
        )

    @property
    def model_loaded(self) -> bool:
        """True if the Qwen generation model is loaded."""
        return self._generator is not None

    @property
    def claude_available(self) -> bool:
        """True if Claude API key is configured."""
        return self._anthropic_client is not None
