"""Find the trained models in a folder and describe them (no model path is written in the code).

A checkpoint (*.pt written by save_checkpoint) knows its inputs, so its role follows from them:
  * fire detection: Sentinel-2 bands only (B2, B8A, B12, ...)
  * spread forecast: a "fire" layer + weather / terrain layers
The report written next to it (<name>.json) gives the test metrics and the decision threshold chosen
on the validation split, and the grid it was trained on (1 km Next Day Wildfire Spread, 375 m
WildfireSpreadTS): the image pipeline works on the grid of the spread model it is given. A spread model
is usable when the pipeline can build all its inputs from one image + Open-Meteo (no US-only layers).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# layers firespread/image_pipeline.analyse can build anywhere (Sentinel-2 + Open-Meteo weather / terrain)
PIPELINE_LAYERS = frozenset({
    "fire", "wind_u", "wind_v", "t2m", "t2m_min", "rh", "precip", "elevation", "slope", "aspect_sin", "aspect_cos",
    "ndvi", "fc_wind_speed", "fc_t2m", "fc_rh", "fire_prev1", "fire_prev2",
})


@dataclass(frozen=True)
class ModelInfo:
    path: Path
    kind: str  # "fire" | "spread" | "unknown"
    inputs: tuple[str, ...]
    threshold: float | None = None  # validation-chosen threshold from the report, if any
    test: dict[str, Any] = field(default_factory=dict)  # test metrics of the report / checkpoint
    cell_m: float | None = None  # grid of a spread model
    members: int = 0  # > 0: ensemble

    @property
    def name(self) -> str:
        return self.path.stem

    @property
    def usable(self) -> bool:
        if self.kind == "spread":
            return not self.missing
        return self.kind == "fire"

    @property
    def missing(self) -> list[str]:
        """Inputs of a spread model the image pipeline cannot build."""
        return [n for n in self.inputs if n not in PIPELINE_LAYERS] if self.kind == "spread" else []

    def label(self) -> str:
        score = self.test.get("f1")
        extra = f"test F1 {score:.3f}" if isinstance(score, (int, float)) else "no report"
        if self.members:
            extra += f", {self.members} models averaged"
        grid = f"{self.cell_m:g} m, " if self.kind == "spread" and self.cell_m else ""
        return f"{self.name} ({grid}{len(self.inputs)} inputs, {extra})"


def _kind(inputs: list[str]) -> str:
    if inputs and all(name.upper().startswith("B") and name[1:2].isdigit() for name in inputs):
        return "fire"
    if "fire" in inputs:
        return "spread"
    return "unknown"


def report_cell_m(path: str | Path) -> float | None:
    """Grid (m) a spread model was trained on, from its report <name>.json (None = unknown)."""
    report_path = Path(path).with_suffix(".json")
    if not report_path.exists():
        return None
    report = json.loads(report_path.read_text())
    cell = report.get("pixel_m") or (1000.0 if report.get("dataset") == "next_day_wildfire_spread" else None)
    return float(cell) if cell else None


def describe(path: str | Path) -> ModelInfo:
    import torch

    path = Path(path)
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    inputs = list(ckpt.get("inputs") or [])
    report_path = path.with_suffix(".json")
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    test = dict(ckpt.get("metrics") or {})
    tests = report.get("test") or {}
    if isinstance(tests, dict):  # train_*.py reports: {"unet@0.5": {...}, ...}
        test.update(next((m for k, m in tests.items() if k.startswith("unet@0.5")), {}))
    threshold = report.get("best_val_threshold")
    return ModelInfo(path, _kind(inputs), tuple(inputs), float(threshold) if threshold is not None else None,
                     test, report_cell_m(path), int(ckpt.get("members") or 0))


def discover(folder: str | Path) -> list[ModelInfo]:
    """All readable checkpoints in `folder`, newest first."""
    out = []
    for path in sorted(Path(folder).glob("*.pt"), key=lambda p: p.stat().st_mtime, reverse=True):
        if ".best_state" in path.name or path.name.endswith(".seed.pt"):
            continue
        try:
            out.append(describe(path))
        except Exception:  # noqa: BLE001 - not a save_checkpoint file: skip it
            continue
    return out
