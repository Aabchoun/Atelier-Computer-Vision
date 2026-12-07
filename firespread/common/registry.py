"""Find the trained models in a folder and describe them (no model path is written in the code).

A checkpoint (*.pt written by save_checkpoint) knows its inputs, so its role follows from them:
  * fire detection: Sentinel-2 bands only (B2, B8A, B12, ...)
  * spread forecast: a "fire" layer + weather / terrain layers
The report written next to it (<name>.json) gives the test metrics and the decision threshold chosen
on the validation split; a spread model trained on another grid than the image pipeline's (e.g. the
375 m WildfireSpreadTS model while the pipeline works on 1 km cells) is listed as not usable yet.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PIPELINE_CELL_M = 1000.0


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
            return self.cell_m in (None, PIPELINE_CELL_M)
        return self.kind == "fire"

    def label(self) -> str:
        score = self.test.get("f1")
        extra = f"test F1 {score:.3f}" if isinstance(score, (int, float)) else "no report"
        if self.members:
            extra += f", {self.members} models averaged"
        return f"{self.name} ({len(self.inputs)} inputs, {extra})"


def _kind(inputs: list[str]) -> str:
    if inputs and all(name.upper().startswith("B") and name[1:2].isdigit() for name in inputs):
        return "fire"
    if "fire" in inputs:
        return "spread"
    return "unknown"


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
    cell = report.get("pixel_m") or (1000.0 if report.get("dataset") == "next_day_wildfire_spread" else None)
    threshold = report.get("best_val_threshold")
    return ModelInfo(path, _kind(inputs), tuple(inputs), float(threshold) if threshold is not None else None,
                     test, float(cell) if cell else None, int(ckpt.get("members") or 0))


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
