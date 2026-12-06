"""Score the fire U-Net at 1 km, the resolution the spread U-Net works at (the hand-off between the two models).

    python scripts/eval_fire_1km.py                      # uses data/raw/sen2fire/cache + models/fire_unet.pt

Why: the fire U-Net sees 10 m Sentinel-2 pixels, the spread U-Net sees 1 km cells (Next Day Wildfire Spread).
Both datasets take their fire labels from the same MODIS MOD14A1 1 km product, so the fair way to put the two
models on one resolution is to aggregate the fire U-Net's 10 m output to 1 km cells, exactly as the image
pipeline does before calling the spread U-Net, and score those cells against the MODIS label.

A 1 km cell (100 x 100 pixels at 10 m) is predicted burning when at least `k` of its pixels have
probability >= `t`. (t, k) are chosen on the Sen2Fire eval split (best F1) and reported on the test scene,
next to the pixel-level score and the SWIR-test baseline with the same rule. A label cell is burning when at
least `--label-fraction` of its pixels are labelled fire. Only full cells are used (512 px -> 5 x 5 cells).
Use the chosen k as --min-fire-pixels in analyse_image.py.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from firespread.agents.fire.agent import swir_fire_test  # noqa: E402
from firespread.common.config import load_config, resolve_path  # noqa: E402
from firespread.common.nn import load_checkpoint, predict_proba  # noqa: E402
from firespread.io.sen2fire import cache_files  # noqa: E402

THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
MIN_PIXELS = (1, 3, 10, 30, 100, 300, 1000, 2000, 3000, 5000)


def cell_counts(a: np.ndarray, factor: int) -> np.ndarray:
    """(H, W) 0/1 -> (H // f, W // f) number of ones per full cell."""
    H, W = a.shape[0] // factor, a.shape[1] // factor
    return a[: H * factor, : W * factor].reshape(H, factor, W, factor).sum(axis=(1, 3))


def scores(pred: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    tp = int(np.sum(pred & truth))
    fp = int(np.sum(pred & ~truth))
    fn = int(np.sum(~pred & truth))
    ratio = lambda a, b: round(a / b, 3) if b else float("nan")  # noqa: E731
    return {"precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn), "f1": ratio(2 * tp, 2 * tp + fp + fn),
            "fire_cells": int(truth.sum()), "predicted_cells": int(pred.sum())}


def collect(x, y, model, meta, factor: int, label_fraction: float, cfg: dict) -> dict[str, np.ndarray]:
    """Per-cell pixel counts above each threshold (U-Net), SWIR-test counts, label cells, pixel F1 counts."""
    b = {name: i for i, name in enumerate(meta["inputs"])}
    unet, swir, label = [], [], []
    pix = np.zeros(3, np.int64)  # tp, fp, fn at t = 0.5, pixel level
    for i in range(len(x)):
        xi, yi = np.asarray(x[i], np.float32), np.asarray(y[i]) > 0.5
        prob = predict_proba(model, xi, meta["mean"], meta["std"])
        base = swir_fire_test(xi[b["B8A"]], xi[b["B11"]], xi[b["B12"]], cfg["swir2_min"], cfg["ratio_min"]) > 0.5
        unet.append(np.stack([cell_counts(prob >= t, factor) for t in THRESHOLDS]))
        swir.append(cell_counts(base, factor))
        label.append(cell_counts(yi, factor) >= label_fraction * factor**2)
        p = prob >= 0.5
        pix += [np.sum(p & yi), np.sum(p & ~yi), np.sum(~p & yi)]
        if (i + 1) % 100 == 0:
            print(f"    {i + 1}/{len(x)} patches")
    return {"unet": np.stack(unet), "swir": np.stack(swir), "label": np.stack(label), "pixel": pix}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data/raw/sen2fire", help="Sen2Fire folder with the cache/ written by train_fire.py")
    parser.add_argument("--model", default="models/fire_unet.pt")
    parser.add_argument("--resolution", type=float, default=10.0, help="Sen2Fire pixel size in m")
    parser.add_argument("--cell", type=float, default=1000.0, help="cell size in m (NDWS = 1000)")
    parser.add_argument("--label-fraction", type=float, default=0.5, help="share of labelled pixels that makes a label cell burning")
    parser.add_argument("--out", default="outputs/metrics/fire_1km.json")
    args = parser.parse_args()

    factor = int(round(args.cell / args.resolution))
    cache = resolve_path(args.data) / "cache"
    model, meta = load_checkpoint(resolve_path(args.model))
    cfg = load_config()["agents"]["fire"]

    data = {}
    for split in ("eval", "test"):
        print(f"== {split}: running the fire U-Net and the SWIR test")
        x_path, y_path = cache_files(cache, split, meta["inputs"])
        data[split] = collect(np.load(x_path, mmap_mode="r"), np.load(y_path, mmap_mode="r"),
                              model, meta, factor, args.label_fraction, cfg)

    ev = data["eval"]
    grid = {(t, k): scores(ev["unet"][:, j] >= k, ev["label"]) for j, t in enumerate(THRESHOLDS) for k in MIN_PIXELS}
    t_best, k_best = max(grid, key=lambda tk: np.nan_to_num(grid[tk]["f1"]))
    k_swir = max(MIN_PIXELS, key=lambda k: np.nan_to_num(scores(ev["swir"] >= k, ev["label"])["f1"]))

    te = data["test"]
    tp, fp, fn = te["pixel"]
    results = {
        "cell_m": args.cell,
        "label_fraction": args.label_fraction,
        "chosen_on_eval": {"threshold": t_best, "min_fire_pixels": k_best, "swir_min_fire_pixels": k_swir},
        "test_pixel_10m_unet": {"f1": round(2 * tp / max(2 * tp + fp + fn, 1), 3)},
        "test_1km_unet": scores(te["unet"][:, THRESHOLDS.index(t_best)] >= k_best, te["label"]),
        "test_1km_swir": scores(te["swir"] >= k_swir, te["label"]),
        "test_1km_unet_by_min_pixels": {k: scores(te["unet"][:, THRESHOLDS.index(t_best)] >= k, te["label"])["f1"] for k in MIN_PIXELS},
    }

    print(f"\nChosen on eval: threshold {t_best}, min fire pixels per 1 km cell {k_best} (SWIR test: {k_swir})")
    print(f"Test, 10 m pixels  U-Net F1 {results['test_pixel_10m_unet']['f1']}")
    for name in ("test_1km_unet", "test_1km_swir"):
        r = results[name]
        print(f"Test, 1 km cells   {name[9:]:5s} F1 {r['f1']}  precision {r['precision']}  recall {r['recall']}  "
              f"({r['predicted_cells']} predicted / {r['fire_cells']} true fire cells)")
    print("U-Net 1 km F1 by min fire pixels:", results["test_1km_unet_by_min_pixels"])

    out = resolve_path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"Saved {out}\nUse it: python scripts/analyse_image.py ... --threshold {t_best} --min-fire-pixels {k_best}")


if __name__ == "__main__":
    main()
