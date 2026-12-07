"""Convert WildfireSpreadTS GeoTIFFs into the training cache (one float16 array per fire).

    # 0. unzip once (49 GB -> about 50 GB)
    unzip -q data/raw/wildfire_spread_ts/WildfireSpreadTS.zip -d data/raw/wildfire_spread_ts/
    # 1. check the band order and units on a few files (fast)
    python scripts/prepare_wsts.py --inspect
    # 2. convert everything (about 1 h; resumable: finished fires are skipped)
    python scripts/prepare_wsts.py

Writes <data>/cache/<year>/fire_<id>.npy (days, layers, H, W) float16 and <data>/cache/index.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from firespread.common.config import resolve_path  # noqa: E402
from firespread.io.wsts import CACHE_VERSION, LAYERS, RAW_BANDS, convert_day, list_fires  # noqa: E402


def read_tif(path: Path) -> tuple[np.ndarray, tuple]:
    import rasterio

    with rasterio.open(path) as src:
        return src.read().astype(np.float32), src.descriptions


def inspect(fires) -> None:
    year, fire_id, days = fires[0]
    raw, descriptions = read_tif(days[0])
    print(f"{len(fires)} fires, {sum(len(d) for _, _, d in fires)} days; first file {days[0]} -> {raw.shape}")
    print(f"{'#':>2} {'expected band':38s} {'description in the file':38s} {'p1':>10s} {'median':>10s} {'p99':>10s} {'NaN':>6s}")
    for i in range(raw.shape[0]):
        a = raw[i]
        lo, med, hi = np.nanpercentile(a, [1, 50, 99]) if np.isfinite(a).any() else (np.nan,) * 3
        exp = RAW_BANDS[i] if i < len(RAW_BANDS) else "?"
        print(f"{i:2d} {exp:38s} {str(descriptions[i]):38s} {lo:10.3f} {med:10.3f} {hi:10.3f} {np.mean(~np.isfinite(a)):6.1%}")
    x = convert_day(raw)
    print("converted layers:")
    for name, a in zip(LAYERS, x):
        print(f"  {name:11s} min {np.nanmin(a):9.3f}  median {np.nanmedian(a):9.3f}  max {np.nanmax(a):9.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data/raw/wildfire_spread_ts")
    parser.add_argument("--inspect", action="store_true", help="print the bands of one file and stop")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    root = resolve_path(args.data)
    fires = list_fires(root)
    if not fires:
        sys.exit(f"no <year>/fire_*/<date>.tif under {root}: unzip WildfireSpreadTS.zip there first")
    if args.inspect:
        inspect(fires)
        return

    cache = root / "cache"
    index = {"version": CACHE_VERSION, "layers": list(LAYERS), "pixel_m": 375.0, "fires": {}}
    t0 = time.time()
    for i, (year, fire_id, days) in enumerate(fires, 1):
        out = cache / str(year) / f"{fire_id}.npy"
        dates = [p.stem for p in days]
        if out.exists() and not args.overwrite:
            shape = np.load(out, mmap_mode="r").shape
        else:
            arr = np.stack([convert_day(read_tif(p)[0]) for p in days]).astype(np.float16)
            out.parent.mkdir(parents=True, exist_ok=True)
            np.save(out, arr)
            shape = arr.shape
        index["fires"][f"{year}/{fire_id}"] = {"year": year, "file": str(out.relative_to(cache)), "dates": dates, "shape": list(shape)}
        if i % 25 == 0 or i == len(fires):
            print(f"  {i}/{len(fires)} fires  ({time.time() - t0:.0f} s)")
    (cache / "index.json").write_text(json.dumps(index))
    print(f"Saved {cache}/index.json. Next: python scripts/train_spread_wsts.py")


if __name__ == "__main__":
    main()
