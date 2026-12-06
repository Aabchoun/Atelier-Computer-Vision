"""Download a Sentinel-2 L2A image of an area, ready for analyse_image.py (free, no account, no key).

    # 1. list the images of an area around a date (cloud cover, tile)
    python scripts/download_s2.py --bbox -8.75 40.55 -8.35 40.85 --date 2024-09-18 --days 3 --list

    # 2. download one: the clearest image on that date (or --item <id> from the list)
    python scripts/download_s2.py --bbox -8.75 40.55 -8.35 40.85 --date 2024-09-18 --name portugal

    # 3. analyse it
    python scripts/analyse_image.py data/images/portugal/*.tif

Source: the Earth Search STAC catalogue (Element 84) of the Sentinel-2 L2A Cloud-Optimised GeoTIFFs on AWS.
Only the window of the bounding box is read, not the whole 110 km tile. The 12 Sentinel-2 bands
(B1-B12 without B10, as in Sen2Fire) are written as one GeoTIFF per band, converted to reflectance (0-1),
at their native resolution (10, 20 or 60 m; analyse_image.py puts them on one 10 m grid).
Needs rasterio and pyproj: pip install -e ".[geo]".
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from datetime import date, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from firespread.common.config import resolve_path  # noqa: E402

STAC = "https://earth-search.aws.element84.com/v1/search"
COLLECTION = "sentinel-2-l2a"
# band -> Earth Search v1 asset keys (common names, then the band code used by some catalogues)
ASSETS = {
    "B1": ("coastal", "B01"),
    "B2": ("blue", "B02"),
    "B3": ("green", "B03"),
    "B4": ("red", "B04"),
    "B5": ("rededge1", "B05"),
    "B6": ("rededge2", "B06"),
    "B7": ("rededge3", "B07"),
    "B8": ("nir", "B08"),
    "B8A": ("nir08", "B8A"),
    "B9": ("nir09", "B09"),
    "B11": ("swir16", "B11"),
    "B12": ("swir22", "B12"),
}


def search(bbox: list[float], start: date, end: date, max_cloud: float) -> list[dict]:
    body = {
        "collections": [COLLECTION],
        "bbox": bbox,
        "datetime": f"{start.isoformat()}T00:00:00Z/{end.isoformat()}T23:59:59Z",
        "query": {"eo:cloud_cover": {"lte": max_cloud}},
        "limit": 100,
    }
    request = urllib.request.Request(STAC, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=60) as response:
        items = json.load(response)["features"]
    return sorted(items, key=lambda it: (it["properties"]["datetime"], it["properties"].get("eo:cloud_cover", 100)))


def asset_of(item: dict, band: str) -> dict:
    for key in ASSETS[band]:
        if key in item["assets"]:
            return item["assets"][key]
    raise KeyError(f"{item['id']}: no asset for {band} (assets: {sorted(item['assets'])})")


def read_window(asset: dict, bbox: list[float], offset_applied: bool):
    """-> (reflectance float32 array, transform, crs) of the bbox window of one band COG, or None if outside it."""
    import rasterio
    from rasterio.warp import transform_bounds
    from rasterio.windows import Window, from_bounds

    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", AWS_NO_SIGN_REQUEST="YES"), rasterio.open(asset["href"]) as src:
        left, bottom, right, top = transform_bounds("EPSG:4326", src.crs, *bbox)
        window = from_bounds(left, bottom, right, top, src.transform).round_offsets().round_lengths()
        try:
            window = window.intersection(Window(0, 0, src.width, src.height))
        except Exception:  # noqa: BLE001 - rasterio raises WindowError when the box misses this tile
            return None
        if window.width < 1 or window.height < 1:
            return None
        dn = src.read(1, window=window).astype(np.float32)
        transform, crs = src.window_transform(window), src.crs
        nodata = src.nodata
    raster = (asset.get("raster:bands") or [{}])[0]
    scale, offset = raster.get("scale", 1e-4), raster.get("offset", 0.0)  # processing baseline >= 04.00: offset -0.1
    if offset_applied:  # Earth Search already removed the +1000 DN offset from the COGs (its metadata still lists it)
        offset = 0.0
    reflectance = dn * scale + offset
    reflectance[dn == (nodata if nodata is not None else 0)] = np.nan
    return reflectance, transform, crs


def read_mosaic(items: list[dict], band: str, bbox: list[float]):
    """The bbox of one band from all tiles of one satellite pass, stitched on the grid of the first tile.

    A box near a tile border is covered by two or more 110 km tiles (they overlap): each tile fills the
    pixels the previous ones left empty."""
    import math

    from rasterio.transform import from_origin
    from rasterio.warp import Resampling, reproject, transform_bounds

    dst = transform = crs = None
    for item in items:
        part = read_window(asset_of(item, band), bbox, item["properties"].get("earthsearch:boa_offset_applied", False))
        if part is None:
            continue
        array, src_transform, src_crs = part
        if dst is None:  # target grid: the box in the first tile's CRS, at the band's resolution
            res = abs(src_transform.a)
            left, bottom, right, top = transform_bounds("EPSG:4326", src_crs, *bbox)
            left, top = math.floor(left / res) * res, math.ceil(top / res) * res
            width, height = math.ceil((right - left) / res), math.ceil((top - bottom) / res)
            transform, crs = from_origin(left, top, res, res), src_crs
            dst = np.full((height, width), np.nan, np.float32)
        tile = np.full(dst.shape, np.nan, np.float32)
        reproject(array, tile, src_transform=src_transform, src_crs=src_crs, dst_transform=transform, dst_crs=crs,
                  src_nodata=np.nan, dst_nodata=np.nan, resampling=Resampling.nearest)
        dst = np.where(np.isnan(dst), tile, dst)
    if dst is None:
        raise ValueError(f"no tile of this pass covers the box for {band}")
    return dst, transform, crs


def write_band(path: Path, array: np.ndarray, transform, crs, band: str) -> None:
    import rasterio

    profile = {"driver": "GTiff", "height": array.shape[0], "width": array.shape[1], "count": 1, "dtype": "float32",
               "crs": crs, "transform": transform, "nodata": np.nan, "compress": "deflate"}
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(array, 1)
        dst.set_band_description(1, band)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bbox", nargs=4, type=float, required=True, metavar=("WEST", "SOUTH", "EAST", "NORTH"), help="degrees")
    parser.add_argument("--date", type=date.fromisoformat, required=True)
    parser.add_argument("--days", type=int, default=0, help="also search this many days before and after --date")
    parser.add_argument("--max-cloud", type=float, default=60.0, help="maximum cloud cover of the tile, %%")
    parser.add_argument("--list", action="store_true", help="only list the images found")
    parser.add_argument("--item", default=None, help="use the pass of this item id (from --list) instead of the clearest one")
    parser.add_argument("--name", default=None, help="output folder name (default: <date>)")
    parser.add_argument("--out", default="data/images")
    args = parser.parse_args()

    items = search(args.bbox, args.date - timedelta(days=args.days), args.date + timedelta(days=args.days), args.max_cloud)
    if not items:
        sys.exit("No Sentinel-2 L2A image found: widen --days or raise --max-cloud.")
    if args.list:
        for it in items:
            p = it["properties"]
            print(f"{p['datetime'][:16]}  cloud {p.get('eo:cloud_cover', float('nan')):5.1f} %  {it['id']}")
        return

    if args.item:
        matches = [it for it in items if it["id"] == args.item]
        if not matches:
            sys.exit(f"{args.item} is not among the images found: run with --list.")
        item = matches[0]
    else:
        same_day = [it for it in items if it["properties"]["datetime"][:10] == args.date.isoformat()] or items
        item = min(same_day, key=lambda it: it["properties"].get("eo:cloud_cover", 100))
    day = item["properties"]["datetime"][:10]
    platform = item["properties"].get("platform", item["id"][:3])
    same_pass = [item] + [it for it in items if it is not item and it["properties"]["datetime"][:10] == day
                          and it["properties"].get("platform", it["id"][:3]) == platform]
    print(f"Image {day} ({platform}): tiles {', '.join(it['id'] for it in same_pass)}")

    out = resolve_path(args.out) / (args.name or day)
    out.mkdir(parents=True, exist_ok=True)
    for band in ASSETS:
        array, transform, crs = read_mosaic(same_pass, band, args.bbox)
        path = out / f"{day}_Sentinel-2_L2A_{band}.tif"
        write_band(path, array, transform, crs, band)
        print(f"  {band:4s} {array.shape[1]} x {array.shape[0]} px  -> {path.name}")
    coverage = float(np.isfinite(array).mean())
    print(f"Coverage: {coverage:.0%} of the box has data", end="")
    print(" -- part of the box is outside the satellite swath: move the box (or try --list for another orbit)" if coverage < 0.9 else "")
    (out / "item.json").write_text(json.dumps({"ids": [it["id"] for it in same_pass], "datetime": item["properties"]["datetime"],
                                               "cloud_cover": [it["properties"].get("eo:cloud_cover") for it in same_pass],
                                               "bbox": args.bbox, "coverage": round(coverage, 3)}, indent=2))
    print(f"Saved {out}\nNext: python scripts/analyse_image.py {args.out}/{out.name}/*.tif")


if __name__ == "__main__":
    main()
