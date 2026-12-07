"""WildfireSpreadTS (Gerard et al., NeurIPS 2023): 607 US fires 2018-2021, one 375 m GeoTIFF per fire and day.

Layout after unzipping:   <root>/<year>/fire_<id>/<YYYY-MM-DD>.tif   (23 bands, see RAW_BANDS)

The raw bands are turned into the layers below (same names and units as firespread/io/ndws.py where the
variable exists there), one float16 array (days, layers, H, W) per fire, cached as
<root>/cache/<year>/fire_<id>.npy + <root>/cache/index.json. Then a training sample is
(layers of day t [+ fire of days t-1, t-2]) -> fire of day t+1, for consecutive days only.

Differences with NDWS that matter for the pipeline:
  * 375 m instead of 1 km, VIIRS active fire instead of MODIS;
  * the NEXT-DAY weather forecast (GFS: wind speed, temperature, humidity) is a layer (fc_*): the weather
    change that stops a fire is visible;
  * slope / aspect are recomputed from the elevation at 375 m, exactly as the image pipeline does.
"""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path

import numpy as np

from firespread.agents.environment.agent import slope_aspect
from firespread.io.ndws import relative_humidity_from_q

PIXEL_SIZE_M = 375.0
CACHE_VERSION = 2

# band order of the WildfireSpreadTS GeoTIFFs (paper, table 1 / repository dataloader)
RAW_BANDS = (
    "VIIRS band M11", "VIIRS band I2", "VIIRS band I1", "NDVI", "EVI2",
    "Total precipitation", "Wind speed", "Wind direction", "Minimum temperature", "Maximum temperature",
    "Energy release component", "Specific humidity", "Slope", "Aspect", "Elevation",
    "Palmer drought severity index (PDSI)", "Landcover class",
    "Forecast: Total precipitation", "Forecast: Wind speed", "Forecast: Wind direction",
    "Forecast: Temperature", "Forecast: Specific humidity", "Active fire",
)
B = {name: i for i, name in enumerate(RAW_BANDS)}

LAYERS = (
    "fire", "wind_u", "wind_v", "t2m", "t2m_min", "rh", "precip", "erc", "pdsi",
    "fc_wind_speed", "fc_t2m", "fc_rh", "fc_precip",
    "elevation", "slope", "aspect_sin", "aspect_cos", "ndvi", "evi2", "m11", "i2", "i1", "landcover",
)
HISTORY = ("fire_prev1", "fire_prev2")  # fire of day t-1 and t-2, built at load time

# vector layers (east, north): rotated / mirrored together with the image
VECTOR_PAIRS = (("wind_u", "wind_v"), ("aspect_sin", "aspect_cos"))

# inputs the image pipeline can also give anywhere in the world (Open-Meteo + Sentinel-2):
# no US-only products (ERC, PDSI), no absolute elevation (the v2 NDWS model learned US terrain),
# no daily minimum temperature.
# Forecast bands checked with prepare_wsts.py --inspect: the forecast wind DIRECTION only spans -90..+90 deg
# (an angle that cannot tell east from west wind): only the forecast wind SPEED is used. The forecast
# precipitation ("total_precipitation_surface_sum", median 20 on dry days) is a sum over forecast steps,
# not mm/day: left out of the pipeline set (Open-Meteo gives mm/day), kept in "all".
INPUT_SETS = {
    "pipeline": ["fire", "wind_u", "wind_v", "t2m", "rh", "precip",
                 "fc_wind_speed", "fc_t2m", "fc_rh",
                 "slope", "aspect_sin", "aspect_cos", "ndvi"],
}
INPUT_SETS["history"] = INPUT_SETS["pipeline"] + list(HISTORY)
INPUT_SETS["all"] = [n for n in LAYERS if n != "landcover"] + list(HISTORY)


def list_fires(root: str | Path) -> list[tuple[int, str, list[Path]]]:
    """[(year, fire id, [day tifs sorted by date])] under <root>/<year>/fire_*/."""
    fires = []
    for year_dir in sorted(p for p in Path(root).iterdir() if p.is_dir() and re.fullmatch(r"\d{4}", p.name)):
        for fire_dir in sorted(p for p in year_dir.iterdir() if p.is_dir() and p.name.startswith("fire_")):
            days = sorted(fire_dir.glob("*.tif"))
            if days:
                fires.append((int(year_dir.name), fire_dir.name, days))
    return fires


def _uv(speed: np.ndarray, direction_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    d = np.radians(direction_deg)
    return -speed * np.sin(d), -speed * np.cos(d)  # meteorological "from" -> vector towards (east, north)


def _celsius(t: np.ndarray) -> np.ndarray:
    return t - 273.15 if np.nanmedian(t) > 150 else t  # GRIDMET is in K; accept degC too


def _unit_ratio(a: np.ndarray) -> np.ndarray:
    return a / 1e4 if np.nanmedian(np.abs(a)) > 1.5 else a  # MODIS/VIIRS vegetation indices stored x 1e4


def convert_day(raw: np.ndarray) -> np.ndarray:
    """(23, H, W) raw bands -> (len(LAYERS), H, W) float32."""
    raw = raw.astype(np.float32)
    g = lambda name: raw[B[name]]  # noqa: E731
    af = np.nan_to_num(g("Active fire"))
    fire = (af > 0).astype(np.float32)
    wind_u, wind_v = _uv(g("Wind speed"), g("Wind direction"))
    elevation = g("Elevation")
    elev_filled = np.where(np.isfinite(elevation), elevation, np.nanmean(elevation) if np.isfinite(elevation).any() else 0.0)
    t2m, fc_t2m = _celsius(g("Maximum temperature")), _celsius(g("Forecast: Temperature"))
    slope, aspect = slope_aspect(elev_filled, PIXEL_SIZE_M)
    aspect = np.radians(aspect)
    layers = {
        "fire": fire,
        "wind_u": wind_u, "wind_v": wind_v,
        "t2m": t2m,
        "t2m_min": _celsius(g("Minimum temperature")),
        "rh": relative_humidity_from_q(g("Specific humidity"), t2m, elev_filled),
        "precip": g("Total precipitation"),
        "erc": g("Energy release component"),
        "pdsi": g("Palmer drought severity index (PDSI)"),
        "fc_wind_speed": g("Forecast: Wind speed"),
        "fc_t2m": fc_t2m,
        "fc_rh": relative_humidity_from_q(g("Forecast: Specific humidity"), fc_t2m, elev_filled),
        "fc_precip": g("Forecast: Total precipitation"),
        "elevation": elevation,
        "slope": slope,
        "aspect_sin": np.nan_to_num(np.sin(aspect)),  # 0 on flat ground (no aspect)
        "aspect_cos": np.nan_to_num(np.cos(aspect)),
        "ndvi": np.clip(_unit_ratio(g("NDVI")), -1, 1),
        "evi2": _unit_ratio(g("EVI2")),
        "m11": g("VIIRS band M11"), "i2": g("VIIRS band I2"), "i1": g("VIIRS band I1"),
        "landcover": g("Landcover class"),
    }
    return np.stack([layers[n].astype(np.float32) for n in LAYERS])


def consecutive_pairs(dates: list[str]) -> list[int]:
    """Indices t such that day t+1 is the next calendar day (a valid (t -> t+1) sample)."""
    d = [date.fromisoformat(s) for s in dates]
    return [t for t in range(len(d) - 1) if (d[t + 1] - d[t]).days == 1]


def load_index(cache_dir: str | Path) -> dict:
    path = Path(cache_dir) / "index.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run scripts/prepare_wsts.py first")
    index = json.loads(path.read_text())
    if index.get("version") != CACHE_VERSION or tuple(index["layers"]) != LAYERS:
        raise ValueError(f"{path} was written by another version: run scripts/prepare_wsts.py --overwrite")
    return index


def layer_rows(inputs: list[str]) -> list[int | str]:
    """Row in the cached array of each input, or the history name (built from the fire layer)."""
    unknown = [n for n in inputs if n not in LAYERS and n not in HISTORY]
    if unknown:
        raise ValueError(f"unknown WildfireSpreadTS layers {unknown} (available: {LAYERS + HISTORY})")
    return [n if n in HISTORY else LAYERS.index(n) for n in inputs]


def sample_inputs(arr: np.ndarray, t: int, rows: list[int | str], window=(slice(None), slice(None))) -> np.ndarray:
    """(C, h, w) float32 inputs of day t from a cached (days, layers, H, W) array."""
    fire = LAYERS.index("fire")
    out = []
    for r in rows:
        if r == "fire_prev1":
            out.append(arr[t - 1, fire][window] if t >= 1 else np.zeros_like(arr[t, fire][window]))
        elif r == "fire_prev2":
            out.append(arr[t - 2, fire][window] if t >= 2 else np.zeros_like(arr[t, fire][window]))
        else:
            out.append(arr[t, r][window])
    return np.stack(out).astype(np.float32)


def augment(x: np.ndarray, y: np.ndarray, inputs: list[str], rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Random 90-degree rotation + mirrors of (C, h, w) RAW inputs and (h, w) target; vectors turn with the map."""
    pairs = [(inputs.index(e), inputs.index(n)) for e, n in VECTOR_PAIRS if e in inputs and n in inputs]
    k = int(rng.integers(4))
    x, y = np.rot90(x, k, axes=(-2, -1)), np.rot90(y, k, axes=(-2, -1))
    x = x.copy()
    for ie, in_ in pairs:
        e, n = x[ie].copy(), x[in_].copy()
        for _ in range(k):  # map turned 90 degrees counter-clockwise: (east, north) -> (-north, east)
            e, n = -n, e
        x[ie], x[in_] = e, n
    if rng.random() < 0.5:  # east <-> west
        x, y = x[..., ::-1].copy(), y[..., ::-1]
        for ie, _ in pairs:
            x[ie] = -x[ie]
    if rng.random() < 0.5:  # north <-> south
        x, y = x[..., ::-1, :].copy(), y[..., ::-1, :]
        for _, in_ in pairs:
            x[in_] = -x[in_]
    return np.ascontiguousarray(x), np.ascontiguousarray(y)
