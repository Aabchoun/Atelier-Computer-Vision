"""One satellite image in -> one result image out: active fire now + next-day spread forecast.

    pip install -e ".[ml,app]"
    streamlit run app/demo_app.py
    # on the VM, then on the laptop:  ssh -L 8501:localhost:8501 <user>@<vm>   and open http://localhost:8501

The chain is the one of scripts/analyse_image.py (firespread/image_pipeline.py):
  Sentinel-2 L2A image -> fire U-Net (10 m) -> cells of the spread model's grid (1 km NDWS / 375 m WildfireSpreadTS:
  fire, NDVI) + weather, next-day weather and terrain of that place (Open-Meteo) -> spread U-Net (day +1 ...) and the
  cellular-automaton simulation -> one figure.

Nothing is fixed in the code: the models are the checkpoints found in `demo.models_dir`, their role comes from
their inputs, thresholds come from configs/default.yaml (`demo:`) or from each model's validation report.
Every slow step is cached (image, fire detection per model, weather / terrain per place and day, result).
"""

from __future__ import annotations

import copy
import hashlib
import io
import os
import sys
from datetime import date
from pathlib import Path

import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from firespread import image_pipeline as ip  # noqa: E402
from firespread.common.config import load_config, resolve_path  # noqa: E402

CONFIG = load_config(os.environ.get("FIRESPREAD_CONFIG"))  # e.g. a config with other models / thresholds
DEMO, FIRE_CFG, SIM_CFG = CONFIG["demo"], CONFIG["agents"]["fire"], CONFIG["agents"]["simulation"]
IMAGE_TYPES = ("tif", "tiff", "zip", "npz")

st.set_page_config(page_title="Wildfire: detection and spread forecast", page_icon="🔥", layout="wide")


# ---------------------------------------------------------------------------------------------
# models
# ---------------------------------------------------------------------------------------------
def models_stamp(folder: Path) -> tuple:
    """Changes when a model is added, removed or retrained: refreshes the cached list."""
    return tuple(sorted((p.name, p.stat().st_mtime) for p in folder.glob("*.pt"))) if folder.exists() else ()


@st.cache_resource(show_spinner="Reading the trained models…")
def list_models(folder: str, _stamp: tuple):
    try:
        from firespread.common.registry import discover
    except ImportError:
        return []
    try:
        return discover(folder)
    except ImportError:  # no PyTorch: baselines only
        return []


def choose_model(models: list, kind: str, default: str | None, label: str, baseline: str):
    """Select box of the usable models of one kind (+ the baseline); default from the config."""
    usable = [m for m in models if m.kind == kind and m.usable]
    options = [None] + usable
    names = [m.name for m in usable]
    index = names.index(default) + 1 if default in names else (1 if usable else 0)
    choice = st.sidebar.selectbox(label, options, index=index, format_func=lambda m: baseline if m is None else m.label())
    skipped = [f"{m.name} (needs {', '.join(m.missing)})" for m in models if m.kind == kind and not m.usable]
    if skipped:
        st.sidebar.caption(f"Not usable on a single image: {'; '.join(skipped)}")
    return choice


# ---------------------------------------------------------------------------------------------
# input image
# ---------------------------------------------------------------------------------------------
def prepared_images(folder: Path) -> dict[str, list[Path]]:
    """Folders of GeoTIFFs (scripts/download_s2.py) -> {name: files}."""
    if not folder.exists():
        return {}
    out = {}
    for d in sorted(p for p in folder.iterdir() if p.is_dir()):
        files = sorted(f for f in d.iterdir() if f.suffix.lower().lstrip(".") in IMAGE_TYPES)
        if files:
            out[d.name] = files
    return out


def fingerprint(parts: list[tuple[str, int, bytes]]) -> str:
    h = hashlib.sha1()
    for name, size, sample in parts:
        h.update(name.encode())
        h.update(str(size).encode())
        h.update(sample)
    return h.hexdigest()[:16]


def select_input() -> tuple[str, list, Path, str] | None:
    """-> (key, sources for read_image, folder of the elevation cache, name used in its file name) or None."""
    folder = resolve_path(DEMO["images_dir"])
    prepared = prepared_images(folder)
    tab_ready, tab_upload = st.tabs([f"Prepared images ({len(prepared)})", "Upload an image"])
    with tab_ready:
        if prepared:
            name = st.selectbox("Image", list(prepared), key="prepared")
            use_ready = st.toggle("Use this image", value=True, key="use_prepared")
        else:
            st.info(f"No image folder in {folder}. Download one with scripts/download_s2.py, or upload a file.")
            use_ready = False
    with tab_upload:
        st.caption("A .zip of single-band GeoTIFFs (Copernicus Browser export), several band GeoTIFFs, "
                   "one multi-band GeoTIFF, or a Sen2Fire .npz patch. All 12 bands give the best fire model.")
        uploads = st.file_uploader("Image file(s)", type=list(IMAGE_TYPES), accept_multiple_files=True)

    if uploads:
        parts = [(u.name, u.size, u.getvalue()[:65536]) for u in uploads]
        key = "upload-" + fingerprint(parts)
        return key, [(u.name, u.getvalue()) for u in uploads], resolve_path(DEMO["cache_dir"]), key
    if use_ready:
        files = prepared[name]
        key = "folder-" + fingerprint([(str(f), f.stat().st_size, str(f.stat().st_mtime).encode()) for f in files])
        return key, files, folder / name, name
    return None


@st.cache_resource(show_spinner="Reading the image…", max_entries=3)
def load_image(key: str, _sources: list):
    return ip.read_image(_sources)


# ---------------------------------------------------------------------------------------------
# cached steps
# ---------------------------------------------------------------------------------------------
@st.cache_resource(show_spinner="Detecting active fire (10 m)…", max_entries=6)
def detect(key: str, model_path: str | None, model_stamp: float, _image):
    """Fire probability per pixel; notes of this run only (the cached image is not modified)."""
    image = copy.copy(_image)
    image.notes = []
    prob, method = ip.detect_fire(image, model_path, FIRE_CFG["swir2_min"], FIRE_CFG["ratio_min"])
    return prob, method, list(image.notes)


@st.cache_data(show_spinner="Weather and terrain for this place and day (Open-Meteo)…", max_entries=16)
def environment(key: str, day: date, days: int, cell_m: float, cache_file: str, _image):
    """-> (weather of the day or None, weather of the next `days` days, elevation of the cells or None, notes)."""
    notes, weather, forecast = [], None, []
    center = _image.center_lonlat()
    if center and day:
        try:
            weather = ip.fetch_weather(*center, day)
            forecast = ip.fetch_forecast(*center, day, days)
        except Exception as exc:  # noqa: BLE001 - the user can type the weather
            notes.append(f"weather download failed ({exc}): set it by hand in the sidebar.")
    image = copy.copy(_image)
    image.notes = []
    elevation = ip.elevation_cached(image, cache_file, cell_m)
    return weather, forecast, elevation, notes + image.notes


@st.cache_data(show_spinner="Forecasting the spread…", max_entries=32)
def run_analysis(key: str, fire_key: tuple, spread_path: str | None, spread_stamp: float, weather: ip.Weather, forecast: list,
                 cell_m: float, threshold: float, min_pixels: int, spread_threshold: float, days: int, _image, _fire, _elevation):
    """-> (figures as PNG bytes, one per forecast day, summary, notes)."""
    prob, method, fire_notes = _fire
    image = copy.copy(_image)
    image.notes = list(_image.notes) + fire_notes
    result = ip.analyse(image, spread_model=spread_path, weather=weather, forecast=forecast, cell_m=cell_m, elevation=_elevation, fire_prob=prob.copy(),
                        fire_method=method, threshold=threshold, min_fire_pixels=min_pixels, spread_threshold=spread_threshold,
                        days=days, online=False, swir2_min=FIRE_CFG["swir2_min"], ratio=FIRE_CFG["ratio_min"], sim_config=SIM_CFG)
    pngs = []
    for d in range(1, days + 1):
        fig = ip.figure(image, result, day=d)
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", dpi=120, bbox_inches="tight")
        pngs.append(buffer.getvalue())
    return pngs, result.summary(), result.notes


# ---------------------------------------------------------------------------------------------
# page
# ---------------------------------------------------------------------------------------------
def weather_controls(base: ip.Weather | None) -> ip.Weather:
    """Weather of the day from Open-Meteo, editable ("what if" the wind turns?)."""
    with st.sidebar.expander("Weather of the day" + (f" ({base.source})" if base else " (by hand)"), expanded=base is None):
        base = base or ip.Weather(5.0, 0.0, 30.0, 25.0, source="manual")
        tag = f"{base.wind_speed}-{base.wind_from}-{base.t2m}"  # reset the sliders when the image / day changes
        weather = ip.Weather(
            st.slider("Wind speed (m/s)", 0.0, 25.0, float(round(base.wind_speed, 1)), 0.1, key=f"ws{tag}"),
            float(st.slider("Wind from (°, 0 = north)", 0, 359, int(round(base.wind_from)) % 360, 1, key=f"wd{tag}")),
            st.slider("Max temperature (°C)", -10.0, 50.0, float(round(base.t2m, 1)), 0.1, key=f"t{tag}"),
            float(st.slider("Min relative humidity (%)", 0, 100, int(round(base.rh)), 1, key=f"rh{tag}")),
            source=base.source,
            precip=st.number_input("Rain (mm / day)", 0.0, 200.0, float(np.nan_to_num(base.precip)), 0.1, key=f"p{tag}"),
            t2m_min=st.slider("Min temperature (°C)", -20.0, 40.0, float(round(np.nan_to_num(base.t2m_min, nan=base.t2m - 12), 1)), 0.1, key=f"tn{tag}"),
        )
        values = lambda w: np.nan_to_num([w.wind_speed, w.wind_from, w.t2m, w.rh, w.precip, w.t2m_min], nan=-999)  # noqa: E731
        if np.abs(values(weather) - values(base)).max() > 0.05:
            weather.source = "edited by hand"
    return weather


def main() -> None:
    st.title("🔥 Wildfire: active fire now and tomorrow's spread")
    st.caption("One Sentinel-2 image in → fire detection (10 m) → cells of the spread model's grid + weather and terrain "
               "→ spread forecast → one figure.")

    # --- sidebar: models and decision thresholds --------------------------------------------
    models_dir = resolve_path(DEMO["models_dir"])
    models = list_models(str(models_dir), models_stamp(models_dir))
    st.sidebar.header("Models")
    fire_model = choose_model(models, "fire", DEMO.get("fire_model"), "Fire detection", "SWIR threshold test (baseline)")
    spread_model = choose_model(models, "spread", DEMO.get("spread_model"), "Spread forecast", "Persistence: tomorrow = today")

    st.sidebar.header("Decisions")
    threshold = st.sidebar.slider("Fire probability of a 10 m pixel", 0.05, 0.95, float(DEMO["fire_threshold"]), 0.05)
    min_pixels = int(st.sidebar.number_input("Fire pixels per km² that make a cell burn", 1, 10000, int(DEMO["min_fire_pixels"]), 100,
                                             help="10 m fire pixels per km², scaled to the cell size of the spread model"))
    default_spread = DEMO.get("spread_threshold") or (spread_model.threshold if spread_model and spread_model.threshold else 0.5)
    spread_threshold = st.sidebar.slider("Forecast probability of a burning cell", 0.05, 0.95, float(default_spread), 0.05,
                                         key=f"st-{spread_model.name if spread_model else 'none'}")
    days = st.sidebar.slider("Days ahead", 1, 5, int(DEMO["forecast_days"]))

    # --- 1. input ---------------------------------------------------------------------------
    st.subheader("1 · Image")
    chosen = select_input()
    if chosen is None:
        return
    key, sources, elev_folder, elev_name = chosen
    try:
        image = load_image(key, sources)
    except Exception as exc:  # noqa: BLE001 - tell the user why
        st.error(f"Could not read the image: {exc}")
        return

    c1, c2, c3 = st.columns(3)
    c1.metric("Size", f"{image.shape[1] * image.resolution / 1000:.0f} × {image.shape[0] * image.resolution / 1000:.0f} km",
              f"{image.shape[1]} × {image.shape[0]} px at {image.resolution:.0f} m", delta_color="off")
    center = image.center_lonlat()
    c2.metric("Centre", f"{center[1]:.3f}° N, {center[0]:.3f}° E" if center else "not georeferenced")
    day = c3.date_input("Acquisition date", value=image.date or date.today())
    st.caption("Bands: " + ", ".join(sorted(image.bands, key=lambda b: (len(b), b))))

    # --- 2. pipeline --------------------------------------------------------------------------
    stamp = lambda m: m.path.stat().st_mtime if m else 0.0  # noqa: E731
    fire = detect(key, str(fire_model.path) if fire_model else None, stamp(fire_model), image)
    cell_m = spread_model.cell_m if spread_model and spread_model.cell_m else ip.CELL_M  # the grid follows the spread model
    elev_file = elev_folder / ip.elevation_cache_name(elev_name, cell_m)
    weather, forecast, elevation, env_notes = environment(key, day, days, cell_m, str(elev_file), image)
    weather = weather_controls(weather)
    pngs, summary, notes = run_analysis(
        key, (str(fire_model.path) if fire_model else None, stamp(fire_model)), str(spread_model.path) if spread_model else None,
        stamp(spread_model), weather, forecast, cell_m, threshold, min_pixels, spread_threshold, days, image, fire, elevation)

    # --- 3. result ----------------------------------------------------------------------------
    st.subheader("2 · Result")
    m = st.columns(4)
    m[0].metric("Burning now", f"{summary.get('burning area today (km²)', 0):.0f} km²", summary.get("grid"), delta_color="off")
    m[1].metric(f"Burning on day +{days}", f"{summary.get(f'day +{days}: cells on fire (km²)', 0):.0f} km²")
    m[2].metric(f"New on day +{days}", f"{summary.get(f'day +{days}: new cells (km²)', 0):.0f} km²")
    sim_key = next((k for k in summary if k.startswith("simulation")), None)
    m[3].metric("Simulation (CA), P ≥ 0.5", f"{summary[sim_key]:.0f} km²" if sim_key else "–")

    shown = st.select_slider("Forecast day", list(range(1, days + 1)), value=days) if days > 1 else 1
    st.image(pngs[shown - 1])
    st.download_button("Download the figure (PNG)", pngs[shown - 1], file_name=f"{image.name}_day{shown}_forecast.png", mime="image/png")
    st.caption(f"Red outline = fire now ({summary.get('grid')}). Spread panel: colour = probability of burning, "
               "yellow = new cells forecast to burn. Arrow = wind direction.")

    with st.expander("Details: weather, models, notes"):
        st.dataframe([{"": k, "value": str(v)} for k, v in summary.items()], hide_index=True)
        for info, role in ((fire_model, "fire"), (spread_model, "spread")):
            if info:
                scores = ", ".join(f"{k} {v:.3f}" for k, v in info.test.items() if k in ("precision", "recall", "f1", "auc_pr"))
                st.write(f"**{role} model** `{info.name}`: inputs {', '.join(info.inputs)}; test {scores or 'n/a'}")
        for note in dict.fromkeys(env_notes + list(notes)):
            st.caption(f"Note: {note}")


main()
