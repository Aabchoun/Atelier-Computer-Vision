import io
import zipfile

import numpy as np
import pytest

from firespread import image_pipeline as ip


def fake_bands(h=200, w=300):
    rng = np.random.default_rng(0)
    bands = {b: (0.05 + 0.02 * rng.random((h, w))).astype(np.float32) for b in ("B2", "B3", "B4", "B8", "B8A", "B11", "B12")}
    bands["B8"] += 0.25  # vegetation everywhere
    bands["B8A"] += 0.25
    bands["B12"][40:60, 100:130] = 0.6  # hot spot: passes the SWIR test
    return bands


def geotiff_zip(bands, resolution=20.0):
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        for band, array in bands.items():
            mem = rasterio.MemoryFile()
            h, w = array.shape
            with mem.open(driver="GTiff", height=h, width=w, count=1, dtype="float32", crs="EPSG:32635",
                          transform=from_origin(400000, 4560000, resolution, resolution)) as dst:
                dst.write(array, 1)
            z.writestr(f"2023-08-23-00_00_Sentinel-2_L2A_{band.replace('B', 'B0') if len(band) == 2 else band}_(Raw).tiff", mem.read())
    return buffer.getvalue()


def test_band_and_date_names():
    assert ip.band_name("2023-08-23_Sentinel-2_L2A_B8A_(Raw).tiff") == "B8A"
    assert ip.band_name("x_B04.tif") == "B4"
    assert ip.band_name("B12.tif") == "B12"
    assert ip.band_name("image.tif") is None
    assert str(ip.date_in("2023-08-23-00:00_x")) == "2023-08-23"


def test_block_reduce_and_upsample():
    a = np.zeros((5, 5), np.float32)
    a[4, 4] = 1
    cells = ip.block_reduce(a, 2, "max")
    assert cells.shape == (3, 3) and cells[2, 2] == 1 and cells.sum() == 1
    assert ip.upsample(cells, 2, (5, 5)).shape == (5, 5)


def test_read_geotiff_zip_and_analyse_offline():
    data = geotiff_zip(fake_bands())
    image = ip.read_image([("scene.zip", data)])
    assert image.georeferenced and abs(image.resolution - 20) < 1e-6
    assert str(image.date) == "2023-08-23" and set(image.bands) >= {"B2", "B8A", "B12"}
    lon, lat = image.center_lonlat()
    assert 20 < lon < 30 and 35 < lat < 45  # UTM 35N

    weather = ip.Weather(wind_speed=5, wind_from=270, t2m=35, rh=15)  # westerly wind -> blows towards east
    assert weather.uv[0] > 4.9 and abs(weather.uv[1]) < 1e-6
    result = ip.analyse(image, weather=weather, online=False, days=2)
    assert result.fire_method == "SWIR baseline" and result.factor == 50
    assert result.fire_cells.shape == (4, 6)
    assert np.nansum(result.fire_cells) >= 1  # the hot spot is found
    assert len(result.spread) == 2
    assert result.simulation.shape == (4, 6) and result.simulation.max() > 0  # the CA spreads from the hot spot
    assert result.summary()["grid"] == "1 km cells" and "burning area today (km²)" in result.summary()
    ip.figure(image, result)


def test_dn_scaled_to_reflectance_and_manual_weather_required():
    bands = {b: a * 1e4 for b, a in fake_bands(80, 140).items()}
    image = ip.read_image([("p.zip", geotiff_zip(bands, resolution=10.0))])
    assert np.nanmax(image.band("B12")) == pytest.approx(0.6, rel=1e-3)
    image.transform = None  # not georeferenced, no internet -> weather must be given
    with pytest.raises(ValueError, match="weather"):
        ip.analyse(image, online=False)


def test_375m_grid_with_next_day_weather(tmp_path, monkeypatch):
    """A WildfireSpreadTS-like model (375 m, fc_* and aspect inputs): cells follow its grid, each forecast day
    gets that day's weather and the next day's."""
    import json

    from firespread.common import nn

    inputs = ["fire", "wind_u", "wind_v", "fc_wind_speed", "fc_t2m", "fc_rh", "aspect_sin", "aspect_cos", "ndvi", "fire_prev1"]
    model_path = tmp_path / "spread_wsts.pt"
    model_path.write_bytes(b"stub")
    model_path.with_suffix(".json").write_text(json.dumps({"dataset": "wildfire_spread_ts", "pixel_m": 375.0}))
    seen = []
    monkeypatch.setattr(nn, "load_checkpoint", lambda path: (object(), {"inputs": inputs}))

    def fake_predict(model, x, mean=None, std=None):
        seen.append(x)
        return x[0]  # tomorrow = today

    monkeypatch.setattr(nn, "predict_proba", fake_predict)

    image = ip.read_image([("scene.zip", geotiff_zip(fake_bands(), resolution=10.0))])  # 2 x 3 km
    today = ip.Weather(5, 270, 35, 15)
    forecast = [ip.Weather(8, 0, 30, 20, t2m_mean=24, rh_mean=40), ip.Weather(2, 90, 28, 30)]
    result = ip.analyse(image, spread_model=model_path, weather=today, forecast=forecast, online=False, days=2, min_fire_pixels=3000)
    assert result.cell_m == 375 and result.factor == 38 and result.fire_cells.shape == (6, 8)
    assert result.summary()["grid"] == "375 m cells" and len(result.forecast) == 2
    day1, day2 = seen
    assert day1.shape == (len(inputs), 6, 8)
    assert np.allclose(day1[1], 5) and np.allclose(day1[3], 8) and np.allclose(day1[4], 24) and np.allclose(day1[5], 40)
    assert np.allclose(day2[2], -8) and np.allclose(day2[3], 2)  # day 2: wind of day +1 (from north), forecast of day +2
    assert np.allclose(day2[4], 28 - 6)  # no daily mean given: max - 6
    assert np.array_equal(day2[9], day1[0])  # fire of the previous day


def test_registry_usable_inputs():
    from pathlib import Path

    from firespread.common.registry import ModelInfo

    assert ModelInfo(Path("a.pt"), "spread", ("fire", "fc_t2m", "aspect_sin"), cell_m=375.0).usable
    bad = ModelInfo(Path("b.pt"), "spread", ("fire", "erc", "pdsi"), cell_m=375.0)
    assert not bad.usable and bad.missing == ["erc", "pdsi"]
