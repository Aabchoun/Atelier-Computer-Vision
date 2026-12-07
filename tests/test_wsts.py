import numpy as np

from firespread.io.wsts import LAYERS, RAW_BANDS, augment, consecutive_pairs, convert_day, layer_rows, sample_inputs


def _raw(h=20, w=30):
    raw = np.zeros((len(RAW_BANDS), h, w), np.float32)
    raw[RAW_BANDS.index("Elevation")] = 500.0
    raw[RAW_BANDS.index("Maximum temperature")] = 303.15  # K
    raw[RAW_BANDS.index("Forecast: Temperature")] = 25.0  # degC
    raw[RAW_BANDS.index("Wind speed")] = 5.0
    raw[RAW_BANDS.index("Wind direction")] = 90.0  # from the east
    raw[RAW_BANDS.index("NDVI")] = 5000.0  # x 1e4
    af = np.full((h, w), np.nan, np.float32)
    af[5, 7] = 1330.0
    raw[RAW_BANDS.index("Active fire")] = af
    return raw


def test_convert_day_units_and_fire():
    x = dict(zip(LAYERS, convert_day(_raw())))
    assert x["fire"].sum() == 1 and x["fire"][5, 7] == 1
    assert np.allclose(x["t2m"], 30.0) and np.allclose(x["fc_t2m"], 25.0)
    assert np.allclose(x["wind_u"], -5.0, atol=1e-4) and np.allclose(x["wind_v"], 0.0, atol=1e-4)  # blowing west
    assert np.allclose(x["ndvi"], 0.5)
    assert np.allclose(x["slope"], 0.0)


def test_augment_turns_wind_with_the_map():
    inputs = ["wind_u", "wind_v"]
    x = np.stack([np.full((4, 4), -5.0), np.zeros((4, 4))]).astype(np.float32)  # towards the west

    class OneTurn:  # rotate once, no mirror
        def integers(self, n):
            return 1

        def random(self):
            return 0.9

    xa, _ = augment(x, np.zeros((4, 4), np.float32), inputs, OneTurn())
    assert np.allclose(xa[0], 0.0) and np.allclose(xa[1], -5.0)  # west turned 90 deg counter-clockwise = south


def test_pairs_and_history():
    assert consecutive_pairs(["2020-07-01", "2020-07-02", "2020-07-04", "2020-07-05"]) == [0, 2]
    arr = np.zeros((3, len(LAYERS), 4, 4), np.float32)
    arr[0, LAYERS.index("fire"), 1, 1] = 1
    x = sample_inputs(arr, 1, layer_rows(["fire", "fire_prev1", "fire_prev2"]))
    assert x[1, 1, 1] == 1 and x[0].sum() == 0 and x[2].sum() == 0
