"""Schnelle Checks: Kalender stimmt, und die vektorisierte Merkmalsberechnung im Training
liefert exakt dasselbe wie features.feature_vector (das ist die Vorlage fuer TypeScript).

Start:  python -m pytest -q
"""

from datetime import date, datetime

import numpy as np
import pandas as pd

from radar.config import ANCHORS, market_open, market_season, shops_open
from radar.features import N_FEATURES, feature_vector
from radar.train import featurize


def test_market_seasons_match_official_dates():
    assert market_season(2025)[0] == date(2025, 11, 24)
    assert market_season(2026)[0] == date(2026, 11, 23)
    assert market_season(2026, closes_early=True)[1] == date(2026, 12, 22)


def test_opening_hours():
    lamberti = next(a for a in ANCHORS if a.id == "m_lamberti")
    saturday = date(2026, 12, 12)
    assert market_open(lamberti, saturday, 20.5)  # Sa bis 21 Uhr
    assert not market_open(lamberti, date(2026, 12, 8), 20.5)  # Di nur bis 20 Uhr
    assert not market_open(lamberti, date(2026, 12, 23), 15)  # Lamberti schliesst am 22.
    assert not shops_open(date(2026, 12, 6), 12)  # Sonntag


def test_featurize_equals_reference():
    rng = np.random.default_rng(0)
    rows = []
    for _ in range(200):
        anchor = ANCHORS[rng.integers(len(ANCHORS))].id
        target = pd.Timestamp("2026-11-20") + pd.Timedelta(minutes=15 * int(rng.integers(0, 40 * 96)))
        rows.append(
            {
                "anchor": anchor,
                "target": target,
                "h": float(rng.choice(np.arange(0, 6.01, 0.25))),
                "temp_c": float(rng.normal(3, 3)),
                "precip_mm": float(abs(rng.normal(0, 1))),
                "parking_now": float(rng.random()),
                "wifi_local": float(rng.uniform(0, 4)),
                "wifi_city": float(rng.uniform(0, 4)),
                "scooters_local": float(rng.uniform(0, 4)),
                "bike_level": float(rng.uniform(0.2, 1.5)),
                "live_known": float(rng.integers(0, 2)),
            }
        )
    frame = pd.DataFrame(rows)
    fast = featurize(frame)
    for i, r in frame.iterrows():
        ref = feature_vector(
            r["anchor"], r["target"].to_pydatetime(), r["h"], r["temp_c"], r["precip_mm"], r["parking_now"],
            r["wifi_local"], r["wifi_city"], r["scooters_local"], r["bike_level"], r["live_known"],
        )
        assert ref.shape == (N_FEATURES,)
        np.testing.assert_allclose(fast[i], ref, atol=1e-5, err_msg=f"Zeile {i}")


def test_feature_vector_has_one_hot_anchor():
    x = feature_vector("m_aegidii", datetime(2026, 12, 12, 18, 0), 1.0, 3.0, 0.0, 0.6)
    assert x[: len(ANCHORS)].sum() == 1
