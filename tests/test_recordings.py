"""Aufzeichnungen: md5-Pruefung beim Speichern und Umbau in Trainingszeilen."""

import hashlib
from datetime import date

import numpy as np
import pytest

from radar import recordings
from radar.recordings import DAY_COLUMNS, load_recordings, real_samples, save_day


def fake_day(hours: int = 8) -> str:
    rows = []
    for i in range(hours * 4):
        t = f"2026-12-07T{8 + i // 4:02d}:{15 * (i % 4):02d}Z"
        values = ["0.500", "3.0", "0.0", "120", "0.9"] + ["0.300"] * 20 + ["12"] * (len(DAY_COLUMNS) - 26)
        rows.append(",".join([t, *values]))
    return "\n".join(rows)


def test_save_checks_md5(tmp_path, monkeypatch):
    monkeypatch.setattr(recordings, "REC", tmp_path)
    body = fake_day()
    with pytest.raises(ValueError):
        save_day(date(2026, 12, 7), body, "0" * 32)
    save_day(date(2026, 12, 7), body, hashlib.md5(body.encode()).hexdigest())
    wide = load_recordings()
    assert len(wide) == 32
    # UTC 08:00 ist in Muenster 09:00 (Winterzeit)
    assert wide.index[0].hour == 9


def test_real_samples_use_measured_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(recordings, "REC", tmp_path)
    body = fake_day()
    save_day(date(2026, 12, 7), body, hashlib.md5(body.encode()).hexdigest())
    inputs = {"wifi_scale": {a: 24.0 for a in recordings.PARKING_IDS},
              "scooter_scale": {a: 6.0 for a in recordings.PARKING_IDS}, "wifi_city_scale": 240.0}
    s = real_samples(load_recordings(), np.random.default_rng(0), inputs)
    assert len(s) > 0
    assert s["anchor"].str.startswith("p__").all()
    assert (s["y"] == 0.3).all() and (s["parking_now"] == 0.5).all()
    assert (s["target"] - s["now"]).dt.total_seconds().max() <= 6 * 3600
    assert (s["wifi_local"] == 0.5).all() and (s["wifi_city"] == 0.5).all() and (s["scooters_local"] == 2).all()
    assert (s["bike_level"] == 0.9).all() and (s["live_known"] == 1).all()


def test_export_sql_stays_below_postgres_argument_limit():
    sql = recordings.export_sql(date(2026, 12, 7))
    assert sql.count("concat_ws(") >= 2
    for block in sql.split("concat_ws(',', ")[1:]:
        depth, args = 0, 1
        for ch in block:
            if ch == "(":
                depth += 1
            elif ch == ")":
                if depth == 0:
                    break
                depth -= 1
            elif ch == "," and depth == 0:
                args += 1
        assert args + 1 <= 100
    # alle Spalten kommen genau einmal und in fester Reihenfolge vor
    positions = [sql.index(f"'{c}'") for c in DAY_COLUMNS[1:]]
    assert positions == sorted(positions)
