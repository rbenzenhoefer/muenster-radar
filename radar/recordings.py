"""Echte Aufzeichnungen der App (Tabelle `readings`) als Trainingsdaten.

Die App schreibt alle 5 Minuten eine Zeile. Der taegliche Lauf holt sie per SQL in
Viertelstunden gemittelt und legt je Tag eine kleine CSV ab:

    data/recordings/YYYY-MM-DD.csv   Spalten: time_utc, Eingaben, parking_occ__<parkhaus> ...

Diese Dateien werden mit ins Repo eingecheckt, damit der Verlauf waechst, auch wenn
jeder Lauf nur die letzten Tage abfragt.

Was daraus wird:
- `parking_occ__<slug>` -> echter Zielwert fuer den Anker `p__<slug>` (Belegung 0..1)
- `parking_occupancy`   -> Eingabe "Parkhausbelegung jetzt"
- `weather_*`           -> Wetter-Eingaben (Niederschlag ist eine 15-min-Menge -> x4 = mm/h)
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from radar.config import ANCHORS
from radar.features import MAX_HORIZON_H

ROOT = Path(__file__).resolve().parents[1]
REC = ROOT / "data" / "recordings"
INPUT_COLUMNS = (
    "parking_occupancy",
    "weather_temperature_c",
    "weather_precipitation_mm",
    "wifi_clients",  # WLAN-Geraete im 1-km-Umkreis (= Eingabe wifi_city)
    "radar_bike_level",  # Radverkehr gestern relativ zu normal (ab v1.1 von der App aufgezeichnet)
)
PARKING_IDS = {a.id for a in ANCHORS if a.kind == "parking"}
# Je Ort aufgezeichnete Live-Eingaben (ab v1.1), fuer alle Orte: daraus entstehen die
# "voll"-Massstaebe je Ort; als Trainingszeilen dienen die Parkhaeuser (nur dort gibt es Zielwerte)
LOCAL_INPUTS = tuple(f"radar_{kind}__{a.id}" for a in ANCHORS for kind in ("wifi", "scooters"))


# Feste Spaltenreihenfolge der Tagesdateien: kompakt, damit eine Tagesabfrage klein bleibt
LOT_SLUGS = tuple(sorted(a.id.removeprefix("p__") for a in ANCHORS if a.kind == "parking"))
DAY_COLUMNS = ("time_utc", *INPUT_COLUMNS, *(f"parking_occ__{s}" for s in LOT_SLUGS), *LOCAL_INPUTS)
SQL_BLOCK = 60  # Spalten je concat_ws-Aufruf (Postgres-Grenze: 100 Argumente inkl. Trennzeichen)


def export_sql(day: date) -> str:
    """SQL fuer genau einen UTC-Tag. Antwort: eine Zeile mit `csv` (Viertelstunden, feste Spalten,
    ~10 KB) und `md5` darueber, damit beim Abspeichern kein Zeichen verloren gehen kann."""
    start, end = day.isoformat(), (day + timedelta(days=1)).isoformat()
    exprs = [f"coalesce(round(avg((\"values\"->>'{c}')::numeric), 3)::text, '')" for c in DAY_COLUMNS[1:]]
    # Postgres erlaubt hoechstens 100 Argumente je Funktionsaufruf: Spalten in Bloecke teilen und die
    # Bloecke verketten. Jeder Block ist nie NULL, die CSV-Zeile bleibt also Zeichen fuer Zeichen gleich.
    blocks = [exprs[i : i + SQL_BLOCK] for i in range(0, len(exprs), SQL_BLOCK)]
    cols = ", ".join(f"concat_ws(',', {', '.join(b)})" for b in blocks)
    return f"""with slots as (
  select to_char(date_bin('15 minutes', recorded_at, timestamptz '2026-01-01 00:00+00') at time zone 'UTC',
                 'YYYY-MM-DD"T"HH24:MI"Z"') as t,
         concat_ws(',', {cols}) as line
  from public.readings
  where recorded_at >= timestamptz '{start} 00:00+00' and recorded_at < timestamptz '{end} 00:00+00'
  group by 1
), body as (select coalesce(string_agg(t || ',' || line, E'\\n' order by t), '') as csv from slots)
select csv, md5(csv) as md5, (select count(*) from slots) as slots from body;"""


def save_day(day: date, csv_text: str, md5: str) -> Path:
    """Text aus der SQL-Zelle `csv` pruefen (md5) und als Tagesdatei speichern."""
    import hashlib

    body = csv_text.strip("\n")
    got = hashlib.md5(body.encode()).hexdigest()
    if got != md5:
        raise ValueError(f"md5 passt nicht ({got} statt {md5}) – Abfrage wiederholen")
    REC.mkdir(parents=True, exist_ok=True)
    target = REC / f"{day.isoformat()}.csv"
    target.write_text(",".join(DAY_COLUMNS) + "\n" + (body + "\n" if body else ""))
    return target


def load_recordings() -> pd.DataFrame:
    """Alle Tagesdateien -> breite Tabelle, Index = lokale Zeit (Europe/Berlin, ohne Zone)."""
    files = sorted(REC.glob("*.csv"))
    frames = [pd.read_csv(f) for f in files]
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame()
    wide = pd.concat(frames, ignore_index=True)
    wide.index = (
        pd.to_datetime(wide.pop("time_utc"), utc=True).dt.tz_convert("Europe/Berlin").dt.tz_localize(None)
    )
    return wide[~wide.index.duplicated(keep="last")].sort_index()


def real_input_days(wide: pd.DataFrame) -> int:
    """An wie vielen Tagen die App die v1.1-Eingaben (WLAN/Roller je Ort) schon aufgezeichnet hat."""
    cols = [c for c in wide.columns if c.startswith("radar_wifi__")] if not wide.empty else []
    if not cols:
        return 0
    has = wide[cols].notna().any(axis=1)
    return int(pd.Series(wide.index[has].date).nunique())


def scales(wide: pd.DataFrame) -> dict:
    """'Voll'-Massstab je Ort = 95. Perzentil der echten Zaehlwerte (erst ab einem Tag Daten)."""
    from radar.config import SCALE_MIN, WIFI_CITY_SCALE_MIN

    out: dict = {"wifi_scale": {}, "scooter_scale": {}}
    if real_input_days(wide) < 1:
        return out
    for a in ANCHORS:
        for kind, key in (("wifi", "wifi_scale"), ("scooters", "scooter_scale")):
            col = f"radar_{kind}__{a.id}"
            if col in wide and wide[col].notna().sum() >= 48 and wide[col].max() > 0:
                out[key][a.id] = round(max(SCALE_MIN, float(wide[col].quantile(0.95))), 2)
    if "wifi_clients" in wide and wide["wifi_clients"].notna().sum() >= 48:
        out["wifi_city_scale"] = round(max(WIFI_CITY_SCALE_MIN, float(wide["wifi_clients"].quantile(0.95))), 1)
    return out


def real_samples(
    wide: pd.DataFrame, rng: np.random.Generator, inputs: dict | None = None, per_slot: int = 3
) -> pd.DataFrame:
    """Trainingszeilen aus echten Messungen, gleiche Spalten wie train.build_samples.

    Ziel: Belegung eines Parkhauses zur Zielzeit. Eingabe "jetzt": gemessene Gesamtbelegung
    zur Zeit jetzt = Ziel - h. Nur Zeilen, fuer die beides gemessen ist.
    """
    if wide.empty or "parking_occupancy" not in wide:
        return pd.DataFrame()
    targets = [c for c in wide.columns if c.startswith("parking_occ__")]
    rows = []
    for column in targets:
        anchor = "p__" + column.removeprefix("parking_occ__")
        if anchor not in PARKING_IDS:
            continue  # Parkhaus kennt das Modell nicht (neu im Feed) -> ignorieren
        series = wide[column].dropna()
        for _ in range(per_slot):
            h = rng.choice(np.arange(0, MAX_HORIZON_H + 0.01, 0.25), size=len(series))
            rows.append(pd.DataFrame({"target": series.index, "anchor": anchor, "h": h, "y": series.to_numpy()}))
    if not rows:
        return pd.DataFrame()
    s = pd.concat(rows, ignore_index=True)
    s["now"] = s["target"] - pd.to_timedelta(s["h"], unit="h")
    s["parking_now"] = wide["parking_occupancy"].reindex(s["now"]).to_numpy()
    temp = wide.get("weather_temperature_c", pd.Series(dtype=float)).ffill(limit=8)
    rain = wide.get("weather_precipitation_mm", pd.Series(dtype=float)).ffill(limit=8) * 4
    s["temp_c"] = temp.reindex(s["target"]).to_numpy() if len(temp) else np.nan
    s["precip_mm"] = rain.reindex(s["target"]).to_numpy() if len(rain) else np.nan
    s["temp_c"] = s["temp_c"].fillna(4.0)  # fehlt das Wetter kurz, Saisonmittel statt Zeile verwerfen
    s["precip_mm"] = s["precip_mm"].fillna(0.0)
    # v1.1-Eingaben zum Zeitpunkt JETZT, relativ wie in der App (radar.features.live_relative);
    # fehlen sie (Aufzeichnung vor dem Update), wird die Zeile verworfen
    from radar.features import live_relative

    inputs = inputs or {}
    key_rows = wide.reindex(s["now"])
    raw_city = key_rows["wifi_clients"].to_numpy() if "wifi_clients" in wide else np.full(len(s), np.nan)
    s["bike_level"] = key_rows["radar_bike_level"].to_numpy() if "radar_bike_level" in wide else np.nan
    raw_wifi = np.full(len(s), np.nan)
    raw_scoot = np.full(len(s), np.nan)
    for anchor in s["anchor"].unique():
        rows = (s["anchor"] == anchor).to_numpy()
        for kind, target in (("wifi", raw_wifi), ("scooters", raw_scoot)):
            name = f"radar_{kind}__{anchor}"
            if name in wide:
                target[rows] = wide[name].reindex(s.loc[rows, "now"]).to_numpy()
    rel = [
        live_relative(inputs, a, w, sc, c) if not (np.isnan(w) or np.isnan(sc) or np.isnan(c)) else (np.nan,) * 4
        for a, w, sc, c in zip(s["anchor"], raw_wifi, raw_scoot, raw_city)
    ]
    cols = ("wifi_local", "wifi_city", "scooters_local", "live_known")
    for col, values in zip(cols, zip(*rel) if rel else [()] * 4):
        s[col] = np.array(values, dtype=float)
    s["season"] = 9999  # Kennzeichen "echt"
    return s.dropna(
        subset=["parking_now", "y", "wifi_city", "bike_level", "wifi_local", "scooters_local"]
    ).reset_index(drop=True)
