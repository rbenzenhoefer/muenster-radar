"""Erzeugt den Trainingsdatensatz: Andrang 0..1 je Ort und Viertelstunde, Adventszeiten 2023-2026.

Was ist echt, was ist erfunden?
- ECHT: Radzaehlstellen (15-min-Werte der Stadt). Sie sind direkt Zielwerte der Orte vom Typ
  "bike" und liefern ausserdem den "Stadtpuls": wie lebhaft ein Tag insgesamt war
  (Feiertage, Regentage, Semesterbetrieb stecken da echt drin).
- ERFUNDEN, aber plausibel: Tagesprofile fuer Maerkte, Parkhaeuser, Einkaufsstrassen,
  Bahnhof und Ausgehviertel. Sie richten sich nach den echten Oeffnungszeiten und werden
  mit dem echten Stadtpuls skaliert.
- ABGELEITET: Wetter. Historische Wetterdaten sind aus dieser Umgebung nicht abrufbar.
  Regen wird deshalb aus echten Einbruechen im Radverkehr geschaetzt (Radfahrende
  meiden Regen), die Temperatur ist ein glatter Zufallsverlauf um 4 Grad C.

Ergebnis: data/processed/activity.csv.gz (lange Tabelle) und data/processed/context.csv.gz
(Stadtpuls, Wetter, Parkhaus-Mittel je Viertelstunde).
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from radar.config import (
    ANCHORS,
    BIKE_REFERENCE,
    BIKE_STATIONS,
    CITY_CENTER,
    any_market_open,
    market_open,
    shops_open,
)

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
SEED = 7
SEASONS = {  # 15.11. bis 31.12.; 2026 nur so weit, wie echte Radzaehldaten vorliegen
    2023: ("2023-11-15", "2023-12-31 23:45"),
    2024: ("2024-11-15", "2024-12-31 23:45"),
    2025: ("2025-11-15", "2025-12-31 23:45"),
    2026: ("2026-11-15", None),
}


def bump(hour: np.ndarray, center: float, width: float) -> np.ndarray:
    return np.exp(-0.5 * ((hour - center) / width) ** 2)


def load_bikes() -> pd.DataFrame:
    bikes = pd.read_csv(PROC / "bikes.csv.gz", parse_dates=["time"])
    wide = bikes.pivot_table(index="time", columns="anchor", values="count")
    return wide.sort_index()


def city_pulse(bikes: pd.DataFrame, index: pd.DatetimeIndex) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Echter Stadtpuls aus allen Radzaehlstellen.

    pulse:  Summe aller Stationen, 1 h geglaettet, auf 0..1 normiert (99. Perzentil = 1)
    day:    Tageslevel relativ zum typischen Wert dieses Wochentags (1.0 = normal)
    resid:  stuendliche Abweichung vom typischen Verlauf (negativ = weniger als ueblich)
    """
    total = bikes.reindex(index).sum(axis=1, min_count=4).interpolate(limit=8)
    smooth = total.rolling(4, center=True, min_periods=1).mean()
    pulse = (smooth / np.nanpercentile(smooth, 99)).clip(0, 1.2)

    frame = pd.DataFrame({"total": total, "wd": index.weekday, "slot": index.hour * 4 + index.minute // 15})
    typical = frame.groupby(["wd", "slot"])["total"].transform("median")
    daily = frame["total"].groupby(index.date).transform("sum")
    typical_daily = typical.groupby(index.date).transform("sum")
    day = (daily / typical_daily).clip(0.3, 1.6).fillna(1.0)
    resid = ((smooth - typical.rolling(4, center=True, min_periods=1).mean()) / (typical + 20)).fillna(0)
    return pulse.fillna(pulse.median()), day, resid


def derive_weather(index: pd.DatetimeIndex, resid: pd.Series, rng: np.random.Generator) -> pd.DataFrame:
    """Regen (mm/h) aus echten Radverkehrs-Einbruechen plus Zufallsschauern, Temperatur als glatter Zufallsverlauf."""
    hour = index.hour + index.minute / 60
    daylight = (hour >= 7) & (hour <= 21)
    dip = (-resid).clip(lower=0)
    # Nur deutliche Einbrueche tagsueber werden als Regen gelesen (nachts fahren eh kaum Leute)
    rain = np.where(daylight, np.clip((dip - 0.12) * 6, 0, 4), 0.0)
    # Dazu zufaellige Schauer (Muenster: an ~40 % der Dezembertage regnet es), damit das Modell
    # Regen nicht nur an Tagen sieht, an denen ohnehin wenig los war
    showers = np.zeros(len(index))
    starts = np.flatnonzero(rng.random(len(index)) < 0.012)
    for s0 in starts:
        length = rng.integers(4, 16)
        showers[s0 : s0 + length] = np.maximum(showers[s0 : s0 + length], rng.gamma(1.5, 0.8))
    rain = np.maximum(rain, showers)
    rain = pd.Series(rain, index=index).rolling(4, center=True, min_periods=1).mean().clip(0, 6)
    # Temperatur: AR(1) auf Stundenbasis um 4 Grad C, Tagesgang +-2.5 Grad C, Regen kuehlt leicht
    n = len(index)
    noise = rng.normal(0, 0.18, n)
    walk = np.zeros(n)
    for i in range(1, n):
        walk[i] = 0.995 * walk[i - 1] + noise[i]
    temp = 4 + 1.0 * walk + 2.5 * np.sin((hour - 9) / 24 * 2 * np.pi) - 0.6 * rain
    return pd.DataFrame({"temp_c": temp.round(1), "precip_mm": rain.round(2)}, index=index)


def profile(kind: str, t: pd.DatetimeIndex, ctx: pd.DataFrame, anchor, rng) -> np.ndarray:
    """Erfundenes, aber regelbasiertes Tagesprofil je Ortstyp (0..1)."""
    hour = np.asarray(t.hour + t.minute / 60, dtype=float)
    wd = np.asarray(t.weekday)
    days = [d.date() for d in t]
    shops = np.array([shops_open(d, h) for d, h in zip(days, hour)])
    # Weiche Variante: Andrang baut sich ueber ~1 h auf und ab statt als Stufe
    shops_soft = pd.Series(shops.astype(float)).rolling(5, center=True, min_periods=1).mean().to_numpy()
    markets_any = np.array([any_market_open(d, h) for d, h in zip(days, hour)])
    to_xmas = np.array([(date(d.year, 12, 24) - d).days for d in days])
    advent = np.clip(1 - to_xmas / 30, 0, 1)  # 0 = Ende November, 1 = Heiligabend
    rain = ctx["precip_mm"].to_numpy()
    cold = np.clip((2 - ctx["temp_c"].to_numpy()) / 8, 0, 1)
    day = ctx["day"].to_numpy()
    pulse = ctx["pulse"].to_numpy()
    weekend = np.select([wd == 5, wd == 6, wd == 4], [1.0, 0.75, 0.85], 0.62)

    if kind == "market":
        is_open = np.array([market_open(anchor, d, h) for d, h in zip(days, hour)])
        _, close = 11, np.where(np.isin(wd, (4, 5)), 21, 20)
        # Langsamer Anlauf mittags, Peak nach Feierabend 17-19 Uhr
        shape = 0.35 + 0.65 * bump(hour, 18.0, 2.2) + 0.25 * bump(hour, 13.5, 1.5)
        level = shape * weekend * (0.75 + 0.35 * advent) * day ** 0.6
        level *= 1 - 0.45 * np.tanh(rain)  # Regen leert die Maerkte
        level *= 1 + 0.08 * cold  # Gluehwein-Effekt bei Kaelte
        # Kurz nach Schluss ist noch etwas los (Abbau, letzte Gaeste)
        after = np.clip(1 - (hour - close) / 0.75, 0, 1) * (hour >= close)
        return np.where(is_open, level, 0.25 * level * after) + 0.02

    if kind == "parking":
        demand = 0.15 + shops_soft * (0.3 + 0.4 * bump(hour, 15.0, 2.5))
        demand = demand + np.where(markets_any, 0.25 * bump(hour, 18.0, 2.0), 0)
        demand *= weekend * (0.85 + 0.25 * advent) * day ** 0.5 * (1 + 0.15 * np.tanh(rain))  # Regen -> mehr Auto
        size = 1.3 - anchor.weight  # kleine Parkhaeuser sind schneller voll
        return 1 - np.exp(-2.2 * demand * size) + 0.05 * bump(hour, 3, 3)

    if kind == "shopping":
        base = 0.05 + 0.1 * markets_any + shops_soft * (0.35 + 0.55 * bump(hour, 15.5, 2.8))
        level = base * weekend * (0.8 + 0.3 * advent) * day ** 0.7 * (1 - 0.3 * np.tanh(rain))
        return 0.7 * level + 0.3 * pulse * np.maximum(shops_soft, markets_any)

    if kind == "transit":
        weekday = wd < 5
        commute = weekday * (0.8 * bump(hour, 7.8, 0.9) + 0.7 * bump(hour, 17.0, 1.3))
        # Besucher kommen mittags an und fahren abends heim, an Markttagen bis nach Marktschluss
        visitors = (0.35 * bump(hour, 11.5, 1.5) + 0.3 * bump(hour, 18.0, 2.0) + 0.35 * bump(hour, 21.0, 1.2) * markets_any) * weekend
        return np.clip(0.05 + commute + visitors * day, 0, 1) * (0.6 + 0.4 * pulse)

    if kind == "nightlife":
        night = np.where(hour < 6, hour + 24, hour)  # 0-6 Uhr gehoert zum Vorabend
        evening = bump(night, 22.5, 2.0)
        party = np.select([wd == 4, wd == 5, wd == 3], [1.0, 1.0, 0.7], 0.35)
        # Freitag/Samstag nach 0 Uhr zaehlt zum Vorabend: Sa 1 Uhr = Fr-Nacht
        prev = (wd - 1) % 7
        party = np.where(hour < 6, np.select([prev == 4, prev == 5, prev == 3], [1.0, 1.0, 0.7], 0.35), party)
        return 0.04 + 0.85 * evening * party * day ** 0.5 * (1 - 0.25 * np.tanh(rain))

    raise ValueError(kind)


def distance_m(lat: float, lng: float) -> float:
    dlat = (lat - CITY_CENTER[0]) * 111_320
    dlng = (lng - CITY_CENTER[1]) * 111_320 * np.cos(np.radians(CITY_CENTER[0]))
    return float(np.hypot(dlat, dlng))


def bike_level_yesterday(bikes: pd.DataFrame, index: pd.DatetimeIndex) -> np.ndarray:
    """ECHT: Radverkehr des Vortags an Neutor + Promenade relativ zum typischen Tag.

    Genau so rechnet es die App (Tagessumme der Zaehlstelle / Referenz, gemittelt).
    """
    by_dir = {v: k for k, v in BIKE_STATIONS.items()}
    ratios = []
    for directory, reference in BIKE_REFERENCE.items():
        daily = bikes[by_dir[directory]].groupby(bikes.index.date).sum(min_count=90)
        ratios.append(daily / reference)
    level = pd.concat(ratios, axis=1).mean(axis=1)
    yesterday = [d - pd.Timedelta(days=1) for d in index.normalize()]
    return level.reindex([d.date() for d in yesterday]).fillna(1.0).to_numpy()


def synthetic_inputs(wide: pd.DataFrame, rng: np.random.Generator, cov_wifi, cov_scoot) -> tuple:
    """ERFUNDEN, bis echte Aufzeichnungen da sind: WLAN-Geraete und Roller um jeden Ort.

    WLAN folgt dem Andrang am Ort (Geraete buchen sich ein, wo Menschen sind), Roller
    sammeln sich mit ~30 min Verzoegerung dort, wo Leute angekommen sind. Wie stark,
    haengt von der (erfundenen) Abdeckung des Ortes ab; ausserhalb 1 km gibt es keine Daten.
    """
    act = wide.rolling(2, min_periods=1).mean()
    n, m = act.shape
    # Alles relativ zum "voll"-Wert des Ortes (1.0 = so viel wie zu den vollsten Zeiten)
    wifi = cov_wifi * (0.08 + act.to_numpy()) + rng.normal(0, 0.06, (n, m)) * (cov_wifi > 0)
    lag = wide.shift(2).bfill().to_numpy()
    scoot = cov_scoot * (0.35 + 0.6 * lag) + rng.normal(0, 0.08, (n, m)) * (cov_scoot > 0)
    central = [a.id for a in ANCHORS if distance_m(a.lat, a.lng) <= 1000 and a.kind != "bike"]
    city = 0.15 + 0.85 * wide[central].mean(axis=1).to_numpy() + rng.normal(0, 0.04, n)
    as_frame = lambda v: pd.DataFrame(np.clip(v, 0, None), index=wide.index, columns=wide.columns)  # noqa: E731
    return as_frame(wifi), as_frame(scoot), np.clip(city, 0, None)


def main() -> None:
    rng = np.random.default_rng(SEED)
    bikes = load_bikes()
    frames, contexts = [], []
    cov_rng = np.random.default_rng(SEED + 1)  # Abdeckung je Ort: fest ueber alle Saisons
    near = np.array([distance_m(a.lat, a.lng) <= 1000 for a in ANCHORS])
    cov_wifi = np.where(near, cov_rng.uniform(0.6, 1.1, len(ANCHORS)), 0.0)
    cov_scoot = np.where(near, cov_rng.uniform(0.6, 1.1, len(ANCHORS)), 0.0)
    input_frames = []
    for year, (start, end) in SEASONS.items():
        end = end or str(bikes.index.max())
        index = pd.date_range(start, end, freq="15min")
        pulse, day, resid = city_pulse(bikes, index)
        weather = derive_weather(index, resid, rng)
        ctx = weather.assign(pulse=pulse.to_numpy(), day=day.to_numpy())
        bike_norm = bikes.reindex(index)
        rows = {}
        for anchor in ANCHORS:
            if anchor.kind == "bike":
                series = bike_norm[anchor.id]
                scale = np.nanpercentile(bikes[anchor.id], 99)
                value = (series / scale).interpolate(limit=8).to_numpy()
            else:
                value = profile(anchor.kind, index, ctx, anchor, rng)
                # Messrauschen + eigene "Laune" jedes Ortes (AR(1)), damit nicht alles synchron ist
                mood = np.zeros(len(index))
                eps = rng.normal(0, 0.02, len(index))
                for i in range(1, len(index)):
                    mood[i] = 0.97 * mood[i - 1] + eps[i]
                value = value * (1 + mood) + rng.normal(0, 0.025, len(index))
            rows[anchor.id] = np.clip(value, 0, 1)
        wide = pd.DataFrame(rows, index=index)
        # Live-Signal, das die App wirklich hat: mittlere Belegung aller Parkhaeuser
        parking_cols = [a.id for a in ANCHORS if a.kind == "parking"]
        ctx["parking_now"] = wide[parking_cols].mean(axis=1)
        wifi_local, scoot_local, wifi_city = synthetic_inputs(wide, rng, cov_wifi, cov_scoot)
        ctx["wifi_city"] = wifi_city
        ctx["bike_level"] = bike_level_yesterday(bikes, index)
        ctx["season"] = year
        inputs = pd.concat(
            {"wifi_local": wifi_local.stack(future_stack=True), "scooters_local": scoot_local.stack(future_stack=True)},
            axis=1,
        )
        inputs.index.names = ["time", "anchor"]
        input_frames.append(inputs.reset_index())
        contexts.append(ctx)
        long = wide.stack(future_stack=True).rename("activity").reset_index()
        long.columns = ["time", "anchor", "activity"]
        long["season"] = year
        frames.append(long)
        print(f"  Saison {year}: {len(index)} Viertelstunden x {len(ANCHORS)} Orte")

    activity = pd.concat(frames, ignore_index=True).dropna()
    context = pd.concat(contexts).rename_axis("time").reset_index()
    activity.to_csv(PROC / "activity.csv.gz", index=False, float_format="%.4f")
    pd.concat(input_frames, ignore_index=True).to_csv(PROC / "inputs.csv.gz", index=False, float_format="%.4f")
    context.to_csv(PROC / "context.csv.gz", index=False, float_format="%.4f")
    print(f"-> activity.csv.gz: {len(activity)} Zeilen; context.csv.gz: {len(context)} Zeilen")


if __name__ == "__main__":
    main()
