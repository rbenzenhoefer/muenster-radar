"""Merkmale (Inputs) des Modells. ts/radarModel.ts baut exakt denselben Vektor nach.

Eine Zeile beschreibt die Frage: "Wie voll ist Ort X in h Stunden?"
Bekannt ist dabei nur, was die App live auch kennt:
  - der Ort (welcher, welcher Typ)
  - die Zielzeit (Uhrzeit, Wochentag, Markt/Laden offen, Abstand zu Weihnachten)
  - das Wetter zur Zielzeit (in der App: die stuendliche Vorhersage)
  - die Belegung der Parkhaeuser JETZT (in der App: live aus dem Parkleitsystem)
  - der Vorhersageabstand h (0 = "jetzt schaetzen", bis 6 h)
  - ab v1.1 JETZT: WLAN-Geraete und abgestellte Leihroller im 250-m-Umkreis des Ortes,
    WLAN-Geraete in der ganzen Altstadt und der Radverkehr von gestern (relativ zu normal)
"""

from __future__ import annotations

import math
from datetime import date, datetime

import numpy as np

from radar.config import ANCHORS, INPUT_CAP, KINDS, any_market_open, market_open, shops_open

ANCHOR_INDEX = {a.id: i for i, a in enumerate(ANCHORS)}
MAX_HORIZON_H = 6.0

FEATURE_NAMES = (
    [f"anchor={a.id}" for a in ANCHORS]
    + [f"kind={k}" for k in KINDS]
    + ["hour_sin", "hour_cos", "hour_sin2", "hour_cos2"]
    + [f"weekday={d}" for d in range(7)]
    + ["market_open_here", "any_market_open", "shops_open"]
    + ["advent", "after_christmas"]
    + ["temp_c_10", "precip_log"]
    + ["horizon"]
    + ["parking_now"]
    + ["now_hour_sin", "now_hour_cos", "now_hour_sin2", "now_hour_cos2"]
    + ["wifi_local", "wifi_city", "scooters_local", "bike_level", "live_known"]
)
N_FEATURES = len(FEATURE_NAMES)


def harmonics(hour: float) -> list[float]:
    angle = 2 * math.pi * hour / 24
    return [math.sin(angle), math.cos(angle), math.sin(2 * angle), math.cos(2 * angle)]


def advent_progress(day: date) -> tuple[float, float]:
    to_xmas = (date(day.year, 12, 24) - day).days
    return min(1.0, max(0.0, 1 - to_xmas / 30)), float(to_xmas < 0)


def feature_vector(
    anchor_id: str,
    target: datetime,
    horizon_h: float,
    temp_c: float,
    precip_mm: float,
    parking_now: float,
    wifi_local: float = 0.0,
    wifi_city: float = 0.0,
    scooters_local: float = 0.0,
    bike_level: float = 1.0,
    live_known: float = 0.0,
) -> np.ndarray:
    """Ein Merkmalsvektor. target ist lokale Zeit (Europe/Berlin), ohne Zeitzone.

    wifi_local, wifi_city, scooters_local sind RELATIVE Werte (Zaehlwert / Massstab des Ortes,
    siehe live_relative), bike_level ein Verhaeltnis (1.0 = normaler Tag).
    """
    anchor = ANCHORS[ANCHOR_INDEX[anchor_id]]
    x = np.zeros(N_FEATURES)
    x[ANCHOR_INDEX[anchor_id]] = 1
    o = len(ANCHORS)
    x[o + KINDS.index(anchor.kind)] = 1
    o += len(KINDS)
    hour = target.hour + target.minute / 60
    x[o : o + 4] = harmonics(hour)
    o += 4
    x[o + target.weekday()] = 1
    o += 7
    day = target.date()
    x[o] = float(market_open(anchor, day, hour))
    x[o + 1] = float(any_market_open(day, hour))
    x[o + 2] = float(shops_open(day, hour))
    o += 3
    x[o : o + 2] = advent_progress(day)
    o += 2
    x[o] = temp_c / 10
    x[o + 1] = math.log1p(max(0.0, precip_mm))
    o += 2
    x[o] = horizon_h / MAX_HORIZON_H
    x[o + 1] = parking_now
    o += 2
    now_hour = (hour - horizon_h) % 24
    x[o : o + 4] = harmonics(now_hour)
    o += 4
    x[o] = min(INPUT_CAP, wifi_local)
    x[o + 1] = min(INPUT_CAP, wifi_city)
    x[o + 2] = min(INPUT_CAP, scooters_local)
    x[o + 3] = min(INPUT_CAP, bike_level)
    x[o + 4] = live_known
    return x


def live_relative(inputs: dict, anchor_id: str, wifi: float, scooters: float, wifi_city: float) -> tuple:
    """Rohe Zaehlwerte -> (wifi_local, wifi_city, scooters_local, live_known), wie die App.

    Gibt es fuer den Ort noch keinen echten Massstab, sind die drei Werte 0 und live_known 0:
    das Modell weiss dann, dass es WLAN/Roller dort nicht kennt, und schaetzt ohne sie.
    """
    ws = inputs.get("wifi_scale", {}).get(anchor_id)
    ss = inputs.get("scooter_scale", {}).get(anchor_id)
    cs = inputs.get("wifi_city_scale")
    if not (ws and ss and cs):
        return 0.0, 0.0, 0.0, 0.0
    return wifi / ws, wifi_city / cs, scooters / ss, 1.0
