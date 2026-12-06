"""Alle Orte und Kalenderregeln, die Simulation, Training und App gemeinsam nutzen.

Koordinaten sind auf etwa 50-100 m genau (aus Karten abgelesen), das reicht fuer
eine Heatmap mit 300-m-Kernen. Jede Zeile hier landet ueber export.py auch in der
App, damit Python und TypeScript garantiert dieselben Orte kennen.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

CITY_CENTER = (51.9625, 7.6275)  # Prinzipalmarkt, wie in der App (src/lib/geo.ts)

# Ortstypen bestimmen das Tagesprofil in der Simulation und sind ein Modell-Input.
KINDS = ("market", "parking", "shopping", "transit", "nightlife", "bike")


@dataclass(frozen=True)
class Anchor:
    id: str
    name: str
    kind: str
    lat: float
    lng: float
    weight: float  # relative Groesse (z. B. Flaeche, Kapazitaet) fuer die Heatmap
    radius_m: float  # Reichweite des Gauss-Kerns auf der Karte
    closes_early: bool = False  # nur Maerkte: Lamberti und Giebelhueuskes schliessen am 22.12.


ANCHORS: tuple[Anchor, ...] = (
    # --- Die sechs Weihnachtsmaerkte (stadt-muenster.de/weihnachtsmarkt, Saison 2026) ---
    Anchor("m_lamberti", "Lichtermarkt St. Lamberti", "market", 51.9632, 7.6286, 1.0, 160, closes_early=True),
    Anchor("m_rathaus", "Weihnachtsmarkt am Rathaus", "market", 51.9617, 7.6279, 0.9, 150),
    Anchor("m_kiepenkerl", "Kiepenkerl", "market", 51.9647, 7.6263, 0.8, 150),
    Anchor("m_aegidii", "Aegidiimarkt", "market", 51.9590, 7.6228, 0.9, 160),
    Anchor("m_giebelhueuskes", "Giebelhüüskesmarkt (Überwasser)", "market", 51.9650, 7.6214, 0.8, 150, closes_early=True),
    Anchor("m_xms", "X-MS Weihnachtsmarkt (Harsewinkelplatz)", "market", 51.9643, 7.6236, 0.6, 140),
    # --- Parkhaeuser: Namen exakt wie im Parkleitsystem. In der Heatmap nur schwach gewichtet
    #     (0.15): ein volles Parkhaus heisst volle Autos, nicht viele Menschen an genau der Stelle., Koordinaten aus OpenStreetMap
    #     (src/lib/sources/parking-locations.ts der App). id = "p__" + Spalten-Slug der App,
    #     so passt parking_occ__<slug> aus der Zeitreihe direkt zum Ort.
    Anchor("p__parkhaus_cineplex", "Parkhaus Cineplex", "parking", 51.94987, 7.63606, 0.15, 130),
    Anchor("p__halle_muensterland_p1", "Halle Münsterland P1", "parking", 51.94903, 7.63691, 0.15, 130),
    Anchor("p__parkhaus_stadthaus_3", "Parkhaus Stadthaus 3", "parking", 51.94939, 7.64103, 0.15, 130),
    Anchor("p__parkhaus_coesfelder_kreuz", "Parkhaus Coesfelder Kreuz", "parking", 51.96597, 7.60114, 0.15, 130),
    Anchor("p__parkhaus_alter_steinweg", "Parkhaus Alter Steinweg", "parking", 51.96217, 7.63223, 0.15, 130),
    Anchor("p__parkplatz_hoerster_platz", "Parkplatz Hörster Platz", "parking", 51.96447, 7.63223, 0.15, 130),
    Anchor("p__parkhaus_theater", "Parkhaus Theater", "parking", 51.96607, 7.62654, 0.15, 130),
    Anchor("p__parkplatz_hafenmarkt", "Parkplatz Hafenmarkt", "parking", 51.95251, 7.6447, 0.15, 130),
    Anchor("p__tiefgarage_hafenmarkt", "Tiefgarage Hafenmarkt", "parking", 51.95186, 7.64513, 0.15, 130),
    Anchor("p__parkhaus_aegidii", "Parkhaus Aegidii", "parking", 51.96046, 7.62299, 0.15, 130),
    Anchor("p__parkplatz_georgskommende", "Parkplatz Georgskommende", "parking", 51.9595, 7.61936, 0.15, 130),
    Anchor("p__parkplatz_busparkplatz", "Parkplatz Busparkplatz", "parking", 51.96574, 7.61689, 0.15, 130),
    Anchor("p__parkplatz_schlossplatz_nord", "Parkplatz Schlossplatz Nord", "parking", 51.96445, 7.61698, 0.15, 130),
    Anchor("p__parkplatz_schlossplatz_sued", "Parkplatz Schlossplatz Süd", "parking", 51.96269, 7.61693, 0.15, 130),
    Anchor("p__parkhaus_bahnhofstrasse", "Parkhaus Bahnhofstraße", "parking", 51.95523, 7.63293, 0.15, 130),
    Anchor("p__parkhaus_bremer_platz", "Parkhaus Bremer Platz", "parking", 51.95791, 7.6377, 0.15, 130),
    Anchor("p__parkhaus_engelenschanze", "Parkhaus Engelenschanze", "parking", 51.95576, 7.63145, 0.15, 130),
    Anchor("p__parkhaus_galeria", "Parkhaus Galeria", "parking", 51.96073, 7.63027, 0.15, 130),
    Anchor("p__parkhaus_muenster_arkaden", "Parkhaus Münster-Arkaden", "parking", 51.95988, 7.62629, 0.15, 130),
    Anchor("p__parkhaus_stubengasse", "Parkhaus Stubengasse", "parking", 51.95999, 7.62967, 0.15, 130),
    # --- Einkaufsstrassen ---
    Anchor("s_ludgeri", "Ludgeristraße", "shopping", 51.9600, 7.6280, 0.9, 130),
    Anchor("s_salz", "Salzstraße", "shopping", 51.9615, 7.6310, 0.7, 130),
    Anchor("s_prinzipal", "Prinzipalmarkt", "shopping", 51.9625, 7.6275, 1.0, 130),
    Anchor("s_rothenburg", "Rothenburg", "shopping", 51.9596, 7.6260, 0.6, 110),
    Anchor("s_bogen", "Bogenstraße / Spiekerhof", "shopping", 51.9640, 7.6270, 0.5, 110),
    # --- Ankunftsknoten ---
    Anchor("t_hbf", "Hauptbahnhof", "transit", 51.9565, 7.6355, 1.0, 180),
    Anchor("t_eisenbahn", "Bushaltestelle Eisenbahnstraße", "transit", 51.9590, 7.6340, 0.4, 120),
    Anchor("t_ludgeriplatz", "Ludgeriplatz", "transit", 51.9555, 7.6265, 0.4, 130),
    Anchor("t_domplatz", "Domplatz (Bus)", "transit", 51.9629, 7.6253, 0.5, 120),
    # --- Abendviertel ---
    Anchor("n_kuhviertel", "Kuhviertel", "nightlife", 51.9655, 7.6235, 0.8, 160),
    Anchor("n_hafen", "Hafen / Kreativkai", "nightlife", 51.9490, 7.6410, 0.7, 200),
    Anchor("n_jovel", "Hansaviertel", "nightlife", 51.9570, 7.6430, 0.4, 180),
    # --- Radzaehlstellen (echte Daten, od-ms/radverkehr-zaehlstellen) ---
    Anchor("b_neutor", "Radzählstelle Neutor", "bike", 51.9672, 7.6178, 0.5, 150),
    Anchor("b_promenade", "Radzählstelle Promenade (Salzstraße)", "bike", 51.9608, 7.6355, 0.5, 150),
    Anchor("b_huefferstr", "Radzählstelle Hüfferstraße", "bike", 51.9612, 7.6120, 0.4, 150),
    Anchor("b_warendorfer", "Radzählstelle Warendorfer Straße", "bike", 51.9640, 7.6440, 0.4, 150),
    Anchor("b_wolbecker", "Radzählstelle Wolbecker Straße", "bike", 51.9560, 7.6420, 0.4, 150),
    Anchor("b_gartenstr", "Radzählstelle Gartenstraße", "bike", 51.9700, 7.6360, 0.4, 150),
    Anchor("b_hammer", "Radzählstelle Hammer Straße", "bike", 51.9500, 7.6290, 0.4, 150),
)

# --- Live-Eingaben ab v1.1 (die App rechnet sie genauso; Werte landen im Modell-Bundle) ---
LOCAL_RADIUS_M = 250  # WLAN-Geraete und Leihroller im Umkreis eines Ortes
# Eingaben sind RELATIV: Zaehlwert / "voll"-Wert des Ortes (95. Perzentil der echten Aufzeichnung).
# Solange fuer einen Ort noch kein echter Massstab existiert, bekommt das Modell einen neutralen
# Wert (den typischen Wert) – WLAN/Roller wirken dort dann einfach noch nicht.
SCALE_MIN = 3.0  # kleinster Massstab, damit 1 Geraet nicht gleich "voll" bedeutet
WIFI_CITY_SCALE_MIN = 50.0
INPUT_CAP = 3.0
# Radverkehr gestern relativ zum typischen Tag: Median der Tagessummen Nov/Dez 2023-2025
BIKE_REFERENCE = {"100035541": 12042.0, "100031297": 14903.0}  # Neutor, Promenade

# Verzeichnisnamen im Repository der Stadt (site_min.json)
BIKE_STATIONS = {
    "b_neutor": "100035541",
    "b_promenade": "100031297",
    "b_huefferstr": "100034982",
    "b_warendorfer": "100034983",
    "b_wolbecker": "100020113",
    "b_gartenstr": "100034978",
    "b_hammer": "100034980",
}


def first_advent(year: int) -> date:
    """1. Advent = vierter Sonntag vor dem 25.12."""
    christmas = date(year, 12, 25)
    last_sunday = christmas - timedelta(days=(christmas.weekday() + 1) % 7 or 7)
    return last_sunday - timedelta(weeks=3)


def market_season(year: int, closes_early: bool = False) -> tuple[date, date]:
    """Muenster eroeffnet am Montag nach Totensonntag (= 1. Advent - 6 Tage), Ende 23.12.

    Gegen die Termine geprueft: 27.11.2023, 25.11.2024, 24.11.2025, 23.11.2026.
    """
    start = first_advent(year) - timedelta(days=6)
    return start, date(year, 12, 22 if closes_early else 23)


def market_hours(day: date) -> tuple[int, int]:
    """Oeffnungszeiten (2025 und 2026 gleich): So-Do 11-20 Uhr, Fr+Sa 11-21 Uhr."""
    return (11, 21) if day.weekday() in (4, 5) else (11, 20)


def market_open(anchor: Anchor, day: date, hour: float) -> bool:
    if anchor.kind != "market":
        return False
    start, end = market_season(day.year, anchor.closes_early)
    if not (start <= day <= end):
        return False
    open_h, close_h = market_hours(day)
    return open_h <= hour < close_h


def any_market_open(day: date, hour: float) -> bool:
    return any(market_open(a, day, hour) for a in ANCHORS if a.kind == "market")


def shops_open(day: date, hour: float) -> bool:
    """Ladenoeffnung wie in NRW ueblich: Mo-Sa 10-20 Uhr, 24./31.12. bis 14 Uhr, Sonn-/Feiertage zu."""
    if day.weekday() == 6 or (day.month, day.day) in ((12, 25), (12, 26)):
        return False
    if (day.month, day.day) in ((12, 24), (12, 31)):
        return 10 <= hour < 14
    return 10 <= hour < 20
