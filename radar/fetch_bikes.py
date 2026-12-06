"""Laedt die echten Radzaehldaten der Stadt Muenster (15-Minuten-Werte) fuer die Adventszeit.

Quelle: https://github.com/od-ms/radverkehr-zaehlstellen (Datenlizenz Deutschland - Namensnennung 2.0)
Ergebnis: data/raw/bikes/<station>_<YYYY-MM>.csv und data/processed/bikes.csv.gz

Warum nur November/Dezember? Das Modell soll die Adventszeit vorhersagen; Sommerdaten
wuerden andere Muster (Aasee, Semesterferien) hineinmischen.
"""

from __future__ import annotations

import io
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

from radar.config import BIKE_STATIONS

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "bikes"
OUT = ROOT / "data" / "processed" / "bikes.csv.gz"
BASE = "https://raw.githubusercontent.com/od-ms/radverkehr-zaehlstellen/main"
MONTHS = ["2023-11", "2023-12", "2024-11", "2024-12", "2025-11", "2025-12", "2026-11", "2026-12"]


def download(directory: str, month: str) -> str | None:
    target = RAW / f"{directory}_{month}.csv"
    if target.exists() and month < "2026-12":  # der laufende Monat wird immer neu geholt
        return target.read_text()
    try:
        with urllib.request.urlopen(f"{BASE}/{directory}/{month}.csv", timeout=30) as response:
            text = response.read().decode("utf-8")
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return None
        raise
    target.write_text(text)
    time.sleep(0.2)
    return text


def parse(text: str, anchor_id: str) -> pd.DataFrame:
    frame = pd.read_csv(io.StringIO(text))
    status_cols = [c for c in frame.columns if c.endswith("-status")]
    value_cols = [c for c in frame.columns if c not in status_cols and c != "Datetime"]
    total = value_cols[0]
    out = pd.DataFrame(
        {
            # Zeitstempel sind lokale Zeit (Europe/Berlin) ohne Offset
            "time": pd.to_datetime(frame["Datetime"]),
            "anchor": anchor_id,
            "count": pd.to_numeric(frame[total], errors="coerce"),
        }
    )
    # Richtungsspalten: "einwaerts"/"IN" vs. "auswaerts"/"OUT" -> Netto-Zufluss in die Altstadt
    inward = [c for c in value_cols[1:] if any(k in c.lower() for k in ("einw", " in)", "in]"))]
    outward = [c for c in value_cols[1:] if any(k in c.lower() for k in ("ausw", "out"))]
    out["inward"] = frame[inward].apply(pd.to_numeric, errors="coerce").sum(axis=1) if inward else pd.NA
    out["outward"] = frame[outward].apply(pd.to_numeric, errors="coerce").sum(axis=1) if outward else pd.NA
    # Statusspalte != 0 bedeutet Stoerung/Ersatzwert -> verwerfen
    if status_cols:
        bad = frame[status_cols[0]].fillna(0) != 0
        out.loc[bad, ["count", "inward", "outward"]] = pd.NA
    return out


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    frames = []
    for anchor_id, directory in BIKE_STATIONS.items():
        for month in MONTHS:
            text = download(directory, month)
            if text is None:
                print(f"  {anchor_id} {month}: keine Datei")
                continue
            frame = parse(text, anchor_id)
            frames.append(frame)
            print(f"  {anchor_id} {month}: {len(frame)} Zeilen, {frame['count'].isna().mean():.0%} fehlend")
    data = pd.concat(frames, ignore_index=True).drop_duplicates(["time", "anchor"])
    data.to_csv(OUT, index=False)
    print(f"-> {OUT.relative_to(ROOT)}: {len(data)} Zeilen, {data['anchor'].nunique()} Zaehlstellen")


if __name__ == "__main__":
    main()
