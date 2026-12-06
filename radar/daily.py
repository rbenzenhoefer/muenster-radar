"""Taeglicher Lauf (siehe AUTOMATION.md). Drei Befehle, die der Agent nacheinander nutzt:

    python -m radar.daily sql                 SQL fuer die Tage, die noch fehlen oder unvollstaendig sind
    python -m radar.daily save DATUM DATEI    Antwort einer SQL-Abfrage (JSON) pruefen und speichern
    python -m radar.daily run                 Radzaehldaten, Simulation, Training, Tests, Entscheidung

`run` schreibt reports/daily/<heute>.md und, wenn das Modell uebernommen wurde,
build/insert_model.sql + build/verify_model.sql + build/checksums.json.
"""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from radar import publish
from radar.recordings import REC, export_sql, save_day

ROOT = Path(__file__).resolve().parents[1]
FIRST_DAY = date(2026, 12, 6)  # ab hier zeichnet die App Werte je Parkhaus auf


def days_to_fetch(today: date) -> list[date]:
    """Gestern und heute immer (heute ist noch unvollstaendig), aeltere nur, wenn die Datei fehlt."""
    days = []
    d = FIRST_DAY
    while d <= today:
        if d >= today - timedelta(days=1) or not (REC / f"{d.isoformat()}.csv").exists():
            days.append(d)
        d += timedelta(days=1)
    return days


def cmd_sql() -> None:
    today = datetime.now(timezone.utc).date()
    for d in days_to_fetch(today):
        print(f"-- {d.isoformat()}  ->  python -m radar.daily save {d.isoformat()} <antwort.json>")
        print(" ".join(export_sql(d).split()))
        print()


def cmd_save(day: str, path: str) -> None:
    answer = json.loads(Path(path).read_text())
    if isinstance(answer, list):  # manche Werkzeuge liefern [{"type":"text","text":"{...}"}]
        answer = json.loads(answer[0]["text"])
    row = answer["rows"][0] if "rows" in answer else answer
    target = save_day(date.fromisoformat(day), row["csv"] or "", row["md5"])
    print(f"OK {target.relative_to(ROOT)}: {row.get('slots', '?')} Viertelstunden, md5 stimmt")


def step(title: str, args: list[str]) -> str:
    print(f"== {title}")
    result = subprocess.run(args, cwd=ROOT, capture_output=True, text=True)
    out = (result.stdout + result.stderr).strip()
    print(out[-2500:])
    if result.returncode != 0:
        raise SystemExit(f"Abbruch bei: {title}")
    return out


def cmd_run() -> None:
    py = sys.executable
    step("Radzaehldaten", [py, "-m", "radar.fetch_bikes"])
    step("Simulation", [py, "-m", "radar.simulate"])
    step("Training + Entscheidung", [py, "-m", "radar.train"])
    step("Python-Tests", [py, "-m", "pytest", "-q"])
    step("TypeScript-Paritaet", ["node", "ts/radarModel.test.ts"])
    decision = json.loads((ROOT / "reports" / "decision.json").read_text())
    metrics = json.loads((ROOT / "reports" / "metrics.json").read_text())
    if decision["accept"]:
        publish.build()

    today = datetime.now(timezone.utc).date().isoformat()
    lines = [
        f"# Lauf {today}",
        "",
        f"**Entscheidung: {decision['verdict']}** – {decision['reason']}",
        "",
        "| Datensatz | Modell | Faustregel | n |",
        "|---|---|---|---|",
    ]
    for split, label in (("real", "echte Parkhausdaten (zurueckgehalten)"), ("val", "Simulation Advent 2025"), ("test", "Simulation Advent 2026")):
        if split in metrics:
            m = metrics[split]
            lines.append(f"| {label} | {m['mae_model'] * 100:.1f} | {m['mae_baseline'] * 100:.1f} | {m['n']} |")
    recs = sorted(p.name for p in REC.glob("*.csv"))
    lines += ["", f"Aufzeichnungen: {len(recs)} Tage ({recs[0] if recs else '-'} bis {recs[-1] if recs else '-'})"]
    out = ROOT / "reports" / "daily" / f"{today}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nPUBLISH={'ja' if decision['accept'] else 'nein'}")


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "sql":
        cmd_sql()
    elif len(sys.argv) >= 4 and sys.argv[1] == "save":
        cmd_save(sys.argv[2], sys.argv[3])
    elif len(sys.argv) >= 2 and sys.argv[1] == "run":
        cmd_run()
    else:
        print(__doc__)
