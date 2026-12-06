"""Bringt models/radar_mlp.json in die App-Datenbank (Tabelle `radar_models`).

Die App laedt immer die neueste Zeile (mit Rueckfall auf ihr eingebautes Modell). Dieses
Skript schreibt nichts selbst, es erzeugt nur:

    build/insert_model.sql   INSERT-Anweisung mit dem kompletten Modell
    build/verify_model.sql   Pruefsummen-Abfrage gegen die neueste Zeile
    build/checksums.json     die Pruefsummen, die dabei herauskommen muessen

Warum Pruefsummen? Das SQL wird von einem Agenten ueber die Lovable-Schnittstelle
ausgefuehrt. Die gewichteten Summen ueber alle Gewichte (mit Zeilen- und Spaltenposition)
fallen auf, wenn auch nur eine Zahl fehlt, vertauscht oder falsch ist.

Start:  python -m radar.publish            (erzeugt die drei Dateien)
        python -m radar.publish --check '<JSON-Antwort der Pruef-Abfrage>'
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
MODEL = ROOT / "models" / "radar_mlp.json"

VERIFY_SQL = """with m as (select id, version, bundle from public.radar_models order by created_at desc, id desc limit 1),
layers as (
  select m.id, m.version, l.idx as layer, l.layer as body
  from m, jsonb_array_elements(m.bundle->'layers') with ordinality as l(layer, idx)
),
q as (
  select layers.layer, sum(v.val::numeric * r.ridx * v.cidx) as wq, count(*) as nq
  from layers, jsonb_array_elements(layers.body->'q') with ordinality as r(row, ridx),
       jsonb_array_elements_text(r.row) with ordinality as v(val, cidx)
  group by layers.layer
),
sb as (
  select layers.layer,
    (select sum(x::numeric * o) from jsonb_array_elements_text(layers.body->'s') with ordinality as t(x, o)) as ws,
    (select sum(x::numeric * o) from jsonb_array_elements_text(layers.body->'b') with ordinality as t(x, o)) as wb
  from layers
)
select (select id from m) as id, (select version from m) as version,
  (select sum(x::numeric * o) from m, jsonb_array_elements_text(m.bundle->'mean') with ordinality as t(x, o)) as wmean,
  (select sum(x::numeric * o) from m, jsonb_array_elements_text(m.bundle->'std') with ordinality as t(x, o)) as wstd,
  (select jsonb_array_length(m.bundle->'anchors') from m) as anchors,
  (select jsonb_agg(jsonb_build_object('layer', q.layer, 'wq', q.wq, 'nq', q.nq, 'ws', sb.ws, 'wb', sb.wb) order by q.layer)
     from q join sb using (layer)) as layers;"""


def checksums(bundle: dict) -> dict:
    def weighted(values: list[float]) -> float:
        return sum(float(v) * (i + 1) for i, v in enumerate(values))

    layers = []
    for li, layer in enumerate(bundle["layers"]):
        wq = sum(v * (r + 1) * (c + 1) for r, row in enumerate(layer["q"]) for c, v in enumerate(row))
        nq = sum(len(row) for row in layer["q"])
        layers.append({"layer": li + 1, "wq": wq, "nq": nq, "ws": weighted(layer["s"]), "wb": weighted(layer["b"])})
    return {
        "version": bundle["version"],
        "wmean": weighted(bundle["mean"]),
        "wstd": weighted(bundle["std"]),
        "anchors": len(bundle["anchors"]),
        "layers": layers,
    }


def build() -> None:
    BUILD.mkdir(exist_ok=True)
    text = MODEL.read_text()
    bundle = json.loads(text)
    # Dollar-Quoting: das JSON braucht so keinerlei Escaping
    tag = "$radar$"
    assert tag not in text
    notes = json.dumps(bundle.get("metrics", {}), ensure_ascii=False)
    sql = (
        "insert into public.radar_models (version, bundle, notes) values ("
        f"'{bundle['version']}', {tag}{text}{tag}::jsonb, {tag}{notes}{tag}) returning id, created_at;"
    )
    (BUILD / "insert_model.sql").write_text(sql)
    (BUILD / "verify_model.sql").write_text(VERIFY_SQL)
    (BUILD / "checksums.json").write_text(json.dumps(checksums(bundle), indent=1))
    print(f"build/insert_model.sql ({len(sql):,} Zeichen), Version {bundle['version']}")


def check(answer: str) -> bool:
    """Vergleicht die Antwort von verify_model.sql (eine Zeile als JSON) mit checksums.json."""
    want = json.loads((BUILD / "checksums.json").read_text())
    got = json.loads(answer)
    if isinstance(got, dict) and "rows" in got:
        got = got["rows"][0]
    if isinstance(got.get("layers"), str):
        got["layers"] = json.loads(got["layers"])
    problems = []
    if got["version"] != want["version"]:
        problems.append(f"Version {got['version']} statt {want['version']}")
    for key in ("wmean", "wstd"):
        if abs(float(got[key]) - want[key]) > 1e-6:
            problems.append(f"{key}: {got[key]} statt {want[key]}")
    if int(got["anchors"]) != want["anchors"]:
        problems.append("Zahl der Orte")
    for g, w in zip(got["layers"], want["layers"], strict=True):
        for key in ("wq", "nq", "ws", "wb"):
            if abs(float(g[key]) - w[key]) > 1e-6:
                problems.append(f"Schicht {w['layer']} {key}: {g[key]} statt {w[key]}")
    print("OK – Modell in der Datenbank ist identisch" if not problems else "FEHLER: " + "; ".join(problems))
    return not problems


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--check":
        sys.exit(0 if check(sys.argv[2]) else 1)
    build()
