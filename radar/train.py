"""Trainiert das Prognosemodell und vergleicht es mit einer ehrlichen Baseline.

Aufteilung nach Saisons (kein Zufallssplit, sonst "kennt" das Modell den Tag schon):
  Training   Advent 2023 + 2024
  Validierung Advent 2025   (Early Stopping, Modellwahl)
  Test       Advent 2026 bis heute (wird nur am Ende einmal ausgewertet)

Baseline "Klimatologie": Mittelwert je Ort x Wochentag x Viertelstunde x Markt-offen aus dem
Training. Das ist, was man ohne Modell taete: "Samstag 18 Uhr ist es am Lamberti meist so voll".
Das Modell muss besser sein, weil es zusaetzlich Wetter und den heutigen Stadtpuls
(Parkhausbelegung jetzt) kennt.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor

from radar.config import (
    ANCHORS,
    BIKE_REFERENCE,
    INPUT_CAP,
    KINDS,
    LOCAL_RADIUS_M,
    any_market_open,
    market_open,
    shops_open,
)
from radar.features import ANCHOR_INDEX, FEATURE_NAMES, MAX_HORIZON_H, N_FEATURES, feature_vector
from radar.features import live_relative
from radar.recordings import load_recordings, real_input_days, real_samples, scales

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
SEED = 42
HORIZONS = np.arange(0, MAX_HORIZON_H + 0.01, 0.25)  # 0, 15 min, ... 6 h
SAMPLES_PER_SLOT = 3
HIDDEN = (32, 16)
UNKNOWN_SHARE = 1 / 3
REAL_INPUT_DAYS = 7  # ab so vielen Tagen echter WLAN-/Roller-Aufzeichnung fliegen die erfundenen raus
REAL_REPEAT = 5  # echte Zeilen zaehlen 5-fach, sonst gehen sie zwischen 250k simulierten unter
GATE_TOLERANCE = 1.02  # auf echten Daten: neues Modell hoechstens 2 % schlechter als das laufende
VAL_ONLY_TOLERANCE = 1.05  # ohne genug echte Testdaten: auf der Simulation hoechstens 5 % schlechter
VAL_GUARD = 1.25  # mit echten Daten darf die Simulation schlechter werden (die Realitaet weicht ab), aber nicht beliebig  # klein genug, dass die App das Netz als Quelltext mitliefern kann  # je (Zeitpunkt, Ort) drei zufaellige Vorhersageabstaende


def build_samples(
    activity: pd.DataFrame, context: pd.DataFrame, inputs: pd.DataFrame, rng: np.random.Generator
) -> pd.DataFrame:
    """Paare (jetzt, Ort, h) -> Andrang zur Zielzeit jetzt+h, mit allen Merkmalen."""
    ctx = context.set_index("time")
    wide = activity.pivot_table(index="time", columns="anchor", values="activity")
    times = wide.index
    rows = []
    for _ in range(SAMPLES_PER_SLOT):
        now = np.repeat(times.values, len(ANCHORS))
        anchor = np.tile(np.array([a.id for a in ANCHORS]), len(times))
        h = rng.choice(HORIZONS, size=len(now))
        rows.append(pd.DataFrame({"now": now, "anchor": anchor, "h": h}))
    s = pd.concat(rows, ignore_index=True)
    s["target"] = s["now"] + pd.to_timedelta(s["h"], unit="h")
    s = s[s["target"].isin(times)].reset_index(drop=True)
    stacked = wide.stack()
    s["y"] = stacked.reindex(pd.MultiIndex.from_arrays([s["target"], s["anchor"]])).to_numpy()
    s["parking_now"] = ctx["parking_now"].reindex(s["now"]).to_numpy()
    s["temp_c"] = ctx["temp_c"].reindex(s["target"]).to_numpy()
    s["precip_mm"] = ctx["precip_mm"].reindex(s["target"]).to_numpy()
    s["season"] = ctx["season"].reindex(s["target"]).to_numpy()
    # v1.1-Eingaben gelten JETZT (zum Zeitpunkt der Vorhersage), nicht zur Zielzeit
    local = inputs.set_index(["time", "anchor"])
    key = pd.MultiIndex.from_arrays([s["now"], s["anchor"]])
    s["wifi_local"] = local["wifi_local"].reindex(key).to_numpy()
    s["scooters_local"] = local["scooters_local"].reindex(key).to_numpy()
    s["wifi_city"] = ctx["wifi_city"].reindex(s["now"]).to_numpy()
    s["bike_level"] = ctx["bike_level"].reindex(s["now"]).to_numpy()
    # Ein Drittel der Zeilen ohne WLAN/Roller ("unbekannt"), damit das Modell auch ohne sie schaetzen kann
    unknown = rng.random(len(s)) < UNKNOWN_SHARE
    s["live_known"] = (~unknown).astype(float)
    s.loc[unknown, ["wifi_local", "wifi_city", "scooters_local"]] = 0.0
    return s.dropna().reset_index(drop=True)


def featurize(s: pd.DataFrame) -> np.ndarray:
    """Schnelle, vektorisierte Version von features.feature_vector (Gleichheit prueft der Test)."""
    n = len(s)
    x = np.zeros((n, N_FEATURES), dtype=np.float32)
    a_idx = s["anchor"].map(ANCHOR_INDEX).to_numpy()
    x[np.arange(n), a_idx] = 1
    o = len(ANCHORS)
    kind_idx = np.array([KINDS.index(ANCHORS[i].kind) for i in a_idx])
    x[np.arange(n), o + kind_idx] = 1
    o += len(KINDS)
    t = pd.DatetimeIndex(s["target"])
    hour = (t.hour + t.minute / 60).to_numpy()
    ang = 2 * np.pi * hour / 24
    x[:, o : o + 4] = np.c_[np.sin(ang), np.cos(ang), np.sin(2 * ang), np.cos(2 * ang)]
    o += 4
    x[np.arange(n), o + t.weekday.to_numpy()] = 1
    o += 7
    # Kalenderflags je eindeutiger Zielzeit einmal berechnen
    uniq = pd.DatetimeIndex(np.unique(t.values))
    flags = {}
    for ts in uniq:
        d, hr = ts.date(), ts.hour + ts.minute / 60
        flags[ts] = (
            [market_open(a, d, hr) for a in ANCHORS],
            any_market_open(d, hr),
            shops_open(d, hr),
        )
    per = [flags[ts] for ts in t]
    x[:, o] = [p[0][i] for p, i in zip(per, a_idx)]
    x[:, o + 1] = [p[1] for p in per]
    x[:, o + 2] = [p[2] for p in per]
    o += 3
    xmas = pd.to_datetime([f"{y}-12-24" for y in t.year])
    to_xmas = (xmas - t.normalize()).days.to_numpy()
    x[:, o] = np.clip(1 - to_xmas / 30, 0, 1)
    x[:, o + 1] = (to_xmas < 0).astype(float)
    o += 2
    x[:, o] = s["temp_c"].to_numpy() / 10
    x[:, o + 1] = np.log1p(np.clip(s["precip_mm"].to_numpy(), 0, None))
    o += 2
    x[:, o] = s["h"].to_numpy() / MAX_HORIZON_H
    x[:, o + 1] = s["parking_now"].to_numpy()
    o += 2
    ang = 2 * np.pi * ((hour - s["h"].to_numpy()) % 24) / 24
    x[:, o : o + 4] = np.c_[np.sin(ang), np.cos(ang), np.sin(2 * ang), np.cos(2 * ang)]
    o += 4
    x[:, o] = np.minimum(INPUT_CAP, s["wifi_local"].to_numpy())
    x[:, o + 1] = np.minimum(INPUT_CAP, s["wifi_city"].to_numpy())
    x[:, o + 2] = np.minimum(INPUT_CAP, s["scooters_local"].to_numpy())
    x[:, o + 3] = np.minimum(INPUT_CAP, s["bike_level"].to_numpy())
    x[:, o + 4] = s["live_known"].to_numpy()
    return x


def climatology(train: pd.DataFrame, x_train: np.ndarray) -> pd.Series:
    t = pd.DatetimeIndex(train["target"])
    key = pd.DataFrame(
        {
            "anchor": train["anchor"].to_numpy(),
            "wd": t.weekday,
            "slot": t.hour * 4 + t.minute // 15,
            "mopen": x_train[:, FEATURE_NAMES.index("market_open_here")],
            "y": train["y"].to_numpy(),
        }
    )
    return key.groupby(["anchor", "wd", "slot", "mopen"])["y"].mean()


def predict_climatology(table: pd.Series, s: pd.DataFrame, x: np.ndarray) -> np.ndarray:
    t = pd.DatetimeIndex(s["target"])
    idx = pd.MultiIndex.from_arrays(
        [s["anchor"].to_numpy(), t.weekday, t.hour * 4 + t.minute // 15, x[:, FEATURE_NAMES.index("market_open_here")]]
    )
    pred = table.reindex(idx).to_numpy()
    # Fehlende Kombination (Markt offen an einem Wochentag, der im Training nie offen war): Ortsmittel
    fallback = s["anchor"].map(table.groupby(level=0).mean()).to_numpy()
    return np.where(np.isnan(pred), fallback, pred)


def quantize(model: MLPRegressor) -> list[dict]:
    """int8-Quantisierung je Ausgabeneuron: W[j][i] ~= q[j][i] * s[j], q in -127..127.

    Macht die Gewichte ~5x kleiner und leicht als Zahlenliste uebertragbar; die Metriken
    unten werden mit dem quantisierten Netz berechnet, also genau dem, was die App rechnet.
    """
    layers = []
    for w, b in zip(model.coefs_, model.intercepts_):
        wt = w.T  # (out, in)
        scale = np.abs(wt).max(axis=1) / 127
        scale[scale == 0] = 1e-8
        scale = np.array([float(f"{v:.5g}") for v in scale])
        q = np.round(wt / scale[:, None]).astype(int)
        layers.append({"q": q.tolist(), "s": scale.tolist(), "b": [round(float(v), 5) for v in b]})
    return layers


def predict_q(layers: list[dict], x: np.ndarray) -> np.ndarray:
    a = x
    for i, layer in enumerate(layers):
        w = np.asarray(layer["q"]) * np.asarray(layer["s"])[:, None]
        a = a @ w.T + np.asarray(layer["b"])
        if i < len(layers) - 1:
            a = np.maximum(a, 0)
    return np.clip(a[:, 0], 0, 1)


def mae(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(a - b)))


def main() -> None:
    rng = np.random.default_rng(SEED)
    started = time.time()
    activity = pd.read_csv(PROC / "activity.csv.gz", parse_dates=["time"])
    context = pd.read_csv(PROC / "context.csv.gz", parse_dates=["time"])
    inputs = pd.read_csv(PROC / "inputs.csv.gz", parse_dates=["time"])
    samples = build_samples(activity, context, inputs, rng)
    print(f"Stichproben: {len(samples):,}  ({time.time() - started:.0f} s)")

    splits = {"train": [2023, 2024], "val": [2025], "test": [2026]}
    parts = {k: samples[samples["season"].isin(v)].reset_index(drop=True) for k, v in splits.items()}
    # Training ausduennen: 250k Zeilen reichen fuer ein Netz dieser Groesse und halten es schnell
    parts["train"] = parts["train"].sample(min(250_000, len(parts["train"])), random_state=SEED)

    # Echte Aufzeichnungen der App: Training + zurueckgehaltener juengster Abschnitt als ehrlicher Test
    recordings = load_recordings()
    input_spec = scales(recordings)
    real = real_samples(recordings, rng, input_spec)
    real_train, real_hold = split_real(real)
    # Erfundene WLAN-/Roller-Verlaeufe sind nur Platzhalter, damit man sieht, wie es mit echten
    # Zahlen aussaehe. Sobald genug echte da sind, werden sie geloescht: alle simulierten Zeilen
    # gelten dann als "WLAN/Roller unbekannt" – was die Zahlen bedeuten, lernt das Modell nur noch
    # aus den echten Aufzeichnungen.
    phase = "echt" if real_input_days(recordings) >= REAL_INPUT_DAYS else "platzhalter"
    if phase == "echt":
        for split in ("train", "val", "test"):
            parts[split]["live_known"] = 0.0
            parts[split][["wifi_local", "wifi_city", "scooters_local"]] = 0.0
    print(f"WLAN/Roller-Eingaben: {phase} ({real_input_days(recordings)} Tage echte Aufzeichnung)")
    if len(real_train):
        parts["train"] = pd.concat([parts["train"]] + [real_train] * REAL_REPEAT, ignore_index=True)
    if len(real_hold):
        parts["real"] = real_hold
    print(f"Echte Zeilen: {len(real_train)} Training, {len(real_hold)} zurueckgehalten")
    xs = {k: featurize(v) for k, v in parts.items()}
    ys = {k: v["y"].to_numpy(dtype=np.float32) for k, v in parts.items()}
    print({k: len(v) for k, v in parts.items()}, f"({time.time() - started:.0f} s)")

    # Standardisieren nur der stetigen Merkmale; One-Hots bleiben 0/1
    mean = xs["train"].mean(axis=0)
    std = xs["train"].std(axis=0)
    binary = np.all(np.isin(xs["train"], (0, 1)), axis=0)
    mean[binary], std[binary] = 0, 1
    std[std < 1e-6] = 1
    # Auf 5 Stellen runden und genau diese Werte ueberall verwenden (App rechnet mit denselben)
    mean = np.array([round(float(v), 5) for v in mean])
    std = np.array([float(f"{float(v):.5g}") for v in std])
    norm = {k: (v - mean) / std for k, v in xs.items()}

    model = MLPRegressor(
        hidden_layer_sizes=HIDDEN,
        activation="relu",
        alpha=1e-4,
        batch_size=512,
        learning_rate_init=2e-3,
        max_iter=60,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=6,
        random_state=SEED,
    )
    model.fit(norm["train"], ys["train"])
    print(f"Training: {model.n_iter_} Epochen ({time.time() - started:.0f} s)")

    layers = quantize(model)
    clim = climatology(parts["train"], xs["train"])
    metrics = {}
    for split in [k for k in ("val", "test", "real") if k in parts]:
        pred = predict_q(layers, norm[split])
        full = np.clip(model.predict(norm[split]), 0, 1)
        print(f"  Quantisierung kostet {mae(frame_y := ys[split], pred) - mae(frame_y, full):+.4f} MAE")
        base = predict_climatology(clim, parts[split], xs[split])
        frame = parts[split].assign(model=pred, base=base)
        frame["kind"] = frame["anchor"].map({a.id: a.kind for a in ANCHORS})
        by_kind = {
            k: {"model": mae(g["y"], g["model"]), "baseline": mae(g["y"], g["base"]), "n": len(g)}
            for k, g in frame.groupby("kind")
        }
        by_h = {
            f"{h:g}h": {"model": mae(g["y"], g["model"]), "baseline": mae(g["y"], g["base"])}
            for h, g in frame.groupby(frame["h"].round())
        }
        metrics[split] = {
            "mae_model": mae(frame["y"], frame["model"]),
            "mae_baseline": mae(frame["y"], frame["base"]),
            "mae_zero": mae(frame["y"], np.full(len(frame), frame["y"].mean())),
            "by_kind": by_kind,
            "by_horizon": by_h,
            "n": len(frame),
        }
        frame.sample(min(50_000, len(frame)), random_state=SEED).to_csv(
            REPORTS / f"predictions_{split}.csv.gz", index=False, float_format="%.4f"
        )
        print(
            f"{split:5s} MAE Modell {metrics[split]['mae_model']:.4f} | "
            f"Klimatologie {metrics[split]['mae_baseline']:.4f} | Mittelwert {metrics[split]['mae_zero']:.4f}"
        )

    MODELS.mkdir(exist_ok=True)
    bundle = {
        "name": "muenster-radar-mlp",
        "version": time.strftime("%Y-%m-%d") + (f"+{len(real_train)}echt" if len(real_train) else ""),
        "description": f"MLP {N_FEATURES}-{HIDDEN[0]}-{HIDDEN[1]}-1 (int8), sagt Andrang 0..1 je Ort fuer 0-6 h voraus",
        "feature_names": FEATURE_NAMES,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "layers": layers,
        "activation": "relu",
        "kinds": list(KINDS),
        "anchors": [
            {"id": a.id, "name": a.name, "kind": a.kind, "lat": a.lat, "lng": a.lng,
             "weight": a.weight, "radius_m": a.radius_m, "closes_early": a.closes_early}
            for a in ANCHORS
        ],
        "max_horizon_h": MAX_HORIZON_H,
        "inputs": {
            "local_radius_m": LOCAL_RADIUS_M,
            "cap": INPUT_CAP,
            "bike_reference": BIKE_REFERENCE,
            "phase": phase,
            **input_spec,
        },
        "metrics": {k: {m: round(v[m], 5) for m in ("mae_model", "mae_baseline", "mae_zero", "n")} for k, v in metrics.items()},
    }
    (MODELS / "candidate.json").write_text(json.dumps(bundle, separators=(",", ":"), ensure_ascii=False))
    (REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # Paritaetsfaelle: Python-Vorhersage fuer feste Eingaben, die der TS-Test nachrechnen muss
    cases = []
    sample = parts["test"].sample(40, random_state=1)
    case_rng = np.random.default_rng(3)
    for _, r in sample.iterrows():
        target = pd.Timestamp(r["target"]).to_pydatetime()
        # Rohe Zaehlwerte wie in der App, umgerechnet wie in der App -> testet den ganzen Weg
        raw = {"wifi": float(case_rng.integers(0, 60)), "scooters": float(case_rng.integers(0, 25)),
               "wifi_city": float(case_rng.integers(20, 400))}
        # Jeder zweite Fall mit Massstaeben (wie nach den ersten echten Naechten), sonst ohne
        override = (
            {"wifi_scale": {r["anchor"]: 20.0}, "scooter_scale": {r["anchor"]: 12.0}, "wifi_city_scale": 250.0}
            if len(cases) % 2
            else {}
        )
        wl, wc, sl, known = live_relative(
            {**bundle["inputs"], **override}, r["anchor"], raw["wifi"], raw["scooters"], raw["wifi_city"]
        )
        x = feature_vector(
            r["anchor"], target, r["h"], r["temp_c"], r["precip_mm"], r["parking_now"], wl, wc, sl,
            r["bike_level"], known,
        )
        y = float(predict_q(layers, ((x - mean) / std)[None, :])[0])
        cases.append(
            {
                "anchor": r["anchor"],
                "target": target.strftime("%Y-%m-%dT%H:%M"),
                "horizon_h": float(r["h"]),
                "temp_c": float(r["temp_c"]),
                "precip_mm": float(r["precip_mm"]),
                "parking_now": float(r["parking_now"]),
                "wifi_raw": raw["wifi"],
                "scooters_raw": raw["scooters"],
                "wifi_city_raw": raw["wifi_city"],
                "inputs_override": override,
                "bike_level": round(float(r["bike_level"]), 6),
                "expected": y,
            }
        )
    (MODELS / "candidate_parity.json").write_text(json.dumps(cases, indent=1))

    decision = gate(bundle, parts, xs)
    (REPORTS / "decision.json").write_text(json.dumps(decision, indent=2, ensure_ascii=False))
    if decision["accept"]:
        (MODELS / "radar_mlp.json").write_text((MODELS / "candidate.json").read_text())
        (MODELS / "parity_cases.json").write_text((MODELS / "candidate_parity.json").read_text())
    print(f"Entscheidung: {decision['verdict']} – {decision['reason']}")
    print(f"Fertig in {time.time() - started:.0f} s")


def split_real(real: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Juengster Abschnitt wird zurueckgehalten: ab 36 h Daten der letzte Tag, ab 6 h das letzte Viertel."""
    if real.empty:
        return real, real
    t = pd.DatetimeIndex(real["target"])
    span = t.max() - t.min()
    if span >= pd.Timedelta(hours=36):
        cut = t.max() - pd.Timedelta(hours=24)
    elif span >= pd.Timedelta(hours=6):
        cut = t.min() + span * 0.75
    else:
        return real, real.iloc[0:0]
    return real[t < cut].reset_index(drop=True), real[t >= cut].reset_index(drop=True)


def gate(bundle: dict, parts: dict, xs: dict) -> dict:
    """Darf das neue Modell das laufende ersetzen?

    Gemessen wird beides auf denselben Daten: zuerst auf den zurueckgehaltenen echten
    Parkhauswerten (wenn genug da sind), sonst auf der simulierten Validierung 2025.
    """
    live_path = MODELS / "radar_mlp.json"
    if os.environ.get("RADAR_FORCE_PROMOTE") == "1":
        return {"accept": True, "verdict": "uebernommen (manuell)", "reason": "von Hand freigegeben (neue Eingaben)"}
    if not live_path.exists():
        return {"accept": True, "verdict": "neu", "reason": "noch kein laufendes Modell"}
    live = json.loads(live_path.read_text())
    if live["layers"] == bundle["layers"] and live["mean"] == bundle["mean"] and live.get("inputs") == bundle["inputs"]:
        return {"accept": False, "verdict": "unveraendert", "reason": "gleiche Gewichte und Massstaebe wie das laufende Modell"}
    if live["feature_names"] != bundle["feature_names"] or [a["id"] for a in live["anchors"]] != [
        a["id"] for a in bundle["anchors"]
    ]:
        return {
            "accept": False,
            "verdict": "abgelehnt",
            "reason": "Eingaben oder Orte haben sich geaendert – braucht ein Code-Update in der App, nicht automatisch",
        }

    def score(model: dict, split: str) -> float:
        x = (xs[split] - np.asarray(model["mean"])) / np.asarray(model["std"])
        return mae(parts[split]["y"].to_numpy(), predict_q(model["layers"], x))

    split = "real" if "real" in parts and len(parts["real"]) >= 200 else "val"
    new, old = score(bundle, split), score(live, split)
    new_val, old_val = score(bundle, "val"), score(live, "val")
    if split == "real":
        ok = new <= old * GATE_TOLERANCE and new_val <= old_val * VAL_GUARD
    else:
        ok = new <= old * VAL_ONLY_TOLERANCE
    return {
        "accept": bool(ok),
        "verdict": "uebernommen" if ok else "abgelehnt",
        "reason": f"{split}: neu {new * 100:.2f} vs. laufend {old * 100:.2f} Punkte; "
        f"Validierung neu {new_val * 100:.2f} vs. {old_val * 100:.2f}",
        "split": split,
        "new": new,
        "old": old,
        "new_val": new_val,
        "old_val": old_val,
        "version": bundle["version"],
    }


if __name__ == "__main__":
    main()
