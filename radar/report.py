"""Bilder fuer Pruefung und Praesentation -> reports/

1. model_vs_baseline.png  Fehler je Ortstyp und Vorhersageabstand, Modell vs. Faustregel
2. markets_saturday.png   Vorhersage fuer die sechs Maerkte an einem Advents-Samstag, trocken vs. Regen
3. heatmap_frames.png     Heatmap + Stroemung zu vier Uhrzeiten (gleiche Rechnung wie in der App)
4. bikes_real_vs_model.png Echte Radzaehlung vs. Modell (der ehrlichste Test: echte Daten)
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from radar.config import ANCHORS  # noqa: E402
from radar.features import feature_vector  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
BUNDLE = json.loads((ROOT / "models" / "radar_mlp.json").read_text())
MEAN, STD = np.array(BUNDLE["mean"]), np.array(BUNDLE["std"])


def predict(x: np.ndarray) -> float:
    a = (x - MEAN) / STD
    for i, layer in enumerate(BUNDLE["layers"]):
        w = np.asarray(layer["q"]) * np.asarray(layer["s"])[:, None]
        a = w @ a + np.asarray(layer["b"])
        if i < len(BUNDLE["layers"]) - 1:
            a = np.maximum(a, 0)
    return float(np.clip(a[0], 0, 1))


def forecast_all(target: datetime, h: float, temp: float, rain: float, parking: float) -> dict[str, float]:
    return {a.id: predict(feature_vector(a.id, target, h, temp, rain, parking)) for a in ANCHORS}


def heat_grid(values: dict[str, float], cell_m: float = 60):
    south, west, north, east = 51.945, 7.605, 51.975, 7.65
    d_lat = cell_m / 111_320
    d_lng = cell_m / (111_320 * math.cos(math.radians((south + north) / 2)))
    rows, cols = math.ceil((north - south) / d_lat), math.ceil((east - west) / d_lng)
    rr, cc = np.mgrid[0:rows, 0:cols] + 0.5
    grid = np.zeros((rows, cols))
    for a in ANCHORS:
        amp = values[a.id] * a.weight
        r0, c0 = (a.lat - south) / d_lat, (a.lng - west) / d_lng
        sigma = a.radius_m / cell_m
        grid += amp * np.exp(-0.5 * ((rr - r0) ** 2 + (cc - c0) ** 2) / sigma**2)
    return grid, (west, east, south, north)


def plot_metrics() -> None:
    metrics = json.loads((REPORTS / "metrics.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for split, style in (("val", "-"), ("test", "--")):
        kinds = metrics[split]["by_kind"]
        names = list(kinds)
        x = np.arange(len(names))
        off = -0.2 if split == "val" else 0.2
        axes[0].bar(x + off - 0.05, [kinds[k]["model"] * 100 for k in names], 0.1, label=f"Modell ({split})")
        axes[0].bar(x + off + 0.05, [kinds[k]["baseline"] * 100 for k in names], 0.1, label=f"Faustregel ({split})", alpha=0.5)
        axes[0].set_xticks(x, names)
        hz = metrics[split]["by_horizon"]
        hs = [float(k[:-1]) for k in hz]
        axes[1].plot(hs, [v["model"] * 100 for v in hz.values()], style, marker="o", label=f"Modell ({split})")
        axes[1].plot(hs, [v["baseline"] * 100 for v in hz.values()], style, marker="x", alpha=0.5, label=f"Faustregel ({split})")
    axes[0].set_title("Fehler je Ortstyp (MAE, Punkte von 100)")
    axes[1].set_title("Fehler je Vorhersageabstand")
    axes[1].set_xlabel("Stunden voraus")
    for ax in axes:
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(REPORTS / "model_vs_baseline.png", dpi=110)


def plot_markets() -> None:
    day = datetime(2026, 12, 12)
    times = [day + timedelta(minutes=15 * i) for i in range(40, 92)]  # 10:00-23:00
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, rain, title in ((axes[0], 0.0, "trocken"), (axes[1], 2.0, "2 mm/h Regen")):
        for a in [a for a in ANCHORS if a.kind == "market"]:
            ys = [predict(feature_vector(a.id, t, 0, 3, rain, 0.65)) for t in times]
            ax.plot(times, ys, label=a.name.split(" (")[0])
        ax.set_title(f"Samstag 12.12.2026, {title}, Parkhäuser 65 % belegt")
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%H:%M"))
    axes[0].set_ylabel("Andrang 0..1")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(REPORTS / "markets_saturday.png", dpi=110)


def plot_heatmaps() -> None:
    hours = [12, 16, 18.5, 21.25]
    frames = []
    for hr in hours:
        t = datetime(2026, 12, 12, int(hr), int(hr % 1 * 60))
        now = forecast_all(t, 0, 3, 0, 0.65)
        later = forecast_all(t + timedelta(minutes=30), 0.5, 3, 0, 0.65)
        frames.append((t, heat_grid(now), heat_grid(later)[0]))
    vmax = max(f[1][0].max() for f in frames)
    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    for ax, (t, (grid, ext), later) in zip(axes, frames):
        masked = np.ma.masked_less(grid / vmax, 0.05)
        ax.imshow(masked, origin="lower", extent=ext, cmap="turbo", vmin=0, vmax=1, aspect="auto")
        delta = later - grid
        gy, gx = np.gradient(delta)
        step = 3
        yy, xx = np.mgrid[0 : grid.shape[0] : step, 0 : grid.shape[1] : step]
        lon = ext[0] + (xx + 0.5) * (ext[1] - ext[0]) / grid.shape[1]
        lat = ext[2] + (yy + 0.5) * (ext[3] - ext[2]) / grid.shape[0]
        ax.quiver(lon, lat, gx[::step, ::step], gy[::step, ::step], color="k", alpha=0.6, scale=None)
        for a in ANCHORS:
            if a.kind == "market":
                ax.plot(a.lng, a.lat, "w*", ms=9, mec="k")
        ax.set_title(t.strftime("Sa %d.%m. %H:%M"))
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Heatmap (Farbe) und Strömung in den nächsten 30 min (Pfeile); Sterne = Weihnachtsmärkte")
    fig.tight_layout()
    fig.savefig(REPORTS / "heatmap_frames.png", dpi=100)


def plot_bikes() -> None:
    pred = pd.read_csv(REPORTS / "predictions_test.csv.gz", parse_dates=["target"])
    bikes = pred[(pred["kind"] == "bike") & (pred["h"] <= 1)].sort_values("target")
    station = bikes[bikes["anchor"] == "b_neutor"]
    fig, ax = plt.subplots(figsize=(12, 3.5))
    ax.scatter(station["target"], station["y"], s=4, label="echt gezählt (normiert)")
    ax.scatter(station["target"], station["model"], s=4, label="Modell (0-1 h voraus)")
    ax.set_title("Radzählstelle Neutor, Advent 2026 – echte Daten, die das Modell nie gesehen hat")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(REPORTS / "bikes_real_vs_model.png", dpi=110)


def main() -> None:
    REPORTS.mkdir(exist_ok=True)
    plot_metrics()
    plot_markets()
    plot_heatmaps()
    plot_bikes()
    print("-> reports/*.png")


if __name__ == "__main__":
    main()
