#!/usr/bin/env bash
# Gesamte Pipeline: echte Daten holen -> Trainingsdaten -> Training -> Tests -> Bilder
# Start:  ./run_all.sh        (mit uv: uv run ./run_all.sh)
set -euo pipefail
cd "$(dirname "$0")"
echo "1/5 Radzaehldaten der Stadt laden";      python -m radar.fetch_bikes | tail -1
echo "2/5 Trainingsdaten erzeugen";            python -m radar.simulate | tail -1
echo "3/5 Modell trainieren";                  python -m radar.train
echo "4/5 Tests (Python + Paritaet mit TS)";   python -m pytest -q && node ts/radarModel.test.ts
echo "5/5 Bilder fuer reports/";               python -m radar.report
