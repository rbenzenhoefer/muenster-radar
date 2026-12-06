# Münster-Radar – Andrangs-Prognose für die Innenstadt

Ein kleines neuronales Netz sagt voraus, **wie voll es an 45 Orten der Innenstadt in den nächsten 0–6 Stunden wird**: an den sechs Weihnachtsmärkten, an 20 Parkhäusern, in Einkaufsstraßen, am Bahnhof, in Ausgehvierteln und an Radzählstellen. Die Lovable-App „Auslastung Münster“ macht daraus eine Karte wie ein Regenradar: mit Zeitregler, Heatmap und Strömungspfeilen.

Dieses Projekt ist der Teil **außerhalb von Lovable**: Daten, Training, Tests. Die App rechnet die Vorhersage dann selbst im Browser, mit genau den Gewichten aus `models/radar_mlp.json`.

```
echte Radzähldaten ─┐
Öffnungszeiten,     ├─> simulate.py ─> train.py ─> models/radar_mlp.json ─> Lovable-App (src/lib/radar/)
Kalender, Wetter   ─┘   (Trainings-    (MLP +       + ts/radarModel.ts       Zeitregler, Heatmap,
                         daten)         Vergleich)                           Strömung
```

## Schnellstart

```bash
cd ~/research/muenster-radar
uv sync                      # legt .venv an und installiert numpy, pandas, scikit-learn, matplotlib, pytest
uv run ./run_all.sh          # Daten holen → simulieren → trainieren → testen → Bilder (~1 min)
```

Ohne uv geht es auch so: `python3 -m venv .venv && source .venv/bin/activate && pip install numpy pandas scikit-learn matplotlib pytest && ./run_all.sh`.

Für den TypeScript-Test braucht es Node 22.18 oder neuer (`node ts/radarModel.test.ts`). Einzelne Schritte laufen in VS Code auch direkt, z. B. `python -m radar.train` im Terminal.

## Was wo liegt

| Datei | Was sie tut |
|---|---|
| `radar/config.py` | Alle 45 Orte mit Koordinaten, Markttermine, Öffnungszeiten. **Hier ändern, wenn ein Ort fehlt.** |
| `radar/fetch_bikes.py` | Lädt die echten 15-Minuten-Radzählwerte der Stadt (Nov/Dez 2023–2026) von GitHub. |
| `radar/simulate.py` | Baut daraus die Trainingsdaten: Andrang 0..1 je Ort und Viertelstunde. |
| `radar/features.py` | Definiert die 75 Eingaben des Modells. Die Vorlage für die TypeScript-Version. |
| `radar/train.py` | Trainiert das Netz, vergleicht mit einer Faustregel, quantisiert auf int8 und exportiert. |
| `radar/report.py` | Bilder für Prüfung und Präsentation in `reports/`. |
| `radar/recordings.py` | Echte Aufzeichnungen der App (je Parkhaus, Viertelstunde) als Trainingsdaten. Tagesdateien in `data/recordings/`. |
| `radar/publish.py` | Erzeugt SQL + Prüfsummen, um ein Modell in die App-Datenbank (`radar_models`) zu schreiben. |
| `radar/daily.py` | Der tägliche Lauf: Daten holen, trainieren, entscheiden. Ablauf in `AUTOMATION.md`. |
| `ts/radarModel.ts` | Inferenz, Heatmap, Strömungsfeld, Live-Korrektur. Identisch mit `src/lib/radar/model.ts` in der App. |
| `ts/radarModel.test.ts` | Prüft, dass TypeScript dasselbe rechnet wie Python (40 Fälle), plus Plausibilität. |
| `tests/test_features.py` | Prüft Kalender und dass die schnelle Merkmalsberechnung der Referenz entspricht. |

## Das Modell

**Frage, die es beantwortet:** „Wie voll ist Ort X in h Stunden?“ Andrang 0 heißt leer, 1 heißt so voll wie zu den vollsten Zeiten.

**Eingaben** (bewusst nur das, was die App live auch kennt):
- welcher Ort und welcher Typ (Markt, Parkhaus, …)
- Zielzeit: Uhrzeit, Wochentag, Markt offen?, Läden offen?, Abstand zu Weihnachten
- Wetter zur Zielzeit: Temperatur, Regen in mm/h (in der App aus der stündlichen Vorhersage)
- **Parkhausbelegung jetzt**: das Live-Signal. Ist heute mehr los als üblich, sieht das Modell es hier.
- Vorhersageabstand h (0–6 h)

**Seit v1.1 zusätzlich als Live-Eingaben:** WLAN-Geräte und abgestellte Leihroller im 250-m-Umkreis jedes Ortes, WLAN-Geräte in der ganzen Altstadt und der Radverkehr von gestern (echt, relativ zu einem normalen Tag). WLAN und Roller gehen *relativ* ein: Zählwert geteilt durch den „voll“-Wert dieses Ortes, den der Nachtlauf aus den echten Aufzeichnungen bestimmt. Solange es für einen Ort noch keinen solchen Maßstab gibt, sagt die Eingabe `live_known = 0` dem Modell „unbekannt“, und es schätzt ohne sie. Dafür hat es im Training ein Drittel der Zeilen ohne diese Werte gesehen.

**Platzhalter → echt:** Wie WLAN und Roller mit dem Andrang zusammenhängen, lernt das Modell vorerst aus erfundenen, plausiblen Beispielverläufen (`simulate.py`, `synthetic_inputs`). Liegen 7 Tage echte Aufzeichnung vor, löscht der Nachtlauf diese Platzhalter: Alle simulierten Zeilen gelten dann als „WLAN/Roller unbekannt“, und die Bedeutung lernt das Modell nur noch aus echten Daten (`inputs.phase` im Modell zeigt den Stand).

**Aufbau:** Mehrschichtiges Perzeptron 80 → 32 → 16 → 1 mit ReLU (scikit-learn), danach int8-quantisiert (rund 3.100 Gewichte, 21 KB). Warum so klein? Es läuft ohne Server direkt im Browser, und die App kann es als Quelltext mitliefern.

**Live-Korrektur in der App:** Wo es eine echte Messung gibt (Parkhäuser), wird das Modell auf den Messwert gezogen. Die Abweichung klingt mit der Vorhersagezeit ab (Halbwertszeit etwa 1,4 h). Das ist eine einfache Form der Datenassimilation, wie sie auch Wettermodelle nutzen.

**Heatmap und Strömung:** Jeder Ort strahlt seinen Andrang als Gauß-Glocke (Radius 100–200 m) auf ein 60-m-Raster. Parkhäuser nur schwach (ein volles Parkhaus heißt volle Autos, nicht viele Menschen genau dort). Dazu kommen ein flächiger Schein über der ganzen Altstadt, der dem mittleren Andrang an Märkten und Einkaufsstraßen folgt, und die gemessenen WLAN-Knoten als eigene kleine Quellen. Die Strömung ist der Gradient der *Änderung* zwischen zwei Zeitpunkten: Pfeile zeigen dorthin, wo es voller wird, und weg von dort, wo es sich leert.

## Was ist echt, was ist erfunden? (bitte so kommunizieren)

| Teil | Herkunft |
|---|---|
| Radverkehr an 7 Zählstellen, 15-min, Advent 2023–2026 | **echt** (Stadt Münster, Datenlizenz Deutschland – Namensnennung 2.0) |
| „Stadtpuls“: wie lebhaft ein Tag insgesamt war | **echt**, aus den Radzählstellen abgeleitet |
| Markttermine und Öffnungszeiten | **echt** (stadt-muenster.de/weihnachtsmarkt) |
| Koordinaten der Parkhäuser | **echt** (OpenStreetMap, aus der App übernommen) |
| Tagesprofile von Märkten, Parkhäusern, Läden, Bahnhof, Kneipen | **simuliert** nach Regeln, mit dem echten Stadtpuls skaliert |
| Wetter der Vergangenheit | **abgeleitet**: Regen aus echten Einbrüchen im Radverkehr plus Zufallsschauer, Temperatur als glatter Zufallsverlauf. Historische Wetterdienste waren aus der Arbeitsumgebung nicht erreichbar. |

Für die simulierten Orte lernt das Modell also vor allem die Regeln, die in `simulate.py` stehen, plus den echten Puls der Stadt. Die Radzählstellen sind der einzige wirklich harte Test.

## Wie gut ist es?

Fehler als mittlere Abweichung in Punkten von 100. Die Faustregel ist „so voll wie im Training an diesem Wochentag zu dieser Viertelstunde“.

| | Modell | Faustregel |
|---|---|---|
| Validierung (Advent 2025) | **4,4** | 6,8 |
| Test (Advent 2026 bis 4.12.) | **4,3** | 5,1 |
| davon echte Radzählstellen, Test | 9,3 | 9,1 |

Ehrlich gelesen: Bei den simulierten Orten schlägt das Netz die Faustregel deutlich, weil es Wetter und den Live-Puls nutzt. Bei den **echten** Radzähldaten 2026 ist es nur gleichauf. Der Radverkehr hängt stark am echten Wetter, und das kennt das Training nur näherungsweise. Das ist der erste Ansatzpunkt für ein besseres Modell (siehe unten). Details in `reports/metrics.json` und `reports/model_vs_baseline.png`.

## Modell aktualisieren → App

**Täglich automatisch:** Jeden Morgen gegen 03:35 Uhr holt ein geplanter Lauf die Aufzeichnungen des Vortags, trainiert neu und schreibt das Modell in die App-Datenbank, wenn es auf echten Daten nicht schlechter ist. Die App lädt es von dort. Details in `AUTOMATION.md`.

**Von Hand, wenn sich Eingaben oder Orte ändern:** Das kann der tägliche Lauf nicht, weil dann auch der Code der App passen muss.
1. Hier ändern (z. B. Orte in `config.py`), dann `./run_all.sh`. Alle Tests müssen grün sein.
2. `models/radar_mlp.json` in der App nach `src/lib/radar/radar_mlp.json` übernehmen und `ts/radarModel.ts` nach `src/lib/radar/model.ts`. Die Paritätsfälle stammen aus `models/parity_cases.json`.

## Nächste Schritte, die sich lohnen

- **Echte Parkhausdaten fließen seit dem 6.12. täglich ein.** Mit jedem Tag ersetzen sie mehr von den simulierten Parkhausprofilen.
- **WLAN-Geräte und Leihroller als Live-Eingaben:** Die App zeichnet beides schon auf. Dafür ändern sich aber die Modell-Eingaben, also braucht es ein Code-Update in der App (siehe oben).
- **Echtes historisches Wetter** (DWD/Bright Sky) statt abgeleitetem, damit die Radzählstellen besser werden.
