# Täglicher Modell-Lauf (ca. 03:35 Uhr)

Ein geplanter Claude-Lauf führt jeden Morgen diese Schritte aus. Er startet als frische Sitzung in der Cloud, holt den Code aus diesem Repo und spricht über den Lovable-Konnektor mit der Datenbank der App (Projekt `7611ab2e-4353-4886-8cda-f3c172df1cac`).

**Warum so und nicht direkt per HTTP?** Die Cloud-Umgebung darf weder `*.lovable.app` noch die Datenbank direkt erreichen. Der Lovable-Konnektor (`query_database`) ist der einzige Weg. Jede Übergabe ist deshalb mit einer Prüfsumme gesichert: md5 für die Daten, gewichtete Summen für das Modell. Ein Abschreibfehler fällt so sofort auf.

## Ablauf

1. **Vorbereiten:** `pip install --break-system-packages numpy pandas scikit-learn matplotlib pytest`
2. **Aufzeichnungen holen:** `python -m radar.daily sql` gibt für jeden fehlenden oder unvollständigen UTC-Tag eine SQL-Abfrage aus. Jede davon mit `query_database` ausführen. Die Antwort (JSON mit `csv`, `md5`, `slots`) unverändert in eine Datei schreiben, dann `python -m radar.daily save <DATUM> <datei>`. Meldet das einen md5-Fehler: Abfrage einmal wiederholen. Klappt es dann immer noch nicht, den Tag überspringen und im Bericht nennen.
3. **Trainieren und entscheiden:** `python -m radar.daily run`. Das lädt die Radzähldaten, simuliert, trainiert, testet (Python + TypeScript-Parität) und entscheidet:
   - **übernommen**, wenn das neue Modell auf zurückgehaltenen echten Parkhausdaten höchstens 2 % schlechter ist als das laufende und auf der Simulation höchstens 25 % schlechter. Gibt es noch zu wenig echte Testdaten (weniger als 200 Zeilen), gilt: auf der Simulation höchstens 5 % schlechter.
   - **unverändert**, wenn die Gewichte identisch sind.
   - **abgelehnt** sonst, oder wenn sich Eingaben oder Orte geändert haben (das braucht ein Code-Update in der App).
   Die letzte Zeile ist `PUBLISH=ja` oder `PUBLISH=nein`.
4. **Nur bei `PUBLISH=ja`:**
   - Inhalt von `build/insert_model.sql` unverändert mit `query_database` ausführen. Die Antwort enthält die `id`.
   - `build/verify_model.sql` ausführen und die Ergebnis-Zeile prüfen: `python -m radar.publish --check '<JSON der Zeile>'`.
   - Bei `FEHLER`: `delete from public.radar_models where id = <id>` und im Bericht melden. Die App nimmt dann wieder das vorherige Modell.
5. **Sichern:** `git add data/recordings models reports/daily reports/metrics.json reports/decision.json`, dann committen und pushen.
6. **Bericht:** Inhalt von `reports/daily/<heute>.md` plus ggf. Probleme.

## Was die App damit macht

Die App lädt alle 30 Minuten die neueste Zeile aus `radar_models` und prüft sie: gleiche Merkmale, gleiche Orte, passende Schichtgrößen. Nur dann nutzt sie das Modell, sonst das eingebaute Startmodell. Ein neues Modell geht also live, ohne dass die App neu veröffentlicht werden muss.

## Von Hand ausführen

Dieselben Schritte gehen auch lokal. Für Schritt 2 und 4 braucht es den Lovable-Konnektor, also eine Claude-Sitzung. `python -m radar.daily run` allein trainiert mit den Aufzeichnungen, die schon in `data/recordings/` liegen.
