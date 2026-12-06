// Prüft, dass TypeScript exakt dasselbe rechnet wie Python.
// Start:  node ts/radarModel.test.ts   (Node >= 22.18, Typen werden einfach weggelassen)

import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

import {
  type ModelBundle,
  featureVector,
  flowField,
  forecastAll,
  forward,
  heatGrid,
  marketSeason,
  sample,
  assimilate,
  parkingAnchorId,
  anchorSources,
  cityBackground,
  wifiSources,
  localCounts,
  bikeLevel,
  toLocal,
  weekday,
} from "./radarModel.ts";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const bundle = JSON.parse(readFileSync(join(root, "models/radar_mlp.json"), "utf8")) as ModelBundle;
const cases = JSON.parse(readFileSync(join(root, "models/parity_cases.json"), "utf8")) as Array<{
  anchor: string;
  target: string;
  horizon_h: number;
  temp_c: number;
  precip_mm: number;
  parking_now: number;
  wifi_raw: number;
  scooters_raw: number;
  wifi_city_raw: number;
  inputs_override: Record<string, unknown>;
  bike_level: number;
  expected: number;
}>;

let failures = 0;
function check(name: string, ok: boolean, detail = ""): void {
  if (!ok) {
    failures += 1;
    console.log(`FAIL ${name} ${detail}`);
  }
}

// 1. Kalender gegen die bekannten Markttermine
const day = (y: number, m: number, d: number): number => Date.UTC(y, m - 1, d) / 86_400_000;
check("Saison 2025", marketSeason(2025, false)[0] === day(2025, 11, 24));
check("Saison 2026", marketSeason(2026, false)[0] === day(2026, 11, 23));
check("Lamberti 22.12.", marketSeason(2026, true)[1] === day(2026, 12, 22));
check("Wochentag", weekday({ year: 2026, month: 12, day: 6, hour: 0, minute: 0 }) === 6);
const winter = toLocal(new Date("2026-12-06T17:30:00Z"));
check("Zeitzone Winter", winter.hour === 18 && winter.minute === 30, JSON.stringify(winter));

// 2. Gleichheit mit Python auf festen Fällen
let maxDiff = 0;
for (const c of cases) {
  const [date, time] = c.target.split("T");
  const [y, m, d] = (date ?? "").split("-").map(Number);
  const [hh, mm] = (time ?? "").split(":").map(Number);
  const target = { year: y ?? 0, month: m ?? 0, day: d ?? 0, hour: hh ?? 0, minute: mm ?? 0 };
  const index = bundle.anchors.findIndex((a) => a.id === c.anchor);
  const caseBundle = { ...bundle, inputs: { ...bundle.inputs, ...c.inputs_override } } as ModelBundle;
  const x = featureVector(caseBundle, index, target, c.horizon_h, {
    tempC: c.temp_c,
    precipMm: c.precip_mm,
    parkingNow: c.parking_now,
    wifiCity: c.wifi_city_raw,
    bikeLevel: c.bike_level,
    local: new Map([[c.anchor, { wifi: c.wifi_raw, scooters: c.scooters_raw }]]),
  });
  const diff = Math.abs(forward(caseBundle, x) - c.expected);
  maxDiff = Math.max(maxDiff, diff);
}
// Gewichte sind auf 5 Nachkommastellen gerundet -> kleine Abweichung erlaubt
check("Parität Python/TS", maxDiff < 2e-3, `max diff ${maxDiff}`);

// 3. Plausibilität: Samstagabend in der Saison voller als Dienstagmorgen
const noLocal = new Map<string, { wifi: number; scooters: number }>();
const cond = () => ({ tempC: 3, precipMm: 0, parkingNow: 0.6, wifiCity: 120, bikeLevel: 1, local: noLocal });
const lamberti = (iso: string): number =>
  forecastAll(bundle, new Date(iso), 0, cond).find((f) => f.anchor.id === "m_lamberti")?.value ?? -1;
const satEvening = lamberti("2026-12-12T17:00:00Z");
const tueMorning = lamberti("2026-12-08T08:00:00Z");
check("Markt Sa-Abend > Di-Morgen", satEvening > tueMorning + 0.3, `${satEvening} vs ${tueMorning}`);
const rainy = forecastAll(bundle, new Date("2026-12-12T17:00:00Z"), 0, () => ({ tempC: 3, precipMm: 3, parkingNow: 0.6, wifiCity: 120, bikeLevel: 1, local: noLocal }))
  .find((f) => f.anchor.id === "m_lamberti")?.value ?? -1;
check("Regen leert den Markt", rainy < satEvening, `${rainy} vs ${satEvening}`);

// 4. Heatmap und Strömung: abends (Markt schließt) fließt es vom Markt weg
const grid = (h: number) => {
  const f = forecastAll(bundle, new Date("2026-12-12T19:00:00Z"), h, cond);
  return heatGrid([...anchorSources(f), cityBackground(f)]);
};
const before = grid(0);
const after = grid(1.5);
check("Heatmap hat Werte", Math.max(...before.values) > 0.3);
check("Lamberti heißer als Aasee", sample(before, 51.9632, 7.6286) > sample(before, 51.955, 7.611) * 3);
check("Altstadt flächig warm", sample(before, 51.9622, 7.6240) > 0.1, String(sample(before, 51.9622, 7.624)));

// 6. v1.1-Eingaben: Zählen im Umkreis, Radverkehr, WLAN wirkt
const counts = localCounts(bundle, [{ lat: 51.9633, lng: 7.6287, count: 30 }, { lat: 51.95, lng: 7.6, count: 99 }], [
  { lat: 51.9631, lng: 7.6285, count: 1 },
  { lat: 51.9631, lng: 7.6285, count: 1 },
]);
check("WLAN im Umkreis", counts.get("m_lamberti")?.wifi === 30 && counts.get("m_lamberti")?.scooters === 2);
check("Rad-Level", Math.abs(bikeLevel(bundle, [{ id: "100035541", lastDayTotal: 12042 }, { id: "100031297", lastDayTotal: null }]) - 1) < 1e-9);
// Mit Maßstab (wie nach dem ersten echten Nachtlauf) muss WLAN wirken
const scaled = {
  ...bundle,
  inputs: { ...bundle.inputs, wifi_scale: { m_lamberti: 20 }, scooter_scale: { m_lamberti: 10 }, wifi_city_scale: 250 },
};
const withWifi = (n: number) =>
  forecastAll(scaled, new Date("2026-12-12T17:00:00Z"), 0, () => ({
    tempC: 3, precipMm: 0, parkingNow: 0.6, wifiCity: 120, bikeLevel: 1,
    local: new Map([["m_lamberti", { wifi: n, scooters: 8 }]]),
  })).find((f) => f.anchor.id === "m_lamberti")?.value ?? -1;
check("mehr WLAN -> voller", withWifi(40) > withWifi(2), `${withWifi(40)} vs ${withWifi(2)}`);
check("WLAN-Quellen", wifiSources(bundle, [{ lat: 51.96, lng: 7.62, count: 10 }])[0]?.amp === 0.5);
const flow = flowField(before, after);
check("Strömung vorhanden", flow.length > 50, String(flow.length));

// 5. Live-Korrektur: Messung zieht das Modell jetzt voll, in 6 h kaum noch
const nowF = forecastAll(bundle, new Date("2026-12-12T15:00:00Z"), 0, cond);
const id = parkingAnchorId("Parkhaus Münster-Arkaden");
check("Parkhaus-ID", bundle.anchors.some((a) => a.id === id), id);
const live = new Map([[id, 0.99]]);
const at0 = assimilate(nowF, nowF, live, 0).find((f) => f.anchor.id === id)?.value ?? 0;
const later = forecastAll(bundle, new Date("2026-12-12T15:00:00Z"), 6, cond);
const raw6 = later.find((f) => f.anchor.id === id)?.value ?? 0;
const at6 = assimilate(later, nowF, live, 6).find((f) => f.anchor.id === id)?.value ?? 0;
check("Assimilation h=0", Math.abs(at0 - 0.99) < 1e-9, String(at0));
check("Assimilation klingt ab", Math.abs(at6 - raw6) < Math.abs(0.99 - (nowF.find((f) => f.anchor.id === id)?.value ?? 0)) * 0.1);

console.log(
  failures === 0
    ? `OK – ${cases.length} Paritätsfälle (max. Abweichung ${maxDiff.toExponential(1)}), Kalender, Plausibilität, Heatmap, Strömung`
    : `${failures} Fehler`,
);
console.log(`   Lamberti Sa 18 Uhr ${satEvening.toFixed(2)}, bei Regen ${rainy.toFixed(2)}, Di 9 Uhr ${tueMorning.toFixed(2)}`);
process.exit(failures === 0 ? 0 : 1);
