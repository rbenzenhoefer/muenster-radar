// Münster-Radar: Prognosemodell, Heatmap und Strömungsfeld – ohne Abhängigkeiten.
//
// Diese Datei ist die Brücke zwischen dem Python-Training (radar/train.py) und der App.
// Sie baut denselben Merkmalsvektor wie radar/features.py, rechnet das trainierte Netz
// (Gewichte aus models/radar_mlp.json) vorwärts und macht aus den Vorhersagen je Ort
// eine Heatmap und ein Vektorfeld. ts/radarModel.test.ts prüft die Gleichheit mit Python.

export type Kind = "market" | "parking" | "shopping" | "transit" | "nightlife" | "bike";

export interface Anchor {
  readonly id: string;
  readonly name: string;
  readonly kind: Kind;
  readonly lat: number;
  readonly lng: number;
  readonly weight: number;
  readonly radius_m: number;
  readonly closes_early: boolean;
}

export interface ModelBundle {
  readonly name: string;
  readonly version: string;
  readonly feature_names: ReadonlyArray<string>;
  readonly mean: ReadonlyArray<number>;
  readonly std: ReadonlyArray<number>;
  /** int8-quantised dense layers: weight[j][i] = q[j][i] * s[j] */
  readonly layers: ReadonlyArray<{
    readonly q: ReadonlyArray<ReadonlyArray<number>>;
    readonly s: ReadonlyArray<number>;
    readonly b: ReadonlyArray<number>;
  }>;
  readonly max_horizon_h: number;
  readonly kinds: ReadonlyArray<Kind>;
  readonly anchors: ReadonlyArray<Anchor>;
  readonly metrics: Readonly<Record<string, Readonly<Record<string, number>>>>;
}

/** Wall-clock time in Münster; the model was trained on local time. */
export interface LocalTime {
  readonly year: number;
  readonly month: number; // 1-12
  readonly day: number;
  readonly hour: number; // 0-23
  readonly minute: number;
}

export interface Conditions {
  /** Weather at the target time (in the app: hourly forecast). */
  readonly tempC: number;
  readonly precipMm: number;
  /** Mean occupancy 0..1 of the car parks right now (live). */
  readonly parkingNow: number;
}

// ---------------------------------------------------------------- calendar

const BERLIN = new Intl.DateTimeFormat("en-GB", {
  timeZone: "Europe/Berlin",
  year: "numeric",
  month: "2-digit",
  day: "2-digit",
  hour: "2-digit",
  minute: "2-digit",
  hourCycle: "h23",
});

export function toLocal(date: Date): LocalTime {
  const parts = Object.fromEntries(BERLIN.formatToParts(date).map((p) => [p.type, p.value]));
  return {
    year: Number(parts.year),
    month: Number(parts.month),
    day: Number(parts.day),
    hour: Number(parts.hour),
    minute: Number(parts.minute),
  };
}

const DAY_MS = 86_400_000;

function dayNumber(year: number, month: number, day: number): number {
  return Date.UTC(year, month - 1, day) / DAY_MS;
}

/** Monday = 0 … Sunday = 6, like Python's date.weekday(). */
export function weekday(t: LocalTime): number {
  return (new Date(Date.UTC(t.year, t.month - 1, t.day)).getUTCDay() + 6) % 7;
}

function firstAdvent(year: number): number {
  const christmas = dayNumber(year, 12, 25);
  const wd = (new Date(christmas * DAY_MS).getUTCDay() + 6) % 7;
  const back = (wd + 1) % 7 || 7;
  return christmas - back - 21;
}

export function marketSeason(year: number, closesEarly: boolean): readonly [number, number] {
  return [firstAdvent(year) - 6, dayNumber(year, 12, closesEarly ? 22 : 23)];
}

function hourOf(t: LocalTime): number {
  return t.hour + t.minute / 60;
}

export function marketOpen(anchor: Anchor, t: LocalTime): boolean {
  if (anchor.kind !== "market") {
    return false;
  }
  const [start, end] = marketSeason(t.year, anchor.closes_early);
  const today = dayNumber(t.year, t.month, t.day);
  if (today < start || today > end) {
    return false;
  }
  const wd = weekday(t);
  const close = wd === 4 || wd === 5 ? 21 : 20;
  const h = hourOf(t);
  return h >= 11 && h < close;
}

export function anyMarketOpen(anchors: ReadonlyArray<Anchor>, t: LocalTime): boolean {
  return anchors.some((a) => marketOpen(a, t));
}

export function shopsOpen(t: LocalTime): boolean {
  const h = hourOf(t);
  const md = t.month * 100 + t.day;
  if (weekday(t) === 6 || md === 1225 || md === 1226) {
    return false;
  }
  if (md === 1224 || md === 1231) {
    return h >= 10 && h < 14;
  }
  return h >= 10 && h < 20;
}

// ---------------------------------------------------------------- features + network

function harmonics(hour: number): Array<number> {
  const a = (2 * Math.PI * hour) / 24;
  return [Math.sin(a), Math.cos(a), Math.sin(2 * a), Math.cos(2 * a)];
}

export function featureVector(
  bundle: ModelBundle,
  anchorIndex: number,
  target: LocalTime,
  horizonH: number,
  c: Conditions,
): Float64Array {
  const anchors = bundle.anchors;
  const anchor = anchors[anchorIndex];
  if (anchor === undefined) {
    throw new Error(`Unbekannter Ort ${anchorIndex}`);
  }
  const x = new Float64Array(bundle.feature_names.length);
  x[anchorIndex] = 1;
  let o = anchors.length;
  x[o + bundle.kinds.indexOf(anchor.kind)] = 1;
  o += bundle.kinds.length;
  const h = hourOf(target);
  x.set(harmonics(h), o);
  o += 4;
  x[o + weekday(target)] = 1;
  o += 7;
  x[o] = marketOpen(anchor, target) ? 1 : 0;
  x[o + 1] = anyMarketOpen(anchors, target) ? 1 : 0;
  x[o + 2] = shopsOpen(target) ? 1 : 0;
  o += 3;
  const toXmas = dayNumber(target.year, 12, 24) - dayNumber(target.year, target.month, target.day);
  x[o] = Math.min(1, Math.max(0, 1 - toXmas / 30));
  x[o + 1] = toXmas < 0 ? 1 : 0;
  o += 2;
  x[o] = c.tempC / 10;
  x[o + 1] = Math.log1p(Math.max(0, c.precipMm));
  o += 2;
  x[o] = horizonH / bundle.max_horizon_h;
  x[o + 1] = c.parkingNow;
  o += 2;
  x.set(harmonics((((h - horizonH) % 24) + 24) % 24), o);
  return x;
}

export function forward(bundle: ModelBundle, features: Float64Array): number {
  let a: Array<number> = Array.from(features, (v, i) => (v - (bundle.mean[i] ?? 0)) / (bundle.std[i] ?? 1));
  bundle.layers.forEach((layer, li) => {
    const out = layer.b.map((bias, j) => {
      const row = layer.q[j] ?? [];
      let sum = 0;
      for (let i = 0; i < a.length; i += 1) {
        sum += (row[i] ?? 0) * (a[i] ?? 0);
      }
      return bias + sum * (layer.s[j] ?? 0);
    });
    a = li < bundle.layers.length - 1 ? out.map((v) => Math.max(0, v)) : out;
  });
  return Math.min(1, Math.max(0, a[0] ?? 0));
}

export interface AnchorForecast {
  readonly anchor: Anchor;
  /** Predicted crowding 0..1 at the target time. */
  readonly value: number;
}

/**
 * Crowding of every anchor at now + horizonH.
 * conditions(target) supplies the weather at the target time and the live parking value.
 * Horizons beyond max_horizon_h are clamped (the model was trained for 0-6 h).
 */
export function forecastAll(
  bundle: ModelBundle,
  now: Date,
  horizonH: number,
  conditions: (targetUtc: Date) => Conditions,
): ReadonlyArray<AnchorForecast> {
  const h = Math.min(bundle.max_horizon_h, Math.max(0, horizonH));
  const targetUtc = new Date(now.getTime() + horizonH * 3_600_000);
  const target = toLocal(targetUtc);
  const c = conditions(targetUtc);
  return bundle.anchors.map((anchor, i) => ({
    anchor,
    value: forward(bundle, featureVector(bundle, i, target, h, c)),
  }));
}

// ---------------------------------------------------------------- heatmap + flow

export interface Grid {
  readonly south: number;
  readonly west: number;
  readonly rows: number;
  readonly cols: number;
  readonly dLat: number;
  readonly dLng: number;
  /** row-major, rows from south to north */
  readonly values: Float64Array;
}

/** Inner city incl. Hbf, Hafen and Schloss; ~60 m cells. */
export const DEFAULT_BOUNDS = { south: 51.945, west: 7.605, north: 51.975, east: 7.65 } as const;
const M_PER_DEG_LAT = 111_320;

export function heatGrid(
  forecasts: ReadonlyArray<AnchorForecast>,
  bounds: { south: number; west: number; north: number; east: number } = DEFAULT_BOUNDS,
  cellM = 60,
): Grid {
  const mPerDegLng = M_PER_DEG_LAT * Math.cos((((bounds.south + bounds.north) / 2) * Math.PI) / 180);
  const dLat = cellM / M_PER_DEG_LAT;
  const dLng = cellM / mPerDegLng;
  const rows = Math.ceil((bounds.north - bounds.south) / dLat);
  const cols = Math.ceil((bounds.east - bounds.west) / dLng);
  const values = new Float64Array(rows * cols);
  for (const { anchor, value } of forecasts) {
    const amp = value * anchor.weight;
    if (amp <= 0.001) {
      continue;
    }
    const r0 = (anchor.lat - bounds.south) / dLat;
    const c0 = (anchor.lng - bounds.west) / dLng;
    const sigmaCells = anchor.radius_m / cellM;
    const reach = Math.ceil(3 * sigmaCells);
    for (let r = Math.max(0, Math.floor(r0 - reach)); r <= Math.min(rows - 1, Math.ceil(r0 + reach)); r += 1) {
      for (let c = Math.max(0, Math.floor(c0 - reach)); c <= Math.min(cols - 1, Math.ceil(c0 + reach)); c += 1) {
        const d2 = ((r + 0.5 - r0) ** 2 + (c + 0.5 - c0) ** 2) / sigmaCells ** 2;
        values[r * cols + c] = (values[r * cols + c] ?? 0) + amp * Math.exp(-0.5 * d2);
      }
    }
  }
  return { south: bounds.south, west: bounds.west, rows, cols, dLat, dLng, values };
}

/** Value of a grid at a coordinate (bilinear), for tooltips and particles. */
export function sample(grid: Grid, lat: number, lng: number): number {
  const r = (lat - grid.south) / grid.dLat - 0.5;
  const c = (lng - grid.west) / grid.dLng - 0.5;
  const r0 = Math.max(0, Math.min(grid.rows - 2, Math.floor(r)));
  const c0 = Math.max(0, Math.min(grid.cols - 2, Math.floor(c)));
  const fr = Math.min(1, Math.max(0, r - r0));
  const fc = Math.min(1, Math.max(0, c - c0));
  const v = (rr: number, cc: number): number => grid.values[rr * grid.cols + cc] ?? 0;
  return (
    v(r0, c0) * (1 - fr) * (1 - fc) +
    v(r0 + 1, c0) * fr * (1 - fc) +
    v(r0, c0 + 1) * (1 - fr) * fc +
    v(r0 + 1, c0 + 1) * fr * fc
  );
}

export interface FlowVector {
  readonly lat: number;
  readonly lng: number;
  /** direction in metres-per-step units, east and north */
  readonly east: number;
  readonly north: number;
  readonly strength: number;
}

/**
 * Where do people move? Towards places that are filling up, away from places that empty.
 * Flow = gradient of (later - earlier) density. Both grids must share the same layout.
 */
export function flowField(earlier: Grid, later: Grid, stride = 3): Array<FlowVector> {
  const out: Array<FlowVector> = [];
  const delta = (r: number, c: number): number =>
    (later.values[r * later.cols + c] ?? 0) - (earlier.values[r * earlier.cols + c] ?? 0);
  for (let r = 1; r < later.rows - 1; r += stride) {
    for (let c = 1; c < later.cols - 1; c += stride) {
      const north = (delta(r + 1, c) - delta(r - 1, c)) / 2;
      const east = (delta(r, c + 1) - delta(r, c - 1)) / 2;
      const strength = Math.hypot(east, north);
      if (strength > 1e-4) {
        out.push({
          lat: later.south + (r + 0.5) * later.dLat,
          lng: later.west + (c + 0.5) * later.dLng,
          east,
          north,
          strength,
        });
      }
    }
  }
  return out;
}

/** Continuous flow at any point (for animated particles). */
export function flowAt(earlier: Grid, later: Grid, lat: number, lng: number): { east: number; north: number } {
  const dLat = later.dLat;
  const dLng = later.dLng;
  const d = (la: number, ln: number): number => sample(later, la, ln) - sample(earlier, la, ln);
  return {
    north: (d(lat + dLat, lng) - d(lat - dLat, lng)) / 2,
    east: (d(lat, lng + dLng) - d(lat, lng - dLng)) / 2,
  };
}

// ---------------------------------------------------------------- live correction

/**
 * Data assimilation light: where a live measurement exists (car parks), the model is pulled
 * towards it. The deviation measured now fades out with the forecast horizon
 * (half-life ~1.4 h), so "today is busier than usual" carries into the next hours.
 *
 * modelNow: model value of each anchor at horizon 0; measuredNow: live value per anchor id.
 */
export function assimilate(
  forecasts: ReadonlyArray<AnchorForecast>,
  modelNow: ReadonlyArray<AnchorForecast>,
  measuredNow: ReadonlyMap<string, number>,
  horizonH: number,
): ReadonlyArray<AnchorForecast> {
  const weight = Math.exp(-Math.max(0, horizonH) / 2);
  const now = new Map(modelNow.map((f) => [f.anchor.id, f.value]));
  return forecasts.map((f) => {
    const measured = measuredNow.get(f.anchor.id);
    const model = now.get(f.anchor.id);
    if (measured === undefined || model === undefined) {
      return f;
    }
    return { anchor: f.anchor, value: Math.min(1, Math.max(0, f.value + (measured - model) * weight)) };
  });
}

/** Feed name of a car park ("Parkhaus Theater") -> anchor id ("p__parkhaus_theater"). */
export function parkingAnchorId(feedName: string): string {
  const slug = feedName
    .toLowerCase()
    .replaceAll("ä", "ae")
    .replaceAll("ö", "oe")
    .replaceAll("ü", "ue")
    .replaceAll("ß", "ss")
    .replaceAll(/[^a-z0-9]+/gu, "_")
    .replaceAll(/^_|_$/gu, "");
  return `p__${slug}`;
}
