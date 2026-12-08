// Closed tracks: loading, projection and poses, the same arithmetic as
// src/dwm/sim/track.py.
//
// A track is a closed centre line stored as points with uniform spacing. For a
// point of the plane, `projectWithTangent` says how far along the track it is
// (`s`) and how far to the left of the centre line (`d`). A lookup grid gives a
// nearby segment, a short walk finds the segment that owns the point, and the
// position inside the segment follows from the tangents at its two ends.
//
// Tracks are loaded from the JSON the Python reference writes. This port never
// generates a track and never builds a grid.

import type { TrackParams } from "./config.ts";

const FORMAT_VERSION = 1;
const MAX_WALK = 16; // upper bound of the segment walk in the projection

export interface Track {
  readonly seed: number;
  readonly params: TrackParams;
  readonly count: number; // number of points N, the line is closed: point N is point 0
  readonly px: Float64Array; // (N) points
  readonly py: Float64Array;
  readonly tx: Float64Array; // (N) unit tangent at each point
  readonly ty: Float64Array;
  readonly segX: Float64Array; // (N) vector from point k to point k + 1
  readonly segY: Float64Array;
  readonly segLen: Float64Array;
  readonly sAt: Float64Array; // (N + 1) distance along the track at each point
  readonly length: number;
  readonly grid: Int16Array; // (gridNy * gridNx) nearest segment per cell or -1, row by row
  readonly gridNx: number;
  readonly gridNy: number;
  readonly gridOriginX: number; // lower left corner of cell (0, 0)
  readonly gridOriginY: number;
}

/** Where a point of the plane lies on the track. All numbers are NaN if `valid` is false. */
export interface Projection {
  d: number; // lateral offset from the centre line, left positive
  s: number; // distance along the track in [0, length)
  valid: boolean;
  ux: number; // unit tangent of the track at the foot point
  uy: number;
}

export interface Pose {
  x: number;
  y: number;
  direction: number; // of the track, radians
}

const BASE64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/** Decodes standard base64 without relying on a browser or Node function. */
function decodeBase64(text: string): Uint8Array {
  let end = text.length;
  while (end > 0 && text[end - 1] === "=") end--;
  const out = new Uint8Array(Math.floor((end * 3) / 4));
  let bits = 0;
  let held = 0;
  let at = 0;
  for (let i = 0; i < end; i++) {
    const value = BASE64.indexOf(text.charAt(i));
    if (value < 0) throw new Error("grid data is not base64");
    held = (held << 6) | value;
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      out[at++] = (held >> bits) & 0xff;
    }
  }
  return out;
}

interface TrackFile {
  format: number;
  seed: number;
  params: TrackParams;
  points: [number, number][];
  grid: { origin: [number, number]; shape: [number, number]; data: string };
}

/** Rebuilds a track from the JSON data of the Python function `track_to_json`. */
export function trackFromJson(data: unknown): Track {
  const file = data as TrackFile | null;
  if (file === null || typeof file !== "object" || file.format !== FORMAT_VERSION) {
    throw new Error(`unsupported track format ${JSON.stringify((file as TrackFile | null)?.format)}`);
  }
  const [gridNy, gridNx] = file.grid.shape;
  const bytes = decodeBase64(file.grid.data);
  if (bytes.length !== gridNy * gridNx * 2) {
    throw new Error("grid data does not match its shape");
  }
  const grid = new Int16Array(gridNy * gridNx);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  for (let i = 0; i < grid.length; i++) grid[i] = view.getInt16(2 * i, true);

  // Segment vectors, lengths and point tangents of the closed line.
  const n = file.points.length;
  const px = new Float64Array(n);
  const py = new Float64Array(n);
  file.points.forEach(([x, y], i) => {
    px[i] = x;
    py[i] = y;
  });
  const tx = new Float64Array(n);
  const ty = new Float64Array(n);
  const segX = new Float64Array(n);
  const segY = new Float64Array(n);
  const segLen = new Float64Array(n);
  const sAt = new Float64Array(n + 1);
  for (let i = 0; i < n; i++) {
    const next = (i + 1) % n;
    const prev = (i - 1 + n) % n;
    const sx = px[next]! - px[i]!;
    const sy = py[next]! - py[i]!;
    segX[i] = sx;
    segY[i] = sy;
    segLen[i] = Math.sqrt(sx * sx + sy * sy);
    const cx = px[next]! - px[prev]!;
    const cy = py[next]! - py[prev]!;
    const chordLen = Math.sqrt(cx * cx + cy * cy);
    tx[i] = cx / chordLen;
    ty[i] = cy / chordLen;
  }
  for (let i = 0; i < n; i++) sAt[i + 1] = sAt[i]! + segLen[i]!;

  return {
    seed: file.seed,
    params: file.params,
    count: n,
    px,
    py,
    tx,
    ty,
    segX,
    segY,
    segLen,
    sAt,
    length: sAt[n]!,
    grid,
    gridNx,
    gridNy,
    gridOriginX: file.grid.origin[0],
    gridOriginY: file.grid.origin[1],
  };
}

function unknown(out: Projection): Projection {
  out.d = NaN;
  out.s = NaN;
  out.valid = false;
  out.ux = NaN;
  out.uy = NaN;
  return out;
}

/**
 * Lateral offset, distance along the track and track direction for the point
 * (x, y). A point is invalid when the lookup grid does not know a segment near
 * it, or when it lies so close to the centre of a tight bend that no single
 * foot point exists.
 *
 * The result is written into `out` and returned; pass an object to reuse it
 * and avoid an allocation per call.
 *
 * The steps, the same as in the reference:
 * 1. Look up the start segment k in the grid cell of the point.
 * 2. Walk: with g(i) = (p - P_i) . T_i for point P_i and unit tangent T_i,
 *    step back while g(k) < 0, else forward while g(k + 1) >= 0, at most 16
 *    steps in total. Indices wrap around the closed line in both directions.
 * 3. The walk has come to rest when g(k) >= 0 and g(k + 1) < 0. A point for
 *    which it has not come to rest after the 16 steps is invalid.
 * 4. t = g(k) / (g(k) - g(k + 1)), clamped to [0, 1] (0 if the denominator is
 *    not positive). Foot point F = P_k + t * (P_k+1 - P_k).
 * 5. Tangent at the foot point U = normalised((1 - t) * T_k + t * T_k+1).
 *    d = |p - F| with the sign of U x (p - F). s = sAt[k] + t * segLen[k], and
 *    s - length if that reaches the track length.
 */
export function projectWithTangent(
  track: Track,
  x: number,
  y: number,
  out: Projection = { d: NaN, s: NaN, valid: false, ux: NaN, uy: NaN },
): Projection {
  const { px, py, tx, ty, count: n } = track;
  const cell = track.params.index_cell;
  const fx = Math.floor((x - track.gridOriginX) / cell);
  const fy = Math.floor((y - track.gridOriginY) / cell);
  // Written so that a coordinate that is not a number counts as outside.
  if (!(fx >= 0 && fx < track.gridNx && fy >= 0 && fy < track.gridNy)) return unknown(out);
  let k = track.grid[fy * track.gridNx + fx]!;
  if (k < 0) return unknown(out);

  let k1 = (k + 1) % n;
  let g0 = (x - px[k]!) * tx[k]! + (y - py[k]!) * ty[k]!;
  let g1 = (x - px[k1]!) * tx[k1]! + (y - py[k1]!) * ty[k1]!;
  for (let step = 0; step < MAX_WALK; step++) {
    if (g0 < 0.0) k = (k - 1 + n) % n;
    else if (g1 >= 0.0) k = k1;
    else break;
    k1 = (k + 1) % n;
    g0 = (x - px[k]!) * tx[k]! + (y - py[k]!) * ty[k]!;
    g1 = (x - px[k1]!) * tx[k1]! + (y - py[k1]!) * ty[k1]!;
  }
  if (!(g0 >= 0.0 && g1 < 0.0)) return unknown(out);

  const den = g0 - g1;
  const t = den > 0.0 ? Math.min(Math.max(g0 / den, 0.0), 1.0) : 0.0;
  const footX = px[k]! + t * track.segX[k]!;
  const footY = py[k]! + t * track.segY[k]!;
  let ux = (1.0 - t) * tx[k]! + t * tx[k1]!;
  let uy = (1.0 - t) * ty[k]! + t * ty[k1]!;
  const norm = Math.sqrt(ux * ux + uy * uy);
  ux = ux / norm;
  uy = uy / norm;
  const wx = x - footX;
  const wy = y - footY;
  const dist = Math.sqrt(wx * wx + wy * wy);
  const s = track.sAt[k]! + t * track.segLen[k]!;
  out.d = ux * wy - uy * wx >= 0.0 ? dist : -dist;
  out.s = s >= track.length ? s - track.length : s;
  out.valid = true;
  out.ux = ux;
  out.uy = uy;
  return out;
}

/** Position and tangent direction at distance `s`, shifted `d` to the left. */
export function poseAt(track: Track, s: number, d = 0.0): Pose {
  const n = track.count;
  // The remainder keeps the sign of `s`, like fmod in the reference.
  let along = s % track.length;
  if (along < 0.0) along += track.length;
  // Number of entries of sAt that are not greater than `along`.
  let low = 0;
  let high = n + 1;
  while (low < high) {
    const mid = (low + high) >> 1;
    if (track.sAt[mid]! <= along) low = mid + 1;
    else high = mid;
  }
  const k = Math.min(low - 1, n - 1);
  const k1 = (k + 1) % n;
  const t = Math.min(Math.max((along - track.sAt[k]!) / track.segLen[k]!, 0.0), 1.0);
  let ux = (1.0 - t) * track.tx[k]! + t * track.tx[k1]!;
  let uy = (1.0 - t) * track.ty[k]! + t * track.ty[k1]!;
  const norm = Math.sqrt(ux * ux + uy * uy);
  ux = ux / norm;
  uy = uy / norm;
  return {
    x: track.px[k]! + t * track.segX[k]! - d * uy,
    y: track.py[k]! + t * track.segY[k]! + d * ux,
    direction: Math.atan2(uy, ux),
  };
}
