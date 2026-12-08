// The driver's view, operation by operation the same as src/dwm/sim/camera.py.
//
// A pinhole camera at a fixed height looks ahead and slightly down. Every pixel
// is split into sub-samples. The viewing ray of a sub-sample either goes to the
// sky or hits the ground plane; a ground point is coloured from the track map.
// Each sub-sample knows how much ground it covers across and along the road,
// and a line contributes by the share of that footprint it fills.
//
// The formula is written out in the module text of the reference. One
// difference is allowed: the order in which the sub-samples of a pixel are
// added. Where the mean falls on a half, a channel may differ by one step.

import type { CameraParams, Rgb, SceneStyle } from "./config.ts";
import { projectWithTangent, type Projection, type Track } from "./track.ts";
import type { VehicleState } from "./vehicle.ts";

function clamp(x: number, low: number, high: number): number {
  return Math.min(Math.max(x, low), high);
}

/** Painted length of the dashed line from 0 to x. */
function painted(x: number, period: number, dashLength: number): number {
  const whole = Math.floor(x / period);
  return whole * dashLength + Math.min(x - whole * period, dashLength);
}

export class Camera {
  readonly width: number;
  readonly height: number;
  private readonly cam: CameraParams;
  private readonly scene: SceneStyle;
  private readonly grassMid: Rgb;
  // Sum of the sky sub-samples of every pixel, the part of the image that never changes.
  private readonly skySum: Float64Array;
  // One entry per sub-sample that looks at the ground.
  private readonly pixel: Int32Array; // index of the pixel it belongs to
  private readonly px: Float64Array; // ground point in the vehicle frame, x ahead
  private readonly py: Float64Array; // y left
  private readonly fade: Float64Array; // how far the grass pattern has faded
  private readonly haze: Float64Array;
  private readonly acy: Float64Array; // ground shift to the next sub-sample column
  private readonly arx: Float64Array; // ground shift to the next sub-sample row
  private readonly ary: Float64Array;
  private readonly sums: Float64Array;
  private readonly hit: Projection = { d: NaN, s: NaN, valid: false, ux: NaN, uy: NaN };

  constructor(cam: CameraParams, scene: SceneStyle) {
    this.cam = cam;
    this.scene = scene;
    this.width = cam.width;
    this.height = cam.height;
    const { grass_a: a, grass_b: b } = scene;
    this.grassMid = [(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0, (a[2] + b[2]) / 2.0];

    const n = cam.supersample;
    const f = cam.width / 2.0 / Math.tan((cam.hfov_deg * (Math.PI / 180.0)) / 2.0);
    const k = 1.0 / (n * f);
    const theta = cam.pitch_down_deg * (Math.PI / 180.0);
    const cosT = Math.cos(theta);
    const sinT = Math.sin(theta);
    this.skySum = new Float64Array(cam.width * cam.height * 3);
    this.sums = new Float64Array(cam.width * cam.height * 3);
    const pixel: number[] = [];
    const px: number[] = [];
    const py: number[] = [];
    const fade: number[] = [];
    const haze: number[] = [];
    const acy: number[] = [];
    const arx: number[] = [];
    const ary: number[] = [];
    for (let subRow = 0; subRow < cam.height * n; subRow++) {
      const row = Math.floor(subRow / n);
      const v = (row + ((subRow % n) + 0.5) / n - cam.height / 2.0) / f;
      const rx = cosT - v * sinT;
      const rz = -sinT - v * cosT;
      for (let subCol = 0; subCol < cam.width * n; subCol++) {
        const col = Math.floor(subCol / n);
        const u = (col + ((subCol % n) + 0.5) / n - cam.width / 2.0) / f;
        const ry = -u;
        const at = row * cam.width + col;
        if (rz >= -1e-6) {
          const blend = clamp((3.0 * rz) / Math.sqrt(rx * rx + ry * ry + rz * rz), 0, 1);
          for (let c = 0; c < 3; c++) {
            const horizon = scene.horizon[c]!;
            this.skySum[at * 3 + c]! += horizon + (scene.sky_top[c]! - horizon) * blend;
          }
          continue;
        }
        const t = cam.cam_height / -rz;
        const dist = t * Math.sqrt(rx * rx + ry * ry);
        const dt = (-cam.cam_height * cosT) / (rz * rz);
        pixel.push(at);
        px.push(cam.forward_offset + t * rx);
        py.push(t * ry);
        fade.push(clamp(dist / scene.grass_fade, 0.0, 1.0));
        haze.push(clamp(dist / cam.haze_distance, 0.0, 1.0));
        acy.push(-t * k);
        arx.push((dt * rx - t * sinT) * k);
        ary.push(dt * ry * k);
      }
    }
    this.pixel = Int32Array.from(pixel);
    this.px = Float64Array.from(px);
    this.py = Float64Array.from(py);
    this.fade = Float64Array.from(fade);
    this.haze = Float64Array.from(haze);
    this.acy = Float64Array.from(acy);
    this.arx = Float64Array.from(arx);
    this.ary = Float64Array.from(ary);
  }

  /**
   * The driver's view as RGB bytes, row by row from the top, three bytes per
   * pixel. Pass `out` (width * height * 3 bytes) to reuse a buffer.
   */
  render(track: Track, state: VehicleState, out?: Uint8Array): Uint8Array {
    const { cam, scene, sums, hit } = this;
    const image = out ?? new Uint8Array(sums.length);
    if (image.length !== sums.length) throw new RangeError("image buffer has the wrong size");
    const cosH = Math.cos(state.heading);
    const sinH = Math.sin(state.heading);
    const halfWidth = track.params.half_width;
    const edgeWidth = scene.edge_line_width;
    const centreHalf = scene.center_line_width / 2.0;
    const period = track.length / Math.floor(track.length / scene.dash_period + 0.5);
    const dashLength = (scene.dash_length * period) / scene.dash_period;
    sums.set(this.skySum);

    for (let i = 0; i < this.pixel.length; i++) {
      const px = this.px[i]!;
      const py = this.py[i]!;
      const wx = state.x + cosH * px - sinH * py;
      const wy = state.y + sinH * px + cosH * py;
      let road = 0.0;
      let line = 0.0;
      if (projectWithTangent(track, wx, wy, hit).valid) {
        const acy = this.acy[i]!;
        const arx = this.arx[i]!;
        const ary = this.ary[i]!;
        // Track direction in the vehicle frame, then the footprint across and along the road.
        const tx = cosH * hit.ux + sinH * hit.uy;
        const ty = -sinH * hit.ux + cosH * hit.uy;
        const wd = Math.max(Math.abs(acy * tx) + Math.abs(ary * tx - arx * ty), 1e-9);
        const ws = Math.max(Math.abs(acy * ty) + Math.abs(arx * tx + ary * ty), 1e-9);
        const low = hit.d - wd / 2.0;
        const high = hit.d + wd / 2.0;
        // The part of the footprint that lies between the offsets a and b.
        const share = (a: number, b: number): number =>
          clamp(Math.min(high, b) - Math.max(low, a), 0.0, wd) / wd;
        road = share(-halfWidth, halfWidth);
        const edge =
          share(halfWidth - edgeWidth, halfWidth) + share(-halfWidth, -halfWidth + edgeWidth);
        const centre = share(-centreHalf, centreHalf);
        const from = painted(hit.s - ws / 2.0, period, dashLength);
        const dash = clamp((painted(hit.s + ws / 2.0, period, dashLength) - from) / ws, 0.0, 1.0);
        line = clamp(edge + centre * dash, 0.0, 1.0);
      }
      const even =
        (Math.floor(wx / scene.grass_cell) + Math.floor(wy / scene.grass_cell)) % 2.0 === 0.0;
      const grass = even ? scene.grass_a : scene.grass_b;
      const fade = this.fade[i]!;
      const haze = this.haze[i]!;
      const at = this.pixel[i]! * 3;
      for (let c = 0; c < 3; c++) {
        const tone = grass[c]!;
        let base = tone + (this.grassMid[c]! - tone) * fade;
        base = base + (scene.asphalt[c]! - base) * road;
        base = base + (scene.line[c]! - base) * line;
        sums[at + c]! += base + (scene.horizon[c]! - base) * haze;
      }
    }

    const samples = cam.supersample * cam.supersample;
    for (let i = 0; i < sums.length; i++) image[i] = Math.floor(sums[i]! / samples + 0.5);
    return image;
  }
}
