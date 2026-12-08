// Track, vehicle and camera as one environment, the same as src/dwm/sim/world.py.
//
// One call to `World.step` applies a command for a tenth of a second and
// returns what the camera sees together with the true state.

import { Camera } from "./camera.ts";
import { DEFAULT_CONFIG, type SimConfig } from "./config.ts";
import { poseAt, projectWithTangent, type Projection, type Track } from "./track.ts";
import { stepVehicle, type VehicleState } from "./vehicle.ts";

/**
 * `x` shifted by whole periods into (-period / 2, period / 2]. The two
 * comparisons at the end catch the rare inputs for which rounding puts the
 * result a hair outside of the interval.
 */
export function wrapHalf(x: number, period: number): number {
  const half = period / 2.0;
  const r = -(-x - period * Math.floor((-x + half) / period));
  if (r > half || r <= -half) return half;
  return r;
}

export interface Observation {
  readonly image: Uint8Array | null; // RGB bytes, null if the world renders no images
  readonly s: number; // distance along the track, keeps counting over the seam
  readonly d: number; // lateral offset from the centre line, left positive
  readonly headingError: number; // vehicle heading minus track direction, in (-pi, pi]
  readonly speed: number;
  readonly steer: number;
  readonly offRoad: boolean; // the reference point of the vehicle is beyond the road edge
  readonly valid: boolean; // false when the vehicle is so far away that the track is unknown
}

export interface Start {
  readonly s: number;
  readonly d?: number; // the centre of the driving lane if left out
  readonly headingError?: number;
  readonly speed?: number;
}

/** The simulator in the browser. */
export class World {
  readonly track: Track;
  readonly config: SimConfig;
  readonly renderImages: boolean; // switch off to drive without the camera
  private readonly camera: Camera;
  private readonly hit: Projection = { d: NaN, s: NaN, valid: false, ux: NaN, uy: NaN };
  private current: VehicleState | null = null;
  private s = 0.0;
  private d = 0.0;
  private headingError = 0.0;

  constructor(track: Track, config: SimConfig = DEFAULT_CONFIG, renderImages = true) {
    this.track = track;
    this.config = config;
    this.renderImages = renderImages;
    this.camera = new Camera(config.camera, config.scene);
  }

  get state(): VehicleState {
    if (this.current === null) throw new Error("call reset() first");
    return this.current;
  }

  /**
   * Places the vehicle at distance `s` with lateral offset `d`. `s` may be any
   * finite number; the returned distance keeps its lap count. Where the track
   * is unknown the observation reports the pose as given here.
   */
  reset(start: Start): Observation {
    const s = start.s;
    const d = start.d ?? this.track.params.lane_center;
    const headingError = start.headingError ?? 0.0;
    if (![s, d, headingError, start.speed ?? 0.0].every(Number.isFinite)) {
      throw new RangeError("reset needs finite numbers");
    }
    const pose = poseAt(this.track, s, d);
    const speed = Math.min(Math.max(start.speed ?? 0.0, 0.0), this.config.vehicle.max_speed);
    this.current = { x: pose.x, y: pose.y, heading: pose.direction + headingError, speed, steer: 0.0 };
    this.s = s;
    this.d = d;
    this.headingError = wrapHalf(headingError, 2.0 * Math.PI);
    return this.observe();
  }

  /** Applies one command for `substeps` physics steps and observes. */
  step(steerCmd: number, accelCmd: number): Observation {
    let state = this.state;
    for (let i = 0; i < this.config.substeps; i++) {
      state = stepVehicle(state, steerCmd, accelCmd, this.config.vehicle, this.config.physics_dt);
    }
    this.current = state;
    return this.observe();
  }

  private observe(): Observation {
    const state = this.state;
    const track = this.track;
    const hit = projectWithTangent(track, state.x, state.y, this.hit);
    if (hit.valid) {
      // Progress since the last valid observation, folded to at most half a lap.
      const lapPosition = this.s - track.length * Math.floor(this.s / track.length);
      this.s += wrapHalf(hit.s - lapPosition, track.length);
      this.d = hit.d;
      const direction = Math.atan2(hit.uy, hit.ux);
      this.headingError = wrapHalf(state.heading - direction, 2.0 * Math.PI);
    }
    return {
      image: this.renderImages ? this.camera.render(track, state) : null,
      s: this.s,
      d: this.d,
      headingError: this.headingError,
      speed: state.speed,
      steer: state.steer,
      offRoad: !hit.valid || Math.abs(this.d) > track.params.half_width,
      valid: hit.valid,
    };
  }
}
