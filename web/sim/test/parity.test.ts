// The browser port against the golden files written by the Python reference
// (tools/export_golden.py). The tolerances are the ones the Python simulator
// is held to in tests/test_golden.py.
//
// With the environment variable DWM_PARITY_OUT set, the differences that were
// measured are written to that file as JSON (see tools/record_port_parity.py).

import { readFileSync, writeFileSync } from "node:fs";
import { afterAll, describe, expect, it } from "vitest";

import { Camera } from "../src/camera.ts";
import { DEFAULT_CONFIG } from "../src/config.ts";
import { poseAt, projectWithTangent, trackFromJson, type Track } from "../src/track.ts";
import { stepVehicle, type VehicleState } from "../src/vehicle.ts";
import { World, wrapHalf, type Observation, type Start } from "../src/world.ts";

const STATE_TOLERANCE = 1e-9; // largest allowed difference of any recorded number at any step
const PIXEL_STEP = 1; // a channel value may differ by this much without counting
const PIXELS_ALLOWED = 6; // pixels per image that may differ by more
const PIXELS_TOUCHED_SHARE = 0.01; // share of the pixels of an image that may differ at all
const IMAGES_TOUCHED = 2; // images of all golden rollouts together that may differ at all
const SEAM_PROBES = 20; // probes on the last segment, which leads back to the first point

const GOLDEN = new URL("../../../tests/golden/", import.meta.url);
const RUNS = ["known", "novel"] as const; // one track each, with probes
const ROLLOUTS = [...RUNS, "manoeuvre"] as const;

interface Rollout {
  track: string;
  start: { s: number; d?: number; heading_error?: number; speed: number };
  commands: [number, number][];
  states: number[][];
  off_road: boolean[];
  valid: boolean[];
  image_shape: [number, number, number];
  images: Record<string, string>;
}

interface Probes {
  track: string;
  points: [number, number][];
  projection: ([number, number, number, number] | null)[];
  positions: [number, number][];
  poses: [number, number, number][];
}

// What the tests measured, for the run record.
const measured = {
  runtime: {
    node: process.versions.node,
    v8: process.versions.v8,
    platform: process.platform,
    arch: process.arch,
  },
  rollouts: {} as Record<string, Record<string, number>>,
  probes: {} as Record<string, Record<string, number>>,
};

afterAll(() => {
  const out = process.env["DWM_PARITY_OUT"];
  if (out) writeFileSync(out, JSON.stringify(measured));
});

function load(name: string): unknown {
  return JSON.parse(readFileSync(new URL(name, GOLDEN), "utf8"));
}

/** The recorded numbers of one step. Speed and steering are read from the observation. */
function row(world: World, obs: Observation): number[] {
  const v = world.state;
  return [v.x, v.y, v.heading, obs.speed, obs.steer, obs.s, obs.d, obs.headingError];
}

interface Replay {
  stored: Rollout;
  track: Track;
  states: number[][];
  offRoad: boolean[];
  valid: boolean[];
  images: Map<string, Uint8Array>;
  sameAsState: boolean; // the observation reports speed and steering of the vehicle state
}

/** Drives the recorded commands of a golden rollout from its recorded start. */
function replay(name: string): Replay {
  const stored = load(`rollout-${name}.json`) as Rollout;
  const track = trackFromJson(load(stored.track));
  const { s, d, heading_error: headingError, speed } = stored.start;
  const start: Start = {
    s,
    speed,
    ...(d === undefined ? {} : { d }),
    ...(headingError === undefined ? {} : { headingError }),
  };
  const world = new World(track);
  let obs = world.reset(start);
  const states = [row(world, obs)];
  const offRoad = [obs.offRoad];
  const valid = [obs.valid];
  const images = new Map<string, Uint8Array>([["0", obs.image!]]);
  let sameAsState = obs.speed === world.state.speed && obs.steer === world.state.steer;
  stored.commands.forEach(([steer, accel], i) => {
    obs = world.step(steer, accel);
    states.push(row(world, obs));
    offRoad.push(obs.offRoad);
    valid.push(obs.valid);
    sameAsState &&= obs.speed === world.state.speed && obs.steer === world.state.steer;
    if (String(i + 1) in stored.images) images.set(String(i + 1), obs.image!);
  });
  return { stored, track, states, offRoad, valid, images, sameAsState };
}

// One replay per rollout for all tests.
const REPLAYS = new Map<string, Replay>(ROLLOUTS.map((name) => [name, replay(name)]));

function wantedImages(stored: Rollout): [string, Uint8Array][] {
  return Object.entries(stored.images).map(([step, data]) => [
    step,
    new Uint8Array(Buffer.from(data, "base64")),
  ]);
}

function largestDifference(got: number[][], want: number[][]): number {
  let worst = 0;
  expect(got.length).toBe(want.length);
  for (let i = 0; i < want.length; i++) {
    const a = got[i]!;
    const b = want[i]!;
    expect(a.length).toBe(b.length);
    for (let j = 0; j < b.length; j++) {
      const diff = Math.abs(a[j]! - b[j]!);
      // A value that is not a number must never pass as a small difference.
      worst = Number.isNaN(diff) ? Infinity : Math.max(worst, diff);
    }
  }
  return worst;
}

/** Pixels of an image whose largest channel difference exceeds `step`. */
function pixelsOff(got: Uint8Array, want: Uint8Array, step: number): number {
  expect(got.length).toBe(want.length);
  let count = 0;
  for (let i = 0; i < want.length; i += 3) {
    const diff = Math.max(
      Math.abs(got[i]! - want[i]!),
      Math.abs(got[i + 1]! - want[i + 1]!),
      Math.abs(got[i + 2]! - want[i + 2]!),
    );
    if (diff > step) count++;
  }
  return count;
}

/** True where the lookup grid of the track knows a segment near the point. */
function onTheMap(track: Track, x: number, y: number): boolean {
  const cell = track.params.index_cell;
  const ix = Math.floor((x - track.gridOriginX) / cell);
  const iy = Math.floor((y - track.gridOriginY) / cell);
  if (!(ix >= 0 && ix < track.gridNx && iy >= 0 && iy < track.gridNy)) return false;
  return track.grid[iy * track.gridNx + ix]! >= 0;
}

it("carries the constants of the reference", () => {
  expect(DEFAULT_CONFIG).toEqual(load("config.json"));
});

describe.each(ROLLOUTS)("golden rollout %s", (name) => {
  const { stored, states, offRoad, valid, images, sameAsState } = REPLAYS.get(name)!;

  it("reproduces every recorded number", () => {
    expect(states.length).toBe(stored.commands.length + 1);
    const worst = largestDifference(states, stored.states);
    expect(worst).toBeLessThanOrEqual(STATE_TOLERANCE);
    expect(offRoad).toEqual(stored.off_road);
    expect(valid).toEqual(stored.valid);
    expect(sameAsState).toBe(true);
    measured.rollouts[name] = {
      ...measured.rollouts[name],
      steps: stored.commands.length,
      largest_state_difference: worst,
    };
  });

  it("reproduces the images", () => {
    const [height, width, channels] = stored.image_shape;
    expect(Object.keys(stored.images).length).toBeGreaterThanOrEqual(8);
    let differing = 0; // images with any difference
    let mostTouched = 0; // largest number of differing pixels in one image
    let mostAbove = 0; // largest number of pixels that differ by more than the step
    for (const [step, want] of wantedImages(stored)) {
      const got = images.get(step)!;
      expect(want.length).toBe(height * width * channels);
      const label = `image of step ${step}`;
      const above = pixelsOff(got, want, PIXEL_STEP);
      const touched = pixelsOff(got, want, 0);
      expect(above, label).toBeLessThanOrEqual(PIXELS_ALLOWED);
      expect(touched, label).toBeLessThanOrEqual(PIXELS_TOUCHED_SHARE * height * width);
      if (touched > 0) differing++;
      mostTouched = Math.max(mostTouched, touched);
      mostAbove = Math.max(mostAbove, above);
    }
    measured.rollouts[name] = {
      ...measured.rollouts[name],
      images: Object.keys(stored.images).length,
      images_differing: differing,
      pixels_differing_max: mostTouched,
      pixels_above_step_max: mostAbove,
    };
  });
});

it("differs from the reference in few images at all", () => {
  let total = 0;
  let touched = 0;
  for (const { stored, images } of REPLAYS.values()) {
    for (const [step, want] of wantedImages(stored)) {
      total++;
      if (pixelsOff(images.get(step)!, want, 0) > 0) touched++;
    }
  }
  expect(total).toBeGreaterThanOrEqual(30);
  expect(touched).toBeLessThanOrEqual(IMAGES_TOUCHED);
});

describe.each(RUNS)("the %s track", (name) => {
  const { stored, track } = REPLAYS.get(name)!;

  it("answers the probes like the reference", () => {
    const probes = load(`probes-${name}.json`) as Probes;
    expect(probes.track).toBe(stored.track);
    const got: number[][] = [];
    const want: number[][] = [];
    let noFootPoint = 0; // points the map knows but the walk finds no foot point for
    probes.points.forEach(([x, y], i) => {
      const p = projectWithTangent(track, x, y);
      const expected = probes.projection[i]!;
      expect(p.valid, `point ${i}`).toBe(expected !== null);
      if (expected === null) {
        expect([p.d, p.s, p.ux, p.uy]).toEqual([NaN, NaN, NaN, NaN]);
        if (onTheMap(track, x, y)) noFootPoint++;
      } else {
        got.push([p.d, p.s, p.ux, p.uy]);
        want.push(expected);
      }
    });
    expect(want.length).toBeGreaterThan(100);
    const lastSegment = track.sAt[track.count - 1]!;
    expect(want.filter((p) => p[1]! > lastSegment).length).toBeGreaterThanOrEqual(SEAM_PROBES);
    expect(noFootPoint).toBeGreaterThanOrEqual(name === "novel" ? 30 : 0);
    const worstProjection = largestDifference(got, want);
    expect(worstProjection).toBeLessThanOrEqual(STATE_TOLERANCE);
    const alongTheSeam = probes.positions.filter(([s]) => {
      const lap = s - track.length * Math.floor(s / track.length);
      return lap > lastSegment;
    });
    expect(alongTheSeam.length).toBeGreaterThanOrEqual(SEAM_PROBES);
    expect(probes.positions.map(([s]) => s)).toEqual(
      expect.arrayContaining([0, track.length, -track.length, -1e-300]),
    );
    const poses = probes.positions.map(([s, d]) => {
      const pose = poseAt(track, s, d);
      return [pose.x, pose.y, pose.direction];
    });
    const worstPose = largestDifference(poses, probes.poses);
    expect(worstPose).toBeLessThanOrEqual(STATE_TOLERANCE);
    measured.probes[name] = {
      points: probes.points.length,
      positions: probes.positions.length,
      largest_difference: Math.max(worstProjection, worstPose),
    };
  });

  it("does not know the track far outside of the grid", () => {
    const cell = track.params.index_cell;
    const far: [number, number][] = [
      [track.gridOriginX - 1000, track.gridOriginY - 1000],
      [track.gridOriginX + track.gridNx * cell + 1000, track.gridOriginY + track.gridNy * cell + 1000],
      [NaN, 0],
    ];
    for (const [x, y] of far) {
      const p = projectWithTangent(track, x, y);
      expect(p.valid).toBe(false);
      expect(p.d).toBeNaN();
    }
  });

  it("reports the given pose where the track is unknown", () => {
    const lost = new World(track, DEFAULT_CONFIG, false);
    const seen = lost.reset({ s: 10, d: 500, headingError: 0.25, speed: 3 });
    expect(seen.valid).toBe(false);
    expect(seen.offRoad).toBe(true);
    expect(seen.image).toBeNull();
    expect([seen.s, seen.d, seen.headingError, seen.speed]).toEqual([10, 500, 0.25, 3]);
  });

  it("folds the given heading error where the track is unknown", () => {
    const lost = new World(track, DEFAULT_CONFIG, false);
    expect(lost.reset({ s: 10, d: 500, headingError: 4 }).headingError).toBe(4 - 2 * Math.PI);
    expect(lost.reset({ s: 10, d: 500, headingError: -Math.PI }).headingError).toBe(Math.PI);
    expect(lost.reset({ s: 10, d: 500, headingError: -4 }).headingError).toBe(2 * Math.PI - 4);
  });

  it("places the vehicle on the lane centre by default", () => {
    const placed = new World(track, DEFAULT_CONFIG, false).reset({ s: 0 });
    expect(placed.d).toBeCloseTo(track.params.lane_center, 9);
    expect(placed.offRoad).toBe(false);
  });
});

describe("track files", () => {
  const good = load("track-known.json") as Record<string, unknown>;

  it("rejects an unknown format", () => {
    expect(() => trackFromJson({ ...good, format: 2 })).toThrow(/format/);
    expect(() => trackFromJson(null)).toThrow(/format/);
  });

  it("rejects a grid that does not match its shape", () => {
    const grid = good["grid"] as { origin: number[]; shape: number[]; data: string };
    const cut = { ...grid, data: grid.data.slice(0, grid.data.length - 4) };
    expect(() => trackFromJson({ ...good, grid: cut })).toThrow(/grid/);
  });
});

describe("vehicle", () => {
  const p = DEFAULT_CONFIG.vehicle;
  const start: VehicleState = { x: 1, y: 2, heading: 0.3, speed: 5, steer: 0.1 };

  it("clips commands outside of [-1, 1]", () => {
    expect(stepVehicle(start, 7, -7, p, 0.02)).toEqual(stepVehicle(start, 1, -1, p, 0.02));
  });

  it("refuses commands that are not numbers", () => {
    expect(() => stepVehicle(start, NaN, 0, p, 0.02)).toThrow(RangeError);
    expect(() => stepVehicle(start, 0, NaN, p, 0.02)).toThrow(RangeError);
  });
});

describe("world", () => {
  const track = trackFromJson(load("track-known.json"));

  it("needs a reset before anything else", () => {
    const world = new World(track);
    expect(() => world.state).toThrow(/reset/);
    expect(() => world.step(0, 0)).toThrow(/reset/);
  });

  it("refuses a start that is not finite", () => {
    const world = new World(track);
    expect(() => world.reset({ s: NaN })).toThrow(RangeError);
    expect(() => world.reset({ s: 0, speed: Infinity })).toThrow(RangeError);
  });

  it("limits the speed of a start to what the vehicle can do", () => {
    const world = new World(track, DEFAULT_CONFIG, false);
    const top = DEFAULT_CONFIG.vehicle.max_speed;
    expect(world.reset({ s: 0, speed: top + 10 }).speed).toBe(top);
    expect(world.state.speed).toBe(top);
    expect(world.reset({ s: 0, speed: -5 }).speed).toBe(0);
    expect(world.state.speed).toBe(0);
  });

  it("starts again with the steering straight", () => {
    const world = new World(track, DEFAULT_CONFIG, false);
    world.reset({ s: 0, speed: 5 });
    for (let i = 0; i < 5; i++) world.step(1, 0);
    expect(world.state.steer).toBeGreaterThan(0.1);
    expect(world.reset({ s: 0, speed: 5 }).steer).toBe(0);
    expect(world.state.steer).toBe(0);
  });

  it("renders into a buffer that is passed in", () => {
    const camera = new Camera(DEFAULT_CONFIG.camera, DEFAULT_CONFIG.scene);
    const world = new World(track, DEFAULT_CONFIG, false);
    world.reset({ s: 40 });
    const fresh = camera.render(track, world.state);
    const buffer = new Uint8Array(fresh.length).fill(7);
    expect(camera.render(track, world.state, buffer)).toBe(buffer);
    expect(buffer).toEqual(fresh);
    world.reset({ s: 400, d: 2, headingError: 0.5 });
    const other = camera.render(track, world.state);
    expect(other).not.toEqual(fresh);
    expect(camera.render(track, world.state, buffer)).toEqual(other);
  });

  it("keeps counting the distance over the seam", () => {
    const world = new World(track, DEFAULT_CONFIG, false);
    const first = world.reset({ s: 3 * track.length - 5, speed: 10 });
    expect(first.s).toBeCloseTo(3 * track.length - 5, 6);
    let last = first;
    for (let i = 0; i < 20; i++) last = world.step(0, 0.5);
    expect(last.s).toBeGreaterThan(3 * track.length);
  });

  it("folds into the half open interval", () => {
    expect(wrapHalf(Math.PI, 2 * Math.PI)).toBe(Math.PI);
    expect(wrapHalf(-Math.PI, 2 * Math.PI)).toBe(Math.PI);
    expect(wrapHalf(7, 4)).toBe(-1);
    expect(wrapHalf(-7, 4)).toBe(1);
  });
});
