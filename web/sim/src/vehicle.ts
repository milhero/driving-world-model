// Kinematic bicycle model, line by line the same as src/dwm/sim/vehicle.py.
//
// The state is the position of the rear axle, the heading, the speed and the
// current steering angle. One step applies a steering and a throttle command,
// each between -1 and 1.

import type { VehicleParams } from "./config.ts";

export interface VehicleState {
  readonly x: number;
  readonly y: number;
  readonly heading: number; // radians, counterclockwise from the x axis, not wrapped
  readonly speed: number; // metres per second, never negative
  readonly steer: number; // steering angle in radians, left positive
}

/**
 * Advances the vehicle by `dt` seconds. Commands outside [-1, 1] are clipped.
 * A command that is not a number throws a `RangeError`.
 */
export function stepVehicle(
  state: VehicleState,
  steerCmd: number,
  accelCmd: number,
  p: VehicleParams,
  dt: number,
): VehicleState {
  if (Number.isNaN(steerCmd) || Number.isNaN(accelCmd)) {
    throw new RangeError("commands must be numbers, got NaN");
  }
  const uS = Math.min(Math.max(steerCmd, -1.0), 1.0);
  const uA = Math.min(Math.max(accelCmd, -1.0), 1.0);
  const delta = uS * p.max_steer - state.steer;
  const limit = p.steer_rate * dt;
  const steer = state.steer + Math.min(Math.max(delta, -limit), limit);
  const a = (uA >= 0.0 ? uA * p.max_accel : uA * p.max_brake) - p.drag * state.speed;
  const speed = Math.min(Math.max(state.speed + a * dt, 0.0), p.max_speed);
  const x = state.x + speed * Math.cos(state.heading) * dt;
  const y = state.y + speed * Math.sin(state.heading) * dt;
  const heading = state.heading + (speed / p.wheelbase) * Math.tan(steer) * dt;
  return { x, y, heading, speed, steer };
}
