// All constants of the driving world, the same values as src/dwm/sim/config.py.
//
// Lengths are in metres, angles in radians unless the name says degrees, times
// in seconds. Colours are RGB in 0..255. The field names are those of the
// Python configuration and of the JSON files both versions share.

export type Rgb = readonly [number, number, number];

/** Geometry of a road. It belongs to the track and is read from the track file. */
export interface TrackParams {
  readonly half_width: number; // road edge to centre line
  readonly lane_center: number; // lateral offset of the driving lane, left positive
  readonly ds: number;
  readonly min_length: number;
  readonly max_length: number;
  readonly min_separation: number;
  readonly index_cell: number; // cell size of the lookup grid
  readonly index_margin: number;
  readonly max_attempts: number;
}

export interface VehicleParams {
  readonly wheelbase: number;
  readonly max_steer: number; // steering angle at command 1, radians
  readonly steer_rate: number; // radians per second
  readonly max_accel: number;
  readonly max_brake: number;
  readonly drag: number; // deceleration per unit of speed, 1/s
  readonly max_speed: number;
}

export interface CameraParams {
  readonly width: number;
  readonly height: number;
  readonly hfov_deg: number;
  readonly cam_height: number;
  readonly pitch_down_deg: number;
  readonly forward_offset: number; // camera position ahead of the rear axle
  readonly supersample: number;
  readonly haze_distance: number;
}

export interface SceneStyle {
  readonly sky_top: Rgb;
  readonly horizon: Rgb;
  readonly grass_a: Rgb;
  readonly grass_b: Rgb;
  readonly asphalt: Rgb;
  readonly line: Rgb;
  readonly edge_line_width: number;
  readonly center_line_width: number;
  readonly dash_period: number; // of the centre line, fitted to the track length when drawn
  readonly dash_length: number;
  readonly grass_cell: number;
  readonly grass_fade: number;
}

/** Everything about the world except the track. */
export interface SimConfig {
  readonly vehicle: VehicleParams;
  readonly camera: CameraParams;
  readonly scene: SceneStyle;
  readonly physics_dt: number;
  readonly substeps: number; // physics steps per command, 10 commands per second
}

export const DEFAULT_CONFIG: SimConfig = {
  vehicle: {
    wheelbase: 2.7,
    max_steer: 0.5,
    steer_rate: 1.0,
    max_accel: 3.0,
    max_brake: 6.0,
    drag: 0.05,
    max_speed: 20.0,
  },
  camera: {
    width: 96,
    height: 64,
    hfov_deg: 90.0,
    cam_height: 1.3,
    pitch_down_deg: 6.0,
    forward_offset: 1.5,
    supersample: 2,
    haze_distance: 150.0,
  },
  scene: {
    sky_top: [120, 170, 220],
    horizon: [200, 215, 230],
    grass_a: [70, 120, 60],
    grass_b: [62, 110, 54],
    asphalt: [70, 72, 78],
    line: [235, 235, 225],
    edge_line_width: 0.15,
    center_line_width: 0.15,
    dash_period: 12.0,
    dash_length: 4.0,
    grass_cell: 4.0,
    grass_fade: 60.0,
  },
  physics_dt: 0.02,
  substeps: 5,
};
