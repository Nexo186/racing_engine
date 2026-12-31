//! Fixed-timestep 4-wheel raycast vehicle controller + chase/orbit camera.
//!
//! Coordinate system (glTF Y-up): +X forward, +Y up, +Z right (-Z left).
//! The `Ground` trait is the single seam for swapping the flat y=0 plane for chunks.

use glam::{Mat4, Quat, Vec3, Vec4};
use serde::Deserialize;
use std::path::Path;

pub const FIXED_DT: f32 = 1.0 / 120.0;
pub const UP: Vec3 = Vec3::Y;
pub const FORWARD: Vec3 = Vec3::X;
pub const RIGHT: Vec3 = Vec3::Z;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wheel {
    FL = 0,
    FR = 1,
    RL = 2,
    RR = 3,
}

#[derive(Clone, Copy, Default, Debug)]
pub struct Controls {
    pub throttle: f32, // -1..1
    pub steer: f32,    // +1 left, -1 right
    pub handbrake: bool,
}

/// Swap this out for a chunk heightfield / triangle query later.
pub trait Ground {
    fn sample_ground(&self, world_pos: Vec3) -> Option<(f32, Vec3, f32)>;
}

pub struct FlatGround {
    pub grip: f32,
}

impl Ground for FlatGround {
    fn sample_ground(&self, _world_pos: Vec3) -> Option<(f32, Vec3, f32)> {
        Some((0.0, UP, self.grip))
    }
}

/// Vehicle-specific parameters loaded from `vehicles/<id>/config.ron`.
///
/// Physics code in this module is deliberately model-agnostic: every mass,
/// powertrain, chassis, tire and aero value it needs comes from this config.
#[derive(Clone, Debug, Deserialize)]
pub struct VehicleConfig {
    pub display_name: String,
    pub mass: f32,
    pub wheelbase: f32,
    pub track_width: f32,
    /// Peak engine torque in Nm; the normalized curve shape lives in `engine_torque`.
    pub engine_torque: f32,
    pub max_rpm: f32,
    pub idle_rpm: f32,
    pub upshift_rpm: f32,
    pub downshift_rpm: f32,
    pub gear_ratios: Vec<f32>,
    pub final_drive: f32,
    /// Steering angle (radians) at standstill before speed-sensitive reduction.
    pub steering_limit: f32,
    pub suspension_stiffness: f32,
    pub suspension_damping: f32,
    pub anti_roll_stiffness: f32,
    /// Fraction of static weight carried by the front axle, in (0, 1).
    pub front_weight_distribution: f32,
    /// Quadratic drag coefficient used by `-aero_coefficient * |v| * v`.
    pub aero_coefficient: f32,
    pub rolling_resistance: f32,
    pub lateral_tire_stiffness: f32,
    pub dry_grip: f32,
    pub handbrake_grip: f32,
    pub brake_force: f32,
    pub front_brake_bias: f32,
    pub handbrake_force: f32,
    pub reverse_force: f32,
    /// Fraction of drive torque sent to the front axle, in [0, 1].
    pub front_drive_share: f32,
    pub roll_inertia: f32,
    pub pitch_inertia: f32,
    pub yaw_inertia: f32,
}

impl VehicleConfig {
    pub fn load_from_path(path: impl AsRef<Path>) -> Result<Self, String> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        let config: Self = ron::from_str(&text)
            .map_err(|e| format!("failed to parse {}: {e}", path.display()))?;
        config.validate().map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(config)
    }

    pub fn validate(&self) -> Result<(), String> {
        let positive = [
            ("mass", self.mass),
            ("wheelbase", self.wheelbase),
            ("track_width", self.track_width),
            ("engine_torque", self.engine_torque),
            ("max_rpm", self.max_rpm),
            ("idle_rpm", self.idle_rpm),
            ("upshift_rpm", self.upshift_rpm),
            ("downshift_rpm", self.downshift_rpm),
            ("final_drive", self.final_drive),
            ("steering_limit", self.steering_limit),
            ("suspension_stiffness", self.suspension_stiffness),
            ("suspension_damping", self.suspension_damping),
            ("anti_roll_stiffness", self.anti_roll_stiffness),
            ("aero_coefficient", self.aero_coefficient),
            ("lateral_tire_stiffness", self.lateral_tire_stiffness),
            ("dry_grip", self.dry_grip),
            ("handbrake_grip", self.handbrake_grip),
            ("brake_force", self.brake_force),
            ("handbrake_force", self.handbrake_force),
            ("reverse_force", self.reverse_force),
            ("roll_inertia", self.roll_inertia),
            ("pitch_inertia", self.pitch_inertia),
            ("yaw_inertia", self.yaw_inertia),
        ];
        for (name, value) in positive {
            if !value.is_finite() || value <= 0.0 {
                return Err(format!("{name} must be finite and positive, got {value}"));
            }
        }
        if self.rolling_resistance < 0.0 || !self.rolling_resistance.is_finite() {
            return Err("rolling_resistance must be finite and non-negative".into());
        }
        if self.gear_ratios.is_empty()
            || self.gear_ratios.iter().any(|r| !r.is_finite() || *r <= 0.0)
        {
            return Err("gear_ratios must contain at least one positive ratio".into());
        }
        if !(self.idle_rpm < self.downshift_rpm
            && self.downshift_rpm < self.upshift_rpm
            && self.upshift_rpm < self.max_rpm)
        {
            return Err("rpm points must satisfy idle < downshift < upshift < max".into());
        }
        for (name, value) in [
            ("front_weight_distribution", self.front_weight_distribution),
            ("front_brake_bias", self.front_brake_bias),
            ("front_drive_share", self.front_drive_share),
        ] {
            if !(0.0..=1.0).contains(&value) {
                return Err(format!("{name} must be in [0, 1], got {value}"));
            }
        }
        if self.front_weight_distribution == 0.0 || self.front_weight_distribution == 1.0 {
            return Err("front_weight_distribution must be strictly between 0 and 1".into());
        }
        Ok(())
    }
}

impl Default for VehicleConfig {
    /// ZENITH R defaults; also the config used by unit tests.
    fn default() -> Self {
        Self {
            display_name: "ZENITH R".into(),
            mass: 1250.0,
            wheelbase: 2.75,
            track_width: 1.70,
            engine_torque: 385.0,
            max_rpm: 8000.0,
            idle_rpm: 950.0,
            upshift_rpm: 7100.0,
            downshift_rpm: 3100.0,
            gear_ratios: vec![3.20, 2.05, 1.45, 1.10, 0.88, 0.72],
            final_drive: 3.40,
            steering_limit: 0.38,
            suspension_stiffness: 46_000.0,
            suspension_damping: 4_800.0,
            anti_roll_stiffness: 10_000.0,
            front_weight_distribution: 0.505,
            aero_coefficient: 0.42,
            rolling_resistance: 6.0,
            lateral_tire_stiffness: 2_400.0,
            dry_grip: 1.45,
            handbrake_grip: 0.32,
            brake_force: 15_000.0,
            front_brake_bias: 0.60,
            handbrake_force: 9_000.0,
            reverse_force: 4_200.0,
            front_drive_share: 0.35,
            roll_inertia: 520.0,
            pitch_inertia: 2_550.0,
            yaw_inertia: 2_800.0,
        }
    }
}

pub struct Vehicle {
    pub config: VehicleConfig,
    pub pos: Vec3,
    pub vel: Vec3,
    pub rot: Quat,
    pub ang_vel: Vec3,
    pub steer_angle: f32,
    pub anchors: [Vec3; 4],
    pub radii: [f32; 4],
    pub compression: [f32; 4],
    pub spin_angle: [f32; 4],
    pub contact: [bool; 4],
    pub eq_compression: [f32; 4],
    /// Normalized tire slip (0 = grip, 1 = sliding) for skid marks / HUD.
    pub slip: [f32; 4],
    /// 1..6 forward, 0 = reverse.
    pub gear: u8,
    pub rpm: f32,
    pub braking: bool,

    rest_length: [f32; 4],
    shift_timer: f32,
}

const MAX_COMPRESSION: f32 = 0.22;
const MAX_DROOP: f32 = 0.10;
const MAX_SUSP_LOAD: f32 = 24_000.0;
const GRAVITY: f32 = 9.81;
const REVERSE_SPEED: f32 = 0.8;
const DRIVETRAIN_EFF: f32 = 0.90;

/// Normalized torque-curve shape: (fraction of max_rpm, fraction of engine_torque).
/// Peak torque and redline are vehicle-specific (`VehicleConfig`); the shape is shared.
const TORQUE_SHAPE: [(f32, f32); 6] = [
    (0.1125, 0.623),
    (0.2500, 0.779),
    (0.4375, 0.922),
    (0.6500, 1.000),
    (0.8500, 0.935),
    (1.0000, 0.753),
];

fn engine_torque(rpm: f32, config: &VehicleConfig) -> f32 {
    let frac = (rpm / config.max_rpm).clamp(TORQUE_SHAPE[0].0, 1.0);
    let mut shape = TORQUE_SHAPE[TORQUE_SHAPE.len() - 1].1;
    for pair in TORQUE_SHAPE.windows(2) {
        if frac <= pair[1].0 {
            let t = (frac - pair[0].0) / (pair[1].0 - pair[0].0);
            shape = pair[0].1 + t * (pair[1].1 - pair[0].1);
            break;
        }
    }
    shape * config.engine_torque
}

impl Vehicle {
    #[allow(dead_code)]
    pub fn new(anchors: [Vec3; 4], radii: [f32; 4]) -> Self {
        Self::new_with_config(anchors, radii, VehicleConfig::default())
    }

    pub fn new_with_config(anchors: [Vec3; 4], radii: [f32; 4], config: VehicleConfig) -> Self {
        debug_assert!(config.validate().is_ok(), "invalid vehicle config");
        let weight = config.mass * GRAVITY;
        let spring_k = config.suspension_stiffness;
        let front_eq = weight * config.front_weight_distribution * 0.5 / spring_k;
        let rear_eq = weight * (1.0 - config.front_weight_distribution) * 0.5 / spring_k;
        let eq = [front_eq, front_eq, rear_eq, rear_eq];
        let rest_length = std::array::from_fn(|i| radii[i] + eq[i]);
        let idle_rpm = config.idle_rpm;

        Self {
            config,
            pos: Vec3::ZERO,
            vel: Vec3::ZERO,
            rot: Quat::IDENTITY,
            ang_vel: Vec3::ZERO,
            steer_angle: 0.0,
            anchors,
            radii,
            compression: eq,
            spin_angle: [0.0; 4],
            contact: [true; 4],
            eq_compression: eq,
            slip: [0.0; 4],
            gear: 1,
            rpm: idle_rpm,
            braking: false,
            rest_length,
            shift_timer: 0.0,
        }
    }

    pub fn reset(&mut self) {
        self.pos = Vec3::ZERO;
        self.vel = Vec3::ZERO;
        self.rot = Quat::IDENTITY;
        self.ang_vel = Vec3::ZERO;
        self.steer_angle = 0.0;
        self.compression = self.eq_compression;
        self.spin_angle = [0.0; 4];
        self.slip = [0.0; 4];
        self.gear = 1;
        self.rpm = self.config.idle_rpm;
        self.braking = false;
        self.shift_timer = 0.0;
    }

    /// Forward speed along the car's heading in km/h (negative in reverse).
    pub fn forward_speed_kmh(&self) -> f32 {
        (self.rot * FORWARD).dot(self.vel) * 3.6
    }

    pub fn speed_kmh(&self) -> f32 {
        self.vel.length() * 3.6
    }

    fn update_transmission(&mut self, dt: f32, forward_speed: f32, controls: &Controls) {
        self.shift_timer = (self.shift_timer - dt).max(0.0);
        let cfg = &self.config;
        let reverse = controls.throttle < 0.0 && forward_speed < REVERSE_SPEED && !controls.handbrake;
        if reverse {
            self.gear = 0;
            self.rpm = (cfg.idle_rpm + (-forward_speed) * 42.0).min(cfg.max_rpm);
            return;
        }
        if self.gear == 0 || (self.gear as usize) > cfg.gear_ratios.len() {
            self.gear = 1;
        }
        let ratio = cfg.gear_ratios[(self.gear - 1) as usize];
        let wheel_rpm = (forward_speed.abs() / (2.0 * std::f32::consts::PI * self.radii[0])) * 60.0
            * ratio
            * cfg.final_drive;
        self.rpm = wheel_rpm.max(cfg.idle_rpm).min(cfg.max_rpm);

        if self.shift_timer <= 0.0 {
            if self.rpm > cfg.upshift_rpm && (self.gear as usize) < cfg.gear_ratios.len() {
                self.gear += 1;
                self.shift_timer = 0.22;
            } else if self.rpm < cfg.downshift_rpm && self.gear > 1 {
                self.gear -= 1;
                self.shift_timer = 0.22;
            }
        }
    }

    /// One deterministic fixed step at `dt = FIXED_DT`.
    pub fn step(&mut self, dt: f32, controls: &Controls, ground: &impl Ground) {
        let speed = self.vel.length();
        let forward_speed = (self.rot * FORWARD).dot(self.vel);
        self.update_transmission(dt, forward_speed, controls);

        let max_steer = self.config.steering_limit / (1.0 + speed * 0.055);
        let target_steer = controls.steer * max_steer;
        self.steer_angle += (target_steer - self.steer_angle) * (10.0 * dt).min(1.0);

        let chassis_up = self.rot * UP;
        let susp_down = -chassis_up;
        let mut linear_force = Vec3::new(0.0, -self.config.mass * GRAVITY, 0.0);
        let mut torque = Vec3::ZERO;

        // Torque at the driven wheels from the engine curve and active gear.
        let drive_total = if self.gear == 0 {
            controls.throttle.min(0.0) * self.config.reverse_force
        } else {
            let gear_idx = ((self.gear.max(1) as usize) - 1)
                .min(self.config.gear_ratios.len().saturating_sub(1));
            let ratio = self.config.gear_ratios.get(gear_idx).copied().unwrap_or(1.0);
            let wheel_r = (self.radii[2] + self.radii[3]) * 0.5;
            let clutch = (forward_speed.abs() / 1.5).clamp(0.78, 1.0);
            controls.throttle.max(0.0)
                * engine_torque(self.rpm, &self.config)
                * ratio
                * self.config.final_drive
                * DRIVETRAIN_EFF
                / wheel_r
                * clutch
        };
        self.braking = controls.throttle < 0.0 && forward_speed >= REVERSE_SPEED;
        let brake_total = if self.braking {
            -controls.throttle * self.config.brake_force
        } else {
            0.0
        };

        // Per-wheel suspension loads, later coupled by anti-roll bars.
        let mut loads = [0.0f32; 4];
        let mut steered = [Vec3::ZERO; 4];
        let mut fwd_dirs = [Vec3::ZERO; 4];
        let mut right_dirs = [Vec3::ZERO; 4];
        let mut radii = [Vec3::ZERO; 4];
        let mut surface_grips = [1.0f32; 4];
        let mut hit_ground = [false; 4];

        for i in 0..4 {
            let local_steer = if i < 2 {
                Quat::from_axis_angle(UP, self.steer_angle)
            } else {
                Quat::IDENTITY
            };
            let wheel_rot = self.rot * local_steer;
            let mut fwd = wheel_rot * FORWARD;
            let mut right = wheel_rot * RIGHT;

            let anchor_world = self.pos + self.rot * self.anchors[i];
            let r = anchor_world - self.pos;
            let (ground_y, normal, surface_grip) = match ground.sample_ground(anchor_world) {
                Some(hit) => hit,
                None => {
                    self.contact[i] = false;
                    self.compression[i] = 0.0;
                    self.slip[i] = 0.0;
                    continue;
                }
            };
            fwd = (fwd - normal * fwd.dot(normal)).normalize_or_zero();
            right = (right - normal * right.dot(normal)).normalize_or_zero();

            // Vertical ray along the suspension axis until it meets ground height.
            let dist = if susp_down.y < -0.15 {
                (anchor_world.y - ground_y) / (-susp_down.y)
            } else {
                f32::INFINITY
            };

            if dist > self.rest_length[i] + MAX_DROOP {
                self.contact[i] = false;
                self.compression[i] = 0.0;
                self.slip[i] = 0.0;
                continue;
            }
            self.contact[i] = true;
            hit_ground[i] = true;
            let compression = (self.rest_length[i] - dist).clamp(0.0, MAX_COMPRESSION);
            let v_wheel = self.vel + self.ang_vel.cross(r);
            // Velocity-derived compression rate: no spikes from clamping the ray length.
            let compression_rate = v_wheel.dot(susp_down);
            self.compression[i] = compression;

            let load = (self.config.suspension_stiffness * compression
                + self.config.suspension_damping * compression_rate)
                .clamp(0.0, MAX_SUSP_LOAD);
            let susp_force = normal * load;
            linear_force += susp_force;
            torque += r.cross(susp_force);

            loads[i] = load;
            steered[i] = normal;
            fwd_dirs[i] = fwd;
            right_dirs[i] = right;
            radii[i] = r;
            surface_grips[i] = surface_grip;
        }

        // Anti-roll bars transfer load across each axle to oppose body roll.
        for (left, right) in [(0usize, 1usize), (2usize, 3usize)] {
            if hit_ground[left] && hit_ground[right] {
                let delta = ((self.compression[left] - self.compression[right])
                    * self.config.anti_roll_stiffness)
                    .clamp(-3_500.0, 3_500.0);
                let up = steered[left];
                let f_l = up * delta;
                let f_r = up * -delta;
                linear_force += f_l + f_r;
                torque += radii[left].cross(f_l) + radii[right].cross(f_r);
                loads[left] = (loads[left] + delta).max(0.0);
                loads[right] = (loads[right] - delta).max(0.0);
            }
        }

        for i in 0..4 {
            if !hit_ground[i] {
                continue;
            }
            let r = radii[i];
            let fwd = fwd_dirs[i];
            let right = right_dirs[i];
            let _normal = steered[i];
            let load = loads[i];
            let v_wheel = self.vel + self.ang_vel.cross(r);
            let v_long = v_wheel.dot(fwd);
            let v_lat = v_wheel.dot(right);

            let mu = if controls.handbrake && i >= 2 {
                self.config.handbrake_grip
            } else {
                self.config.dry_grip
            } * surface_grips[i];
            // Friction circle: one shared traction budget for longitudinal + lateral force.
            let max_force = load * mu;

            let drive_share = if i < 2 {
                self.config.front_drive_share * 0.5
            } else {
                (1.0 - self.config.front_drive_share) * 0.5
            };
            let brake_share = if i < 2 {
                self.config.front_brake_bias * 0.5
            } else {
                (1.0 - self.config.front_brake_bias) * 0.5
            };
            let handbrake_rear = controls.handbrake && i >= 2;
            let mut long_desired = -self.config.rolling_resistance * v_long;
            if drive_total != 0.0 {
                let drive_factor = if handbrake_rear { 0.35 } else { 1.0 };
                long_desired += drive_total * drive_share * drive_factor;
            }
            if brake_total > 0.0 && v_long > 0.1 {
                long_desired -= brake_total * brake_share;
            }
            if handbrake_rear {
                long_desired -= v_long.signum() * self.config.handbrake_force * 0.25;
            }

            // Friction circle. Normally lateral grip has priority so throttle on corner
            // exit cannot spin the car; with the handbrake, longitudinal force wins to
            // deliberately break rear traction.
            let lat_desired = -v_lat * self.config.lateral_tire_stiffness;
            let (lat_force, long_budget) = if handbrake_rear {
                let long = long_desired.clamp(-max_force, max_force);
                let budget = (max_force * max_force - long * long).max(0.0).sqrt();
                (lat_desired.clamp(-budget, budget), max_force)
            } else {
                let lat = lat_desired.clamp(-max_force * 0.92, max_force * 0.92);
                let budget = (max_force * max_force - lat * lat).max(0.0).sqrt();
                (lat, budget)
            };
            let long_force = long_desired.clamp(-long_budget, long_budget);

            // Slip = tire lateral slip angle combined with grip saturation.
            self.slip[i] = if speed < 1.0 {
                0.0
            } else {
                let slip_angle = v_lat.abs() / (v_long.abs() + 2.0);
                let saturation = lat_desired.abs() / max_force.max(1.0);
                ((slip_angle - 0.06) / 0.30 * (saturation / 1.2)).clamp(0.0, 1.0)
            };

            let long_vec = fwd * long_force;
            let lat_vec = right * lat_force;
            linear_force += long_vec + lat_vec;
            torque += r.cross(long_vec) + r.cross(lat_vec);

            // Roll forward (+X) with axle along +Z -> negative spin around +Z.
            let lock = if handbrake_rear { 0.15 } else { 1.0 };
            self.spin_angle[i] -= (v_long / self.radii[i]) * dt * lock;
        }

        // Aerodynamic drag: -aero_coefficient * |v| * v
        linear_force -= self.vel * (self.config.aero_coefficient * speed);

        // Body-space yaw / roll / pitch damping, scaled by each car's inertia.
        // Handbrake loosens yaw damping for controllable drifts.
        let body_ang = self.rot.inverse() * self.ang_vel;
        let damp_body = Vec3::new(
            body_ang.x * 1_200.0 * self.config.roll_inertia / 520.0,
            body_ang.y * if controls.handbrake { 500.0 } else { 2_600.0 }
                * self.config.yaw_inertia / 2800.0,
            body_ang.z * 1_100.0 * self.config.pitch_inertia / 2550.0,
        );
        torque -= self.rot * damp_body;

        let accel = linear_force / self.config.mass;
        self.vel += accel * dt;
        self.pos += self.vel * dt;

        let body_torque = self.rot.inverse() * torque;
        let inertia = Vec3::new(
            self.config.roll_inertia,
            self.config.yaw_inertia,
            self.config.pitch_inertia,
        );
        let body_accel = body_torque / inertia;
        self.ang_vel += (self.rot * body_accel) * dt;

        let omega_q = Quat::from_xyzw(self.ang_vel.x, self.ang_vel.y, self.ang_vel.z, 0.0);
        self.rot = (self.rot + (omega_q * self.rot) * (0.5 * dt)).normalize();

    }

    /// Visual transform (world position + orientation) for one wheel mesh node.
    pub fn wheel_transform(&self, index: usize) -> (Vec3, Quat) {
        let travel = if self.contact[index] {
            self.eq_compression[index] - self.compression[index]
        } else {
            -0.045
        };
        let local = self.anchors[index] + UP * travel;
        let world_pos = self.pos + self.rot * local;
        let steer = if index < 2 {
            Quat::from_axis_angle(UP, self.steer_angle)
        } else {
            Quat::IDENTITY
        };
        let spin = Quat::from_axis_angle(RIGHT, self.spin_angle[index]);
        (world_pos, self.rot * steer * spin)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CameraMode {
    Chase,
    Orbit,
}

pub struct Camera {
    pub pos: Vec3,
    pub rot: Quat,
    pub mode: CameraMode,
    pub orbit_yaw: f32,
    pub orbit_pitch: f32,
    pub orbit_dist: f32,
    pub fov: f32,
}

impl Camera {
    pub fn new() -> Self {
        Self {
            pos: Vec3::new(5.8, 2.5, -4.0),
            rot: Quat::IDENTITY,
            mode: CameraMode::Orbit,
            orbit_yaw: -0.62,
            orbit_pitch: 0.28,
            orbit_dist: 7.2,
            fov: 62.0,
        }
    }

    pub fn mouse_delta(&mut self, dx: f64, dy: f64) {
        self.orbit_yaw += dx as f32 * 0.005;
        self.orbit_pitch = (self.orbit_pitch + dy as f32 * 0.004).clamp(-0.15, 1.2);
    }

    pub fn zoom(&mut self, delta: f32) {
        self.orbit_dist = (self.orbit_dist + delta * 0.01).clamp(3.5, 25.0);
    }

    fn look_at(pos: Vec3, target: Vec3) -> Quat {
        let dir = (target - pos).normalize_or_zero();
        let right = dir.cross(UP).normalize_or(Vec3::Z);
        let up = right.cross(dir).normalize();
        // Camera looks along local -Z (standard projection convention).
        let mat = Mat4::from_cols(
            right.extend(0.0),
            up.extend(0.0),
            (-dir).extend(0.0),
            Vec4::W,
        );
        Quat::from_mat4(&mat)
    }

    pub fn update(&mut self, dt: f32, vehicle: &Vehicle) {
        let dt = dt.min(0.05);
        let fwd = vehicle.rot * FORWARD;
        let speed_kmh = vehicle.speed_kmh();
        let target_fov = if self.mode == CameraMode::Chase {
            62.0 + (speed_kmh / 260.0).clamp(0.0, 1.0) * 12.0
        } else {
            62.0
        };
        self.fov += (target_fov - self.fov) * (1.0 - (-4.0 * dt).exp());

        if self.mode == CameraMode::Orbit {
            let target = vehicle.pos + UP * 0.68;
            let horiz = self.orbit_dist * self.orbit_pitch.cos();
            let desired = target
                + Vec3::new(
                    horiz * self.orbit_yaw.cos(),
                    self.orbit_dist * self.orbit_pitch.sin() + 0.8,
                    horiz * self.orbit_yaw.sin(),
                );
            self.pos = desired;
            self.rot = Self::look_at(self.pos, target);
            return;
        }

        let desired_pos = vehicle.pos - fwd * (5.8 + speed_kmh * 0.006)
            + UP * 2.4
            - vehicle.vel * 0.045;
        let look_target = vehicle.pos + fwd * 4.5 + UP * 0.60 + vehicle.vel * 0.10;
        let alpha = 1.0 - (-6.0 * dt).exp();
        self.pos = self.pos.lerp(desired_pos, alpha);
        let desired_rot = Self::look_at(self.pos, look_target);
        self.rot = self.rot.slerp(desired_rot, (1.0 - (-10.0 * dt).exp()).min(1.0));
    }

    /// Rotation-only view matrix for camera-relative rendering.
    pub fn view_rotation(&self) -> Mat4 {
        Mat4::from_quat(self.rot.inverse())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_vehicle() -> Vehicle {
        let anchors = [
            Vec3::new(1.39, 0.365, -0.855),
            Vec3::new(1.39, 0.365, 0.855),
            Vec3::new(-1.36, 0.382, -0.845),
            Vec3::new(-1.36, 0.382, 0.845),
        ];
        let radii = [0.365, 0.365, 0.382, 0.382];
        Vehicle::new(anchors, radii)
    }

    fn drive(v: &mut Vehicle, steps: usize, ctrl: &Controls) {
        let ground = FlatGround { grip: 1.0 };
        for _ in 0..steps {
            v.step(FIXED_DT, ctrl, &ground);
        }
    }

    #[test]
    fn shipped_vehicle_configs_parse_and_validate() {
        for id in ["zenith_r", "muscle", "sedan", "bosozoku", "formula", "hypercar"] {
            let path = format!("{}/vehicles/{id}/config.ron", env!("CARGO_MANIFEST_DIR"));
            let cfg = VehicleConfig::load_from_path(&path)
                .unwrap_or_else(|e| panic!("{id} config: {e}"));
            assert!(!cfg.display_name.is_empty());
            assert!(!cfg.gear_ratios.is_empty());
        }
    }

    #[test]
    fn invalid_vehicle_configs_are_rejected() {
        let mut bad = VehicleConfig::default();
        bad.mass = 0.0;
        assert!(bad.validate().is_err());
        let mut bad = VehicleConfig::default();
        bad.gear_ratios.clear();
        assert!(bad.validate().is_err());
        let mut bad = VehicleConfig::default();
        bad.front_weight_distribution = 1.25;
        assert!(bad.validate().is_err());
    }

    #[test]
    fn settles_without_nan() {
        let mut v = test_vehicle();
        let ground = FlatGround { grip: 1.0 };
        for _ in 0..360 {
            v.step(FIXED_DT, &Controls::default(), &ground);
        }
        assert!(v.pos.y.is_finite() && v.pos.y.abs() < 0.05, "y = {}", v.pos.y);
        assert!(v.contact.iter().all(|c| *c));
        assert!(v.speed_kmh() < 1.0);
    }

    #[test]
    fn throttle_drives_forward() {
        let mut v = test_vehicle();
        let ctrl = Controls { throttle: 1.0, ..Default::default() };
        drive(&mut v, 480, &ctrl);
        assert!(v.pos.x > 4.0, "x = {}", v.pos.x);
        assert!(v.speed_kmh() > 30.0, "speed = {}", v.speed_kmh());
        assert!(v.spin_angle.iter().all(|a| a.is_finite()));
        drive(&mut v, 480, &ctrl);
        assert!(v.gear > 1, "should upshift, gear = {}", v.gear);
    }

    #[test]
    fn steering_turns_left() {
        let mut v = test_vehicle();
        let ctrl = Controls { throttle: 0.7, steer: 1.0, ..Default::default() };
        drive(&mut v, 360, &ctrl);
        assert!(v.pos.z < -0.5, "left turn should move toward -Z, z = {}", v.pos.z);
    }

    #[test]
    fn gears_shift_up_and_top_speed_is_bounded() {
        let mut v = test_vehicle();
        let ctrl = Controls { throttle: 1.0, ..Default::default() };
        drive(&mut v, 120 * 30, &ctrl);
        assert!(v.gear >= 4, "expected high gear, got {}", v.gear);
        assert!(v.rpm <= v.config.max_rpm + 1.0, "rpm = {}", v.rpm);
        assert!(v.speed_kmh() > 180.0 && v.speed_kmh() < 300.0, "top speed = {}", v.speed_kmh());
    }

    #[test]
    fn braking_slows_and_reverse_moves_backward() {
        let mut v = test_vehicle();
        drive(&mut v, 240, &Controls { throttle: 1.0, ..Default::default() });
        let fast = v.forward_speed_kmh();
        drive(&mut v, 120, &Controls { throttle: -1.0, ..Default::default() });
        assert!(v.forward_speed_kmh() < fast, "braking should reduce speed");
        drive(&mut v, 360, &Controls { throttle: -1.0, ..Default::default() });
        assert!(v.forward_speed_kmh() < -5.0, "reverse speed = {}", v.forward_speed_kmh());
        assert_eq!(v.gear, 0);
    }

    #[test]
    fn handbrake_produces_rear_slip() {
        let mut v = test_vehicle();
        drive(&mut v, 240, &Controls { throttle: 1.0, ..Default::default() });
        let ctrl = Controls { throttle: 0.4, steer: 1.0, handbrake: true };
        drive(&mut v, 90, &ctrl);
        assert!(v.slip[2] > v.slip[0], "handbrake rear slip {:?}", v.slip);
        assert!(v.slip.iter().all(|s| s.is_finite() && (0.0..=1.0).contains(s)));
    }

    struct VoidGround;
    impl Ground for VoidGround {
        fn sample_ground(&self, _: Vec3) -> Option<(f32, Vec3, f32)> {
            None
        }
    }

    #[test]
    fn airborne_wheels_produce_no_drive_force() {
        let mut v = test_vehicle();
        let ctrl = Controls { throttle: 1.0, ..Default::default() };
        for _ in 0..120 {
            v.step(FIXED_DT, &ctrl, &VoidGround);
        }
        assert!(v.contact.iter().all(|c| !c));
        assert!(v.pos.x.abs() < 1e-4, "airborne car must not accelerate: x = {}", v.pos.x);
        assert!(v.vel.y < -9.5);
    }

    #[test]
    fn landing_does_not_spike_suspension_load() {
        let mut v = test_vehicle();
        v.pos.y = 2.0;
        let ground = FlatGround { grip: 1.0 };
        let mut max_y_accel = 0.0f32;
        for _ in 0..360 {
            v.step(FIXED_DT, &Controls::default(), &ground);
            max_y_accel = max_y_accel.max(v.vel.y.abs());
        }
        assert!(max_y_accel < 12.0, "landing velocity spike: {max_y_accel}");
        assert!(v.pos.y.is_finite() && v.pos.y.abs() < 0.05);
    }

    #[test]
    fn long_random_inputs_remain_finite() {
        let mut v = test_vehicle();
        let ground = FlatGround { grip: 1.0 };
        let mut seed = 12_345u32;
        for step in 0..120 * 60 {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let ctrl = Controls {
                throttle: ((seed >> 8) % 200) as f32 / 100.0 - 1.0,
                steer: ((seed >> 18) % 200) as f32 / 100.0 - 1.0,
                handbrake: (seed >> 28) & 1 == 1,
            };
            v.step(FIXED_DT, &ctrl, &ground);
            if step % 600 == 0 {
                v.reset();
            }
            assert!(
                v.pos.is_finite() && v.vel.is_finite() && v.rot.is_finite()
                    && v.ang_vel.is_finite() && v.rpm.is_finite(),
                "non-finite state at step {step}"
            );
        }
    }
}
