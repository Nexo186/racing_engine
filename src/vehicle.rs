//! Fixed-timestep 4-wheel raycast vehicle controller + chase/orbit camera.
//!
//! Coordinate system (glTF Y-up): +X forward, +Y up, +Z right (-Z left).
//! The `Ground` trait is the single seam for swapping the flat y=0 plane for chunks.

use glam::{Mat4, Quat, Vec3, Vec4};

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

/// Per-car setup applied to mass, power, grip, aero and steering.
#[derive(Clone, Copy, Debug)]
pub struct VehicleTune {
    pub mass: f32,
    pub engine_scale: f32,
    pub grip_scale: f32,
    pub drag_scale: f32,
    pub steer_scale: f32,
}

impl Default for VehicleTune {
    fn default() -> Self {
        Self {
            mass: 1250.0,
            engine_scale: 1.0,
            grip_scale: 1.0,
            drag_scale: 1.0,
            steer_scale: 1.0,
        }
    }
}

pub struct Vehicle {
    pub tune: VehicleTune,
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

    mass: f32,
    spring_k: f32,
    damper_c: f32,
    anti_roll_k: f32,
    rest_length: [f32; 4],
    shift_timer: f32,
}

const MAX_COMPRESSION: f32 = 0.22;
const MAX_DROOP: f32 = 0.10;
const MAX_SUSP_LOAD: f32 = 24_000.0;
const GRAVITY: f32 = 9.81;
const ROLLING: f32 = 6.0;
const DRAG_K: f32 = 0.42;
const LAT_STIFFNESS: f32 = 2_400.0;
const GRIP_DRY: f32 = 1.45;
const GRIP_HANDBRAKE: f32 = 0.32;
const BRAKE_FORCE: f32 = 15_000.0;
const HANDBRAKE_FORCE: f32 = 9_000.0;
const REVERSE_FORCE: f32 = 4_200.0;
const REVERSE_SPEED: f32 = 0.8;

// Simplified 6-speed automatic drivetrain.
const GEAR_RATIOS: [f32; 6] = [3.20, 2.05, 1.45, 1.10, 0.88, 0.72];
const FINAL_DRIVE: f32 = 3.40;
const DRIVETRAIN_EFF: f32 = 0.90;
const IDLE_RPM: f32 = 950.0;
const REDLINE_RPM: f32 = 8_000.0;
const UPSHIFT_RPM: f32 = 7_100.0;
const DOWNSHIFT_RPM: f32 = 3_100.0;
/// Torque curve (rpm, Nm) for a naturally-aspirated JDM V10-ish engine.
const TORQUE_CURVE: [(f32, f32); 6] = [
    (900.0, 240.0),
    (2_000.0, 300.0),
    (3_500.0, 355.0),
    (5_200.0, 385.0),
    (6_800.0, 360.0),
    (8_000.0, 290.0),
];

fn engine_torque(rpm: f32) -> f32 {
    let r = rpm.clamp(TORQUE_CURVE[0].0, TORQUE_CURVE[TORQUE_CURVE.len() - 1].0);
    for pair in TORQUE_CURVE.windows(2) {
        if r <= pair[1].0 {
            let t = (r - pair[0].0) / (pair[1].0 - pair[0].0);
            return pair[0].1 + t * (pair[1].1 - pair[0].1);
        }
    }
    TORQUE_CURVE[TORQUE_CURVE.len() - 1].1
}

impl Vehicle {
    #[allow(dead_code)]
    pub fn new(anchors: [Vec3; 4], radii: [f32; 4]) -> Self {
        Self::new_tuned(anchors, radii, VehicleTune::default())
    }

    pub fn new_tuned(anchors: [Vec3; 4], radii: [f32; 4], tune: VehicleTune) -> Self {
        let mass = tune.mass;
        let spring_k = 46_000.0;
        let damper_c = 4_800.0;
        let anti_roll_k = 10_000.0;

        // Balance static axle loads by lever arm so the car settles level with zero pitch torque.
        let front_x = (anchors[0].x + anchors[1].x) * 0.5;
        let rear_x = (anchors[2].x + anchors[3].x) * 0.5;
        let wheelbase = front_x - rear_x;
        let weight = mass * GRAVITY;
        let front_eq = weight * (-rear_x) / wheelbase * 0.5 / spring_k;
        let rear_eq = weight * front_x / wheelbase * 0.5 / spring_k;
        let eq = [front_eq, front_eq, rear_eq, rear_eq];
        let rest_length = std::array::from_fn(|i| radii[i] + eq[i]);

        Self {
            tune,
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
            rpm: IDLE_RPM,
            braking: false,
            mass,
            spring_k,
            damper_c,
            anti_roll_k,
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
        self.rpm = IDLE_RPM;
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
        let reverse = controls.throttle < 0.0 && forward_speed < REVERSE_SPEED && !controls.handbrake;
        if reverse {
            self.gear = 0;
            self.rpm = (IDLE_RPM + (-forward_speed) * 42.0).min(REDLINE_RPM);
            return;
        }
        if self.gear == 0 {
            self.gear = 1;
        }
        let ratio = GEAR_RATIOS[(self.gear - 1) as usize];
        let wheel_rpm = (forward_speed.abs() / (2.0 * std::f32::consts::PI * self.radii[0])) * 60.0
            * ratio
            * FINAL_DRIVE;
        self.rpm = wheel_rpm.max(IDLE_RPM).min(REDLINE_RPM);

        if self.shift_timer <= 0.0 {
            if self.rpm > UPSHIFT_RPM && (self.gear as usize) < GEAR_RATIOS.len() {
                self.gear += 1;
                self.shift_timer = 0.22;
            } else if self.rpm < DOWNSHIFT_RPM && self.gear > 1 {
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

        let max_steer = 0.38 * self.tune.steer_scale / (1.0 + speed * 0.055);
        let target_steer = controls.steer * max_steer;
        self.steer_angle += (target_steer - self.steer_angle) * (10.0 * dt).min(1.0);

        let chassis_up = self.rot * UP;
        let susp_down = -chassis_up;
        let mut linear_force = Vec3::new(0.0, -self.mass * GRAVITY, 0.0);
        let mut torque = Vec3::ZERO;

        // Torque at the driven wheels from the engine curve and active gear.
        let drive_total = if self.gear == 0 {
            controls.throttle.min(0.0) * REVERSE_FORCE * self.tune.engine_scale
        } else {
            let ratio = GEAR_RATIOS[(self.gear - 1) as usize];
            let wheel_r = (self.radii[2] + self.radii[3]) * 0.5;
            let clutch = (forward_speed.abs() / 1.5).clamp(0.78, 1.0);
            controls.throttle.max(0.0)
                * engine_torque(self.rpm)
                * ratio
                * FINAL_DRIVE
                * DRIVETRAIN_EFF
                / wheel_r
                * clutch
                * self.tune.engine_scale
        };
        self.braking = controls.throttle < 0.0 && forward_speed >= REVERSE_SPEED;
        let mass_ratio = self.tune.mass / 1250.0;
        let brake_total = if self.braking {
            -controls.throttle * BRAKE_FORCE * mass_ratio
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

            let load = (self.spring_k * compression + self.damper_c * compression_rate)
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
                let delta = ((self.compression[left] - self.compression[right]) * self.anti_roll_k)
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
                GRIP_HANDBRAKE
            } else {
                GRIP_DRY
            } * surface_grips[i] * self.tune.grip_scale;
            // Friction circle: one shared traction budget for longitudinal + lateral force.
            let max_force = load * mu;

            let drive_share = if i < 2 { 0.175 } else { 0.325 };
            let brake_share = if i < 2 { 0.30 } else { 0.20 };
            let handbrake_rear = controls.handbrake && i >= 2;
            let mut long_desired = -ROLLING * v_long;
            if drive_total != 0.0 {
                let drive_factor = if handbrake_rear { 0.35 } else { 1.0 };
                long_desired += drive_total * drive_share * drive_factor;
            }
            if brake_total > 0.0 && v_long > 0.1 {
                long_desired -= brake_total * brake_share;
            }
            if handbrake_rear {
                long_desired -= v_long.signum() * HANDBRAKE_FORCE * 0.25;
            }

            // Friction circle. Normally lateral grip has priority so throttle on corner
            // exit cannot spin the car; with the handbrake, longitudinal force wins to
            // deliberately break rear traction.
            let lat_desired = -v_lat * LAT_STIFFNESS;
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

        // Aerodynamic drag: -k_drag * |v| * v
        linear_force -= self.vel * (DRAG_K * self.tune.drag_scale * speed);

        // Body-space yaw / roll / pitch damping; handbrake loosens yaw for controllable drifts.
        let body_ang = self.rot.inverse() * self.ang_vel;
        let damp_body = Vec3::new(
            body_ang.x * 1_200.0,
            body_ang.y * if controls.handbrake { 500.0 } else { 2_600.0 },
            body_ang.z * 1_100.0,
        );
        torque -= self.rot * damp_body;

        let accel = linear_force / self.mass;
        self.vel += accel * dt;
        self.pos += self.vel * dt;

        let body_torque = self.rot.inverse() * torque;
        let inertia = Vec3::new(520.0, 2_800.0, 2_550.0) * mass_ratio;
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
        assert!(v.rpm <= REDLINE_RPM + 1.0, "rpm = {}", v.rpm);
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
