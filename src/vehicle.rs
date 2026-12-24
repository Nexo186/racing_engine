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

pub struct Vehicle {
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

    mass: f32,
    spring_k: f32,
    damper_c: f32,
    rest_length: [f32; 4],
}

const MAX_COMPRESSION: f32 = 0.22;
const MAX_DROOP: f32 = 0.10;
const GRAVITY: f32 = 9.81;
const ENGINE_FORCE: f32 = 9200.0;
const REVERSE_FORCE: f32 = 4200.0;
const BRAKE_FORCE: f32 = 14000.0;
const ROLLING: f32 = 8.0;
const DRAG_K: f32 = 0.75;
const LAT_STIFFNESS: f32 = 1550.0;
const GRIP_DRY: f32 = 1.30;
const GRIP_HANDBRAKE: f32 = 0.34;

impl Vehicle {
    pub fn new(anchors: [Vec3; 4], radii: [f32; 4]) -> Self {
        let mass = 1250.0;
        let spring_k = 46_000.0;
        let damper_c = 4_800.0;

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
            mass,
            spring_k,
            damper_c,
            rest_length,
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
    }

    /// One deterministic fixed step at `dt = FIXED_DT`.
    pub fn step(&mut self, dt: f32, controls: &Controls, ground: &impl Ground) {
        let speed = self.vel.length();
        let max_steer = 0.44 / (1.0 + speed * 0.045);
        let target_steer = controls.steer * max_steer;
        self.steer_angle += (target_steer - self.steer_angle) * (12.0 * dt).min(1.0);

        let chassis_up = self.rot * UP;
        let susp_down = -chassis_up;
        let mut linear_force = Vec3::new(0.0, -self.mass * GRAVITY, 0.0);
        let mut torque = Vec3::ZERO;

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
                continue;
            }
            self.contact[i] = true;
            let compression = (self.rest_length[i] - dist).clamp(0.0, MAX_COMPRESSION);
            let compression_vel = (compression - self.compression[i]) / dt;
            self.compression[i] = compression;

            // F_s = k * compression + c * d(compression)/dt
            // (compression increases as the chassis approaches the ground, so the
            // damper adds upward force while compressing to dissipate energy.)
            let load = (self.spring_k * compression + self.damper_c * compression_vel).max(0.0);
            let susp_force = normal * load;
            linear_force += susp_force;
            torque += r.cross(susp_force);

            let v_wheel = self.vel + self.ang_vel.cross(r);
            let v_long = v_wheel.dot(fwd);
            let v_lat = v_wheel.dot(right);

            // AWD 35/65 front/rear torque split.
            let drive_share = if i < 2 { 0.175 } else { 0.325 };
            let mut long_force = -ROLLING * v_long;
            if controls.throttle > 0.0 {
                long_force += controls.throttle * ENGINE_FORCE * drive_share;
            } else if controls.throttle < 0.0 {
                if v_long > 0.6 {
                    long_force -= BRAKE_FORCE * drive_share;
                } else {
                    long_force += controls.throttle * REVERSE_FORCE * drive_share;
                }
            }
            let long_vec = fwd * long_force;
            linear_force += long_vec;
            torque += r.cross(long_vec);

            // Lateral grip with Coulomb clamp; rear handbrake breaks traction.
            let mu = if controls.handbrake && i >= 2 {
                GRIP_HANDBRAKE
            } else {
                GRIP_DRY
            } * surface_grip;
            let max_lat = load * mu;
            let lat_force = (-v_lat * LAT_STIFFNESS * mu).clamp(-max_lat, max_lat);
            let lat_vec = right * lat_force;
            linear_force += lat_vec;
            torque += r.cross(lat_vec);

            // Roll forward (+X) with axle along +Z -> negative spin around +Z.
            self.spin_angle[i] -= (v_long / self.radii[i]) * dt;
        }

        // Aerodynamic drag: -k_drag * |v| * v
        linear_force -= self.vel * (DRAG_K * speed);

        // Yaw / roll / pitch damping for stability.
        torque -= Vec3::new(
            self.ang_vel.x * 900.0,
            self.ang_vel.y * if controls.handbrake { 420.0 } else { 1100.0 },
            self.ang_vel.z * 900.0,
        );

        let accel = linear_force / self.mass;
        self.vel += accel * dt;
        self.pos += self.vel * dt;

        let body_torque = self.rot.inverse() * torque;
        let inertia = Vec3::new(520.0, 2800.0, 2550.0);
        let body_accel = body_torque / inertia;
        self.ang_vel += (self.rot * body_accel) * dt;

        let omega_q = Quat::from_xyzw(self.ang_vel.x, self.ang_vel.y, self.ang_vel.z, 0.0);
        self.rot = (self.rot + (omega_q * self.rot) * (0.5 * dt)).normalize();

        // Prevent sinking through flat ground on extreme impacts.
        if self.pos.y < -0.12 {
            self.pos.y = -0.12;
            if self.vel.y < 0.0 {
                self.vel.y = 0.0;
            }
        }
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

    pub fn speed_kmh(&self) -> f32 {
        self.vel.length() * 3.6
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
        let fwd = vehicle.rot * FORWARD;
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

        let desired_pos = vehicle.pos - fwd * 5.8 + UP * 2.4 - vehicle.vel * 0.045;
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
        let ground = FlatGround { grip: 1.0 };
        let ctrl = Controls { throttle: 1.0, ..Default::default() };
        for _ in 0..480 {
            v.step(FIXED_DT, &ctrl, &ground);
        }
        assert!(v.pos.x > 4.0, "x = {}", v.pos.x);
        assert!(v.speed_kmh() > 30.0, "speed = {}", v.speed_kmh());
        assert!(v.spin_angle.iter().all(|a| a.is_finite()));
    }

    #[test]
    fn steering_turns_left() {
        let mut v = test_vehicle();
        let ground = FlatGround { grip: 1.0 };
        let ctrl = Controls { throttle: 0.7, steer: 1.0, ..Default::default() };
        for _ in 0..360 {
            v.step(FIXED_DT, &ctrl, &ground);
        }
        assert!(v.pos.z < -0.5, "left turn should move toward -Z, z = {}", v.pos.z);
    }
}
