//! Procedural stadium/oval circuit shared by physics (`Ground`) and the ground shader.
//!
//! Centerline: two straights of length `2 * half_straight` at `z = +/- turn_radius`,
//! joined by semicircular ends of radius `turn_radius` centered at `( +/- half_straight, 0 )`.
//! The signed distance to the centerline is exact:
//!     d = sqrt(max(|x| - L, 0)^2 + z^2) - R
//! so `|d|` is the lateral distance to the nearest point on the racing line.

use crate::vehicle::{Ground, UP};
use glam::Vec3;
use std::f32::consts::PI;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Surface {
    Asphalt,
    Curb,
    OffTrack,
}

impl Surface {
    pub fn grip(self) -> f32 {
        match self {
            Surface::Asphalt => 1.35,
            Surface::Curb => 0.95,
            Surface::OffTrack => 0.72,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Circuit {
    pub half_straight: f32,
    pub turn_radius: f32,
    pub road_half_width: f32,
    pub curb_width: f32,
}

impl Default for Circuit {
    fn default() -> Self {
        Self {
            half_straight: 90.0,
            turn_radius: 48.0,
            road_half_width: 7.5,
            curb_width: 1.2,
        }
    }
}

impl Circuit {
    /// Signed distance from the oval centerline (negative inside the oval).
    pub fn signed_distance(&self, x: f32, z: f32) -> f32 {
        let s = (x.abs() - self.half_straight).max(0.0);
        (s * s + z * z).sqrt() - self.turn_radius
    }

    /// Distance to the nearest centerline point, always >= 0.
    pub fn lateral_distance(&self, x: f32, z: f32) -> f32 {
        self.signed_distance(x, z).abs()
    }

    pub fn surface_at(&self, x: f32, z: f32) -> Surface {
        let d = self.lateral_distance(x, z);
        if d <= self.road_half_width {
            Surface::Asphalt
        } else if d <= self.road_half_width + self.curb_width {
            Surface::Curb
        } else {
            Surface::OffTrack
        }
    }

    /// Approximate arc length (meters) around the lap from the start/finish line at
    /// `(x = 0, z = +turn_radius)`, going counter-clockwise in the +X direction.
    /// Mirrored in `GROUND_SHADER` for curb/line striping.
    #[allow(dead_code)]
    pub fn along_track(&self, x: f32, z: f32) -> f32 {
        let l = self.half_straight;
        let r = self.turn_radius;
        let straight = 2.0 * l;
        let arc = PI * r;
        if x.abs() <= l {
            if z >= 0.0 {
                x + l
            } else {
                straight + arc + (l - x)
            }
        } else if x > l {
            // Right turn: angle measured from +X axis, going from +PI/2 down to -PI/2.
            let theta = z.atan2(x - l);
            straight + r * (PI * 0.5 - theta)
        } else {
            // Left turn: angle from -PI/2 down to -3*PI/2 (wrapped to (-PI, PI]).
            let mut theta = z.atan2(x + l);
            if theta > 0.0 {
                theta -= 2.0 * PI;
            }
            2.0 * straight + arc + r * (-PI * 0.5 - theta)
        }
    }

    #[allow(dead_code)]
    pub fn lap_length(&self) -> f32 {
        4.0 * self.half_straight + 2.0 * PI * self.turn_radius
    }
}

impl Ground for Circuit {
    fn sample_ground(&self, world_pos: Vec3) -> Option<(f32, Vec3, f32)> {
        Some((0.0, UP, self.surface_at(world_pos.x, world_pos.z).grip()))
    }
}

/// Counts completed laps when crossing `x = 0` on the top straight in the +X direction.
#[derive(Clone, Copy, Debug)]
pub struct LapTracker {
    pub laps: u32,
    pub lap_time: f32,
    pub best_lap: Option<f32>,
    start_z: f32,
    start_tolerance: f32,
    started: bool,
    prev_x: f32,
    prev_z: f32,
}

impl LapTracker {
    pub fn new(circuit: &Circuit) -> Self {
        Self {
            laps: 0,
            lap_time: 0.0,
            best_lap: None,
            start_z: circuit.turn_radius,
            start_tolerance: circuit.road_half_width + 1.5,
            started: false,
            prev_x: 0.0,
            prev_z: circuit.turn_radius,
        }
    }

    pub fn reset(&mut self, pos: Vec3) {
        self.laps = 0;
        self.lap_time = 0.0;
        self.best_lap = None;
        self.started = false;
        self.prev_x = pos.x;
        self.prev_z = pos.z;
    }

    pub fn update(&mut self, pos: Vec3, dt: f32) -> bool {
        let on_start_straight = (self.prev_z - self.start_z).abs() < self.start_tolerance
            && (pos.z - self.start_z).abs() < self.start_tolerance;
        let crossed = on_start_straight && self.prev_x < 0.0 && pos.x >= 0.0;
        self.prev_x = pos.x;
        self.prev_z = pos.z;

        if crossed {
            if self.started {
                self.best_lap = Some(match self.best_lap {
                    Some(b) => b.min(self.lap_time),
                    None => self.lap_time,
                });
                self.laps += 1;
                self.lap_time = 0.0;
                return true;
            }
            self.started = true;
            self.lap_time = 0.0;
        } else if self.started {
            self.lap_time += dt;
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn centerline_distance_is_exact_on_all_segments() {
        let c = Circuit::default();
        assert_eq!(c.lateral_distance(0.0, c.turn_radius), 0.0);
        assert_eq!(c.lateral_distance(90.0, c.turn_radius), 0.0);
        assert_eq!(c.lateral_distance(c.half_straight + c.turn_radius, 0.0), 0.0);
        assert_eq!(c.lateral_distance(-c.half_straight - c.turn_radius, 0.0), 0.0);
        assert!((c.lateral_distance(0.0, 0.0) - c.turn_radius).abs() < 1e-4);
        assert_eq!(c.signed_distance(0.0, c.turn_radius + 3.0), 3.0);
        assert_eq!(c.signed_distance(0.0, c.turn_radius - 3.0), -3.0);
    }

    #[test]
    fn surface_regions_match_road_width() {
        let c = Circuit::default();
        let z = c.turn_radius;
        assert_eq!(c.surface_at(0.0, z), Surface::Asphalt);
        assert_eq!(c.surface_at(0.0, z + c.road_half_width - 0.1), Surface::Asphalt);
        assert_eq!(c.surface_at(0.0, z + c.road_half_width + 0.5), Surface::Curb);
        assert_eq!(c.surface_at(0.0, z + c.road_half_width + c.curb_width + 0.5), Surface::OffTrack);
        assert!(c.sample_ground(Vec3::new(0.0, 0.0, z)).unwrap().2 > c.sample_ground(Vec3::ZERO).unwrap().2);
    }

    #[test]
    fn along_track_is_monotonic_and_wraps() {
        let c = Circuit::default();
        let samples = [
            (0.0, c.turn_radius),
            (c.half_straight, c.turn_radius),
            (c.half_straight + c.turn_radius, 0.0),
            (c.half_straight, -c.turn_radius),
            (0.0, -c.turn_radius),
            (-c.half_straight, -c.turn_radius),
            (-c.half_straight - c.turn_radius, 0.0),
            (-c.half_straight, c.turn_radius),
        ];
        let mut prev = -1.0;
        for (i, (x, z)) in samples.iter().enumerate() {
            let s = c.along_track(*x, *z);
            if i + 1 == samples.len() {
                // Last sample is the start line again: wrap back to 0.
                assert!(s < 5.0, "expected wrap to 0, got {s}");
            } else {
                assert!(s > prev, "along_track not monotonic at ({x}, {z}): {s} <= {prev}");
            }
            prev = s;
        }
        let total = c.lap_length();
        assert!(prev < total || prev < 5.0, "along = {prev}, lap = {total}");
    }

    #[test]
    fn lap_tracker_counts_forward_crossings_only() {
        let c = Circuit::default();
        let mut laps = LapTracker::new(&c);
        let z = c.turn_radius;
        laps.update(Vec3::new(-2.0, 0.0, z), 0.1);
        assert!(!laps.update(Vec3::new(1.0, 0.0, z), 0.1)); // starts timer
        assert_eq!(laps.laps, 0);
        laps.update(Vec3::new(-1.0, 0.0, z), 0.1);
        assert!(laps.update(Vec3::new(1.0, 0.0, z), 0.25)); // completes lap
        assert_eq!(laps.laps, 1);
        assert!(laps.best_lap.is_some());
        // Wrong-way crossing should not count.
        laps.update(Vec3::new(1.0, 0.0, z), 0.1);
        assert!(!laps.update(Vec3::new(-1.0, 0.0, z), 0.1));
        assert_eq!(laps.laps, 1);
    }
}
