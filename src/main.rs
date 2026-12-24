mod asset;
mod renderer;
mod vehicle;

use asset::SceneAsset;
use renderer::Renderer;
use std::collections::HashSet;
use std::sync::Arc;
use std::time::{Duration, Instant};
use vehicle::{Camera, CameraMode, Controls, FlatGround, Vehicle, Wheel, FIXED_DT};
use winit::application::ApplicationHandler;
use winit::event::{ElementState, KeyEvent, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{Key, NamedKey};
use winit::window::{Window, WindowId};

#[derive(Hash, Eq, PartialEq, Clone, Copy, Debug)]
enum InputKey {
    Up,
    Down,
    Left,
    Right,
    Handbrake,
}

fn map_key(key: &Key) -> Option<InputKey> {
    match key {
        Key::Named(NamedKey::ArrowUp) => Some(InputKey::Up),
        Key::Named(NamedKey::ArrowDown) => Some(InputKey::Down),
        Key::Named(NamedKey::ArrowLeft) => Some(InputKey::Left),
        Key::Named(NamedKey::ArrowRight) => Some(InputKey::Right),
        Key::Named(NamedKey::Space) => Some(InputKey::Handbrake),
        Key::Character(c) => match c.to_ascii_lowercase().as_str() {
            "w" => Some(InputKey::Up),
            "s" => Some(InputKey::Down),
            "a" => Some(InputKey::Left),
            "d" => Some(InputKey::Right),
            _ => None,
        },
        _ => None,
    }
}

struct State {
    window: Arc<Window>,
    renderer: Renderer,
    vehicle: Vehicle,
    camera: Camera,
    ground: FlatGround,
    keys: HashSet<InputKey>,
    dragging: bool,
    last_cursor: Option<(f64, f64)>,
    last: Instant,
    start: Instant,
    accumulator: Duration,
    elapsed: f32,
    last_log: f32,
}

impl State {
    fn controls(&self) -> Controls {
        let throttle =
            (self.keys.contains(&InputKey::Up) as i32 - self.keys.contains(&InputKey::Down) as i32) as f32;
        let steer =
            (self.keys.contains(&InputKey::Left) as i32 - self.keys.contains(&InputKey::Right) as i32) as f32;
        Controls {
            throttle,
            steer,
            handbrake: self.keys.contains(&InputKey::Handbrake),
        }
    }

    fn update(&mut self, dt: f32) {
        let controls = self.controls();
        let step = Duration::from_secs_f32(FIXED_DT);
        self.accumulator += Duration::from_secs_f32(dt.min(0.1));
        while self.accumulator >= step {
            self.vehicle.step(FIXED_DT, &controls, &self.ground);
            self.accumulator -= step;
        }
        self.camera.update(dt.min(0.05), &self.vehicle);
        self.elapsed = self.start.elapsed().as_secs_f32();
        if self.elapsed - self.last_log > 0.75 {
            self.last_log = self.elapsed;
            println!(
                "speed {:5.1} km/h | pos ({:6.2}, {:5.2}, {:6.2}) | steer {:+5.2} | contacts {}",
                self.vehicle.speed_kmh(),
                self.vehicle.pos.x,
                self.vehicle.pos.y,
                self.vehicle.pos.z,
                self.vehicle.steer_angle,
                self.vehicle.contact.iter().filter(|c| **c).count()
            );
        }
    }

    fn render(&mut self) {
        if let Err(e) = self.renderer.render(&self.vehicle, &self.camera, self.elapsed) {
            eprintln!("render error: {e}");
        }
    }
}

struct App {
    asset: SceneAsset,
    state: Option<State>,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }
        let window = Arc::new(
            event_loop
                .create_window(
                    Window::default_attributes()
                        .with_title("ZENITH R - Racing Engine Prototype (WASD / Space / C / R)")
                        .with_inner_size(winit::dpi::LogicalSize::new(1280, 720)),
                )
                .expect("failed to create window"),
        );
        let renderer = pollster::block_on(Renderer::new(Arc::clone(&window), &self.asset))
            .expect("failed to initialize wgpu renderer");

        let corners = [Wheel::FL, Wheel::FR, Wheel::RL, Wheel::RR];
        let anchors = corners.map(|w| self.asset.wheels[w as usize].anchor);
        let radii = corners.map(|w| self.asset.wheels[w as usize].radius);
        let now = Instant::now();
        self.state = Some(State {
            window,
            renderer,
            vehicle: Vehicle::new(anchors, radii),
            camera: Camera::new(),
            ground: FlatGround { grip: 1.0 },
            keys: HashSet::new(),
            dragging: false,
            last_cursor: None,
            last: now,
            start: now,
            accumulator: Duration::ZERO,
            elapsed: 0.0,
            last_log: -1.0,
        });
        println!("Controls: WASD/Arrows drive, Space handbrake drift, C camera, R reset, mouse drag orbit");
        event_loop.set_control_flow(ControlFlow::Poll);
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(state) = self.state.as_mut() else { return };
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => state.renderer.resize(size.width, size.height),
            WindowEvent::KeyboardInput {
                event: KeyEvent { logical_key, state: key_state, repeat: false, .. },
                ..
            } => {
                if key_state == ElementState::Pressed {
                    match logical_key.as_ref() {
                        Key::Character(c) if c.eq_ignore_ascii_case("c") => {
                            state.camera.mode = match state.camera.mode {
                                CameraMode::Chase => CameraMode::Orbit,
                                CameraMode::Orbit => CameraMode::Chase,
                            };
                            println!("Camera: {:?}", state.camera.mode);
                        }
                        Key::Character(c) if c.eq_ignore_ascii_case("r") => {
                            state.vehicle.reset();
                            println!("Vehicle reset");
                        }
                        _ => {}
                    }
                }
                if let Some(k) = map_key(&logical_key) {
                    match key_state {
                        ElementState::Pressed => {
                            if k != InputKey::Handbrake {
                                state.camera.mode = CameraMode::Chase;
                            }
                            state.keys.insert(k);
                        }
                        ElementState::Released => { state.keys.remove(&k); }
                    }
                }
            }
            WindowEvent::MouseInput { button: MouseButton::Left, state: ms, .. } => {
                state.dragging = ms == ElementState::Pressed;
                if state.dragging {
                    state.last_cursor = None;
                }
            }
            WindowEvent::CursorMoved { position, .. } if state.dragging => {
                if let Some((px, py)) = state.last_cursor {
                    state.camera.mouse_delta(position.x - px, position.y - py);
                }
                state.last_cursor = Some((position.x, position.y));
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let step = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y * 24.0,
                    MouseScrollDelta::PixelDelta(p) => p.y as f32,
                };
                state.camera.zoom(step);
            }
            WindowEvent::RedrawRequested => state.render(),
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(state) = self.state.as_mut() {
            let now = Instant::now();
            let dt = (now - state.last).as_secs_f32();
            state.last = now;
            state.update(dt);
            state.window.request_redraw();
        }
    }
}

fn find_asset() -> Result<std::path::PathBuf, Box<dyn std::error::Error>> {
    let rel = std::path::Path::new("assets").join("car.glb");
    if let Ok(exe) = std::env::current_exe() {
        let beside_exe = exe.parent().map(|dir| dir.join(&rel));
        if let Some(path) = beside_exe {
            if path.exists() {
                return Ok(path);
            }
        }
    }
    if rel.exists() {
        return Ok(rel);
    }
    Err("could not find assets/car.glb next to the executable or in the current directory".into())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let asset = asset::load(find_asset()?)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    let event_loop = EventLoop::new()?;
    let mut app = App { asset, state: None };
    event_loop.run_app(&mut app)?;
    Ok(())
}
