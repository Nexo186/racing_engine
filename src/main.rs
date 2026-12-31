mod asset;
mod hud;
mod renderer;
mod track;
mod vehicle;

use asset::SceneAsset;
use renderer::{FrameInfo, Renderer};
use std::collections::HashSet;
use std::sync::Arc;
use std::time::{Duration, Instant};
use track::{Circuit, LapTracker, Surface};
use vehicle::{Camera, CameraMode, Controls, FlatGround, Ground, Vehicle, VehicleTune, Wheel, FIXED_DT, UP};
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GroundMode {
    Track,
    Uniform,
}

struct ActiveGround {
    circuit: Circuit,
    mode: GroundMode,
    flat: FlatGround,
}

impl ActiveGround {
    fn new(circuit: Circuit) -> Self {
        Self { circuit, mode: GroundMode::Track, flat: FlatGround { grip: 1.25 } }
    }

    fn name(&self) -> &'static str {
        match self.mode {
            GroundMode::Track => "TRACK GRIP",
            GroundMode::Uniform => "UNIFORM GRIP",
        }
    }

    fn surface(&self, pos: glam::Vec3) -> Surface {
        match self.mode {
            GroundMode::Track => self.circuit.surface_at(pos.x, pos.z),
            GroundMode::Uniform => Surface::Asphalt,
        }
    }

    fn spawn(&self) -> glam::Vec3 {
        match self.mode {
            GroundMode::Track => glam::Vec3::new(-4.0, 0.0, self.circuit.turn_radius),
            GroundMode::Uniform => glam::Vec3::ZERO,
        }
    }
}

impl Ground for ActiveGround {
    fn sample_ground(&self, world_pos: glam::Vec3) -> Option<(f32, glam::Vec3, f32)> {
        match self.mode {
            GroundMode::Track => self.circuit.sample_ground(world_pos),
            GroundMode::Uniform => self.flat.sample_ground(world_pos),
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct CarSpec {
    id: &'static str,
    name: &'static str,
    tune: VehicleTune,
}

const CARS: &[CarSpec] = &[
    CarSpec {
        id: "car", name: "ZENITH R",
        tune: VehicleTune { mass: 1250.0, engine_scale: 1.0, grip_scale: 1.0, drag_scale: 1.0, steer_scale: 1.0 },
    },
    CarSpec {
        id: "muscle", name: "MUSCLE V8",
        tune: VehicleTune { mass: 1500.0, engine_scale: 1.18, grip_scale: 0.92, drag_scale: 1.25, steer_scale: 0.92 },
    },
    CarSpec {
        id: "sedan", name: "SPORT SEDAN",
        tune: VehicleTune { mass: 1450.0, engine_scale: 0.90, grip_scale: 1.00, drag_scale: 1.05, steer_scale: 1.02 },
    },
    CarSpec {
        id: "bosozoku", name: "BOSOZOKU",
        tune: VehicleTune { mass: 1320.0, engine_scale: 1.00, grip_scale: 1.02, drag_scale: 1.20, steer_scale: 1.00 },
    },
    CarSpec {
        id: "f1", name: "FORMULA 1",
        tune: VehicleTune { mass: 820.0, engine_scale: 1.30, grip_scale: 1.55, drag_scale: 0.85, steer_scale: 0.80 },
    },
    CarSpec {
        id: "hypercar", name: "HYPERCAR",
        tune: VehicleTune { mass: 1180.0, engine_scale: 1.45, grip_scale: 1.25, drag_scale: 0.90, steer_scale: 1.00 },
    },
];

fn car_index(id: &str) -> Option<usize> {
    CARS.iter().position(|c| c.id == id)
}

struct State {
    asset: SceneAsset,
    car: CarSpec,
    window: Arc<Window>,
    renderer: Renderer,
    vehicle: Vehicle,
    camera: Camera,
    ground: ActiveGround,
    laps: LapTracker,
    keys: HashSet<InputKey>,
    dragging: bool,
    last_cursor: Option<(f64, f64)>,
    last: Instant,
    start: Instant,
    accumulator: Duration,
    elapsed: f32,
    fps: f32,
    last_log: f32,
    show_hud: bool,
    /// Optional path for machine-readable telemetry (`RACE_AGENT_TELEMETRY`), used by the agent pipeline.
    telemetry_path: Option<std::path::PathBuf>,
    last_telemetry: f32,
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

    /// Writes one JSON line with the full vehicle state. Agents poll this file to close the loop.
    fn write_telemetry(&self, path: &std::path::Path) {
        let f = self.vehicle.rot * vehicle::FORWARD;
        let surface = match self.ground.surface(self.vehicle.pos) {
            Surface::Asphalt => "asphalt",
            Surface::Curb => "curb",
            Surface::OffTrack => "off_track",
        };
        let controls = self.controls();
        let slip = self.vehicle.slip.iter().copied().fold(0.0f32, f32::max);
        let best = self
            .laps
            .best_lap
            .map(|b| format!("{b:.3}"))
            .unwrap_or_else(|| "null".to_string());
        let line = format!(
            concat!(
                "{{\"t\":{:.3},\"x\":{:.3},\"y\":{:.3},\"z\":{:.3},\"fx\":{:.4},\"fz\":{:.4},",
                "\"vx\":{:.3},\"vz\":{:.3},\"speed\":{:.2},\"gear\":{},\"rpm\":{:.1},",
                "\"laps\":{},\"lap_time\":{:.3},\"best\":{},\"surface\":\"{}\",\"slip\":{:.3},",
                "\"throttle\":{:.2},\"steer\":{:.2},\"handbrake\":{},\"fps\":{:.1},\"car\":\"{}\"}}\n"
            ),
            self.elapsed,
            self.vehicle.pos.x,
            self.vehicle.pos.y,
            self.vehicle.pos.z,
            f.x,
            f.z,
            self.vehicle.vel.x,
            self.vehicle.vel.z,
            self.vehicle.forward_speed_kmh(),
            self.vehicle.gear,
            self.vehicle.rpm,
            self.laps.laps,
            self.laps.lap_time,
            best,
            surface,
            slip,
            controls.throttle,
            controls.steer,
            controls.handbrake,
            self.fps,
            self.car.id,
        );
        let _ = std::fs::write(path, line);
    }

    fn reset_vehicle(&mut self) {
        self.vehicle.reset();
        self.vehicle.pos = self.ground.spawn();
        self.laps.reset(self.vehicle.pos);
        self.camera.pos = self.vehicle.pos - (self.vehicle.rot * vehicle::FORWARD) * 5.8 + UP * 2.4;
    }

    fn update(&mut self, dt: f32) {
        let controls = self.controls();
        let step = Duration::from_secs_f32(FIXED_DT);
        self.accumulator += Duration::from_secs_f32(dt.min(0.1));
        let mut sim_dt = 0.0;
        while self.accumulator >= step {
            self.vehicle.step(FIXED_DT, &controls, &self.ground);
            if self.laps.update(self.vehicle.pos, FIXED_DT) {
                println!(
                    "Lap {} complete in {} s",
                    self.laps.laps,
                    hud::format_time(self.laps.best_lap.unwrap_or(self.laps.lap_time))
                );
            }
            self.accumulator -= step;
            sim_dt += FIXED_DT;
        }
        if dt > 0.0001 {
            self.fps += (1.0 / dt - self.fps) * 0.1;
        }
        self.camera.update(dt.min(0.05), &self.vehicle);
        self.elapsed = self.start.elapsed().as_secs_f32();
        let _ = sim_dt;
        if let Some(path) = &self.telemetry_path {
            if self.elapsed - self.last_telemetry >= 1.0 / 60.0 {
                self.last_telemetry = self.elapsed;
                self.write_telemetry(path);
            }
        }
        if self.elapsed - self.last_log > 0.75 {
            self.last_log = self.elapsed;
            println!(
                "speed {:5.1} km/h | gear {} | rpm {:4.0} | pos ({:6.2}, {:5.2}, {:6.2}) | contacts {} | {}",
                self.vehicle.forward_speed_kmh(),
                self.vehicle.gear,
                self.vehicle.rpm,
                self.vehicle.pos.x,
                self.vehicle.pos.y,
                self.vehicle.pos.z,
                self.vehicle.contact.iter().filter(|c| **c).count(),
                self.ground.name(),
            );
        }
    }

    fn render(&mut self) {
        let controls = self.controls();
        let surface = self.ground.surface(self.vehicle.pos);
        let info = FrameInfo {
            controls: &controls,
            laps: &self.laps,
            surface,
            ground_name: self.ground.name(),
            car_name: self.car.name,
            fps: self.fps,
            show_hud: self.show_hud,
        };
        if let Err(e) = self.renderer.render(&self.vehicle, &self.camera, &self.ground.circuit, &info, self.elapsed) {
            eprintln!("render error: {e}");
        }
    }
}

struct App {
    initial_car: usize,
    state: Option<State>,
}

impl App {
    fn switch_car(&mut self, index: usize) {
        let Some(state) = self.state.as_mut() else { return };
        let spec = CARS[index];
        let path = match find_asset(spec.id) {
            Ok(p) => p,
            Err(e) => {
                println!("{} unavailable: {e}", spec.name);
                return;
            }
        };
        let asset = match asset::load(path) {
            Ok(a) => a,
            Err(e) => {
                println!("{} failed to load: {e}", spec.name);
                return;
            }
        };
        let corners = [Wheel::FL, Wheel::FR, Wheel::RL, Wheel::RR];
        let anchors = corners.map(|w| asset.wheels[w as usize].anchor);
        let radii = corners.map(|w| asset.wheels[w as usize].radius);
        state.renderer.swap_asset(&asset);
        state.asset = asset;
        state.car = spec;
        state.vehicle = Vehicle::new_tuned(anchors, radii, spec.tune);
        state.vehicle.pos = state.ground.spawn();
        state.laps.reset(state.vehicle.pos);
        state.camera.pos =
            state.vehicle.pos - (state.vehicle.rot * vehicle::FORWARD) * 5.8 + UP * 2.4;
        println!("Car: {} ({})", spec.name, spec.id);
    }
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
                        .with_title("ZENITH R - Racing Engine (1-6 Cars / WASD / Space / C / R / Esc)")
                        .with_inner_size(winit::dpi::LogicalSize::new(1280, 720)),
                )
                .expect("failed to create window"),
        );
        let car = CARS[self.initial_car];
        let asset = asset::load(find_asset(car.id).expect("failed to locate car asset"))
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
            .expect("failed to load car asset");
        let renderer = pollster::block_on(Renderer::new(Arc::clone(&window), &asset))
            .expect("failed to initialize wgpu renderer");

        let corners = [Wheel::FL, Wheel::FR, Wheel::RL, Wheel::RR];
        let anchors = corners.map(|w| asset.wheels[w as usize].anchor);
        let radii = corners.map(|w| asset.wheels[w as usize].radius);
        let now = Instant::now();
        let ground = ActiveGround::new(Circuit::default());
        let mut vehicle = Vehicle::new_tuned(anchors, radii, car.tune);
        vehicle.pos = ground.spawn();
        let mut camera = Camera::new();
        camera.pos = vehicle.pos - (vehicle.rot * vehicle::FORWARD) * 5.8 + UP * 2.4;
        self.state = Some(State {
            asset,
            car,
            window,
            renderer,
            vehicle,
            camera,
            laps: LapTracker::new(&ground.circuit),
            ground,
            keys: HashSet::new(),
            dragging: false,
            last_cursor: None,
            last: now,
            start: now,
            accumulator: Duration::ZERO,
            elapsed: 0.0,
            fps: 60.0,
            last_log: -1.0,
            show_hud: true,
            telemetry_path: std::env::var_os("RACE_AGENT_TELEMETRY").map(std::path::PathBuf::from),
            last_telemetry: -1.0,
        });
        println!("Car: {} | Controls: 1-6 switch car, WASD/Arrows drive, Space drift, C camera, R reset, G grip, H HUD, Esc quit", car.name);
        event_loop.set_control_flow(ControlFlow::Poll);
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        if let WindowEvent::KeyboardInput {
            event: KeyEvent { logical_key, state: key_state, repeat: false, .. }, ..
        } = &event
        {
            if *key_state == ElementState::Pressed {
                if let Key::Character(c) = logical_key.as_ref() {
                    if let Ok(d) = c.parse::<u32>() {
                        if (1..=CARS.len() as u32).contains(&d) {
                            self.switch_car((d - 1) as usize);
                        }
                    }
                }
            }
        }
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
                        Key::Named(NamedKey::Escape) => event_loop.exit(),
                        Key::Character(c) if c.eq_ignore_ascii_case("c") => {
                            state.camera.mode = match state.camera.mode {
                                CameraMode::Chase => CameraMode::Orbit,
                                CameraMode::Orbit => CameraMode::Chase,
                            };
                            println!("Camera: {:?}", state.camera.mode);
                        }
                        Key::Character(c) if c.eq_ignore_ascii_case("r") => {
                            state.reset_vehicle();
                            println!("Vehicle reset");
                        }
                        Key::Character(c) if c.eq_ignore_ascii_case("g") => {
                            state.ground.mode = match state.ground.mode {
                                GroundMode::Track => GroundMode::Uniform,
                                GroundMode::Uniform => GroundMode::Track,
                            };
                            println!("Surface grip: {}", state.ground.name());
                        }
                        Key::Character(c) if c.eq_ignore_ascii_case("h") => {
                            state.show_hud = !state.show_hud;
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

fn find_asset(id: &str) -> Result<std::path::PathBuf, Box<dyn std::error::Error>> {
    let rel = std::path::Path::new("assets").join(format!("{id}.glb"));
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
    Err(format!("could not find {} next to the executable or in the current directory", rel.display()).into())
}

fn print_help() {
    print!(
        r#"ZENITH R racing engine
Usage: racing_engine [options]

Options:
  --sim <seconds>      Run headless physics simulation (no window / GPU)
  --throttle <-1..1>   Throttle for headless simulation (default 1)
  --steer <-1..1>      Steer for headless simulation (default 0)
  --handbrake          Hold handbrake in headless simulation
  --flat               Use uniform flat grip instead of circuit surfaces
  --car <id>           Car to drive: car, muscle, sedan, bosozoku, f1, hypercar
  --help               Show this help

In-game: 1-6 switch car, WASD/Arrows drive, Space drift, C camera, R reset, G grip, H HUD, Esc quit
"#
    );
}

fn arg_value(args: &[String], flag: &str) -> Option<String> {
    let i = args.iter().position(|a| a == flag)?;
    args.get(i + 1).cloned()
}

fn run_headless(asset: &SceneAsset, spec: CarSpec, args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let seconds: f32 = arg_value(args, "--sim")
        .ok_or("--sim requires a duration in seconds")?
        .parse()?;
    let throttle: f32 = arg_value(args, "--throttle").unwrap_or_else(|| "1".into()).parse()?;
    let steer: f32 = arg_value(args, "--steer").unwrap_or_else(|| "0".into()).parse()?;
    let controls = Controls {
        throttle: throttle.clamp(-1.0, 1.0),
        steer: steer.clamp(-1.0, 1.0),
        handbrake: args.iter().any(|a| a == "--handbrake"),
    };
    let circuit = Circuit::default();
    let mut ground = ActiveGround::new(circuit);
    if args.iter().any(|a| a == "--flat") {
        ground.mode = GroundMode::Uniform;
    }
    let corners = [Wheel::FL, Wheel::FR, Wheel::RL, Wheel::RR];
    let anchors = corners.map(|w| asset.wheels[w as usize].anchor);
    let radii = corners.map(|w| asset.wheels[w as usize].radius);
    let mut vehicle = Vehicle::new_tuned(anchors, radii, spec.tune);
    vehicle.pos = ground.spawn();
    let mut laps = LapTracker::new(&ground.circuit);
    let steps = (seconds / FIXED_DT) as usize;
    println!(
        "Headless sim: {} | {seconds:.2}s @ {:.0} Hz | throttle {:.2} steer {:.2} handbrake {} | {}",
        spec.name,
        1.0 / FIXED_DT,
        controls.throttle,
        controls.steer,
        controls.handbrake,
        ground.name()
    );
    for step in 0..steps {
        vehicle.step(FIXED_DT, &controls, &ground);
        laps.update(vehicle.pos, FIXED_DT);
        if (step + 1) % 120 == 0 {
            println!(
                "t={:5.1}s | {:6.1} km/h | yaw {:+6.1} | gear {} | rpm {:4.0} | pos ({:7.2}, {:5.2}, {:7.2}) | lap {} | surface {:?}",
                (step + 1) as f32 * FIXED_DT,
                vehicle.forward_speed_kmh(),
                vehicle.rot.to_euler(glam::EulerRot::YXZ).0.to_degrees(),
                vehicle.gear,
                vehicle.rpm,
                vehicle.pos.x,
                vehicle.pos.y,
                vehicle.pos.z,
                laps.laps,
                ground.surface(vehicle.pos),
            );
        }
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "--help" || a == "-h") {
        print_help();
        return Ok(());
    }
    let car = match arg_value(&args, "--car") {
        Some(id) => car_index(&id)
            .ok_or_else(|| format!("unknown --car '{id}' (choose from: {})",
                CARS.iter().map(|c| c.id).collect::<Vec<_>>().join(", ")))?,
        None => 0,
    };
    let spec = CARS[car];
    let asset = asset::load(find_asset(spec.id)?)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    if args.iter().any(|a| a == "--sim") {
        return run_headless(&asset, spec, &args);
    }
    let event_loop = EventLoop::new()?;
    let mut app = App { initial_car: car, state: None };
    event_loop.run_app(&mut app)?;
    Ok(())
}
