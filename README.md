# racing_engine

A native Rust playable prototype for a 3D racing engine: **wgpu 31 (Vulkan)** renderer + **fixed-timestep 120 Hz raycast vehicle controller**, driving the original **ZENITH R** JDM-inspired supercar exported from Blender as glTF Binary.

## Features

### Vehicle physics (`src/vehicle.rs`)
- 4-wheel raycast suspension with load-balanced static axle forces, velocity-derived damper forces (no clamping spikes on landing), and anti-roll bars.
- 6-speed automatic gearbox with an RPM-dependent torque curve, clutch launch, up/downshift hysteresis, reverse, and speed-responsive steering.
- Friction-circle traction model: one shared grip budget per tire for longitudinal and lateral force; AWD 35/65 torque split, load-limited drive/brake, aero drag, body-space damping, and `Space` handbrake drift with slip telemetry.
- Telemetry exposed for HUD/rendering: forward speed, gear, RPM, braking, per-wheel slip, wheel compression/spin.

### Circuit & timing (`src/track.rs`)
- Procedural oval circuit with an exact signed-distance centerline shared by physics (`Ground`) and the WGSL ground shader: asphalt (high grip), striped red/white curbs (reduced grip), off-track terrain (low grip), white edge lines, dashed center line, and a checkered start/finish line.
- Lap counter, current lap time, and best lap tracking.
- `Ground` trait remains the single seam for swapping in chunked heightfields or triangle queries.

### Rendering (`src/renderer.rs`, `src/hud.rs`)
- Camera-relative view-projection (`model_pos - camera_pos`) ready for open-world chunking.
- WGSL PBR-lite shading (GGX specular, metallic/roughness, hemisphere ambient, rim light, emissive), ACES filmic tone mapping, and 4× MSAA.
- Dynamic brake/reverse lights and always-on headlights driven from the glTF material names.
- Ground contact shadow and a skid-mark trail emitted from tire slip.
- Dependency-free bitmap-font GPU HUD: speed, gear, RPM bar, lap times, surface, drift indicator, FPS, and control hints.
- Chase and orbit cameras with speed-sensitive FOV.

## Run

```bash
cargo run --release
```

Requires a Vulkan-capable GPU/driver (loads system `vulkan-1.dll` at runtime; no Vulkan SDK needed to build). The executable looks for `assets/car.glb` next to itself or in the current working directory; the prebuilt Windows zip in Releases already includes it.

| Input | Action |
|---|---|
| `W` / `S` or `↑` / `↓` | Throttle / brake-reverse (auto-switches to chase camera) |
| `A` / `D` or `←` / `→` | Steer |
| `Space` | Handbrake drift (reduces rear lateral grip) |
| `C` | Toggle chase / orbit camera |
| `R` | Reset vehicle & lap timer |
| `G` | Toggle circuit grip / uniform flat grip |
| `H` | Toggle HUD |
| `Esc` | Quit |
| Mouse drag / wheel | Orbit / zoom in orbit mode |

### Headless simulation

Run deterministic physics without opening a window or initializing Vulkan (useful for tuning and CI):

```bash
cargo run --release -- --sim 20 --throttle 1 --steer 0.1
cargo run --release -- --sim 8 --throttle 1 --steer 0.6 --handbrake
cargo run --release -- --help
```

## Agent gameplay pipeline (real-time vision)

`tools/agent/race_agent.py` plays the full windowed game (never `--sim`) with live telemetry (`RACE_AGENT_TELEMETRY`, ~60 Hz) and a background **real-time vision stream** (~15 fps):

```powershell
py tools/agent/race_agent.py start
py tools/agent/race_agent.py stream --fps 20 --seconds 10   # continuous vision channel
py tools/agent/race_agent.py vision --latest                 # read the newest frame
py tools/agent/race_agent.py autopilot --laps 2 --vision-fps 15
py tools/agent/race_agent.py stop
```

The stream atomically updates `vision/latest.png`, `vision/frame.raw` (RGB24) and `vision/vision.json` (frame id, timestamp, dimensions, measured fps, capture latency), so an agent can poll fresh frames with ~65 ms latency. `autopilot` starts this stream automatically and uses it for low-latency shots.

## Project layout

```text
assets/car.glb        ZENITH R exported from Blender (5 nodes, 25 PBR materials)
tools/export_car.py   Blender -> glTF-Binary export script (+Y up, axle-centered wheels)
src/main.rs           winit loop, 120 Hz accumulator, input, headless CLI
src/renderer.rs       wgpu 31 Vulkan setup, WGSL shaders, MSAA, decals, mesh upload
src/asset.rs          glTF loader (CHASSIS + 4 WHEEL_* nodes)
src/vehicle.rs        4-wheel raycast suspension, gearbox, friction-circle grip, cameras
src/track.rs          oval circuit SDF, Ground implementation, lap timing
src/hud.rs            5x7 bitmap font and GPU HUD quads
```

## Re-exporting the car

```bash
blender -b path/to/scene.blend -P tools/export_car.py -- assets/car.glb
```
The scene needs collections `CAR_Body`, `CAR_Details`, `CAR_Wheels` and `WHEEL_*_ROOT` empties; output defaults to `assets/car.glb` relative to the repository root.

## Chunking hook

Replace `Circuit` / `FlatGround` in `src/main.rs` with an implementation of:
```rust
pub trait Ground {
    fn sample_ground(&self, world_pos: Vec3) -> Option<(f32, Vec3, f32)>;
}
```
returning `(height, normal, grip)` to swap the flat/circuit surface for a chunk heightfield or triangle query without changing vehicle physics.

## Tests

```bash
cargo test
```
Covers suspension settling and landing stability, throttle/gearbox/top speed, braking and reverse, steering direction, handbrake slip, airborne wheels, long randomized inputs, circuit distance/surface/lap logic.

## License

MIT — see [LICENSE](LICENSE).
