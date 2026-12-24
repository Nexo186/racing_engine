# racing_engine

A native Rust playable prototype for a 3D racing engine: **wgpu 31 (Vulkan)** renderer + **fixed-timestep 120 Hz raycast vehicle controller**, driving the original **ZENITH R** JDM-inspired supercar exported from Blender as glTF Binary.

## Features
- glTF-Binary loader splitting `CHASSIS` and `WHEEL_FL`, `WHEEL_FR`, `WHEEL_RL`, `WHEEL_RR` (wheel node translations = axle centers; radii derived from tire geometry).
- WGSL PBR-lite shading (GGX specular, metallic/roughness, hemisphere ambient, emissive) + procedural infinite grid/checkerboard ground.
- Camera-relative view-projection (`model_pos - camera_pos`) ready for open-world chunking.
- 4-wheel raycast suspension with load-balanced static axle forces, AWD traction, aerodynamic drag, speed-sensitive steering, lateral tire grip, and `Space` handbrake drift.
- Chase and orbit cameras; fixed 120 Hz physics accumulator.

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
| `R` | Reset vehicle |
| Mouse drag / wheel | Orbit / zoom in orbit mode |

## Project layout
```text
assets/car.glb        ZENITH R exported from Blender (5 nodes, 25 PBR materials)
tools/export_car.py   Blender -> glTF-Binary export script (+Y up, axle-centered wheels)
src/main.rs           winit loop + 120 Hz accumulator + input
src/renderer.rs       wgpu 31 Vulkan setup, WGSL shaders, glTF mesh upload
src/asset.rs          glTF loader (CHASSIS + 4 WHEEL_* nodes)
src/vehicle.rs        4-wheel raycast suspension, tire grip, chase/orbit camera, Ground trait
```

## Re-exporting the car
```bash
blender -b path/to/scene.blend -P tools/export_car.py -- assets/car.glb
```
The scene needs collections `CAR_Body`, `CAR_Details`, `CAR_Wheels` and `WHEEL_*_ROOT` empties; output defaults to `assets/car.glb` relative to the repository root.

## Chunking hook
Replace `FlatGround` in `src/vehicle.rs` with an implementation of:
```rust
pub trait Ground {
    fn sample_ground(&self, world_pos: Vec3) -> Option<(f32, Vec3, f32)>;
}
```
returning `(height, normal, grip)` to swap the flat `y = 0` plane for a chunk heightfield or triangle query without changing vehicle physics.

## Tests
```bash
cargo test
```
Covers suspension settling, throttle acceleration, and steering direction.

## License
MIT — see [LICENSE](LICENSE).
