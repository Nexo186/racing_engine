//! wgpu 31 (Vulkan) renderer: shared circuit ground, PBR-lite glTF car, dynamic
//! brake/head lights, contact shadow, skid marks, 4x MSAA, ACES tone mapping and HUD.

use crate::asset::{Material, MaterialUniform, MeshData, SceneAsset, Vertex};
use crate::hud::Hud;
use crate::track::{Circuit, LapTracker, Surface};
use crate::vehicle::{Camera, Controls, Vehicle};
use glam::{Mat4, Vec3};
use std::sync::Arc;
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct FrameUniforms {
    view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 4],
    sun_dir: [f32; 4],
    params: [f32; 4], // time, ground_center_x, ground_center_z, srgb_flag
    track: [f32; 4],  // half_straight, turn_radius, road_half_width, curb_width
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct ModelUniforms {
    model: [[f32; 4]; 4],
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct DecalVertex {
    position: [f32; 3],
    uv: [f32; 2],
    alpha: f32,
}

const MSAA_SAMPLES: u32 = 4;
const MAX_SKID_QUADS: usize = 400;

const FRAME_WGSL: &str = r#"
struct Frame {
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    sun_dir: vec4<f32>,
    params: vec4<f32>,
    track: vec4<f32>,
}
"#;

const ACES_WGSL: &str = r#"
fn aces(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51; let b = 0.03; let c = 2.43; let d = 0.59; let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}
fn to_display(color: vec3<f32>, srgb_flag: f32) -> vec3<f32> {
    var c = aces(color);
    if (srgb_flag > 0.5) {
        c = pow(c, vec3<f32>(1.0 / 2.2));
    }
    return c;
}
"#;

const CAR_SHADER: &str = r#"
__FRAME__
struct Model { model: mat4x4<f32> };
struct Mat {
    base_color: vec4<f32>,
    emissive: vec4<f32>,
    params: vec4<f32>, // metallic, roughness, clearcoat, clearcoat_roughness
};
@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<uniform> model: Model;
@group(1) @binding(0) var<uniform> mat: Mat;

struct VSIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};
struct VSOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
};

@vertex
fn vs_main(in: VSIn) -> VSOut {
    let world = model.model * vec4<f32>(in.position, 1.0);
    var out: VSOut;
    // Camera-relative view-projection: subtract camera position here.
    out.clip = frame.view_proj * vec4<f32>(world.xyz - frame.camera_pos.xyz, 1.0);
    out.world_pos = world.xyz;
    out.normal = normalize((model.model * vec4<f32>(in.normal, 0.0)).xyz);
    return out;
}

__ACES__

@fragment
fn fs_main(in: VSOut) -> @location(0) vec4<f32> {
    let n = normalize(in.normal);
    let l = normalize(frame.sun_dir.xyz);
    let v = normalize(frame.camera_pos.xyz - in.world_pos);
    let h = normalize(l + v);
    let ndl = max(dot(n, l), 0.0);
    let ndv = max(dot(n, v), 0.001);
    let ndh = max(dot(n, h), 0.0);
    let vdh = max(dot(v, h), 0.0);

    let albedo = mat.base_color.rgb;
    let metallic = mat.params.x;
    let roughness = clamp(mat.params.y, 0.045, 1.0);
    let f0 = mix(vec3<f32>(0.04), albedo, metallic);
    let f = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - vdh, 5.0);

    let a = roughness * roughness;
    let a2 = a * a;
    let denom = ndh * ndh * (a2 - 1.0) + 1.0;
    let d = a2 / (3.14159265 * denom * denom + 0.00001);
    let k = (roughness + 1.0) * (roughness + 1.0) / 8.0;
    let g = (ndv / (ndv * (1.0 - k) + k)) * (ndl / (ndl * (1.0 - k) + k));
    let spec = (d * g * f) / (4.0 * ndv * ndl + 0.0001);
    let kd = (vec3<f32>(1.0) - f) * (1.0 - metallic);
    let diffuse = kd * albedo / 3.14159265;

    // Clear-coat layer (KHR_materials_clearcoat): a sharp dielectric GGX sheet
    // over the base paint, attenuated by its own Fresnel term.
    let coat = clamp(mat.params.z, 0.0, 1.0);
    let coat_roughness = clamp(mat.params.w, 0.03, 1.0);
    let coat_a = coat_roughness * coat_roughness;
    let coat_a2 = coat_a * coat_a;
    let coat_denom = ndh * ndh * (coat_a2 - 1.0) + 1.0;
    let coat_d = coat_a2 / (3.14159265 * coat_denom * coat_denom + 0.00001);
    let coat_k = (coat_roughness + 1.0) * (coat_roughness + 1.0) / 8.0;
    let coat_g = (ndv / (ndv * (1.0 - coat_k) + coat_k)) * (ndl / (ndl * (1.0 - coat_k) + coat_k));
    let coat_f0 = vec3<f32>(0.04);
    let coat_f = coat_f0 + (vec3<f32>(1.0) - coat_f0) * pow(1.0 - vdh, 5.0);
    let coat_spec = select(vec3<f32>(0.0),
        (coat_d * coat_g * coat_f) / (4.0 * ndv * ndl + 0.0001) * coat,
        coat > 0.001);
    let base_attenuation = vec3<f32>(1.0) - coat_f * coat;

    let sun = vec3<f32>(2.6, 2.4, 2.1);
    let sky = mix(vec3<f32>(0.03, 0.045, 0.08), vec3<f32>(0.28, 0.36, 0.52), n.y * 0.5 + 0.5);
    let rim = pow(1.0 - ndv, 3.0) * (0.25 + 0.75 * max(dot(n, l), 0.0));
    var color = (diffuse + spec) * base_attenuation * sun * ndl
        + coat_spec * sun * ndl
        + albedo * (1.0 - metallic * 0.65) * sky * 0.45 * base_attenuation
        + f0 * sky * 0.35 * (1.0 - roughness) * base_attenuation
        + f0 * sky * rim * 0.8
        + coat_f0 * sky * coat * (1.0 - coat_roughness) * 1.6
        + mat.emissive.rgb;

    return vec4<f32>(to_display(color, frame.params.w), 1.0);
}
"#;

const GROUND_SHADER: &str = r#"
__FRAME__
@group(0) @binding(0) var<uniform> frame: Frame;

struct VSOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
};

@vertex
fn vs_main(@location(0) position: vec2<f32>) -> VSOut {
    let world = vec3<f32>(
        position.x * 4000.0 + frame.params.y,
        0.0,
        position.y * 4000.0 + frame.params.z
    );
    var out: VSOut;
    out.clip = frame.view_proj * vec4<f32>(world - frame.camera_pos.xyz, 1.0);
    out.world_pos = world;
    return out;
}

fn track_signed(p: vec2<f32>) -> f32 {
    let s = max(abs(p.x) - frame.track.x, 0.0);
    return sqrt(s * s + p.y * p.y) - frame.track.y;
}

fn along_track(p: vec2<f32>) -> f32 {
    let l = frame.track.x;
    let r = frame.track.y;
    let straight = 2.0 * l;
    let arc = 3.14159265 * r;
    if (abs(p.x) <= l) {
        if (p.y >= 0.0) { return p.x + l; }
        return straight + arc + (l - p.x);
    } else if (p.x > l) {
        let theta = atan2(p.y, p.x - l);
        return straight + r * (1.5707963 - theta);
    }
    var theta = atan2(p.y, p.x + l);
    if (theta > 0.0) { theta = theta - 6.2831853; }
    return 2.0 * straight + arc + r * (-1.5707963 - theta);
}

fn hash21(p: vec2<f32>) -> f32 {
    return fract(sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.5453);
}

__ACES__

@fragment
fn fs_main(in: VSOut) -> @location(0) vec4<f32> {
    let p = in.world_pos.xz;
    let d = abs(track_signed(p));
    let road_w = frame.track.z;
    let curb_w = frame.track.w;
    let along = along_track(p);
    let aa = max(fwidth(d), 0.01);

    // Off-track terrain: dark grass with a subtle test-grid for scale reference.
    let grid_uv = p * 0.25;
    let g = abs(fract(grid_uv) - 0.5) / max(fwidth(grid_uv), vec2<f32>(0.0001));
    let line = 1.0 - min(min(g.x, g.y), 1.0);
    let grain = hash21(floor(p * 1.4));
    var color = mix(vec3<f32>(0.018, 0.032, 0.022), vec3<f32>(0.026, 0.042, 0.028), grain)
        + vec3<f32>(0.020, 0.055, 0.095) * line * 0.35;

    // Curbs: alternating red/white blocks every 3 m.
    let curb_stripe = floor(along / 3.0) % 2.0;
    let curb_col = mix(vec3<f32>(0.55, 0.035, 0.045), vec3<f32>(0.72, 0.72, 0.70), curb_stripe);
    let curb_mask = 1.0 - smoothstep(road_w - aa, road_w + aa, d);
    color = mix(color, curb_col * 0.75, 1.0 - curb_mask);

    // Asphalt with fine aggregate and a slightly polished racing line.
    let asphalt_grain = hash21(floor(p * 18.0)) * 0.006;
    let racing_line = 1.0 - smoothstep(0.0, 3.2, d);
    var road_col = vec3<f32>(0.034, 0.037, 0.043) + vec3<f32>(asphalt_grain)
        - vec3<f32>(0.006, 0.006, 0.005) * racing_line;
    let edge_line = 1.0 - smoothstep(0.07, 0.22, abs(d - (road_w - 0.35)));
    road_col = mix(road_col, vec3<f32>(0.62, 0.64, 0.66), edge_line * 0.85);
    let center_dash = (1.0 - smoothstep(0.06, 0.15, d)) * step(0.45, fract(along / 9.0));
    road_col = mix(road_col, vec3<f32>(0.45, 0.46, 0.45), center_dash * 0.55);

    // Start/finish checkered band at x = 0 on the top straight.
    if (abs(p.x) < 1.6 && abs(p.y - frame.track.y) < road_w) {
        let chk = (floor(p.x * 2.5) + floor((p.y - frame.track.y) * 2.5)) % 2.0;
        road_col = mix(vec3<f32>(0.03, 0.03, 0.035), vec3<f32>(0.85, 0.85, 0.82), chk);
    }

    color = mix(color, road_col, curb_mask);
    let ndl = max(normalize(frame.sun_dir.xyz).y, 0.0);
    color = color * (0.62 + 0.70 * ndl);

    let dist = length(p - frame.camera_pos.xz);
    let fog = clamp((dist - 60.0) / 320.0, 0.0, 1.0);
    color = mix(color, vec3<f32>(0.010, 0.015, 0.026), fog);
    return vec4<f32>(to_display(color, frame.params.w), 1.0);
}
"#;

const DECAL_SHADER: &str = r#"
__FRAME__
@group(0) @binding(0) var<uniform> frame: Frame;

struct VSIn {
    @location(0) position: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) alpha: f32,
};
struct VSOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) alpha: f32,
};

@vertex
fn vs_main(in: VSIn) -> VSOut {
    var out: VSOut;
    out.clip = frame.view_proj * vec4<f32>(in.position - frame.camera_pos.xyz, 1.0);
    out.uv = in.uv;
    out.alpha = in.alpha;
    return out;
}

@fragment
fn fs_shadow(in: VSOut) -> @location(0) vec4<f32> {
    let r = length(in.uv - vec2<f32>(0.5)) * 2.0;
    let a = in.alpha * pow(clamp(1.0 - r, 0.0, 1.0), 1.4);
    return vec4<f32>(0.004, 0.006, 0.010, a);
}

@fragment
fn fs_skid(in: VSOut) -> @location(0) vec4<f32> {
    let edge = clamp(1.0 - abs(in.uv.y - 0.5) * 2.0, 0.0, 1.0);
    let fade = smoothstep(0.0, 0.12, in.uv.x) * smoothstep(0.0, 0.12, 1.0 - in.uv.x);
    return vec4<f32>(0.005, 0.006, 0.008, in.alpha * edge * fade);
}
"#;

pub struct FrameInfo<'a> {
    pub controls: &'a Controls,
    pub laps: &'a LapTracker,
    pub surface: Surface,
    pub ground_name: &'a str,
    pub car_name: &'a str,
    pub fps: f32,
    pub show_hud: bool,
}

struct GpuMesh {
    vertex: wgpu::Buffer,
    index: wgpu::Buffer,
    primitives: Vec<crate::asset::PrimitiveRange>,
    model_bind_group: wgpu::BindGroup,
}

struct SkidTrail {
    last: [Option<Vec3>; 4],
    quads: Vec<DecalVertex>,
    head: usize,
}

impl SkidTrail {
    fn new() -> Self {
        Self {
            last: [None; 4],
            quads: vec![
                DecalVertex { position: [0.0; 3], uv: [0.0; 2], alpha: 0.0 };
                MAX_SKID_QUADS * 6
            ],
            head: 0,
        }
    }

    fn update(&mut self, vehicle: &Vehicle, controls: &Controls) {
        for i in 0..4 {
            let slip = vehicle.slip[i];
            let active = slip > 0.25 || (controls.handbrake && i >= 2 && vehicle.contact[i]);
            let (wpos, _) = vehicle.wheel_transform(i);
            let contact_pos = Vec3::new(wpos.x, 0.012, wpos.z);
            if !active || !vehicle.contact[i] {
                self.last[i] = None;
                continue;
            }
            let Some(prev) = self.last[i] else {
                self.last[i] = Some(contact_pos);
                continue;
            };
            let delta = contact_pos - prev;
            if delta.length() < 0.30 {
                continue;
            }
            let dir = delta.normalize();
            let side = Vec3::new(-dir.z, 0.0, dir.x) * (vehicle.radii[i] * 0.42);
            let a = (slip * 0.55).clamp(0.10, 0.65);
            let p0 = prev - side;
            let p1 = prev + side;
            let p2 = contact_pos + side;
            let p3 = contact_pos - side;
            let verts = [
                DecalVertex { position: p0.to_array(), uv: [0.0, 0.0], alpha: a },
                DecalVertex { position: p1.to_array(), uv: [0.0, 1.0], alpha: a },
                DecalVertex { position: p2.to_array(), uv: [1.0, 1.0], alpha: a },
                DecalVertex { position: p0.to_array(), uv: [0.0, 0.0], alpha: a },
                DecalVertex { position: p2.to_array(), uv: [1.0, 1.0], alpha: a },
                DecalVertex { position: p3.to_array(), uv: [1.0, 0.0], alpha: a },
            ];
            let start = self.head * 6;
            self.quads[start..start + 6].copy_from_slice(&verts);
            self.head = (self.head + 1) % MAX_SKID_QUADS;
            self.last[i] = Some(contact_pos);
        }
    }
}

/// GPU resources that depend on the currently selected car asset.
struct LoadedAsset {
    material_bgs: Vec<wgpu::BindGroup>,
    material_bufs: Vec<wgpu::Buffer>,
    base_materials: Vec<MaterialUniform>,
    brake_materials: Vec<usize>,
    headlight_materials: Vec<usize>,
    chassis: GpuMesh,
    wheels: [GpuMesh; 4],
}

pub struct Renderer {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    msaa: wgpu::Texture,
    depth: wgpu::Texture,
    srgb_target: bool,
    car_pipeline: wgpu::RenderPipeline,
    ground_pipeline: wgpu::RenderPipeline,
    shadow_pipeline: wgpu::RenderPipeline,
    skid_pipeline: wgpu::RenderPipeline,
    object_layout: wgpu::BindGroupLayout,
    material_layout: wgpu::BindGroupLayout,
    frame_buf: wgpu::Buffer,
    ground_frame_bg: wgpu::BindGroup,
    decal_frame_bg: wgpu::BindGroup,
    loaded: LoadedAsset,
    model_bufs: [wgpu::Buffer; 5],
    quad_vbo: wgpu::Buffer,
    quad_ibo: wgpu::Buffer,
    shadow_vbo: wgpu::Buffer,
    skid_vbo: wgpu::Buffer,
    skids: SkidTrail,
    hud: Hud,
}

impl Renderer {
    pub async fn new(window: Arc<winit::window::Window>, asset: &SceneAsset) -> Result<Self, String> {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = wgpu::Backends::VULKAN;
        let instance = wgpu::Instance::new(desc);
        let surface = instance.create_surface(Arc::clone(&window)).map_err(|e| e.to_string())?;
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                ..Default::default()
            })
            .await
            .map_err(|e| format!("no suitable Vulkan adapter: {e:?}"))?;
        let info = adapter.get_info();
        println!(
            "GPU: {} ({:?}), driver {}, backend {:?}",
            info.name, info.device_type, info.driver, info.backend
        );
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("racing_device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                ..Default::default()
            })
            .await
            .map_err(|e| format!("request_device failed: {e}"))?;

        let caps = surface.get_capabilities(&adapter);
        let size = window.inner_size();
        let mut config = surface
            .get_default_config(&adapter, size.width.max(1), size.height.max(1))
            .ok_or("surface has no default configuration")?;
        let srgb = caps
            .formats
            .iter()
            .copied()
            .find(|f| matches!(f, wgpu::TextureFormat::Bgra8UnormSrgb | wgpu::TextureFormat::Rgba8UnormSrgb));
        if let Some(fmt) = srgb {
            config.format = fmt;
        }
        if caps.present_modes.contains(&wgpu::PresentMode::Fifo) {
            config.present_mode = wgpu::PresentMode::Fifo;
        }
        println!(
            "Surface: {:?}, sRGB={}, MSAA={}x",
            config.format,
            srgb.is_some(),
            MSAA_SAMPLES
        );
        surface.configure(&device, &config);
        let msaa = make_color_msaa(&device, config.format, config.width, config.height);
        let depth = make_depth(&device, config.width, config.height);

        let frame_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frame_uniform"),
            size: size_of::<FrameUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let object_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("object_layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let frame_only_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("frame_only_layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let material_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("material_layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let make_frame_bg = |layout: &wgpu::BindGroupLayout, label: &str| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: frame_buf.as_entire_binding(),
                }],
            })
        };
        let ground_frame_bg = make_frame_bg(&frame_only_layout, "ground_frame_bg");
        let decal_frame_bg = make_frame_bg(&frame_only_layout, "decal_frame_bg");

        let car_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("car_wgsl"),
            source: wgpu::ShaderSource::Wgsl(
                CAR_SHADER
                    .replace("__FRAME__", FRAME_WGSL)
                    .replace("__ACES__", ACES_WGSL)
                    .into(),
            ),
        });
        let ground_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ground_wgsl"),
            source: wgpu::ShaderSource::Wgsl(
                GROUND_SHADER
                    .replace("__FRAME__", FRAME_WGSL)
                    .replace("__ACES__", ACES_WGSL)
                    .into(),
            ),
        });
        let decal_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("decal_wgsl"),
            source: wgpu::ShaderSource::Wgsl(DECAL_SHADER.replace("__FRAME__", FRAME_WGSL).into()),
        });

        let car_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("car_pipeline_layout"),
            bind_group_layouts: &[Some(&object_layout), Some(&material_layout)],
            immediate_size: 0,
        });
        let frame_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("frame_pipeline_layout"),
            bind_group_layouts: &[Some(&frame_only_layout)],
            immediate_size: 0,
        });

        let car_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("car_pipeline"),
            layout: Some(&car_layout),
            vertex: wgpu::VertexState {
                module: &car_module,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: size_of::<Vertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x2],
                })],
            },
            fragment: Some(wgpu::FragmentState {
                module: &car_module,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState { count: MSAA_SAMPLES, ..Default::default() },
            multiview_mask: None,
            cache: None,
        });

        let ground_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("ground_pipeline"),
            layout: Some(&frame_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &ground_module,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: 8,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x2],
                })],
            },
            fragment: Some(wgpu::FragmentState {
                module: &ground_module,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState { count: MSAA_SAMPLES, ..Default::default() },
            multiview_mask: None,
            cache: None,
        });

        let decal_target = wgpu::ColorTargetState {
            format: config.format,
            blend: Some(wgpu::BlendState::ALPHA_BLENDING),
            write_mask: wgpu::ColorWrites::ALL,
        };
        let decal_vertex = wgpu::VertexBufferLayout {
            array_stride: size_of::<DecalVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x2, 2 => Float32],
        };
        let make_decal_pipeline = |entry: &'static str, label: &'static str| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&frame_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &decal_module,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[Some(decal_vertex.clone())],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &decal_module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    targets: &[Some(decal_target.clone())],
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(wgpu::CompareFunction::LessEqual),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState { count: MSAA_SAMPLES, ..Default::default() },
                multiview_mask: None,
                cache: None,
            })
        };
        let shadow_pipeline = make_decal_pipeline("fs_shadow", "shadow_pipeline");
        let skid_pipeline = make_decal_pipeline("fs_skid", "skid_pipeline");

        let quad_vbo = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ground_quad"),
            contents: bytemuck::cast_slice(&[-1.0f32, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0]),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let quad_ibo = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ground_indices"),
            contents: bytemuck::cast_slice(&[0u16, 1, 2, 0, 2, 3]),
            usage: wgpu::BufferUsages::INDEX,
        });
        let shadow_vbo = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("shadow_vbo"),
            size: (6 * size_of::<DecalVertex>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let skid_vbo = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("skid_vbo"),
            size: (MAX_SKID_QUADS * 6 * size_of::<DecalVertex>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut model_bufs = Vec::with_capacity(5);
        for _ in 0..5 {
            model_bufs.push(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("model_uniform"),
                size: size_of::<ModelUniforms>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        let model_bufs: [wgpu::Buffer; 5] = model_bufs.try_into().ok().unwrap();
        let loaded = Self::upload_asset(
            &device,
            &object_layout,
            &material_layout,
            &frame_buf,
            &model_bufs,
            asset,
        );
        let hud = Hud::new(&device, config.format, config.width, config.height);

        Ok(Self {
            surface,
            device,
            queue,
            config,
            msaa,
            depth,
            srgb_target: srgb.is_some(),
            car_pipeline,
            ground_pipeline,
            shadow_pipeline,
            skid_pipeline,
            object_layout,
            material_layout,
            frame_buf,
            ground_frame_bg,
            decal_frame_bg,
            loaded,
            model_bufs,
            quad_vbo,
            quad_ibo,
            shadow_vbo,
            skid_vbo,
            skids: SkidTrail::new(),
            hud,
        })
    }

    fn upload_asset(
        device: &wgpu::Device,
        object_layout: &wgpu::BindGroupLayout,
        material_layout: &wgpu::BindGroupLayout,
        frame_buf: &wgpu::Buffer,
        model_bufs: &[wgpu::Buffer; 5],
        asset: &SceneAsset,
    ) -> LoadedAsset {
        let base_materials: Vec<MaterialUniform> = asset.materials.iter().map(MaterialUniform::from).collect();
        let (mut material_bufs, mut material_bgs) = (Vec::new(), Vec::new());
        for (i, u) in base_materials.iter().enumerate() {
            let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&format!("material_uniform_{i}")),
                contents: bytemuck::bytes_of(u),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("material_bg"),
                layout: material_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buf.as_entire_binding(),
                }],
            });
            material_bufs.push(buf);
            material_bgs.push(bg);
        }
        let is_light = |m: &Material, words: &[&str]| {
            words.iter().any(|w| m.name.to_ascii_lowercase().contains(w))
        };
        let brake_materials: Vec<usize> = asset
            .materials
            .iter()
            .enumerate()
            .filter(|(_, m)| is_light(m, &["tailred", "tailcore"]))
            .map(|(i, _)| i)
            .collect();
        let headlight_materials: Vec<usize> = asset
            .materials
            .iter()
            .enumerate()
            .filter(|(_, m)| is_light(m, &["led_white", "led_drl", "headlightlens", "headlight"]))
            .map(|(i, _)| i)
            .collect();
        let make_bg = |buf: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("object_bg"),
                layout: object_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: frame_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: buf.as_entire_binding() },
                ],
            })
        };
        let chassis = upload_mesh(device, &asset.chassis, make_bg(&model_bufs[0]));
        let wheels = std::array::from_fn(|i| upload_mesh(device, &asset.wheels[i], make_bg(&model_bufs[i + 1])));
        LoadedAsset {
            material_bgs,
            material_bufs,
            base_materials,
            brake_materials,
            headlight_materials,
            chassis,
            wheels,
        }
    }

    /// Swap the car meshes/materials without touching the Vulkan surface.
    pub fn swap_asset(&mut self, asset: &SceneAsset) {
        self.loaded = Self::upload_asset(
            &self.device,
            &self.object_layout,
            &self.material_layout,
            &self.frame_buf,
            &self.model_bufs,
            asset,
        );
        self.skids = SkidTrail::new();
        self.queue.write_buffer(&self.skid_vbo, 0, bytemuck::cast_slice(&self.skids.quads));
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(&self.device, &self.config);
        self.msaa = make_color_msaa(&self.device, self.config.format, width, height);
        self.depth = make_depth(&self.device, width, height);
        self.hud.resize(width, height);
    }

    fn update_lights(&self, braking: bool) {
        for &idx in &self.loaded.brake_materials {
            let mut u = self.loaded.base_materials[idx];
            if braking {
                u.emissive = [u.emissive[0] * 4.0 + 1.6, u.emissive[1] * 0.6, u.emissive[2] * 0.6, 1.0];
            }
            self.queue.write_buffer(&self.loaded.material_bufs[idx], 0, bytemuck::bytes_of(&u));
        }
        for &idx in &self.loaded.headlight_materials {
            let mut u = self.loaded.base_materials[idx];
            u.emissive = [
                u.emissive[0] + 0.35,
                u.emissive[1] + 0.32,
                u.emissive[2] + 0.25,
                1.0,
            ];
            self.queue.write_buffer(&self.loaded.material_bufs[idx], 0, bytemuck::bytes_of(&u));
        }
    }

    fn update_shadow(&self, vehicle: &Vehicle) {
        let fwd = vehicle.rot * crate::vehicle::FORWARD;
        let right = vehicle.rot * crate::vehicle::RIGHT;
        let center = vehicle.pos + Vec3::new(0.0, 0.006, 0.0);
        let half_l = 2.85;
        let half_w = 1.15;
        let corner = |sx: f32, sz: f32, u: f32, v: f32| DecalVertex {
            position: (center + fwd * (sx * half_l) + right * (sz * half_w)).to_array(),
            uv: [u, v],
            alpha: 0.72,
        };
        let verts = [
            corner(-1.0, -1.0, 0.0, 0.0),
            corner(1.0, -1.0, 1.0, 0.0),
            corner(1.0, 1.0, 1.0, 1.0),
            corner(-1.0, -1.0, 0.0, 0.0),
            corner(1.0, 1.0, 1.0, 1.0),
            corner(-1.0, 1.0, 0.0, 1.0),
        ];
        self.queue.write_buffer(&self.shadow_vbo, 0, bytemuck::cast_slice(&verts));
    }

    fn build_hud(&mut self, vehicle: &Vehicle, info: &FrameInfo<'_>) {
        if !info.show_hud {
            self.hud.clear();
            return;
        }
        let w = self.hud.width as f32;
        let height = self.hud.height as f32;
        let h = &mut self.hud;
        h.clear();
        let panel = [0.012, 0.020, 0.035, 0.58];
        let white = [0.92, 0.95, 1.0, 0.95];
        let cyan = [0.25, 0.78, 1.0, 0.95];
        let dim = [0.55, 0.65, 0.78, 0.80];
        let red = [1.0, 0.24, 0.28, 0.95];

        // Speedometer / gear / RPM bar (bottom left), anchored to the viewport height.
        let base = height - 110.0;
        h.quad(18.0, base - 10.0, 360.0, 100.0, panel);
        let speed = vehicle.forward_speed_kmh().abs().round() as i32;
        h.text(&format!("{speed:03}"), 30.0, base, 6.0, white);
        h.text("KM/H", 150.0, base + 36.0, 2.0, dim);
        let gear = if vehicle.gear == 0 { "R".to_string() } else { format!("{}", vehicle.gear) };
        h.text("GEAR", 30.0, base + 52.0, 2.0, dim);
        h.text(&gear, 82.0, base + 46.0, 4.0, cyan);
        let rpm_frac = (vehicle.rpm / 8_000.0).clamp(0.0, 1.0);
        h.quad(30.0, base + 78.0, 280.0, 8.0, [0.10, 0.14, 0.20, 0.75]);
        let rpm_color = if rpm_frac > 0.88 { red } else if rpm_frac > 0.72 { [1.0, 0.80, 0.20, 0.95] } else { cyan };
        h.quad(30.0, base + 78.0, 280.0 * rpm_frac, 8.0, rpm_color);
        h.text("RPM", 320.0, base + 74.0, 2.0, dim);

        // Lap / timing / telemetry (top left).
        h.quad(16.0, 14.0, 260.0, if info.laps.best_lap.is_some() { 112.0 } else { 88.0 }, panel);
        let mut y = 24.0;
        h.text(&format!("LAP {}", info.laps.laps + 1), 28.0, y, 2.4, white);
        y += 26.0;
        h.text(&format!("TIME {}", crate::hud::format_time(info.laps.lap_time)), 28.0, y, 2.0, dim);
        y += 22.0;
        if let Some(best) = info.laps.best_lap {
            h.text(&format!("BEST {}", crate::hud::format_time(best)), 28.0, y, 2.0, cyan);
            y += 22.0;
        }
        let surface_name = match info.surface {
            Surface::Asphalt => "ASPHALT",
            Surface::Curb => "CURB",
            Surface::OffTrack => "OFF TRACK",
        };
        h.text(surface_name, 28.0, y, 2.0, if info.surface == Surface::Asphalt { dim } else { red });
        y += 24.0;
        if vehicle.slip.iter().any(|s| *s > 0.35) {
            h.text("DRIFT", 28.0, y, 2.6, [1.0, 0.62, 0.12, 0.98]);
        }

        // Status (top right) and controls hint (bottom left).
        h.quad(w - 268.0, 14.0, 252.0, 48.0, panel);
        h.text(&format!("{} {:.0} FPS", info.ground_name, info.fps), w - 250.0, 22.0, 2.0, dim);
        h.text(info.car_name, w - 250.0, 42.0, 2.0, cyan);
        h.quad(18.0, height - 34.0, 590.0, 32.0, panel);
        h.text("WASD DRIVE / SPACE DRIFT", 28.0, height - 28.0, 1.6, dim);
        h.text("1-6 CARS / C CAM / R RESET / G GRIP / H HUD / ESC QUIT", 28.0, height - 14.0, 1.6, dim);
    }

    pub fn render(
        &mut self,
        vehicle: &Vehicle,
        camera: &Camera,
        circuit: &Circuit,
        info: &FrameInfo<'_>,
        elapsed: f32,
    ) -> Result<(), String> {
        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(f) => f,
            wgpu::CurrentSurfaceTexture::Suboptimal(f) => {
                self.surface.configure(&self.device, &self.config);
                f
            }
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => {
                return Ok(())
            }
            wgpu::CurrentSurfaceTexture::Outdated => {
                self.surface.configure(&self.device, &self.config);
                return Ok(());
            }
            wgpu::CurrentSurfaceTexture::Lost => return Err("surface lost".into()),
            wgpu::CurrentSurfaceTexture::Validation => return Err("surface validation error".into()),
        };
        let view = frame.texture.create_view(&wgpu::TextureViewDescriptor::default());
        let msaa_view = self.msaa.create_view(&wgpu::TextureViewDescriptor::default());
        let depth_view = self.depth.create_view(&wgpu::TextureViewDescriptor::default());

        let aspect = self.config.width as f32 / self.config.height as f32;
        let proj = Mat4::perspective_rh(camera.fov.to_radians(), aspect, 0.1, 4000.0);
        let frame_uniform = FrameUniforms {
            view_proj: (proj * camera.view_rotation()).to_cols_array_2d(),
            camera_pos: camera.pos.extend(1.0).to_array(),
            sun_dir: Vec3::new(0.45, 0.78, 0.32).normalize().extend(0.0).to_array(),
            params: [
                elapsed,
                camera.pos.x,
                camera.pos.z,
                if self.srgb_target { 0.0 } else { 1.0 },
            ],
            track: [
                circuit.half_straight,
                circuit.turn_radius,
                circuit.road_half_width,
                circuit.curb_width,
            ],
        };
        self.queue.write_buffer(&self.frame_buf, 0, bytemuck::bytes_of(&frame_uniform));

        let chassis_model = Mat4::from_translation(vehicle.pos) * Mat4::from_quat(vehicle.rot);
        self.write_model(0, chassis_model);
        for i in 0..4 {
            let (wpos, wrot) = vehicle.wheel_transform(i);
            self.write_model(i + 1, Mat4::from_translation(wpos) * Mat4::from_quat(wrot));
        }
        let reverse_lights = vehicle.gear == 0 && vehicle.forward_speed_kmh() < -2.0;
        self.update_lights(vehicle.braking || info.controls.handbrake || reverse_lights);
        self.skids.update(vehicle, info.controls);
        self.queue.write_buffer(&self.skid_vbo, 0, bytemuck::cast_slice(&self.skids.quads));
        self.update_shadow(vehicle);
        self.build_hud(vehicle, info);
        self.hud.upload(&self.queue);

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("main_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &msaa_view,
                    depth_slice: None,
                    resolve_target: Some(&view),
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.012,
                            g: 0.018,
                            b: 0.032,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });

            pass.set_pipeline(&self.ground_pipeline);
            pass.set_bind_group(0, &self.ground_frame_bg, &[]);
            pass.set_vertex_buffer(0, self.quad_vbo.slice(..));
            pass.set_index_buffer(self.quad_ibo.slice(..), wgpu::IndexFormat::Uint16);
            pass.draw_indexed(0..6, 0, 0..1);

            pass.set_pipeline(&self.skid_pipeline);
            pass.set_bind_group(0, &self.decal_frame_bg, &[]);
            pass.set_vertex_buffer(0, self.skid_vbo.slice(..));
            pass.draw(0..(MAX_SKID_QUADS * 6) as u32, 0..1);

            pass.set_pipeline(&self.shadow_pipeline);
            pass.set_bind_group(0, &self.decal_frame_bg, &[]);
            pass.set_vertex_buffer(0, self.shadow_vbo.slice(..));
            pass.draw(0..6, 0..1);

            pass.set_pipeline(&self.car_pipeline);
            for mesh in std::iter::once(&self.loaded.chassis).chain(self.loaded.wheels.iter()) {
                pass.set_bind_group(0, &mesh.model_bind_group, &[]);
                pass.set_vertex_buffer(0, mesh.vertex.slice(..));
                pass.set_index_buffer(mesh.index.slice(..), wgpu::IndexFormat::Uint32);
                for prim in &mesh.primitives {
                    pass.set_bind_group(1, &self.loaded.material_bgs[prim.material], &[]);
                    pass.draw_indexed(
                        prim.first_index..prim.first_index + prim.index_count,
                        0,
                        0..1,
                    );
                }
            }
        }
        {
            let mut hud_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("hud_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &msaa_view,
                    depth_slice: None,
                    resolve_target: Some(&view),
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            self.hud.draw(&mut hud_pass);
        }
        self.queue.submit(Some(encoder.finish()));
        self.queue.present(frame);
        Ok(())
    }

    fn write_model(&self, slot: usize, model: Mat4) {
        let u = ModelUniforms {
            model: model.to_cols_array_2d(),
        };
        self.queue.write_buffer(&self.model_bufs[slot], 0, bytemuck::bytes_of(&u));
    }
}

fn make_color_msaa(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
    width: u32,
    height: u32,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("msaa_color"),
        size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: MSAA_SAMPLES,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
        texture_binding_view_dimension: None,
    })
}

fn make_depth(device: &wgpu::Device, width: u32, height: u32) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("depth_tex"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: MSAA_SAMPLES,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
        texture_binding_view_dimension: None,
    })
}

fn upload_mesh(
    device: &wgpu::Device,
    data: &MeshData,
    model_bind_group: wgpu::BindGroup,
) -> GpuMesh {
    let vertex = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(&format!("{}_vbo", data.name)),
        contents: bytemuck::cast_slice(&data.vertices),
        usage: wgpu::BufferUsages::VERTEX,
    });
    let index = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(&format!("{}_ibo", data.name)),
        contents: bytemuck::cast_slice(&data.indices),
        usage: wgpu::BufferUsages::INDEX,
    });
    GpuMesh {
        vertex,
        index,
        primitives: data.primitives.clone(),
        model_bind_group,
    }
}
