//! Minimal wgpu 31 (Vulkan) renderer: procedural ground + PBR-lite glTF car meshes.

use crate::asset::{MaterialUniform, MeshData, SceneAsset, Vertex};
use crate::vehicle::{Camera, Vehicle};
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
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct ModelUniforms {
    model: [[f32; 4]; 4],
}

const CAR_SHADER: &str = r#"
struct Frame {
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    sun_dir: vec4<f32>,
    params: vec4<f32>,
};
struct Model { model: mat4x4<f32> };
struct Mat {
    base_color: vec4<f32>,
    emissive: vec4<f32>,
    params: vec4<f32>, // metallic, roughness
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

    let sun = vec3<f32>(2.4, 2.25, 2.0);
    let sky = mix(vec3<f32>(0.035, 0.05, 0.085), vec3<f32>(0.28, 0.36, 0.50), n.y * 0.5 + 0.5);
    var color = (diffuse + spec) * sun * ndl
        + albedo * (1.0 - metallic * 0.65) * sky * 0.45
        + f0 * sky * 0.30 * (1.0 - roughness)
        + mat.emissive.rgb;

    color = color / (color + vec3<f32>(1.0));
    if (frame.params.w > 0.5) {
        color = pow(color, vec3<f32>(1.0 / 2.2));
    }
    return vec4<f32>(color, 1.0);
}
"#;

const GROUND_SHADER: &str = r#"
struct Frame {
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    sun_dir: vec4<f32>,
    params: vec4<f32>,
};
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

@fragment
fn fs_main(in: VSOut) -> @location(0) vec4<f32> {
    let p = in.world_pos.xz;
    let grid_uv = p * 0.25; // 4 m cells
    let g = abs(fract(grid_uv) - 0.5) / max(fwidth(grid_uv), vec2<f32>(0.0001));
    let line = 1.0 - min(min(g.x, g.y), 1.0);
    let checker = (floor(p.x * 0.125) + floor(p.y * 0.125)) % 2.0;
    let base = mix(vec3<f32>(0.007, 0.010, 0.015), vec3<f32>(0.014, 0.018, 0.026), checker);
    let ndl = max(normalize(frame.sun_dir.xyz).y, 0.0);
    var color = base * (0.45 + 0.90 * ndl) + vec3<f32>(0.025, 0.09, 0.20) * line * 0.45;
    let dist = length(p - frame.camera_pos.xz);
    let fog = clamp((dist - 45.0) / 280.0, 0.0, 1.0);
    color = mix(color, vec3<f32>(0.006, 0.009, 0.016), fog);
    color = color / (color + vec3<f32>(1.0));
    if (frame.params.w > 0.5) {
        color = pow(color, vec3<f32>(1.0 / 2.2));
    }
    return vec4<f32>(color, 1.0);
}
"#;

struct GpuMesh {
    vertex: wgpu::Buffer,
    index: wgpu::Buffer,
    primitives: Vec<crate::asset::PrimitiveRange>,
    model_bind_group: wgpu::BindGroup,
}

pub struct Renderer {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    depth: wgpu::Texture,
    srgb_target: bool,
    car_pipeline: wgpu::RenderPipeline,
    ground_pipeline: wgpu::RenderPipeline,
    frame_buf: wgpu::Buffer,
    ground_frame_bg: wgpu::BindGroup,
    material_bgs: Vec<wgpu::BindGroup>,
    chassis: GpuMesh,
    wheels: [GpuMesh; 4],
    model_bufs: [wgpu::Buffer; 5],
    quad_vbo: wgpu::Buffer,
    quad_ibo: wgpu::Buffer,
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
        println!("Surface: {:?}, sRGB={}", config.format, srgb.is_some());
        surface.configure(&device, &config);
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
        let ground_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ground_layout"),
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

        let ground_frame_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ground_frame_bg"),
            layout: &ground_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: frame_buf.as_entire_binding(),
            }],
        });

        let material_bgs = asset
            .materials
            .iter()
            .map(|m| {
                let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("material_uniform"),
                    contents: bytemuck::bytes_of(&MaterialUniform::from(m)),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("material_bg"),
                    layout: &material_layout,
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: buf.as_entire_binding(),
                    }],
                })
            })
            .collect();

        let car_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("car_wgsl"),
            source: wgpu::ShaderSource::Wgsl(CAR_SHADER.into()),
        });
        let ground_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ground_wgsl"),
            source: wgpu::ShaderSource::Wgsl(GROUND_SHADER.into()),
        });

        let car_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("car_pipeline_layout"),
            bind_group_layouts: &[Some(&object_layout), Some(&material_layout)],
            immediate_size: 0,
        });
        let ground_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ground_pipeline_layout"),
            bind_group_layouts: &[Some(&ground_layout)],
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
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let ground_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("ground_pipeline"),
            layout: Some(&ground_pipeline_layout),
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
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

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

        let mut model_bufs = Vec::with_capacity(5);
        for _ in 0..5 {
            model_bufs.push(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("model_uniform"),
                size: size_of::<ModelUniforms>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        let make_bg = |buf: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("object_bg"),
                layout: &object_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: frame_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: buf.as_entire_binding(),
                    },
                ],
            })
        };
        let chassis = upload_mesh(&device, &asset.chassis, make_bg(&model_bufs[0]));
        let wheel_meshes =
            std::array::from_fn(|i| upload_mesh(&device, &asset.wheels[i], make_bg(&model_bufs[i + 1])));

        Ok(Self {
            surface,
            device,
            queue,
            config,
            depth,
            srgb_target: srgb.is_some(),
            car_pipeline,
            ground_pipeline,
            frame_buf,
            ground_frame_bg,
            material_bgs,
            chassis,
            wheels: wheel_meshes,
            model_bufs: model_bufs.try_into().ok().unwrap(),
            quad_vbo,
            quad_ibo,
        })
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(&self.device, &self.config);
        self.depth = make_depth(&self.device, width, height);
    }

    pub fn render(&mut self, vehicle: &Vehicle, camera: &Camera, elapsed: f32) -> Result<(), String> {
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
        let depth_view = self.depth.create_view(&wgpu::TextureViewDescriptor::default());

        let aspect = self.config.width as f32 / self.config.height as f32;
        let proj = Mat4::perspective_rh(62.0_f32.to_radians(), aspect, 0.1, 4000.0);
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
        };
        self.queue.write_buffer(&self.frame_buf, 0, bytemuck::bytes_of(&frame_uniform));

        let chassis_model = Mat4::from_translation(vehicle.pos) * Mat4::from_quat(vehicle.rot);
        self.write_model(0, chassis_model);
        for i in 0..4 {
            let (wpos, wrot) = vehicle.wheel_transform(i);
            self.write_model(i + 1, Mat4::from_translation(wpos) * Mat4::from_quat(wrot));
        }

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("main_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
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

            pass.set_pipeline(&self.car_pipeline);
            for mesh in std::iter::once(&self.chassis).chain(self.wheels.iter()) {
                pass.set_bind_group(0, &mesh.model_bind_group, &[]);
                pass.set_vertex_buffer(0, mesh.vertex.slice(..));
                pass.set_index_buffer(mesh.index.slice(..), wgpu::IndexFormat::Uint32);
                for prim in &mesh.primitives {
                    pass.set_bind_group(1, &self.material_bgs[prim.material], &[]);
                    pass.draw_indexed(
                        prim.first_index..prim.first_index + prim.index_count,
                        0,
                        0..1,
                    );
                }
            }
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

fn make_depth(device: &wgpu::Device, width: u32, height: u32) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("depth_tex"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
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
