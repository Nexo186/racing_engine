//! glTF-Binary loader that splits the exported ZENITH R into CHASSIS + 4 WHEEL_* nodes.

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use std::path::Path;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable, Debug)]
pub struct Vertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
}

#[derive(Clone, Debug)]
pub struct Material {
    pub name: String,
    pub base_color: [f32; 4],
    pub emissive: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    /// KHR_materials_clearcoat clearcoatFactor (0 when absent).
    pub clearcoat: f32,
    /// KHR_materials_clearcoat clearcoatRoughnessFactor.
    pub clearcoat_roughness: f32,
}

#[derive(Clone, Debug)]
pub struct PrimitiveRange {
    pub first_index: u32,
    pub index_count: u32,
    pub material: usize,
}

#[derive(Clone, Debug)]
pub struct MeshData {
    pub name: String,
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
    pub primitives: Vec<PrimitiveRange>,
    /// Node translation in glTF Y-up space. For wheels this is the axle center.
    pub anchor: Vec3,
    /// Wheel radius derived from the lowest local vertex (-min_y); 0 for chassis.
    pub radius: f32,
}

#[derive(Debug)]
pub struct SceneAsset {
    pub materials: Vec<Material>,
    pub chassis: MeshData,
    /// Indexed by `Wheel` enum: FL, FR, RL, RR.
    pub wheels: [MeshData; 4],
}

fn read_vec3(accessor: &gltf::Accessor<'_>, buffers: &[gltf::buffer::Data]) -> Vec<[f32; 3]> {
    use gltf::accessor::{DataType, Dimensions};
    assert_eq!(accessor.dimensions(), Dimensions::Vec3);
    assert_eq!(accessor.data_type(), DataType::F32);
    let view = accessor.view().expect("sparse accessors are not supported");
    let buf: &[u8] = &buffers[view.buffer().index()];
    let base = view.offset() + accessor.offset();
    let stride = view.stride().unwrap_or(12);
    (0..accessor.count())
        .map(|i| {
            let o = base + i * stride;
            [
                f32::from_le_bytes(buf[o..o + 4].try_into().unwrap()),
                f32::from_le_bytes(buf[o + 4..o + 8].try_into().unwrap()),
                f32::from_le_bytes(buf[o + 8..o + 12].try_into().unwrap()),
            ]
        })
        .collect()
}

fn read_vec2(accessor: &gltf::Accessor<'_>, buffers: &[gltf::buffer::Data]) -> Vec<[f32; 2]> {
    use gltf::accessor::{DataType, Dimensions};
    assert_eq!(accessor.dimensions(), Dimensions::Vec2);
    assert_eq!(accessor.data_type(), DataType::F32);
    let view = accessor.view().expect("sparse accessors are not supported");
    let buf: &[u8] = &buffers[view.buffer().index()];
    let base = view.offset() + accessor.offset();
    let stride = view.stride().unwrap_or(8);
    (0..accessor.count())
        .map(|i| {
            let o = base + i * stride;
            [
                f32::from_le_bytes(buf[o..o + 4].try_into().unwrap()),
                f32::from_le_bytes(buf[o + 4..o + 8].try_into().unwrap()),
            ]
        })
        .collect()
}

fn read_indices(accessor: &gltf::Accessor<'_>, buffers: &[gltf::buffer::Data]) -> Vec<u32> {
    use gltf::accessor::{DataType, Dimensions};
    assert_eq!(accessor.dimensions(), Dimensions::Scalar);
    let view = accessor.view().expect("sparse accessors are not supported");
    let buf: &[u8] = &buffers[view.buffer().index()];
    let base = view.offset() + accessor.offset();
    let (csize, read): (usize, fn(&[u8]) -> u32) = match accessor.data_type() {
        DataType::U8 => (1, |b| b[0] as u32),
        DataType::U16 => (2, |b| u16::from_le_bytes([b[0], b[1]]) as u32),
        DataType::U32 => (4, |b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])),
        other => panic!("unsupported index component type: {other:?}"),
    };
    let stride = view.stride().unwrap_or(csize);
    (0..accessor.count())
        .map(|i| {
            let o = base + i * stride;
            read(&buf[o..o + csize])
        })
        .collect()
}

fn clearcoat_factors(mat: &gltf::Material<'_>) -> (f32, f32) {
    let Some(ext) = mat.extension_value("KHR_materials_clearcoat") else {
        return (0.0, 0.0);
    };
    let factor = ext
        .get("clearcoatFactor")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0) as f32;
    let roughness = ext
        .get("clearcoatRoughnessFactor")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0) as f32;
    (factor.clamp(0.0, 1.0), roughness.clamp(0.0, 1.0))
}

fn convert_material(mat: &gltf::Material<'_>) -> Material {
    let pbr = mat.pbr_metallic_roughness();
    let base_color = pbr.base_color_factor();
    let emissive_rgb = mat.emissive_factor();
    let strength = mat.emissive_strength().unwrap_or(1.0);
    let (clearcoat, clearcoat_roughness) = clearcoat_factors(mat);
    Material {
        name: mat.name().unwrap_or("UNNAMED").to_string(),
        base_color,
        emissive: [
            emissive_rgb[0] * strength,
            emissive_rgb[1] * strength,
            emissive_rgb[2] * strength,
            1.0,
        ],
        metallic: pbr.metallic_factor(),
        roughness: pbr.roughness_factor(),
        clearcoat,
        clearcoat_roughness,
    }
}

fn read_node(node: &gltf::Node<'_>, buffers: &[gltf::buffer::Data], materials: &[Material]) -> MeshData {
    use gltf::mesh::Semantic;
    let (translation, _, _) = node.transform().decomposed();
    let anchor = Vec3::from(translation);
    let mesh = node.mesh().expect("expected a mesh node");
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let mut primitives = Vec::new();

    for prim in mesh.primitives() {
        let pos_acc = prim
            .get(&Semantic::Positions)
            .expect("primitive missing POSITION");
        let positions = read_vec3(&pos_acc, buffers);
        let normals = prim
            .get(&Semantic::Normals)
            .map(|a| read_vec3(&a, buffers))
            .unwrap_or_else(|| vec![[0.0, 1.0, 0.0]; positions.len()]);
        let uvs = prim
            .get(&Semantic::TexCoords(0))
            .map(|a| read_vec2(&a, buffers))
            .unwrap_or_else(|| vec![[0.0, 0.0]; positions.len()]);

        let first_index = indices.len() as u32;
        let vertex_base = vertices.len() as u32;
        for i in 0..positions.len() {
            vertices.push(Vertex {
                position: positions[i],
                normal: normals[i],
                uv: uvs[i],
            });
        }
        if let Some(idx_acc) = prim.indices() {
            for idx in read_indices(&idx_acc, buffers) {
                indices.push(vertex_base + idx);
            }
        } else {
            for i in 0..positions.len() as u32 {
                indices.push(vertex_base + i);
            }
        }
        let mat_idx = prim.material().index().unwrap_or(0);
        primitives.push(PrimitiveRange {
            first_index,
            index_count: (indices.len() as u32) - first_index,
            material: mat_idx.min(materials.len().saturating_sub(1)),
        });
    }

    let min_y = vertices
        .iter()
        .map(|v| v.position[1])
        .fold(f32::INFINITY, f32::min);
    let radius = if node.name().unwrap_or("").starts_with("WHEEL_") {
        (-min_y).max(0.1)
    } else {
        0.0
    };

    MeshData {
        name: node.name().unwrap_or("UNNAMED").to_string(),
        vertices,
        indices,
        primitives,
        anchor,
        radius,
    }
}

pub fn load(path: impl AsRef<Path>) -> Result<SceneAsset, String> {
    let (doc, buffers, _) = gltf::import(&path).map_err(|e| format!("gltf import failed: {e}"))?;
    let materials: Vec<Material> = doc.materials().map(|m| convert_material(&m)).collect();
    let nodes: Vec<MeshData> = doc
        .nodes()
        .filter(|n| n.mesh().is_some())
        .map(|n| read_node(&n, &buffers, &materials))
        .collect();

    let take = |name: &str| -> Result<MeshData, String> {
        nodes
            .iter()
            .find(|n| n.name == name)
            .cloned()
            .ok_or_else(|| format!("missing node '{name}' in glb"))
    };

    let chassis = take("CHASSIS")?;
    let wheels = [
        take("WHEEL_FL")?,
        take("WHEEL_FR")?,
        take("WHEEL_RL")?,
        take("WHEEL_RR")?,
    ];

    println!(
        "Loaded {}: {} materials, chassis {} verts / {} prims",
        path.as_ref().display(),
        materials.len(),
        chassis.vertices.len(),
        chassis.primitives.len()
    );
    for w in &wheels {
        println!(
            "  {} anchor=({:.3}, {:.3}, {:.3}) radius={:.3}m {} verts / {} prims",
            w.name,
            w.anchor.x,
            w.anchor.y,
            w.anchor.z,
            w.radius,
            w.vertices.len(),
            w.primitives.len()
        );
    }

    Ok(SceneAsset {
        materials,
        chassis,
        wheels,
    })
}

/// Uniform buffer payload matching `struct Mat` in the WGSL shader.
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub struct MaterialUniform {
    pub base_color: [f32; 4],
    pub emissive: [f32; 4],
    pub params: [f32; 4], // metallic, roughness, clearcoat, clearcoat_roughness
}

impl MaterialUniform {
    pub fn from(m: &Material) -> Self {
        Self {
            base_color: m.base_color,
            emissive: m.emissive,
            params: [m.metallic, m.roughness, m.clearcoat, m.clearcoat_roughness],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn procedural_paint_materials_export_clearcoat() {
        for id in ["muscle", "sedan", "bosozoku", "formula", "hypercar"] {
            let path = format!("{}/vehicles/{id}/car.glb", env!("CARGO_MANIFEST_DIR"));
            let scene = load(&path).unwrap_or_else(|e| panic!("{id}: {e}"));
            let paint = scene
                .materials
                .iter()
                .find(|m| m.name.contains("Paint"))
                .unwrap_or_else(|| panic!("{id}: paint material missing"));
            assert!(
                paint.clearcoat > 0.8,
                "{id} paint clearcoat = {}",
                paint.clearcoat
            );
            assert!(
                paint.clearcoat_roughness < 0.12,
                "{id} clearcoat roughness = {}",
                paint.clearcoat_roughness
            );
            let uniform = MaterialUniform::from(paint);
            assert_eq!(uniform.params[2], paint.clearcoat);
            assert_eq!(uniform.params[3], paint.clearcoat_roughness);
        }
    }
}
