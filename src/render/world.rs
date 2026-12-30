use bytemuck::{Pod, Zeroable};
use glam::Vec3;

pub(super) const GRID: u32 = 384;
pub(super) const TERRAIN_RENDER_SIZE: f32 = 220.0;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct MeshVertex {
    pub(super) position: [f32; 3],
    pub(super) normal: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct Instance {
    pub(super) position: [f32; 3],
    pub(super) scale: [f32; 3],
    pub(super) color: [f32; 4],
}

pub(super) fn build_terrain_vertices() -> Vec<[f32; 2]> {
    let mut vertices = Vec::with_capacity((GRID * GRID) as usize);
    for z in 0..GRID {
        for x in 0..GRID {
            let px = x as f32 / (GRID - 1) as f32 * TERRAIN_RENDER_SIZE - TERRAIN_RENDER_SIZE * 0.5;
            let pz = z as f32 / (GRID - 1) as f32 * TERRAIN_RENDER_SIZE - TERRAIN_RENDER_SIZE * 0.5;
            vertices.push([px, pz]);
        }
    }
    vertices
}

pub(super) fn build_terrain_indices() -> Vec<u32> {
    let mut indices = Vec::with_capacity(((GRID - 1) * (GRID - 1) * 6) as usize);
    for z in 0..GRID - 1 {
        for x in 0..GRID - 1 {
            let a = z * GRID + x;
            let b = a + 1;
            let c = a + GRID;
            let d = c + 1;
            indices.extend_from_slice(&[a, c, b, b, c, d]);
        }
    }
    indices
}

pub(super) fn build_cube() -> Vec<MeshVertex> {
    let faces = [
        (Vec3::Z, [Vec3::new(-0.5, -0.5, 0.5), Vec3::new(0.5, -0.5, 0.5), Vec3::new(0.5, 0.5, 0.5), Vec3::new(-0.5, 0.5, 0.5)]),
        (-Vec3::Z, [Vec3::new(0.5, -0.5, -0.5), Vec3::new(-0.5, -0.5, -0.5), Vec3::new(-0.5, 0.5, -0.5), Vec3::new(0.5, 0.5, -0.5)]),
        (Vec3::X, [Vec3::new(0.5, -0.5, 0.5), Vec3::new(0.5, -0.5, -0.5), Vec3::new(0.5, 0.5, -0.5), Vec3::new(0.5, 0.5, 0.5)]),
        (-Vec3::X, [Vec3::new(-0.5, -0.5, -0.5), Vec3::new(-0.5, -0.5, 0.5), Vec3::new(-0.5, 0.5, 0.5), Vec3::new(-0.5, 0.5, -0.5)]),
        (Vec3::Y, [Vec3::new(-0.5, 0.5, 0.5), Vec3::new(0.5, 0.5, 0.5), Vec3::new(0.5, 0.5, -0.5), Vec3::new(-0.5, 0.5, -0.5)]),
        (-Vec3::Y, [Vec3::new(-0.5, -0.5, -0.5), Vec3::new(0.5, -0.5, -0.5), Vec3::new(0.5, -0.5, 0.5), Vec3::new(-0.5, -0.5, 0.5)]),
    ];
    let mut vertices = Vec::with_capacity(36);
    for (normal, points) in faces {
        for index in [0usize, 1, 2, 0, 2, 3] {
            let p = points[index];
            vertices.push(MeshVertex {
                position: p.to_array(),
                normal: normal.to_array(),
            });
        }
    }
    vertices
}

pub(super) fn build_pine() -> Vec<MeshVertex> {
    let mut vertices = Vec::new();
    let sides = 16;
    for (base, tip, radius) in [
        (0.0f32, 0.52f32, 0.49f32),
        (0.18, 0.70, 0.42),
        (0.38, 0.87, 0.34),
        (0.60, 1.0, 0.25),
    ] {
        for side in 0..sides {
            let a0 = side as f32 / sides as f32 * std::f32::consts::TAU;
            let a1 = (side + 1) as f32 / sides as f32 * std::f32::consts::TAU;
            let p0 = Vec3::new(a0.cos() * radius, base, a0.sin() * radius);
            let p1 = Vec3::new(a1.cos() * radius, base, a1.sin() * radius);
            let top = Vec3::new(0.0, tip, 0.0);
            let normal = (p1 - p0).cross(top - p0).normalize_or_zero();
            for point in [p0, p1, top] {
                vertices.push(MeshVertex {
                    position: point.to_array(),
                    normal: normal.to_array(),
                });
            }
        }
    }
    for layer in 0..6 {
        let y = 0.10 + layer as f32 * 0.145;
        let radius = 0.47 * (1.0 - y * 0.78);
        for side in 0..16 {
            let angle = side as f32 / 16.0 * std::f32::consts::TAU;
            let radial = Vec3::new(angle.cos(), 0.0, angle.sin());
            let tangent = Vec3::new(-angle.sin(), 0.0, angle.cos());
            let root = radial * (radius * 0.18) + Vec3::Y * y;
            let outer = radial * (radius * 1.04) + Vec3::Y * (y - 0.035);
            let tip = radial * (radius * 1.38) + Vec3::Y * (y + 0.075);
            let wing = tangent * (radius * 0.24);
            for (a, b, c) in [
                (root, outer + wing, tip),
                (root, tip, outer - wing),
            ] {
                let normal = (b - a).cross(c - a).normalize_or_zero();
                for point in [a, b, c] {
                    vertices.push(MeshVertex {
                        position: point.to_array(),
                        normal: normal.to_array(),
                    });
                }
            }
        }
    }
    vertices
}

pub(super) fn build_instances() -> (Vec<Instance>, u32, u32) {
    (
        vec![Instance {
            position: [0.0, -1000.0, 0.0],
            scale: [0.0, 0.0, 0.0],
            color: [0.0, 0.0, 0.0, 0.0],
        }],
        1,
        0,
    )
}

