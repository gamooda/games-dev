use crate::engine::Footprint;
use bytemuck::{Pod, Zeroable};
use glam::{Vec2, Vec3};
use std::collections::{HashMap, VecDeque};
use wgpu::util::DeviceExt;

pub(super) const MAP_GRID: u32 = 1024;
pub(super) const STAMP_COUNT: usize = 32;
pub(super) const SNOW_PARTICLE_COUNT: u32 = 1600;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct StampGpu {
    pub(super) position: [f32; 2],
    pub(super) radius: f32,
    pub(super) strength: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct ComputeUniform {
    pub(super) count: u32,
    pub(super) world_size: f32,
    pub(super) decay: f32,
    pub(super) padding: f32,
    pub(super) origin: [f32; 2],
    pub(super) ring: [u32; 2],
    pub(super) shift: [i32; 2],
    pub(super) padding2: [u32; 2],
}


pub(super) struct SnowGpu {
    pub(super) height_buffer: wgpu::Buffer,
    pub(super) stamp_buffer: wgpu::Buffer,
    pub(super) compute_pipeline: wgpu::ComputePipeline,
    pub(super) compute_bind_group: wgpu::BindGroup,
    pub(super) compute_uniform_buffer: wgpu::Buffer,
}

impl SnowGpu {
    pub(super) async fn new(device: &wgpu::Device) -> anyhow::Result<Self> {
        let height_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("GPU Snow Height Map"),
            size: (MAP_GRID * MAP_GRID * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let stamp_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Snow Footprints"),
            size: (STAMP_COUNT * std::mem::size_of::<StampGpu>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let compute_uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Snow Compute Settings"),
            contents: bytemuck::bytes_of(&ComputeUniform {
                count: 0,
                world_size: crate::engine::WORLD_SIZE,
                decay: 0.9996,
                padding: 0.0,
                origin: [-130.0, -130.0],
                ring: [0, 0],
                shift: [0, 0],
                padding2: [0, 0],
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let compute_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Snow Compute Layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let compute_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Snow Compute Bind Group"),
            layout: &compute_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: height_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: stamp_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: compute_uniform_buffer.as_entire_binding(),
                },
            ],
        });
        let compute_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Snow Deformation Compute Shader"),
            source: wgpu::ShaderSource::Wgsl(super::SNOW_COMPUTE.into()),
        });
        super::ensure_shader_compiled(&compute_shader, "Вычислительный шейдер деформации снега").await?;
        let compute_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Snow Compute Pipeline Layout"),
            bind_group_layouts: &[&compute_layout],
            push_constant_ranges: &[],
        });
        let compute_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Snow Deformation Pipeline"),
            layout: Some(&compute_pipeline_layout),
            module: &compute_shader,
            entry_point: "main",
            compilation_options: Default::default(),
            cache: None,
        });
        Ok(Self {
            height_buffer,
            stamp_buffer,
            compute_pipeline,
            compute_bind_group,
            compute_uniform_buffer,
        })
    }
}


pub(super) struct SnowState {
    pub(super) last_footprints: Vec<Footprint>,
    pub(super) particle_cycles: HashMap<(i64, i64), i64>,
    pub(super) impact_queue: VecDeque<StampGpu>,
    pub(super) window_cell: Option<(i64, i64)>,
}

impl SnowState {
    pub(super) fn new() -> Self {
        Self {
            last_footprints: Vec::new(),
            particle_cycles: HashMap::new(),
            impact_queue: VecDeque::with_capacity(256),
            window_cell: None,
        }
    }
}

fn hash21_cpu(x: f32, y: f32) -> f32 {
    let mut q = Vec3::new(x * 0.1031, y * 0.1030, x * 0.0973);
    q = q - q.floor();
    q += Vec3::splat(q.dot(Vec3::new(q.y + 33.33, q.z + 33.33, q.x + 33.33)));
    ((q.x + q.y) * q.z).fract()
}

pub(super) fn snowflake_landing_position(cell_x: i64, cell_z: i64, seed: u32, time: f32) -> [f32; 2] {
    let seed_value = (seed & 0xffff) as f32 * 0.001;
    let x = cell_x as f32;
    let z = cell_z as f32;
    let cell_seed = hash21_cpu(x + seed_value * 0.17, z - seed_value * 0.13);
    let jitter_x = hash21_cpu(x + 17.3 + seed_value, z + 4.1) * 1.25;
    let jitter_z = hash21_cpu(x + 3.7, z + 29.1 + seed_value) * 1.25;
    let wind_x = (time * 0.12 + cell_seed * 9.0).sin() * 0.45;
    let wind_z = (time * 0.09 + cell_seed * 13.0).cos() * 0.32;
    [x * 1.25 + jitter_x + wind_x, z * 1.25 + jitter_z + wind_z]
}

pub(super) fn snowflake_cell_position(cell_x: i64, cell_z: i64, seed: u32, time: f32) -> ([f32; 2], f32, i64) {
    let seed_value = (seed & 0xffff) as f32 * 0.001;
    let x = cell_x as f32;
    let z = cell_z as f32;
    let cell_seed = hash21_cpu(x + seed_value * 0.17, z - seed_value * 0.13);
    let jitter_x = hash21_cpu(x + 17.3 + seed_value, z + 4.1) * 1.25;
    let jitter_z = hash21_cpu(x + 3.7, z + 29.1 + seed_value) * 1.25;
    let speed = 0.025 + cell_seed * 0.014;
    let phase = time * speed + hash21_cpu(x + 71.0, z + 19.0);
    let cycle = phase.floor() as i64;
    let fall = phase.fract();
    let wind_x = (time * 0.12 + cell_seed * 9.0).sin() * 0.45 * fall;
    let wind_z = (time * 0.09 + cell_seed * 13.0).cos() * 0.32 * fall;
    ([x * 1.25 + jitter_x + wind_x, z * 1.25 + jitter_z + wind_z], fall, cycle)
}

impl SnowState {
    pub(super) fn collect_snowfall_impacts(&mut self, time: f32, camera_x: f32, camera_z: f32, seed: u32) {
        let center_x = (camera_x / 1.25).floor() as i64;
        let center_z = (camera_z / 1.25).floor() as i64;
        if self.window_cell != Some((center_x, center_z)) {
            self.window_cell = Some((center_x, center_z));
        }
        for index in 0..SNOW_PARTICLE_COUNT {
            let cell_x = center_x + (index % 40) as i64 - 20;
            let cell_z = center_z + (index / 40) as i64 - 20;
            let key = (cell_x, cell_z);
            let (_, _, cycle) = snowflake_cell_position(cell_x, cell_z, seed, time);
            let previous = self.particle_cycles.insert(key, cycle);
            if previous.map(|value| cycle > value).unwrap_or(false) {
                if self.impact_queue.len() < 512 {
                    self.impact_queue.push_back(StampGpu {
                        position: snowflake_landing_position(cell_x, cell_z, seed, time),
                        radius: 0.135,
                        strength: -0.025,
                    });
                }
            }
        }
        if self.particle_cycles.len() > 1600 {
            self.particle_cycles.retain(|key, _| {
                (key.0 - center_x).abs() < 30 && (key.1 - center_z).abs() < 30
            });
        }
    }
}

pub(super) fn newly_added_footprints(previous: &[Footprint], current: &[Footprint]) -> Vec<Footprint> {
    let overlap_limit = previous.len().min(current.len());
    let overlap = (0..=overlap_limit)
        .rev()
        .find(|count| previous[previous.len() - *count..] == current[..*count])
        .unwrap_or(0);
    current[overlap..].to_vec()
}

pub(super) fn to_gpu_stamp(stamp: Footprint) -> StampGpu {
    StampGpu {
        position: [stamp.position.x, stamp.position.y],
        radius: stamp.radius,
        strength: stamp.strength,
    }
}

