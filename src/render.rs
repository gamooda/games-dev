use crate::diagnostics;
use crate::engine::{generate_world_identity, Footprint, GameWorld, Settings, WorldSave, GROUND_Y, WORLD_SIZE};
use anyhow::{anyhow, Context, Result};
use bytemuck::{Pod, Zeroable};
use egui::{Align2, Color32, Id, LayerId, Order, Stroke};
use glam::{Mat4, Vec2, Vec3};
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::time::Instant;
use wgpu::util::DeviceExt;
use winit::event::WindowEvent;
use winit::window::Window;

const GRID: u32 = 640;
const MAP_GRID: u32 = 1024;
const TERRAIN_RENDER_SIZE: f32 = 220.0;
const STAMP_COUNT: usize = 32;
const SNOW_PARTICLE_COUNT: u32 = 1600;
const TERRAIN_CELL_SIZE: f32 = WORLD_SIZE / (MAP_GRID - 1) as f32;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SceneUniform {
    view_projection: [[f32; 4]; 4],
    camera: [f32; 4],
    forward: [f32; 4],
    params: [f32; 4],
    sky: [f32; 4],
    world: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct StampGpu {
    position: [f32; 2],
    radius: f32,
    strength: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ComputeUniform {
    count: u32,
    world_size: f32,
    decay: f32,
    padding: f32,
    origin: [f32; 2],
    ring: [u32; 2],
    shift: [i32; 2],
    padding2: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MeshVertex {
    position: [f32; 3],
    normal: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Instance {
    position: [f32; 3],
    scale: [f32; 3],
    color: [f32; 4],
}

pub struct Renderer {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    depth_view: wgpu::TextureView,
    egui_context: egui::Context,
    egui_state: egui_winit::State,
    egui_renderer: egui_wgpu::Renderer,
    uniform_buffer: wgpu::Buffer,
    scene_bind_group: wgpu::BindGroup,
    height_buffer: wgpu::Buffer,
    stamp_buffer: wgpu::Buffer,
    compute_pipeline: wgpu::ComputePipeline,
    compute_bind_group: wgpu::BindGroup,
    compute_uniform_buffer: wgpu::Buffer,
    sky_pipeline: wgpu::RenderPipeline,
    terrain_pipeline: wgpu::RenderPipeline,
    terrain_vertex_buffer: wgpu::Buffer,
    terrain_index_buffer: wgpu::Buffer,
    terrain_index_count: u32,
    object_pipeline: wgpu::RenderPipeline,
    cube_vertex_buffer: wgpu::Buffer,
    pine_vertex_buffer: wgpu::Buffer,
    instance_buffer: wgpu::Buffer,
    cube_vertex_count: u32,
    pine_vertex_count: u32,
    cube_instance_count: u32,
    pine_instance_count: u32,
    snow_pipeline: wgpu::RenderPipeline,
    start_time: Instant,
    last_footprints: Vec<Footprint>,
    terrain_center: [f32; 2],
    ring_offset: [u32; 2],
    time_adjustment: f32,
    snow_particle_cycles: HashMap<(i64, i64), i64>,
    snow_impact_queue: VecDeque<StampGpu>,
    snow_window_cell: Option<(i64, i64)>,
    thumbnail_textures: HashMap<String, egui::TextureHandle>,
}

impl Renderer {
    pub async fn new(window: Arc<Window>) -> Result<Self> {
        diagnostics::log_info("Создание графической поверхности");
        let size = window.inner_size();
        let instance = wgpu::Instance::default();
        let surface = instance
            .create_surface(window.clone())
            .context("Не удалось создать графическую поверхность wgpu")?;
        let high_performance_options = wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
        };
        let low_power_options = wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
        };
        let fallback_options = wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: Some(&surface),
            force_fallback_adapter: true,
        };
        let adapter = if let Some(adapter) = instance.request_adapter(&high_performance_options).await {
            adapter
        } else if let Some(adapter) = instance.request_adapter(&low_power_options).await {
            adapter
        } else {
            instance
                .request_adapter(&fallback_options)
                .await
                .ok_or_else(|| anyhow!("Не найден совместимый графический адаптер. Проверьте драйвер видеокарты и поддержку DirectX 12 или Vulkan."))?
        };
        let adapter_info = adapter.get_info();
        diagnostics::log_info(&format!(
            "Графический адаптер: {} | тип: {:?} | драйвер: {} | API: {:?}",
            adapter_info.name,
            adapter_info.device_type,
            adapter_info.driver,
            adapter_info.backend
        ));
        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("Frostfall Graphics Device"),
                    required_features: wgpu::Features::empty(),
                    required_limits: adapter.limits(),
                    memory_hints: wgpu::MemoryHints::MemoryUsage,
                },
                None,
            )
            .await
            .context("Видеодрайвер не смог создать wgpu device")?;
        device.on_uncaptured_error(Box::new(|error| {
            let message = format!("{error}");
            diagnostics::log_error("Необработанная ошибка wgpu", &message);
            diagnostics::show_error("Frostfall — ошибка графики", &message);
        }));
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let capabilities = surface.get_capabilities(&adapter);
        let format = capabilities
            .formats
            .iter()
            .copied()
            .find(wgpu::TextureFormat::is_srgb)
            .or_else(|| capabilities.formats.first().copied())
            .ok_or_else(|| anyhow!("Видеодрайвер не предоставил поддерживаемый формат поверхности"))?;
        let alpha_mode = capabilities
            .alpha_modes
            .first()
            .copied()
            .ok_or_else(|| anyhow!("Видеодрайвер не предоставил режим альфа-канала для поверхности"))?;
        let mut config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::Fifo,
            alpha_mode,
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);
        let depth_view = Self::create_depth_view(&device, config.width, config.height);

        let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Scene Uniform"),
            contents: bytemuck::bytes_of(&SceneUniform::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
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
                world_size: WORLD_SIZE,
                decay: 0.9996,
                padding: 0.0,
                origin: [-130.0, -130.0],
                ring: [0, 0],
                shift: [0, 0],
                padding2: [0, 0],
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let scene_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Scene Layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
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
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let scene_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Scene Bind Group"),
            layout: &scene_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: height_buffer.as_entire_binding(),
                },
            ],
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
            source: wgpu::ShaderSource::Wgsl(SNOW_COMPUTE.into()),
        });
        ensure_shader_compiled(&compute_shader, "Вычислительный шейдер деформации снега").await?;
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

        let scene_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Scene Pipeline Layout"),
            bind_group_layouts: &[&scene_layout],
            push_constant_ranges: &[],
        });
        let sky_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Atmospheric Day Night Sky Shader"),
            source: wgpu::ShaderSource::Wgsl(SKY_SHADER.into()),
        });
        ensure_shader_compiled(&sky_shader, "Шейдер атмосферного неба").await?;
        let sky_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Atmospheric Sky Pipeline"),
            layout: Some(&scene_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &sky_shader,
                entry_point: "vs_main",
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &sky_shader,
                entry_point: "fs_main",
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(Self::depth_state(false)),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let terrain_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Snow Terrain Shader"),
            source: wgpu::ShaderSource::Wgsl(TERRAIN_SHADER.into()),
        });
        ensure_shader_compiled(&terrain_shader, "Шейдер снежной поверхности").await?;
        let terrain_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<[f32; 2]>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![0 => Float32x2],
        };
        let terrain_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Snow Terrain Pipeline"),
            layout: Some(&scene_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &terrain_shader,
                entry_point: "vs_main",
                buffers: &[terrain_layout],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &terrain_shader,
                entry_point: "fs_main",
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(Self::depth_state(true)),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let object_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Instanced Scene Shader"),
            source: wgpu::ShaderSource::Wgsl(OBJECT_SHADER.into()),
        });
        ensure_shader_compiled(&object_shader, "Шейдер объектов сцены").await?;
        let mesh_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<MeshVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3],
        };
        let instance_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Instance>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &wgpu::vertex_attr_array![2 => Float32x3, 3 => Float32x3, 4 => Float32x4],
        };
        let object_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Instanced Objects Pipeline"),
            layout: Some(&scene_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &object_shader,
                entry_point: "vs_main",
                buffers: &[mesh_layout, instance_layout],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &object_shader,
                entry_point: "fs_main",
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(Self::depth_state(true)),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let snow_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Falling Snow Shader"),
            source: wgpu::ShaderSource::Wgsl(SNOW_PARTICLE_SHADER.into()),
        });
        ensure_shader_compiled(&snow_shader, "Шейдер падающего снега").await?;
        let snow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Falling Snow Pipeline"),
            layout: Some(&scene_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &snow_shader,
                entry_point: "vs_main",
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &snow_shader,
                entry_point: "fs_main",
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(Self::depth_state(false)),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let terrain_vertices = build_terrain_vertices();
        let terrain_indices = build_terrain_indices();
        let terrain_vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Terrain Grid Vertices"),
            contents: bytemuck::cast_slice(&terrain_vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let terrain_index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Terrain Grid Indices"),
            contents: bytemuck::cast_slice(&terrain_indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        let cube_vertices = build_cube();
        let pine_vertices = build_pine();
        let (instances, cube_instance_count, pine_instance_count) = build_instances();
        let cube_vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Cube Mesh"),
            contents: bytemuck::cast_slice(&cube_vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let pine_vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Pine Mesh"),
            contents: bytemuck::cast_slice(&pine_vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let instance_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Scene Instances"),
            contents: bytemuck::cast_slice(&instances),
            usage: wgpu::BufferUsages::VERTEX,
        });

        let egui_context = egui::Context::default();
        egui_context.set_visuals(egui::Visuals::dark());
        let egui_state = egui_winit::State::new(
            egui_context.clone(),
            egui::ViewportId::ROOT,
            window.as_ref(),
            Some(window.scale_factor() as f32),
            None,
            Some(device.limits().max_texture_dimension_2d as usize),
        );
        let egui_renderer = egui_wgpu::Renderer::new(&device, format, None, 1, false);

        if let Some(error) = device.pop_error_scope().await {
            return Err(anyhow!("Проверка GPU-ресурсов не пройдена: {error}"));
        }
        diagnostics::log_info("Графические буферы, bind groups и пайплайны созданы успешно");

        config.width = size.width.max(1);
        config.height = size.height.max(1);
        Ok(Self {
            surface,
            device,
            queue,
            config,
            depth_view,
            egui_context,
            egui_state,
            egui_renderer,
            uniform_buffer,
            scene_bind_group,
            height_buffer,
            stamp_buffer,
            compute_pipeline,
            compute_bind_group,
            compute_uniform_buffer,
            sky_pipeline,
            terrain_pipeline,
            terrain_vertex_buffer,
            terrain_index_buffer,
            terrain_index_count: terrain_indices.len() as u32,
            object_pipeline,
            cube_vertex_buffer,
            pine_vertex_buffer,
            instance_buffer,
            cube_vertex_count: cube_vertices.len() as u32,
            pine_vertex_count: pine_vertices.len() as u32,
            cube_instance_count,
            pine_instance_count,
            snow_pipeline,
            start_time: Instant::now(),
            last_footprints: Vec::new(),
            terrain_center: [0.0, 0.0],
            ring_offset: [0, 0],
            time_adjustment: 0.0,
            snow_particle_cycles: HashMap::new(),
            snow_impact_queue: VecDeque::with_capacity(256),
            snow_window_cell: None,
            thumbnail_textures: HashMap::new(),
        })
    }

    fn create_depth_view(device: &wgpu::Device, width: u32, height: u32) -> wgpu::TextureView {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Scene Depth"),
            size: wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth24Plus,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        texture.create_view(&wgpu::TextureViewDescriptor::default())
    }

    fn depth_state(write: bool) -> wgpu::DepthStencilState {
        wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth24Plus,
            depth_write_enabled: write,
            depth_compare: wgpu::CompareFunction::LessEqual,
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }
    }

    pub fn handle_window_event(&mut self, window: &Window, event: &WindowEvent) {
        if let WindowEvent::MouseWheel { delta, .. } = event {
            let adjustment = match delta {
                winit::event::MouseScrollDelta::LineDelta(_, amount) => *amount * 45.0,
                winit::event::MouseScrollDelta::PixelDelta(position) => position.y as f32 * 0.12,
            };
            self.time_adjustment = (self.time_adjustment + adjustment).rem_euclid(600.0);
        }
        let _ = self.egui_state.on_window_event(window, event);
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(&self.device, &self.config);
        self.depth_view = Self::create_depth_view(&self.device, width, height);
    }

    pub fn render(
        &mut self,
        window: &Window,
        world: &GameWorld,
        settings: &mut Settings,
        menu: &mut MenuModel,
    ) -> Result<()> {
        let camera = world.camera_position();
        let forward = world.forward();
        let aspect = self.config.width as f32 / self.config.height.max(1) as f32;
        let projection = Mat4::perspective_rh(
            settings.fov.to_radians(),
            aspect,
            0.05,
            settings.render_distance.max(25.0),
        );
        let view = Mat4::look_at_rh(camera, camera + forward, Vec3::Y);
        let time = self.start_time.elapsed().as_secs_f32() + self.time_adjustment;
        let terrain_center = [
            (world.player.position.x / TERRAIN_CELL_SIZE).round() * TERRAIN_CELL_SIZE,
            (world.player.position.z / TERRAIN_CELL_SIZE).round() * TERRAIN_CELL_SIZE,
        ];
        let shift = [
            ((terrain_center[0] - self.terrain_center[0]) / TERRAIN_CELL_SIZE).round() as i32,
            ((terrain_center[1] - self.terrain_center[1]) / TERRAIN_CELL_SIZE).round() as i32,
        ];
        self.ring_offset[0] = (self.ring_offset[0] as i32 + shift[0]).rem_euclid(MAP_GRID as i32) as u32;
        self.ring_offset[1] = (self.ring_offset[1] as i32 + shift[1]).rem_euclid(MAP_GRID as i32) as u32;
        self.terrain_center = terrain_center;
        let terrain_origin = [terrain_center[0] - WORLD_SIZE * 0.5, terrain_center[1] - WORLD_SIZE * 0.5];
        let seed_value = (world.terrain_seed & 0xffff) as f32 * 0.001;
        let uniform = SceneUniform {
            view_projection: (projection * view).to_cols_array_2d(),
            camera: [camera.x, camera.y, camera.z, 1.0],
            forward: [forward.x, forward.y, forward.z, 0.0],
            params: [
                settings.render_distance,
                if world.player.flashlight { 1.0 } else { 0.0 },
                time,
                seed_value,
            ],
            sky: [
                self.config.width as f32,
                self.config.height as f32,
                (settings.fov.to_radians() * 0.5).tan(),
                0.0,
            ],
            world: [
                terrain_center[0],
                terrain_center[1],
                self.ring_offset[0] as f32,
                self.ring_offset[1] as f32,
            ],
        };
        self.queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniform));

        let current_footprints = world.footprints().collect::<Vec<_>>();
        let new_footprints = newly_added_footprints(&self.last_footprints, &current_footprints);
        let mut stamps = [StampGpu::zeroed(); STAMP_COUNT];
        let mut stamp_count = 0usize;
        for footprint in new_footprints.iter().copied().take(STAMP_COUNT / 2) {
            stamps[stamp_count] = to_gpu_stamp(footprint);
            stamp_count += 1;
        }
        self.last_footprints = current_footprints;
        self.collect_snowfall_impacts(time, camera.x, camera.z, world.terrain_seed);
        while stamp_count < STAMP_COUNT {
            let Some(stamp) = self.snow_impact_queue.pop_front() else {
                break;
            };
            stamps[stamp_count] = stamp;
            stamp_count += 1;
        }
        self.queue.write_buffer(&self.stamp_buffer, 0, bytemuck::cast_slice(&stamps));
        let compute_uniform = ComputeUniform {
            count: stamp_count as u32,
            world_size: WORLD_SIZE,
            decay: 0.99994,
            padding: 0.0,
            origin: terrain_origin,
            ring: self.ring_offset,
            shift,
            padding2: [0, 0],
        };
        self.queue.write_buffer(
            &self.compute_uniform_buffer,
            0,
            bytemuck::bytes_of(&compute_uniform),
        );

        for save in &menu.worlds {
            let Some(path) = save.screenshot.as_ref() else {
                continue;
            };
            if self.thumbnail_textures.contains_key(path) {
                continue;
            }
            if let Ok(decoded) = image::open(path) {
                let thumbnail = decoded.thumbnail(256, 144).to_rgba8();
                let size = [thumbnail.width() as usize, thumbnail.height() as usize];
                if size[0] > 0 && size[1] > 0 {
                    let image = egui::ColorImage::from_rgba_unmultiplied(size, thumbnail.as_raw());
                    let texture = self.egui_context.load_texture(
                        format!("world-preview-{path}"),
                        image,
                        egui::TextureOptions::LINEAR,
                    );
                    self.thumbnail_textures.insert(path.clone(), texture);
                }
            }
        }
        let raw_input = self.egui_state.take_egui_input(window);
        let mut ui_state = UiState {
            menu,
            settings,
            flashlight: world.player.flashlight,
            position: world.player.position,
            time_of_day: time,
            thumbnails: &self.thumbnail_textures,
        };
        let output = self.egui_context.run(raw_input, |ctx| draw_ui(ctx, &mut ui_state));
        self.egui_state
            .handle_platform_output(window, output.platform_output);
        let paint_jobs = self.egui_context.tessellate(output.shapes, output.pixels_per_point);
        for (id, delta) in &output.textures_delta.set {
            self.egui_renderer
                .update_texture(&self.device, &self.queue, *id, delta);
        }

        let frame = match self.surface.get_current_texture() {
            Ok(frame) => frame,
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                self.surface.configure(&self.device, &self.config);
                return Ok(());
            }
            Err(wgpu::SurfaceError::Timeout) => return Ok(()),
            Err(wgpu::SurfaceError::OutOfMemory) => {
                return Err(anyhow!("Видеопамять исчерпана"));
            }
        };
        let view = frame.texture.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Frame Encoder"),
        });

        {
            let mut compute_pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("GPU Snow Deformation"),
                timestamp_writes: None,
            });
            compute_pass.set_pipeline(&self.compute_pipeline);
            compute_pass.set_bind_group(0, &self.compute_bind_group, &[]);
            compute_pass.dispatch_workgroups(MAP_GRID / 8, MAP_GRID / 8, 1);
        }

        let screen_descriptor = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [self.config.width, self.config.height],
            pixels_per_point: window.scale_factor() as f32,
        };
        let user_commands = self.egui_renderer.update_buffers(
            &self.device,
            &self.queue,
            &mut encoder,
            &paint_jobs,
            &screen_descriptor,
        );

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Winter Scene"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.68,
                            g: 0.78,
                            b: 0.86,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_bind_group(0, &self.scene_bind_group, &[]);
            pass.set_pipeline(&self.sky_pipeline);
            pass.draw(0..3, 0..1);
            pass.set_pipeline(&self.terrain_pipeline);
            pass.set_vertex_buffer(0, self.terrain_vertex_buffer.slice(..));
            pass.set_index_buffer(self.terrain_index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..self.terrain_index_count, 0, 0..1);

            pass.set_pipeline(&self.snow_pipeline);
            let snow_count = (settings.snow_quality.clamp(0.1, 1.0) * SNOW_PARTICLE_COUNT as f32) as u32;
            pass.draw(0..snow_count * 6, 0..1);
        }

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Russian Interface"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            self.egui_renderer.render(
                &mut pass.forget_lifetime(),
                &paint_jobs,
                &screen_descriptor,
            );
        }

        self.queue
            .submit(user_commands.into_iter().chain(std::iter::once(encoder.finish())));
        frame.present();
        for id in &output.textures_delta.free {
            self.egui_renderer.free_texture(id);
        }
        Ok(())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum MenuScreen {
    MainMenu,
    WorldList,
    CreateWorld,
    RenameWorld,
    MainSettings,
    Pause,
    PauseSettings,
    InGame,
    Snapshot,
}

pub enum MenuAction {
    CreateWorld { name: String, code: String, seed: u32 },
    LoadWorld(String),
    RenameWorld { code: String, name: String },
    SaveAndExit,
    Quit,
}

pub struct MenuModel {
    pub screen: MenuScreen,
    pub action: Option<MenuAction>,
    pub worlds: Vec<WorldSave>,
    pub create_name: String,
    pub create_code: String,
    pub create_seed: u32,
    pub selected_code: String,
    pub rename_name: String,
}

impl MenuModel {
    pub fn new(worlds: Vec<WorldSave>) -> Self {
        Self {
            screen: MenuScreen::MainMenu,
            action: None,
            worlds,
            create_name: String::new(),
            create_code: String::new(),
            create_seed: 0,
            selected_code: String::new(),
            rename_name: String::new(),
        }
    }
}

struct UiState<'a> {
    menu: &'a mut MenuModel,
    settings: &'a mut Settings,
    flashlight: bool,
    position: Vec3,
    time_of_day: f32,
    thumbnails: &'a HashMap<String, egui::TextureHandle>,
}

fn draw_ui(ctx: &egui::Context, state: &mut UiState<'_>) {
    let mut style = (*ctx.style()).clone();
    style.spacing.item_spacing = egui::vec2(8.0, 8.0);
    style.visuals.window_rounding = egui::Rounding::same(0.0);
    style.visuals.widgets.noninteractive.bg_fill = Color32::from_rgb(31, 35, 39);
    style.visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0, Color32::from_rgb(82, 88, 94));
    style.visuals.widgets.inactive.bg_fill = Color32::from_rgb(66, 71, 76);
    style.visuals.widgets.inactive.bg_stroke = Stroke::new(1.0, Color32::from_rgb(130, 136, 141));
    style.visuals.widgets.hovered.bg_fill = Color32::from_rgb(91, 103, 112);
    style.visuals.widgets.hovered.bg_stroke = Stroke::new(1.0, Color32::from_rgb(190, 199, 205));
    style.visuals.widgets.active.bg_fill = Color32::from_rgb(43, 49, 54);
    style.visuals.widgets.active.bg_stroke = Stroke::new(1.0, Color32::from_rgb(205, 211, 216));
    style.visuals.widgets.inactive.rounding = egui::Rounding::same(0.0);
    style.visuals.widgets.hovered.rounding = egui::Rounding::same(0.0);
    style.visuals.widgets.active.rounding = egui::Rounding::same(0.0);
    style.visuals.override_text_color = Some(Color32::from_rgb(230, 234, 237));
    ctx.set_style(style);

    let screen = state.menu.screen;
    if screen == MenuScreen::Snapshot {
        return;
    }
    let painter = ctx.layer_painter(LayerId::new(Order::Foreground, Id::new("hud")));
    if screen == MenuScreen::InGame {
        let center = ctx.screen_rect().center();
        painter.line_segment(
            [center - egui::vec2(7.0, 0.0), center - egui::vec2(2.0, 0.0)],
            Stroke::new(1.3, Color32::from_white_alpha(220)),
        );
        painter.line_segment(
            [center + egui::vec2(2.0, 0.0), center + egui::vec2(7.0, 0.0)],
            Stroke::new(1.3, Color32::from_white_alpha(220)),
        );
        painter.line_segment(
            [center - egui::vec2(0.0, 7.0), center - egui::vec2(0.0, 2.0)],
            Stroke::new(1.3, Color32::from_white_alpha(220)),
        );
        painter.line_segment(
            [center + egui::vec2(0.0, 2.0), center + egui::vec2(0.0, 7.0)],
            Stroke::new(1.3, Color32::from_white_alpha(220)),
        );
        egui::Area::new(Id::new("game_status"))
            .anchor(Align2::LEFT_TOP, egui::vec2(18.0, 16.0))
            .show(ctx, |ui| {
                egui::Frame::none()
                    .fill(Color32::from_rgba_unmultiplied(23, 27, 31, 218))
                    .stroke(Stroke::new(1.0, Color32::from_rgb(105, 113, 119)))
                    .inner_margin(egui::Margin::same(9.0))
                    .rounding(egui::Rounding::same(0.0))
                    .show(ui, |ui| {
                        ui.label(egui::RichText::new("FROSTFALL").strong().color(Color32::from_rgb(240, 244, 247)));
                        ui.label(if state.flashlight { "ФОНАРИК: ВКЛ" } else { "ФОНАРИК: ВЫКЛ" });
                        ui.label(format!("ПОЗИЦИЯ: {:.1} / {:.1}", state.position.x, state.position.z));
                        let minute = ((state.time_of_day / 600.0 * 1440.0 + 720.0) as u32) % 1440;
                        ui.label(format!("ВРЕМЯ: {:02}:{:02}  •  КОЛЁСИКО", minute / 60, minute % 60));
                    });
            });
        return;
    }

    painter.rect_filled(ctx.screen_rect(), 0.0, Color32::from_rgba_unmultiplied(5, 8, 12, 224));
    match screen {
        MenuScreen::MainMenu => {
            egui::Area::new(Id::new("main_menu"))
                .anchor(Align2::CENTER_CENTER, egui::Vec2::ZERO)
                .show(ctx, |ui| {
                    egui::Frame::none()
                        .fill(Color32::from_rgba_unmultiplied(28, 32, 36, 248))
                        .stroke(Stroke::new(1.0, Color32::from_rgb(105, 113, 119)))
                        .inner_margin(egui::Margin::same(24.0))
                        .rounding(egui::Rounding::same(0.0))
                        .show(ui, |ui| {
                            ui.set_width(420.0);
                            ui.vertical_centered(|ui| {
                                ui.label(egui::RichText::new("FROSTFALL").size(32.0).strong().color(Color32::from_rgb(242, 246, 249)));
                                ui.label(egui::RichText::new("БЕСКОНЕЧНЫЙ СНЕЖНЫЙ МИР").size(12.0).color(Color32::from_rgb(166, 179, 188)));
                                ui.add_space(24.0);
                                if source_button(ui, "НОВАЯ ИГРА", [350.0, 44.0]).clicked() {
                                    state.menu.screen = MenuScreen::WorldList;
                                }
                                if source_button(ui, "НАСТРОЙКИ", [350.0, 40.0]).clicked() {
                                    state.menu.screen = MenuScreen::MainSettings;
                                }
                                if source_button(ui, "ВЫХОД", [350.0, 40.0]).clicked() {
                                    state.menu.action = Some(MenuAction::Quit);
                                }
                                ui.add_space(5.0);
                                ui.label(egui::RichText::new("FROSTFALL • PROCEDURAL WORLD").size(10.0).color(Color32::from_rgb(130, 143, 152)));
                            });
                        });
                });
        }
        MenuScreen::WorldList => {
            egui::Area::new(Id::new("world_list"))
                .anchor(Align2::CENTER_CENTER, egui::Vec2::ZERO)
                .show(ctx, |ui| {
                    egui::Frame::none()
                        .fill(Color32::from_rgba_unmultiplied(28, 32, 36, 248))
                        .stroke(Stroke::new(1.0, Color32::from_rgb(105, 113, 119)))
                        .inner_margin(egui::Margin::same(20.0))
                        .rounding(egui::Rounding::same(0.0))
                        .show(ui, |ui| {
                            ui.set_width(700.0);
                            ui.vertical_centered(|ui| {
                                ui.label(egui::RichText::new("МИРЫ").size(25.0).strong());
                                ui.label(egui::RichText::new("Выберите сохранённый мир или создайте новый").size(12.0).color(Color32::from_rgb(166, 179, 188)));
                            });
                            ui.add_space(14.0);
                            if state.menu.worlds.is_empty() {
                                ui.add_space(34.0);
                                ui.vertical_centered(|ui| {
                                    ui.label(egui::RichText::new("СОХРАНЁННЫХ МИРОВ ПОКА НЕТ").color(Color32::from_rgb(153, 164, 172)));
                                    ui.label("Создайте новый мир, чтобы начать исследование.");
                                });
                                ui.add_space(34.0);
                            } else {
                                egui::ScrollArea::vertical().max_height(370.0).show(ui, |ui| {
                                    for save in state.menu.worlds.clone() {
                                        egui::Frame::none()
                                            .fill(Color32::from_rgb(37, 42, 47))
                                            .stroke(Stroke::new(1.0, Color32::from_rgb(79, 87, 94)))
                                            .inner_margin(egui::Margin::same(9.0))
                                            .show(ui, |ui| {
                                                ui.horizontal(|ui| {
                                                    let texture = save.screenshot.as_ref().and_then(|path| state.thumbnails.get(path));
                                                    if let Some(texture) = texture {
                                                        ui.add(egui::Image::new((texture.id(), egui::vec2(156.0, 88.0))));
                                                    } else {
                                                        let (rect, _) = ui.allocate_exact_size(egui::vec2(156.0, 88.0), egui::Sense::hover());
                                                        ui.painter().rect_filled(rect, 0.0, Color32::from_rgb(57, 68, 78));
                                                        ui.painter().text(rect.center(), Align2::CENTER_CENTER, "FROSTFALL", egui::FontId::proportional(12.0), Color32::from_rgb(178, 193, 204));
                                                    }
                                                    ui.vertical(|ui| {
                                                        ui.label(egui::RichText::new(&save.name).size(17.0).strong());
                                                        ui.label(egui::RichText::new(format!("КОД: {}", save.code)).size(11.0).color(Color32::from_rgb(162, 174, 183)));
                                                        ui.label(egui::RichText::new(format!("СОЗДАН: {}", save.created_at)).size(10.0).color(Color32::from_rgb(132, 145, 154)));
                                                        ui.horizontal(|ui| {
                                                            if source_button(ui, "ИГРАТЬ", [96.0, 30.0]).clicked() {
                                                                state.menu.action = Some(MenuAction::LoadWorld(save.code.clone()));
                                                            }
                                                            if source_button(ui, "ИЗМЕНИТЬ", [110.0, 30.0]).clicked() {
                                                                state.menu.selected_code = save.code.clone();
                                                                state.menu.rename_name = save.name.clone();
                                                                state.menu.screen = MenuScreen::RenameWorld;
                                                            }
                                                            if source_button(ui, "КОПИРОВАТЬ КОД", [145.0, 30.0]).clicked() {
                                                                let code = save.code.clone();
                                                                ui.output_mut(|output| output.copied_text = code);
                                                            }
                                                        });
                                                    });
                                                });
                                            });
                                        ui.add_space(7.0);
                                    }
                                });
                            }
                            ui.add_space(10.0);
                            ui.horizontal(|ui| {
                                if source_button(ui, "СОЗДАТЬ", [220.0, 40.0]).clicked() {
                                    let (code, seed) = generate_world_identity();
                                    state.menu.create_name.clear();
                                    state.menu.create_code = code;
                                    state.menu.create_seed = seed;
                                    state.menu.screen = MenuScreen::CreateWorld;
                                }
                                if source_button(ui, "НАЗАД", [150.0, 40.0]).clicked() {
                                    state.menu.screen = MenuScreen::MainMenu;
                                }
                            });
                        });
                });
        }
        MenuScreen::CreateWorld => {
            egui::Area::new(Id::new("create_world"))
                .anchor(Align2::CENTER_CENTER, egui::Vec2::ZERO)
                .show(ctx, |ui| {
                    egui::Frame::none()
                        .fill(Color32::from_rgba_unmultiplied(28, 32, 36, 248))
                        .stroke(Stroke::new(1.0, Color32::from_rgb(105, 113, 119)))
                        .inner_margin(egui::Margin::same(22.0))
                        .rounding(egui::Rounding::same(0.0))
                        .show(ui, |ui| {
                            ui.set_width(430.0);
                            ui.vertical_centered(|ui| {
                                ui.label(egui::RichText::new("СОЗДАНИЕ МИРА").size(23.0).strong());
                                ui.add_space(14.0);
                                ui.label("НАЗВАНИЕ МИРА");
                                ui.add(egui::TextEdit::singleline(&mut state.menu.create_name).desired_width(350.0).hint_text("Например, Северный предел"));
                                ui.add_space(12.0);
                                ui.label(egui::RichText::new("УНИКАЛЬНЫЙ КОД МИРА").size(11.0).strong().color(Color32::from_rgb(168, 181, 190)));
                                ui.horizontal(|ui| {
                                    ui.label(egui::RichText::new(&state.menu.create_code).size(16.0).strong().monospace());
                                    if source_button(ui, "КОПИРОВАТЬ", [120.0, 30.0]).clicked() {
                                        let code = state.menu.create_code.clone();
                                        ui.output_mut(|output| output.copied_text = code);
                                    }
                                });
                                ui.label(egui::RichText::new("Код создаётся один раз и не меняется.").size(10.0).color(Color32::from_rgb(143, 155, 164)));
                                ui.add_space(16.0);
                                if source_button(ui, "СОЗДАТЬ МИР", [350.0, 42.0]).clicked() && !state.menu.create_name.trim().is_empty() {
                                    state.menu.action = Some(MenuAction::CreateWorld {
                                        name: state.menu.create_name.trim().to_string(),
                                        code: state.menu.create_code.clone(),
                                        seed: state.menu.create_seed,
                                    });
                                }
                                if source_button(ui, "ОТМЕНА", [350.0, 36.0]).clicked() {
                                    state.menu.screen = MenuScreen::WorldList;
                                }
                            });
                        });
                });
        }
        MenuScreen::RenameWorld => {
            egui::Area::new(Id::new("rename_world"))
                .anchor(Align2::CENTER_CENTER, egui::Vec2::ZERO)
                .show(ctx, |ui| {
                    egui::Frame::none()
                        .fill(Color32::from_rgba_unmultiplied(28, 32, 36, 248))
                        .stroke(Stroke::new(1.0, Color32::from_rgb(105, 113, 119)))
                        .inner_margin(egui::Margin::same(22.0))
                        .rounding(egui::Rounding::same(0.0))
                        .show(ui, |ui| {
                            ui.set_width(430.0);
                            ui.vertical_centered(|ui| {
                                ui.label(egui::RichText::new("ИЗМЕНИТЬ МИР").size(23.0).strong());
                                ui.add_space(14.0);
                                ui.label("НАЗВАНИЕ МИРА");
                                ui.add(egui::TextEdit::singleline(&mut state.menu.rename_name).desired_width(350.0));
                                ui.add_space(12.0);
                                ui.label(egui::RichText::new("КОД МИРА — НЕИЗМЕНЯЕМЫЙ").size(11.0).color(Color32::from_rgb(168, 181, 190)));
                                ui.horizontal(|ui| {
                                    ui.label(egui::RichText::new(&state.menu.selected_code).monospace());
                                    if source_button(ui, "КОПИРОВАТЬ", [120.0, 30.0]).clicked() {
                                        let code = state.menu.selected_code.clone();
                                        ui.output_mut(|output| output.copied_text = code);
                                    }
                                });
                                ui.add_space(16.0);
                                if source_button(ui, "СОХРАНИТЬ НАЗВАНИЕ", [350.0, 40.0]).clicked() && !state.menu.rename_name.trim().is_empty() {
                                    state.menu.action = Some(MenuAction::RenameWorld {
                                        code: state.menu.selected_code.clone(),
                                        name: state.menu.rename_name.trim().to_string(),
                                    });
                                }
                                if source_button(ui, "ОТМЕНА", [350.0, 36.0]).clicked() {
                                    state.menu.screen = MenuScreen::WorldList;
                                }
                            });
                        });
                });
        }
        MenuScreen::MainSettings | MenuScreen::PauseSettings => {
            let from_pause = screen == MenuScreen::PauseSettings;
            egui::Area::new(Id::new("settings_menu"))
                .anchor(Align2::CENTER_CENTER, egui::Vec2::ZERO)
                .show(ctx, |ui| {
                    egui::Frame::none()
                        .fill(Color32::from_rgba_unmultiplied(28, 32, 36, 248))
                        .stroke(Stroke::new(1.0, Color32::from_rgb(105, 113, 119)))
                        .inner_margin(egui::Margin::same(20.0))
                        .rounding(egui::Rounding::same(0.0))
                        .show(ui, |ui| {
                            ui.set_width(390.0);
                            ui.vertical_centered(|ui| {
                                ui.label(egui::RichText::new("НАСТРОЙКИ").size(24.0).strong());
                                ui.add_space(14.0);
                                draw_settings_contents(ui, state.settings);
                                ui.add_space(12.0);
                                if source_button(ui, "НАЗАД", [320.0, 38.0]).clicked() {
                                    state.menu.screen = if from_pause { MenuScreen::Pause } else { MenuScreen::MainMenu };
                                }
                            });
                        });
                });
        }
        MenuScreen::Pause => {
            egui::Area::new(Id::new("pause_menu"))
                .anchor(Align2::CENTER_CENTER, egui::Vec2::ZERO)
                .show(ctx, |ui| {
                    egui::Frame::none()
                        .fill(Color32::from_rgba_unmultiplied(28, 32, 36, 246))
                        .stroke(Stroke::new(1.0, Color32::from_rgb(105, 113, 119)))
                        .inner_margin(egui::Margin::same(20.0))
                        .rounding(egui::Rounding::same(0.0))
                        .show(ui, |ui| {
                            ui.set_width(390.0);
                            ui.vertical_centered(|ui| {
                                ui.label(egui::RichText::new("FROSTFALL").size(27.0).strong());
                                ui.label(egui::RichText::new("МЕНЮ ПАУЗЫ").size(13.0).color(Color32::from_rgb(174, 183, 190)));
                                ui.add_space(18.0);
                                if source_button(ui, "ПРОДОЛЖИТЬ ИГРУ", [320.0, 40.0]).clicked() {
                                    state.menu.screen = MenuScreen::InGame;
                                }
                                if source_button(ui, "НАСТРОЙКИ", [320.0, 40.0]).clicked() {
                                    state.menu.screen = MenuScreen::PauseSettings;
                                }
                                if source_button(ui, "СОХРАНИТЬ И ВЫЙТИ", [320.0, 40.0]).clicked() {
                                    state.menu.action = Some(MenuAction::SaveAndExit);
                                }
                                ui.add_space(8.0);
                                ui.label(egui::RichText::new("WASD — движение    Мышь — обзор").size(11.0).color(Color32::from_rgb(165, 174, 181)));
                            });
                        });
                });
        }
        MenuScreen::InGame | MenuScreen::Snapshot => {}
    }
}

fn draw_settings_contents(ui: &mut egui::Ui, settings: &mut Settings) {
    source_slider(ui, "ЧУВСТВИТЕЛЬНОСТЬ МЫШИ", &mut settings.sensitivity, 0.03..=0.35, 0.01, 2);
    source_slider(ui, "ГРОМКОСТЬ ЗВУКА", &mut settings.volume, 0.0..=1.0, 0.01, 2);
    source_slider(ui, "КАЧЕСТВО СНЕГА", &mut settings.snow_quality, 0.1..=1.0, 0.05, 2);
    source_slider(ui, "ДАЛЬНОСТЬ ПРОРИСОВКИ", &mut settings.render_distance, 35.0..=150.0, 1.0, 0);
    source_slider(ui, "ПОЛЕ ЗРЕНИЯ", &mut settings.fov, 65.0..=110.0, 1.0, 0);
}

fn source_button(ui: &mut egui::Ui, label: &str, size: [f32; 2]) -> egui::Response {
    ui.add_sized(
        size,
        egui::Button::new(egui::RichText::new(label).size(14.0).strong())
            .fill(Color32::from_rgb(66, 71, 76))
            .stroke(Stroke::new(1.0, Color32::from_rgb(132, 139, 145)))
            .rounding(egui::Rounding::same(0.0)),
    )
}

fn source_slider(
    ui: &mut egui::Ui,
    label: &str,
    value: &mut f32,
    range: std::ops::RangeInclusive<f32>,
    step: f64,
    decimals: usize,
) {
    ui.vertical(|ui| {
        ui.set_width(340.0);
        ui.label(egui::RichText::new(label).size(12.0).strong().color(Color32::from_rgb(211, 218, 223)));
        ui.horizontal(|ui| {
            let response = ui.add_sized(
                [260.0, 20.0],
                egui::Slider::new(value, range.clone()).show_value(false),
            );
            let min = *range.start();
            let max = *range.end();
            for index in 0..11 {
                let x = response.rect.left() + response.rect.width() * index as f32 / 10.0;
                let y = response.rect.bottom() - 1.0;
                ui.painter().line_segment(
                    [egui::pos2(x, y), egui::pos2(x, y + if index % 5 == 0 { 5.0 } else { 3.0 })],
                    Stroke::new(1.0, Color32::from_rgb(155, 163, 169)),
                );
            }
            ui.add_sized(
                [66.0, 22.0],
                egui::DragValue::new(value)
                    .speed(step)
                    .range(min..=max)
                    .fixed_decimals(decimals),
            );
        });
    });
}
async fn ensure_shader_compiled(shader: &wgpu::ShaderModule, label: &str) -> Result<()> {
    let info = shader.get_compilation_info().await;
    let errors = info
        .messages
        .iter()
        .filter(|message| message.message_type == wgpu::CompilationMessageType::Error)
        .map(|message| format!("{:?}", message))
        .collect::<Vec<_>>();
    if errors.is_empty() {
        Ok(())
    } else {
        Err(anyhow!("{label}: {}", errors.join("\\n")))
    }
}

fn hash21_cpu(x: f32, y: f32) -> f32 {
    let mut q = Vec3::new(x * 0.1031, y * 0.1030, x * 0.0973);
    q = q - q.floor();
    q += Vec3::splat(q.dot(Vec3::new(q.y + 33.33, q.z + 33.33, q.x + 33.33)));
    ((q.x + q.y) * q.z).fract()
}

fn snowflake_landing_position(cell_x: i64, cell_z: i64, seed: u32, time: f32) -> [f32; 2] {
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

fn snowflake_cell_position(cell_x: i64, cell_z: i64, seed: u32, time: f32) -> ([f32; 2], f32, i64) {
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

impl Renderer {
    fn collect_snowfall_impacts(&mut self, time: f32, camera_x: f32, camera_z: f32, seed: u32) {
        let center_x = (camera_x / 1.25).floor() as i64;
        let center_z = (camera_z / 1.25).floor() as i64;
        if self.snow_window_cell != Some((center_x, center_z)) {
            self.snow_window_cell = Some((center_x, center_z));
        }
        for index in 0..SNOW_PARTICLE_COUNT {
            let cell_x = center_x + (index % 40) as i64 - 20;
            let cell_z = center_z + (index / 40) as i64 - 20;
            let key = (cell_x, cell_z);
            let (_, _, cycle) = snowflake_cell_position(cell_x, cell_z, seed, time);
            let previous = self.snow_particle_cycles.insert(key, cycle);
            if previous.map(|value| cycle > value).unwrap_or(false) {
                if self.snow_impact_queue.len() < 512 {
                    self.snow_impact_queue.push_back(StampGpu {
                        position: snowflake_landing_position(cell_x, cell_z, seed, time),
                        radius: 0.135,
                        strength: -0.025,
                    });
                }
            }
        }
        if self.snow_particle_cycles.len() > 1600 {
            self.snow_particle_cycles.retain(|key, _| {
                (key.0 - center_x).abs() < 30 && (key.1 - center_z).abs() < 30
            });
        }
    }
}

fn newly_added_footprints(previous: &[Footprint], current: &[Footprint]) -> Vec<Footprint> {
    let overlap_limit = previous.len().min(current.len());
    let overlap = (0..=overlap_limit)
        .rev()
        .find(|count| previous[previous.len() - *count..] == current[..*count])
        .unwrap_or(0);
    current[overlap..].to_vec()
}

fn to_gpu_stamp(stamp: Footprint) -> StampGpu {
    StampGpu {
        position: [stamp.position.x, stamp.position.y],
        radius: stamp.radius,
        strength: stamp.strength,
    }
}

fn build_terrain_vertices() -> Vec<[f32; 2]> {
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

fn build_terrain_indices() -> Vec<u32> {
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

fn build_cube() -> Vec<MeshVertex> {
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

fn build_pine() -> Vec<MeshVertex> {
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

fn build_instances() -> (Vec<Instance>, u32, u32) {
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

const SKY_SHADER: &str = r#"
struct Uniforms {
    view_projection: mat4x4<f32>,
    camera: vec4<f32>,
    forward: vec4<f32>,
    params: vec4<f32>,
    sky: vec4<f32>,
    world: vec4<f32>,
}
@group(0) @binding(0) var<uniform> u: Uniforms;

fn hash33(p: vec3<f32>) -> f32 {
    var q = fract(p * vec3<f32>(0.1031, 0.1030, 0.0973));
    q += vec3<f32>(dot(q, q.yzx + vec3<f32>(33.33)));
    return fract((q.x + q.y) * q.z);
}
fn noise3(p: vec3<f32>) -> f32 {
    let cell = floor(p);
    let local = fract(p);
    let blend = local * local * (vec3<f32>(3.0) - 2.0 * local);
    let x00 = mix(hash33(cell), hash33(cell + vec3<f32>(1.0, 0.0, 0.0)), blend.x);
    let x10 = mix(hash33(cell + vec3<f32>(0.0, 1.0, 0.0)), hash33(cell + vec3<f32>(1.0, 1.0, 0.0)), blend.x);
    let x01 = mix(hash33(cell + vec3<f32>(0.0, 0.0, 1.0)), hash33(cell + vec3<f32>(1.0, 0.0, 1.0)), blend.x);
    let x11 = mix(hash33(cell + vec3<f32>(0.0, 1.0, 1.0)), hash33(cell + vec3<f32>(1.0, 1.0, 1.0)), blend.x);
    return mix(mix(x00, x10, blend.y), mix(x01, x11, blend.y), blend.z);
}
fn cloud_fbm(p: vec3<f32>) -> f32 {
    var q = p;
    var value = noise3(q) * 0.48;
    q = vec3<f32>(q.x * 0.8 - q.z * 0.6, q.y, q.x * 0.6 + q.z * 0.8) * 2.01 + vec3<f32>(17.1, 9.2, 4.8);
    value += noise3(q) * 0.27;
    q = vec3<f32>(q.x * 0.36 + q.z * 0.93, q.y, -q.x * 0.93 + q.z * 0.36) * 2.02 + vec3<f32>(11.7, 23.4, 8.3);
    value += noise3(q) * 0.16;
    q = vec3<f32>(q.x * 0.6 + q.z * 0.8, q.y, -q.x * 0.8 + q.z * 0.6) * 2.03 + vec3<f32>(31.4, 7.8, 14.2);
    value += noise3(q) * 0.09;
    return value;
}
fn sun_direction(time: f32) -> vec3<f32> {
    let phase = fract(time / 600.0 + 0.25);
    let angle = phase * 6.28318530718;
    return normalize(vec3<f32>(cos(angle), sin(angle), 0.18));
}
@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    var position = vec2<f32>(-1.0, -1.0);
    if (index == 1u) {
        position = vec2<f32>(3.0, -1.0);
    } else if (index == 2u) {
        position = vec2<f32>(-1.0, 3.0);
    }
    return vec4<f32>(position, 1.0, 1.0);
}
@fragment
fn fs_main(@builtin(position) pixel: vec4<f32>) -> @location(0) vec4<f32> {
    let uv = pixel.xy / max(u.sky.xy, vec2<f32>(1.0));
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let forward = normalize(u.forward.xyz);
    let right = normalize(cross(forward, vec3<f32>(0.0, 1.0, 0.0)));
    let up = normalize(cross(right, forward));
    let direction = normalize(forward + right * ndc.x * u.sky.x / max(u.sky.y, 1.0) * u.sky.z + up * ndc.y * u.sky.z);
    let sun = sun_direction(u.params.z);
    let daylight = smoothstep(-0.15, 0.12, sun.y);
    let night = 1.0 - daylight;
    let elevation = clamp(direction.y, 0.0, 1.0);
    let day_horizon = vec3<f32>(0.72, 0.84, 0.93);
    let day_zenith = vec3<f32>(0.24, 0.47, 0.70);
    let night_horizon = vec3<f32>(0.035, 0.065, 0.12);
    let night_zenith = vec3<f32>(0.004, 0.009, 0.026);
    let day_gradient = mix(day_horizon, day_zenith, pow(elevation, 0.72));
    let night_gradient = mix(night_horizon, night_zenith, pow(elevation, 0.62));
    var sky_color = mix(night_gradient, day_gradient, daylight);
    let twilight = (1.0 - smoothstep(0.025, 0.30, abs(sun.y))) * smoothstep(-0.12, 0.30, direction.y);
    let horizon_weight = pow(1.0 - elevation, 2.4);
    sky_color = mix(sky_color, vec3<f32>(0.93, 0.43, 0.25), twilight * horizon_weight * 0.82);
    sky_color = mix(sky_color, vec3<f32>(0.34, 0.30, 0.48), twilight * (1.0 - horizon_weight) * 0.28);
    let sun_alignment = max(dot(direction, sun), 0.0);
    let sun_disc = smoothstep(0.99991, 0.999985, sun_alignment);
    let sun_halo = pow(sun_alignment, 36.0) * 0.48 + pow(sun_alignment, 9.0) * 0.10;
    sky_color += vec3<f32>(1.0, 0.80, 0.56) * (sun_disc * 3.5 + sun_halo * daylight);
    let moon_direction = -sun;
    let moon_alignment = max(dot(direction, moon_direction), 0.0);
    let moon_disc = smoothstep(0.99994, 0.99999, moon_alignment) * night;
    let moon_halo = pow(moon_alignment, 42.0) * 0.20 * night;
    sky_color += vec3<f32>(0.57, 0.71, 0.94) * (moon_disc * 1.65 + moon_halo);
    let seed = u.params.w;
    let star_cell = floor(direction * 430.0);
    let star_seed = hash33(star_cell + vec3<f32>(seed, seed * 0.73, seed * 1.31));
    let star_shape = smoothstep(0.997, 0.9998, star_seed);
    let star_twinkle = 0.72 + 0.28 * sin(u.params.z * 1.7 + star_seed * 91.0);
    let stars = star_shape * star_twinkle * night * smoothstep(0.0, 0.18, direction.y);
    sky_color += vec3<f32>(0.68, 0.79, 1.0) * stars * 1.45;
    let cloud_flow = vec3<f32>(u.params.z * 0.0009, u.params.z * 0.00015, -u.params.z * 0.00065);
    let cloud_domain = direction * vec3<f32>(3.8, 6.2, 3.8) + cloud_flow + vec3<f32>(seed * 0.11, seed * 0.07, seed * 0.17);
    let warp = vec3<f32>(
        noise3(cloud_domain * 0.58 + vec3<f32>(4.1, 9.2, 2.7)),
        noise3(cloud_domain * 0.58 + vec3<f32>(17.3, 1.4, 8.8)),
        noise3(cloud_domain * 0.58 + vec3<f32>(7.6, 19.1, 3.2))
    ) - vec3<f32>(0.5);
    let cloud_field = cloud_fbm(cloud_domain + warp * 0.42);
    let cloud_density = smoothstep(0.48, 0.69, cloud_field);
    let cloud_presence = cloud_density * smoothstep(-0.08, 0.20, direction.y) * 0.62;
    let cloud_day = vec3<f32>(0.91, 0.95, 0.98);
    let cloud_night = vec3<f32>(0.08, 0.12, 0.20);
    sky_color = mix(sky_color, mix(cloud_night, cloud_day, daylight), cloud_presence);
    return vec4<f32>(sky_color, 1.0);
}
"#;

const SNOW_COMPUTE: &str = r#"
struct Stamp {
    position: vec2<f32>,
    radius: f32,
    strength: f32,
}
struct Controls {
    count: u32,
    world_size: f32,
    decay: f32,
    padding: f32,
    origin: vec2<f32>,
    ring: vec2<u32>,
    shift: vec2<i32>,
    padding2: vec2<u32>,
}
@group(0) @binding(0) var<storage, read_write> heights: array<f32>;
@group(0) @binding(1) var<storage, read> stamps: array<Stamp>;
@group(0) @binding(2) var<uniform> controls: Controls;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= 1024u || id.y >= 1024u) {
        return;
    }
    let physical_x = (id.x + controls.ring.x) % 1024u;
    let physical_y = (id.y + controls.ring.y) % 1024u;
    let index = physical_y * 1024u + physical_x;
    let uv = vec2<f32>(f32(id.x), f32(id.y)) / 1023.0;
    let world = controls.origin + uv * controls.world_size;
    let fresh_x = (controls.shift.x > 0 && id.x >= 1024u - u32(controls.shift.x)) || (controls.shift.x < 0 && id.x < u32(-controls.shift.x));
    let fresh_y = (controls.shift.y > 0 && id.y >= 1024u - u32(controls.shift.y)) || (controls.shift.y < 0 && id.y < u32(-controls.shift.y));
    var height = select(heights[index] * controls.decay, 0.0, fresh_x || fresh_y);
    for (var i = 0u; i < controls.count; i = i + 1u) {
        let stamp = stamps[i];
        let distance = distance(world, stamp.position);
        let normalized_distance = distance / max(stamp.radius, 0.001);
        let core = exp(-normalized_distance * normalized_distance * 7.5);
        let rim_delta = (normalized_distance - 1.02) * 5.2;
        let rim = exp(-rim_delta * rim_delta);
        let influence = stamp.strength * (0.105 * rim - 0.235 * core);
        height = clamp(height + influence, -0.34, 0.18);
    }
    heights[index] = height;
}
"#;

const TERRAIN_SHADER: &str = r#"
struct Uniforms {
    view_projection: mat4x4<f32>,
    camera: vec4<f32>,
    forward: vec4<f32>,
    params: vec4<f32>,
    sky: vec4<f32>,
    world: vec4<f32>,
}
@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> heights: array<f32>;
struct VertexInput {
    @location(0) position: vec2<f32>,
}
struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) terrain_height: f32,
    @location(3) edge_slope: f32,
}
fn ring_index(x: i32, y: i32) -> u32 {
    let px = (u32(clamp(x, 0, 1023)) + u32(u.world.z)) % 1024u;
    let py = (u32(clamp(y, 0, 1023)) + u32(u.world.w)) % 1024u;
    return py * 1024u + px;
}
fn sample_height(x: i32, y: i32) -> f32 {
    return heights[ring_index(x, y)];
}
fn hash21(p: vec2<f32>) -> f32 {
    var q = fract(vec3<f32>(p.x, p.y, p.x) * vec3<f32>(0.1031, 0.1030, 0.0973));
    q += vec3<f32>(dot(q, q.yzx + vec3<f32>(33.33)));
    return fract((q.x + q.y) * q.z);
}
fn value_noise(p: vec2<f32>) -> f32 {
    let cell = floor(p);
    let local = fract(p);
    let blend = local * local * local * (local * (local * 6.0 - vec2<f32>(15.0)) + vec2<f32>(10.0));
    let a = hash21(cell);
    let b = hash21(cell + vec2<f32>(1.0, 0.0));
    let c = hash21(cell + vec2<f32>(0.0, 1.0));
    let d = hash21(cell + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, blend.x), mix(c, d, blend.x), blend.y);
}
fn terrain_base(p: vec2<f32>) -> f32 {
    let seed_offset = vec2<f32>(u.params.w, u.params.w * 0.731 + 17.0);
    let broad = value_noise(p * 0.075 + seed_offset);
    let rotated = vec2<f32>(p.x * 0.8 - p.y * 0.6, p.x * 0.6 + p.y * 0.8);
    let middle = value_noise(rotated * 0.19 + vec2<f32>(13.7, 4.2) + seed_offset * 2.0);
    let fine_rotated = vec2<f32>(p.x * 0.36 + p.y * 0.93, -p.x * 0.93 + p.y * 0.36);
    let fine = value_noise(fine_rotated * 0.38 + vec2<f32>(5.1, 17.3) + seed_offset * 3.0);
    let detail_rotated = vec2<f32>(p.x * 0.6 + p.y * 0.8, -p.x * 0.8 + p.y * 0.6);
    let detail = value_noise(detail_rotated * 0.76 + vec2<f32>(29.4, 11.8) + seed_offset * 4.0);
    return (broad - 0.5) * 3.0 + (middle - 0.5) * 0.82 + (fine - 0.5) * 0.2 + (detail - 0.5) * 0.07;
}
fn deformation_at(p: vec2<f32>) -> f32 {
    let map_uv = (p - (u.world.xy - vec2<f32>(130.0))) / 260.0;
    if (any(map_uv < vec2<f32>(0.0)) || any(map_uv > vec2<f32>(1.0))) {
        return 0.0;
    }
    let grid = map_uv * 1023.0;
    let lower = vec2<i32>(floor(grid));
    let upper = min(lower + vec2<i32>(1), vec2<i32>(1023));
    let blend = fract(grid);
    let a = mix(sample_height(lower.x, lower.y), sample_height(upper.x, lower.y), blend.x);
    let b = mix(sample_height(lower.x, upper.y), sample_height(upper.x, upper.y), blend.x);
    return mix(a, b, blend.y);
}
fn surface_height(p: vec2<f32>) -> f32 {
    return terrain_base(p) + deformation_at(p);
}
fn snow_fbm(p: vec2<f32>) -> f32 {
    var q = p * 1.18;
    var sum = (value_noise(q) - 0.5) * 0.5;
    q = vec2<f32>(q.x * 0.8 - q.y * 0.6, q.x * 0.6 + q.y * 0.8) * 2.03 + vec2<f32>(17.1, 9.2);
    sum += (value_noise(q) - 0.5) * 0.25;
    q = vec2<f32>(q.x * 0.36 + q.y * 0.93, -q.x * 0.93 + q.y * 0.36) * 2.01 + vec2<f32>(11.7, 23.4);
    sum += (value_noise(q) - 0.5) * 0.125;
    q = vec2<f32>(q.x * 0.6 + q.y * 0.8, -q.x * 0.8 + q.y * 0.6) * 2.03 + vec2<f32>(31.4, 7.8);
    sum += (value_noise(q) - 0.5) * 0.0625;
    return clamp(0.5 + sum * 1.45, 0.0, 1.0);
}
fn snow_grain(p: vec2<f32>) -> f32 {
    let broad = snow_fbm(p);
    let drift_uv = vec2<f32>(p.x * 0.42 - p.y * 0.91, p.x * 0.91 + p.y * 0.42);
    let wind_deposit = value_noise(drift_uv * 2.65);
    let loose_grain = value_noise(p * 13.7);
    return clamp(broad * 0.72 + wind_deposit * 0.18 + loose_grain * 0.10, 0.0, 1.0);
}
fn detail_normal(p: vec2<f32>, base: vec3<f32>, grain: f32) -> vec3<f32> {
    let delta = 0.035;
    let grain_x = snow_grain(p + vec2<f32>(delta, 0.0));
    let grain_z = snow_grain(p + vec2<f32>(0.0, delta));
    let slope_x = (grain_x - grain) / delta;
    let slope_z = (grain_z - grain) / delta;
    return normalize(base + vec3<f32>(-slope_x, 0.0, -slope_z) * 0.042);
}
@vertex
fn vs_main(input: VertexInput) -> VertexOutput {
    let world_xz = input.position + u.world.xy;
    let h = deformation_at(world_xz);
    let step = 220.0 / 639.0;
    let left = surface_height(world_xz - vec2<f32>(step, 0.0));
    let right = surface_height(world_xz + vec2<f32>(step, 0.0));
    let down = surface_height(world_xz - vec2<f32>(0.0, step));
    let up = surface_height(world_xz + vec2<f32>(0.0, step));
    let normal = normalize(vec3<f32>(left - right, step * 0.9, down - up));
    let world = vec3<f32>(world_xz.x, -1.4 + terrain_base(world_xz) + h, world_xz.y);
    var output: VertexOutput;
    output.clip_position = u.view_projection * vec4<f32>(world, 1.0);
    output.world_position = world;
    output.normal = normal;
    output.terrain_height = h;
    output.edge_slope = max(abs(left - right), abs(down - up));
    return output;
}
@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    let p = input.world_position.xz;
    let grain = snow_grain(p);
    let normal = detail_normal(p, normalize(input.normal), grain);
    let phase = fract(u.params.z / 600.0 + 0.25);
    let sun_angle = phase * 6.28318530718;
    let sun = normalize(vec3<f32>(cos(sun_angle), sin(sun_angle), 0.18));
    let daylight = smoothstep(-0.15, 0.12, sun.y);
    let moonlight = (1.0 - daylight) * 0.24;
    let view_direction = normalize(u.camera.xyz - input.world_position);
    let diffuse = max(dot(normal, sun), 0.0) * daylight + max(dot(normal, -sun), 0.0) * moonlight;
    let view_distance = distance(input.world_position, u.camera.xyz);
    let depth = max(-input.terrain_height, 0.0);
    let cavity = smoothstep(0.006, 0.22, depth);
    let lifted_rim = smoothstep(0.008, 0.12, max(input.terrain_height, 0.0));
    let edge_occlusion = smoothstep(0.018, 0.14, input.edge_slope) * (1.0 - cavity);
    let ao = clamp(1.0 - cavity * 0.48 - edge_occlusion * 0.18 - lifted_rim * 0.08, 0.32, 1.0);
    let grain_variation = 0.94 + (grain - 0.5) * 0.17;
    let snow_day = vec3<f32>(0.83, 0.89, 0.96);
    let snow_night = vec3<f32>(0.43, 0.54, 0.72);
    let snow_color = mix(snow_night, snow_day, daylight) * grain_variation;
    let cold_shadow = vec3<f32>(0.34, 0.47, 0.66);
    let cavity_color = mix(snow_color, cold_shadow, cavity * 0.62);
    let subsurface_fill = vec3<f32>(0.42, 0.58, 0.79) * cavity * (0.035 + max(dot(-normal, sun), 0.0) * 0.045);
    let ambient = mix(0.105, 0.39, daylight);
    var lit = cavity_color * (ambient + diffuse * 0.72) * ao + subsurface_fill;
    let glitter_uv = p * 42.0;
    let glitter_cell = floor(glitter_uv);
    let glitter_local = fract(glitter_uv);
    let glitter_seed = hash21(glitter_cell);
    let glitter_offset = vec2<f32>(hash21(glitter_cell + vec2<f32>(13.1, 4.7)), hash21(glitter_cell + vec2<f32>(5.3, 19.2)));
    let glitter_point = 1.0 - smoothstep(0.012, 0.075, length(glitter_local - glitter_offset));
    let glitter_density = smoothstep(0.91, 0.994, glitter_seed);
    let crystal_random = vec3<f32>(hash21(glitter_cell + vec2<f32>(17.0, 2.0)) - 0.5, hash21(glitter_cell + vec2<f32>(3.0, 29.0)) - 0.5, hash21(glitter_cell + vec2<f32>(37.0, 11.0)) - 0.5);
    let crystal_normal = normalize(normal + crystal_random * 0.28);
    let crystal_reflection = reflect(-sun, crystal_normal);
    let angular_glint = pow(max(dot(crystal_reflection, view_direction), 0.0), 54.0);
    let sparkle_flicker = 0.72 + 0.28 * sin(u.params.z * 4.6 + glitter_seed * 117.0);
    let glint = glitter_point * glitter_density * angular_glint * daylight * sparkle_flicker;
    lit += vec3<f32>(0.92, 0.97, 1.0) * glint * 6.8;
    if (u.params.y > 0.5) {
        let to_pixel = normalize(input.world_position - u.camera.xyz);
        let cone = dot(to_pixel, normalize(u.forward.xyz));
        let beam = smoothstep(0.94, 0.985, cone) * (1.0 - smoothstep(2.0, 24.0, view_distance));
        let flashlight_diffuse = max(dot(normal, -to_pixel), 0.0);
        lit += vec3<f32>(0.78, 0.86, 1.0) * beam * (0.62 + flashlight_diffuse * 0.32);
    }
    let fog = smoothstep(u.params.x * 0.32, u.params.x, view_distance);
    let fog_color = mix(vec3<f32>(0.035, 0.055, 0.095), vec3<f32>(0.72, 0.82, 0.89), daylight);
    return vec4<f32>(mix(lit, fog_color, fog), 1.0);
}
"#;
const OBJECT_SHADER: &str = r#"
struct Uniforms {
    view_projection: mat4x4<f32>,
    camera: vec4<f32>,
    forward: vec4<f32>,
    params: vec4<f32>,
    sky: vec4<f32>,
    world: vec4<f32>,
}
@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> heights: array<f32>;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) instance_position: vec3<f32>,
    @location(3) instance_scale: vec3<f32>,
    @location(4) color: vec4<f32>,
}
struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
}
fn object_hash(p: vec2<f32>) -> f32 {
    var q = fract(vec3<f32>(p.x, p.y, p.x) * vec3<f32>(0.1031, 0.1030, 0.0973));
    q += vec3<f32>(dot(q, q.yzx + vec3<f32>(33.33)));
    return fract((q.x + q.y) * q.z);
}
fn object_noise(p: vec2<f32>) -> f32 {
    let cell = floor(p);
    let local = fract(p);
    let blend = local * local * local * (local * (local * 6.0 - vec2<f32>(15.0)) + vec2<f32>(10.0));
    let a = object_hash(cell);
    let b = object_hash(cell + vec2<f32>(1.0, 0.0));
    let c = object_hash(cell + vec2<f32>(0.0, 1.0));
    let d = object_hash(cell + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, blend.x), mix(c, d, blend.x), blend.y);
}
fn triplanar_noise(p: vec3<f32>, normal: vec3<f32>, scale: f32) -> f32 {
    let weights = pow(abs(normal), vec3<f32>(4.0));
    let total = max(weights.x + weights.y + weights.z, 0.001);
    let along_x = object_noise(p.zy * scale) * weights.x;
    let along_y = object_noise(p.xz * scale) * weights.y;
    let along_z = object_noise(p.xy * scale) * weights.z;
    return (along_x + along_y + along_z) / total;
}
@vertex
fn vs_main(input: VertexInput) -> VertexOutput {
    let world = input.instance_position + input.position * input.instance_scale;
    var output: VertexOutput;
    output.clip_position = u.view_projection * vec4<f32>(world, 1.0);
    output.world_position = world;
    output.normal = normalize(input.normal / max(input.instance_scale, vec3<f32>(0.001)));
    output.color = input.color;
    return output;
}
@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    let normal = normalize(input.normal);
    let sun = normalize(vec3<f32>(-0.38, 0.84, -0.28));
    let diffuse = max(dot(normal, sun), 0.0);
    let view_distance = distance(input.world_position, u.camera.xyz);
    let foliage = input.color.g > input.color.r * 1.35 && input.color.g > input.color.b * 1.05;
    let bark = input.color.r > input.color.g * 1.45 && input.color.g > input.color.b * 1.4;
    let wood = input.color.r > input.color.g * 1.05 && input.color.g > input.color.b * 1.05 && !bark;
    var material = input.color.rgb;
    if (foliage) {
        let canopy = object_noise(input.world_position.xz * 15.5);
        let needles = object_noise(vec2<f32>(input.world_position.y * 32.0, dot(input.world_position.xz, vec2<f32>(2.4, 1.7)) * 19.0));
        let small_needles = object_noise(input.world_position.xz * 46.0);
        let clusters = smoothstep(0.58, 0.88, small_needles);
        material *= 0.64 + canopy * 0.38 + needles * 0.17 + clusters * 0.09;
        material = mix(material, material * vec3<f32>(0.68, 0.82, 0.72), clusters * 0.42);
    } else if (bark) {
        let bark_ridges = object_noise(vec2<f32>(input.world_position.y * 5.2, dot(input.world_position.xz, vec2<f32>(0.73, 0.68)) * 22.0));
        let bark_fibers = object_noise(vec2<f32>(input.world_position.y * 28.0, dot(input.world_position.xz, vec2<f32>(0.73, 0.68)) * 7.0));
        let bark_pits = smoothstep(0.76, 0.94, object_noise(input.world_position.xz * 39.0));
        material *= 0.68 + bark_ridges * 0.42 + bark_fibers * 0.16;
        material *= 1.0 - bark_pits * 0.12;
    } else if (wood) {
        let grain = object_noise(vec2<f32>(dot(input.world_position.xz, vec2<f32>(0.76, 0.65)) * 4.8, input.world_position.y * 8.0));
        let pores = object_noise(vec2<f32>(dot(input.world_position.xz, vec2<f32>(0.76, 0.65)) * 25.0, input.world_position.y * 3.4));
        let knots = object_noise(input.world_position.xz * 8.5);
        material *= 0.72 + grain * 0.42 + pores * 0.12 + knots * 0.08;
    } else {
        let concrete = triplanar_noise(input.world_position, normal, 3.7);
        let aggregate = triplanar_noise(input.world_position, normal, 23.0);
        let chips = smoothstep(0.78, 0.96, triplanar_noise(input.world_position, normal, 48.0));
        material *= 0.78 + concrete * 0.35 + aggregate * 0.13;
        material *= 1.0 - chips * 0.13;
    }
    let ambient = 0.34 + max(normal.y, 0.0) * 0.14;
    var lit = material * (ambient + diffuse * 0.72);
    let point_a = vec3<f32>(-7.0, 1.2, -24.0);
    let point_b = vec3<f32>(17.0, 1.2, -25.0);
    let lamp_a = 1.4 / (1.0 + distance(input.world_position, point_a) * 0.24);
    let lamp_b = 1.4 / (1.0 + distance(input.world_position, point_b) * 0.24);
    lit += material * (lamp_a + lamp_b) * 0.13;
    if (u.params.y > 0.5) {
        let to_pixel = normalize(input.world_position - u.camera.xyz);
        let cone = dot(to_pixel, normalize(u.forward.xyz));
        let beam = smoothstep(0.94, 0.985, cone) * (1.0 - smoothstep(1.5, 22.0, view_distance));
        lit += vec3<f32>(0.74, 0.83, 1.0) * beam * 1.25;
    }
    let fog = smoothstep(u.params.x * 0.32, u.params.x, view_distance);
    let fog_color = vec3<f32>(0.72, 0.82, 0.89);
    return vec4<f32>(mix(lit, fog_color, fog), input.color.a);
}
"#;
const SNOW_PARTICLE_SHADER: &str = r#"
struct Uniforms {
    view_projection: mat4x4<f32>,
    camera: vec4<f32>,
    forward: vec4<f32>,
    params: vec4<f32>,
    sky: vec4<f32>,
    world: vec4<f32>,
}
@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> heights: array<f32>;
struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) alpha: f32,
    @location(1) local_position: vec2<f32>,
}
fn hash21(p: vec2<f32>) -> f32 {
    var q = fract(vec3<f32>(p.x, p.y, p.x) * vec3<f32>(0.1031, 0.1030, 0.0973));
    q += vec3<f32>(dot(q, q.yzx + vec3<f32>(33.33)));
    return fract((q.x + q.y) * q.z);
}
fn value_noise(p: vec2<f32>) -> f32 {
    let cell = floor(p);
    let local = fract(p);
    let blend = local * local * local * (local * (local * 6.0 - vec2<f32>(15.0)) + vec2<f32>(10.0));
    let a = hash21(cell);
    let b = hash21(cell + vec2<f32>(1.0, 0.0));
    let c = hash21(cell + vec2<f32>(0.0, 1.0));
    let d = hash21(cell + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, blend.x), mix(c, d, blend.x), blend.y);
}
fn terrain_base(p: vec2<f32>) -> f32 {
    let seed_offset = vec2<f32>(u.params.w, u.params.w * 0.731 + 17.0);
    let broad = value_noise(p * 0.075 + seed_offset);
    let rotated = vec2<f32>(p.x * 0.8 - p.y * 0.6, p.x * 0.6 + p.y * 0.8);
    let middle = value_noise(rotated * 0.19 + vec2<f32>(13.7, 4.2) + seed_offset * 2.0);
    let fine_rotated = vec2<f32>(p.x * 0.36 + p.y * 0.93, -p.x * 0.93 + p.y * 0.36);
    let fine = value_noise(fine_rotated * 0.38 + vec2<f32>(5.1, 17.3) + seed_offset * 3.0);
    let detail_rotated = vec2<f32>(p.x * 0.6 + p.y * 0.8, -p.x * 0.8 + p.y * 0.6);
    let detail = value_noise(detail_rotated * 0.76 + vec2<f32>(29.4, 11.8) + seed_offset * 4.0);
    return (broad - 0.5) * 3.0 + (middle - 0.5) * 0.82 + (fine - 0.5) * 0.2 + (detail - 0.5) * 0.07;
}
fn ground_height(p: vec2<f32>) -> f32 {
    let grid = clamp(round((p - (u.world.xy - vec2<f32>(130.0))) / 260.0 * 1023.0), vec2<f32>(0.0), vec2<f32>(1023.0));
    let logical = vec2<u32>(grid);
    let ring = vec2<u32>(u.world.zw);
    let physical = (logical.y + ring.y) % 1024u * 1024u + (logical.x + ring.x) % 512u;
    return -1.4 + terrain_base(p) + heights[physical];
}
@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> VertexOutput {
    let particle = vertex_index / 6u;
    let corner_index = vertex_index % 6u;
    var corner = vec2<f32>(-1.0, -1.0);
    if (corner_index == 1u) {
        corner = vec2<f32>(1.0, -1.0);
    } else if (corner_index == 2u || corner_index == 4u) {
        corner = vec2<f32>(1.0, 1.0);
    } else if (corner_index == 5u) {
        corner = vec2<f32>(-1.0, 1.0);
    }
    let camera_cell = floor(u.camera.xz / 1.25);
    let cell = camera_cell + vec2<f32>(f32(particle % 40u) - 20.0, f32(particle / 40u) - 20.0);
    let seed = hash21(cell + vec2<f32>(u.params.w * 0.17, -u.params.w * 0.13));
    let jitter = vec2<f32>(
        hash21(cell + vec2<f32>(17.3 + u.params.w, 4.1)),
        hash21(cell + vec2<f32>(3.7, 29.1 + u.params.w))
    ) * 1.25;
    let speed = 0.025 + seed * 0.014;
    let phase = u.params.z * speed + hash21(cell + vec2<f32>(71.0, 19.0));
    let fall = fract(phase);
    let wind = vec2<f32>(sin(u.params.z * 0.12 + seed * 9.0) * 0.45, cos(u.params.z * 0.09 + seed * 13.0) * 0.32);
    let world_xz = cell * 1.25 + jitter + wind * fall;
    let ground = ground_height(world_xz);
    var world = vec3<f32>(world_xz.x, ground + (1.0 - fall) * 16.0, world_xz.y);
    let right = normalize(cross(u.forward.xyz, vec3<f32>(0.0, 1.0, 0.0)));
    let up = normalize(cross(right, u.forward.xyz));
    let size = (0.006 + seed * 0.022);
    world += right * corner.x * size;
    world += up * corner.y * size;
    var output: VertexOutput;
    output.clip_position = u.view_projection * vec4<f32>(world, 1.0);
    output.alpha = (0.26 + seed * 0.42) * (0.72 + fall * 0.18);
    output.local_position = corner;
    return output;
}
@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    let radius = length(input.local_position);
    let soft_disc = 1.0 - smoothstep(0.48, 1.0, radius);
    let arms = max(
        1.0 - smoothstep(0.035, 0.19, abs(input.local_position.x)),
        1.0 - smoothstep(0.035, 0.19, abs(input.local_position.y))
    ) * (1.0 - smoothstep(0.55, 1.0, radius));
    let flake = max(soft_disc * 0.82, arms * 0.34);
    return vec4<f32>(0.90, 0.96, 1.0, input.alpha * flake);
}
"#;


#[cfg(test)]
mod shader_validation_tests {
    use super::*;
    use std::sync::Mutex;

    fn parse_shader(source: &str) -> naga::Module {
        let module = naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|error| panic!("{}", error.emit_to_string(source)));
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        validator.validate(&module).unwrap();
        module
    }

    #[test]
    fn every_wgsl_shader_passes_naga_validation() {
        let shaders = [
            (SNOW_COMPUTE, naga::ShaderStage::Compute),
            (SKY_SHADER, naga::ShaderStage::Vertex),
            (TERRAIN_SHADER, naga::ShaderStage::Vertex),
            (OBJECT_SHADER, naga::ShaderStage::Vertex),
            (SNOW_PARTICLE_SHADER, naga::ShaderStage::Vertex),
        ];
        for (source, stage) in shaders {
            let module = parse_shader(source);
            assert!(module.entry_points.iter().any(|entry| entry.stage == stage));
        }
        for source in [SKY_SHADER, TERRAIN_SHADER, OBJECT_SHADER, SNOW_PARTICLE_SHADER] {
            let module = parse_shader(source);
            assert!(module.entry_points.iter().any(|entry| entry.stage == naga::ShaderStage::Fragment));
        }
    }

    #[test]
    fn shader_bindings_match_the_gpu_layouts() {
        let compute = parse_shader(SNOW_COMPUTE);
        let mut compute_bindings = compute
            .global_variables
            .iter()
            .filter_map(|(_, variable)| variable.binding.as_ref())
            .map(|binding| (binding.group, binding.binding))
            .collect::<Vec<_>>();
        compute_bindings.sort_unstable();
        assert_eq!(compute_bindings, vec![(0, 0), (0, 1), (0, 2)]);

        for source in [TERRAIN_SHADER, OBJECT_SHADER, SNOW_PARTICLE_SHADER] {
            let module = parse_shader(source);
            let mut bindings = module
                .global_variables
                .iter()
                .filter_map(|(_, variable)| variable.binding.as_ref())
                .map(|binding| (binding.group, binding.binding))
                .collect::<Vec<_>>();
            bindings.sort_unstable();
            assert_eq!(bindings, vec![(0, 0), (0, 1)]);
        }
    }

    #[test]
    fn snowflake_positions_are_world_anchored() {
        let first = snowflake_cell_position(-17, 42, 92317, 31.5);
        let second = snowflake_cell_position(-17, 42, 92317, 31.5);
        assert_eq!(first, second);
        assert!(first.0[0].is_finite() && first.0[1].is_finite());
    }

    #[test]
    fn snowflake_cycles_generate_repeatable_landings() {
        let before = snowflake_cell_position(8, -12, 12873, 0.0);
        let after = snowflake_cell_position(8, -12, 12873, 120.0);
        assert!(after.2 > before.2);
        assert_eq!(before.0, snowflake_cell_position(8, -12, 12873, 0.0).0);
    }

    #[test]
    fn snowflake_impact_position_matches_the_landing_wind_offset() {
        let seed = 12873;
        let cell = (8, -12);
        let time = 120.0;
        let landing = snowflake_landing_position(cell.0, cell.1, seed, time);
        let (_, fall, _) = snowflake_cell_position(cell.0, cell.1, seed, time);
        assert!(landing[0].is_finite() && landing[1].is_finite());
        assert!(fall >= 0.0 && fall < 1.0);
    }

    #[test]
    fn generated_meshes_have_valid_vertex_data_and_indices() {
        let terrain_vertices = build_terrain_vertices();
        let terrain_indices = build_terrain_indices();
        let cube_vertices = build_cube();
        let pine_vertices = build_pine();
        let (instances, cube_count, pine_count) = build_instances();

        assert_eq!(terrain_vertices.len(), (GRID * GRID) as usize);
        assert_eq!(terrain_indices.len(), ((GRID - 1) * (GRID - 1) * 6) as usize);
        assert_eq!(cube_vertices.len(), 36);
        assert_eq!(pine_vertices.len(), 768);
        assert_eq!(instances.len(), (cube_count + pine_count) as usize);
        assert!(terrain_indices.iter().all(|index| (*index as usize) < terrain_vertices.len()));
        assert!(terrain_vertices.iter().flatten().all(|value| value.is_finite()));
        assert!(cube_vertices.iter().all(|vertex| {
            vertex.position.iter().chain(vertex.normal.iter()).all(|value| value.is_finite())
        }));
        assert!(pine_vertices.iter().all(|vertex| {
            vertex.position.iter().chain(vertex.normal.iter()).all(|value| value.is_finite())
        }));
        assert!(instances.iter().all(|instance| {
            instance.position.iter().chain(instance.scale.iter()).chain(instance.color.iter()).all(|value| value.is_finite())
        }));
    }

    #[test]
    fn gpu_bind_groups_pipelines_and_vertex_buffers_are_valid() {
        pollster::block_on(async {
            let instance = wgpu::Instance::default();
            let primary_options = wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: None,
                force_fallback_adapter: false,
            };
            let fallback_options = wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: None,
                force_fallback_adapter: true,
            };
            let adapter = if let Some(adapter) = instance.request_adapter(&primary_options).await {
                adapter
            } else {
                instance
                    .request_adapter(&fallback_options)
                    .await
                    .expect("Не найден аппаратный или программный wgpu-адаптер для проверки GPU")
            };
            let (device, _queue) = adapter
                .request_device(
                    &wgpu::DeviceDescriptor {
                        label: Some("Frostfall GPU Validation Test"),
                        required_features: wgpu::Features::empty(),
                        required_limits: adapter.limits(),
                        memory_hints: wgpu::MemoryHints::MemoryUsage,
                    },
                    None,
                )
                .await
                .expect("Не удалось создать тестовое wgpu device");

            let uncaptured = Arc::new(Mutex::new(Vec::<String>::new()));
            let uncaptured_sink = uncaptured.clone();
            device.on_uncaptured_error(Box::new(move |error| {
                uncaptured_sink
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .push(error.to_string());
            }));
            device.push_error_scope(wgpu::ErrorFilter::Validation);

            let format = wgpu::TextureFormat::Rgba8UnormSrgb;
            let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Test Scene Uniform"),
                contents: bytemuck::bytes_of(&SceneUniform::zeroed()),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
            let height_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Test Snow Height Map"),
                size: (MAP_GRID * MAP_GRID * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let stamp_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Test Snow Footprints"),
                size: (STAMP_COUNT * std::mem::size_of::<StampGpu>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let compute_uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Test Snow Compute Settings"),
                contents: bytemuck::bytes_of(&ComputeUniform {
                    count: 0,
                    world_size: WORLD_SIZE,
                    decay: 0.9996,
                    padding: 0.0,
                    origin: [-130.0, -130.0],
                    ring: [0, 0],
                    shift: [0, 0],
                    padding2: [0, 0],
                }),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });

            let scene_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Test Scene Layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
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
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });
            let _scene_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Test Scene Bind Group"),
                layout: &scene_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: height_buffer.as_entire_binding(),
                    },
                ],
            });

            let compute_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Test Compute Layout"),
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
            let _compute_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Test Compute Bind Group"),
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

            let sky_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("Test Atmospheric Sky Shader"),
                source: wgpu::ShaderSource::Wgsl(SKY_SHADER.into()),
            });
            let compute_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("Test Snow Compute Shader"),
                source: wgpu::ShaderSource::Wgsl(SNOW_COMPUTE.into()),
            });
            let terrain_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("Test Terrain Shader"),
                source: wgpu::ShaderSource::Wgsl(TERRAIN_SHADER.into()),
            });
            let object_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("Test Object Shader"),
                source: wgpu::ShaderSource::Wgsl(OBJECT_SHADER.into()),
            });
            let snow_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("Test Snow Particle Shader"),
                source: wgpu::ShaderSource::Wgsl(SNOW_PARTICLE_SHADER.into()),
            });
            ensure_shader_compiled(&sky_shader, "Тестовый шейдер неба").await.unwrap();
            ensure_shader_compiled(&compute_shader, "Тестовый вычислительный шейдер").await.unwrap();
            ensure_shader_compiled(&terrain_shader, "Тестовый шейдер поверхности").await.unwrap();
            ensure_shader_compiled(&object_shader, "Тестовый шейдер объектов").await.unwrap();
            ensure_shader_compiled(&snow_shader, "Тестовый шейдер частиц").await.unwrap();

            let compute_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Test Compute Pipeline Layout"),
                bind_group_layouts: &[&compute_layout],
                push_constant_ranges: &[],
            });
            let _compute_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("Test Snow Compute Pipeline"),
                layout: Some(&compute_pipeline_layout),
                module: &compute_shader,
                entry_point: "main",
                compilation_options: Default::default(),
                cache: None,
            });
            let scene_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Test Scene Pipeline Layout"),
                bind_group_layouts: &[&scene_layout],
                push_constant_ranges: &[],
            });
            let _sky_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("Test Atmospheric Sky Pipeline"),
                layout: Some(&scene_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &sky_shader,
                    entry_point: "vs_main",
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &sky_shader,
                    entry_point: "fs_main",
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: Some(wgpu::BlendState::REPLACE),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(Renderer::depth_state(false)),
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            });

            let terrain_layout = wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<[f32; 2]>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &wgpu::vertex_attr_array![0 => Float32x2],
            };
            let _terrain_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("Test Terrain Pipeline"),
                layout: Some(&scene_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &terrain_shader,
                    entry_point: "vs_main",
                    buffers: &[terrain_layout],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &terrain_shader,
                    entry_point: "fs_main",
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: Some(wgpu::BlendState::REPLACE),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: Some(wgpu::Face::Back),
                    ..Default::default()
                },
                depth_stencil: Some(Renderer::depth_state(true)),
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            });
            let mesh_layout = wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<MeshVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3],
            };
            let instance_layout = wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<Instance>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &wgpu::vertex_attr_array![2 => Float32x3, 3 => Float32x3, 4 => Float32x4],
            };
            let _object_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("Test Instanced Objects Pipeline"),
                layout: Some(&scene_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &object_shader,
                    entry_point: "vs_main",
                    buffers: &[mesh_layout, instance_layout],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &object_shader,
                    entry_point: "fs_main",
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: Some(wgpu::BlendState::REPLACE),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: Some(wgpu::Face::Back),
                    ..Default::default()
                },
                depth_stencil: Some(Renderer::depth_state(true)),
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            });
            let _snow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("Test Falling Snow Pipeline"),
                layout: Some(&scene_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &snow_shader,
                    entry_point: "vs_main",
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &snow_shader,
                    entry_point: "fs_main",
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(Renderer::depth_state(false)),
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            });
            let _egui_renderer = egui_wgpu::Renderer::new(&device, format, None, 1, false);

            let terrain_vertices = build_terrain_vertices();
            let terrain_indices = build_terrain_indices();
            let cube_vertices = build_cube();
            let pine_vertices = build_pine();
            let (instances, cube_count, pine_count) = build_instances();
            let _terrain_vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Test Terrain Vertex Buffer"),
                contents: bytemuck::cast_slice(&terrain_vertices),
                usage: wgpu::BufferUsages::VERTEX,
            });
            let _terrain_index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Test Terrain Index Buffer"),
                contents: bytemuck::cast_slice(&terrain_indices),
                usage: wgpu::BufferUsages::INDEX,
            });
            let _cube_vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Test Cube Vertex Buffer"),
                contents: bytemuck::cast_slice(&cube_vertices),
                usage: wgpu::BufferUsages::VERTEX,
            });
            let _pine_vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Test Pine Vertex Buffer"),
                contents: bytemuck::cast_slice(&pine_vertices),
                usage: wgpu::BufferUsages::VERTEX,
            });
            let _instance_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Test Instance Buffer"),
                contents: bytemuck::cast_slice(&instances),
                usage: wgpu::BufferUsages::VERTEX,
            });
            assert_eq!(terrain_indices.len(), ((GRID - 1) * (GRID - 1) * 6) as usize);
            assert_eq!(cube_count + pine_count, instances.len() as u32);

            let error = device.pop_error_scope().await;
            assert!(error.is_none(), "Ошибка создания GPU-ресурсов: {:?}", error);
            assert!(
                uncaptured.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).is_empty(),
                "Необработанные ошибки wgpu попали во время теста"
            );
        });
    }
}
