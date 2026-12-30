use crate::diagnostics;
use crate::engine::{GameWorld, Settings, WORLD_SIZE};
use anyhow::{anyhow, Context, Result};
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;
use wgpu::util::DeviceExt;
use winit::event::WindowEvent;
use winit::window::Window;

mod material;
mod snow;
mod ui;
mod world;
#[cfg(test)]
mod validation;

pub use ui::{MenuAction, MenuModel, MenuScreen};
use material::SnowMaterial;
use snow::{newly_added_footprints, to_gpu_stamp, ComputeUniform, SnowGpu, SnowState, StampGpu, MAP_GRID, SNOW_PARTICLE_COUNT, STAMP_COUNT};
use ui::{draw_ui, UiState};
use world::{build_cube, build_instances, build_pine, build_terrain_indices, build_terrain_vertices, Instance, MeshVertex, GRID, TERRAIN_RENDER_SIZE};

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
    snow_gpu: SnowGpu,
    _snow_material: SnowMaterial,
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
    terrain_center: [f32; 2],
    ring_offset: [u32; 2],
    time_adjustment: f32,
    snow_state: SnowState,
    snow_compute_frame: u32,
    last_snow_compute: Instant,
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
        let snow_gpu = SnowGpu::new(&device).await?;
        let snow_material = SnowMaterial::new(&device, &queue)?;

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
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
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
                    resource: snow_gpu.height_buffer.as_entire_binding()
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&snow_material.albedo_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&snow_material.normal_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(&snow_material.sampler),
                },
            ],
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
            snow_gpu,
            _snow_material: snow_material,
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
            terrain_center: [0.0, 0.0],
            ring_offset: [0, 0],
            time_adjustment: 0.0,
            snow_state: SnowState::new(),
            snow_compute_frame: 0,
            last_snow_compute: Instant::now(),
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

        let dispatch_snow = shift != [0, 0] || self.snow_compute_frame % 4 == 0;
        self.snow_compute_frame = self.snow_compute_frame.wrapping_add(1);
        if dispatch_snow {
            let current_footprints = world.footprints().collect::<Vec<_>>();
            let new_footprints = newly_added_footprints(&self.snow_state.last_footprints, &current_footprints);
            let mut stamps = [StampGpu::zeroed(); STAMP_COUNT];
            let mut stamp_count = 0usize;
            for footprint in new_footprints.iter().copied().take(STAMP_COUNT / 2) {
                stamps[stamp_count] = to_gpu_stamp(footprint);
                stamp_count += 1;
            }
            self.snow_state.last_footprints = current_footprints;
            self.snow_state.collect_snowfall_impacts(time, camera.x, camera.z, world.terrain_seed);
            while stamp_count < STAMP_COUNT {
                let Some(stamp) = self.snow_state.impact_queue.pop_front() else {
                    break;
                };
                stamps[stamp_count] = stamp;
                stamp_count += 1;
            }
            self.queue.write_buffer(&self.snow_gpu.stamp_buffer, 0, bytemuck::cast_slice(&stamps));
            let elapsed_frames = self.last_snow_compute.elapsed().as_secs_f32() * 60.0;
            let compute_uniform = ComputeUniform {
                count: stamp_count as u32,
                world_size: WORLD_SIZE,
                decay: 0.99994f32.powf(elapsed_frames.min(600.0)),
                padding: 0.0,
                origin: terrain_origin,
                ring: self.ring_offset,
                shift,
                padding2: [0, 0],
            };
            self.queue.write_buffer(
                &self.snow_gpu.compute_uniform_buffer,
                0,
                bytemuck::bytes_of(&compute_uniform),
            );
            self.last_snow_compute = Instant::now();
        }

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

        if dispatch_snow {
            let mut compute_pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("GPU Snow Deformation"),
                timestamp_writes: None,
            });
            compute_pass.set_pipeline(&self.snow_gpu.compute_pipeline);
            compute_pass.set_bind_group(0, &self.snow_gpu.compute_bind_group, &[]);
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

const SKY_SHADER: &str = concat!(
    include_str!("shaders/lighting.wgsl"),
    "\n",
    include_str!("shaders/sky.wgsl")
);
const SNOW_COMPUTE: &str = include_str!("shaders/snow_deformation.wgsl");
const TERRAIN_SHADER: &str = concat!(
    include_str!("shaders/snow_surface.wgsl"),
    "\n",
    include_str!("shaders/post_processing.wgsl")
);
const OBJECT_SHADER: &str = include_str!("shaders/world_geometry.wgsl");
const SNOW_PARTICLE_SHADER: &str = include_str!("shaders/snow_particles.wgsl");

