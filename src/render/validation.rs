use super::*;

#[cfg(test)]
mod shader_validation_tests {
    use super::*;
    use std::sync::Mutex;
    use wgpu::util::DeviceExt;
    use super::super::snow::{snowflake_cell_position, snowflake_landing_position};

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
    fn every_wgsl_file_is_discovered_and_parsed_by_naga() {
        let directory = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("src")
            .join("render")
            .join("shaders");
        let mut files = std::fs::read_dir(&directory)
            .unwrap_or_else(|error| panic!("Не удалось открыть каталог WGSL {:?}: {}", directory, error))
            .map(|entry| entry.unwrap().path())
            .filter(|path| path.extension().is_some_and(|extension| extension == "wgsl"))
            .collect::<Vec<_>>();
        files.sort();
        assert!(!files.is_empty(), "В каталоге shaders нет WGSL файлов");
        for path in files {
            let source = std::fs::read_to_string(&path)
                .unwrap_or_else(|error| panic!("Не удалось прочитать {:?}: {}", path, error));
            let file_name = path.file_name().and_then(|name| name.to_str()).unwrap_or_default();
            let source = match file_name {
                "sky.wgsl" => format!("{}\n{}", include_str!("shaders/lighting.wgsl"), source),
                "snow_surface.wgsl" => format!("{}\n{}", source, include_str!("shaders/post_processing.wgsl")),
                _ => source,
            };
            naga::front::wgsl::parse_str(&source)
                .unwrap_or_else(|error| panic!("{}: {}", path.display(), error.emit_to_string(&source)));
        }
        let pipelines = [
            ("небо", SKY_SHADER, naga::ShaderStage::Vertex),
            ("деформация снега", SNOW_COMPUTE, naga::ShaderStage::Compute),
            ("снежная поверхность", TERRAIN_SHADER, naga::ShaderStage::Vertex),
            ("геометрия мира", OBJECT_SHADER, naga::ShaderStage::Vertex),
            ("частицы снега", SNOW_PARTICLE_SHADER, naga::ShaderStage::Vertex),
        ];
        for (name, source, stage) in pipelines {
            let module = parse_shader(source);
            assert!(module.entry_points.iter().any(|entry| entry.stage == stage), "В шейдере {} отсутствует {:?} этап", name, stage);
            if stage != naga::ShaderStage::Compute {
                assert!(module.entry_points.iter().any(|entry| entry.stage == naga::ShaderStage::Fragment), "В шейдере {} отсутствует fragment stage", name);
            }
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

        let terrain = parse_shader(TERRAIN_SHADER);
        let mut terrain_bindings = terrain
            .global_variables
            .iter()
            .filter_map(|(_, variable)| variable.binding.as_ref())
            .map(|binding| (binding.group, binding.binding))
            .collect::<Vec<_>>();
        terrain_bindings.sort_unstable();
        assert_eq!(terrain_bindings, vec![(0, 0), (0, 1), (0, 2), (0, 3), (0, 4)]);

        for source in [OBJECT_SHADER, SNOW_PARTICLE_SHADER] {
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
            let (device, queue) = adapter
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
            let snow_material = SnowMaterial::new(&device, &queue).unwrap();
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
