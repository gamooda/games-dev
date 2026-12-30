use anyhow::{Context, Result};
use image::imageops::{resize, FilterType};

pub(super) struct SnowMaterial {
    _albedo_texture: wgpu::Texture,
    _normal_texture: wgpu::Texture,
    pub(super) albedo_view: wgpu::TextureView,
    pub(super) normal_view: wgpu::TextureView,
    pub(super) sampler: wgpu::Sampler,
}

impl SnowMaterial {
    pub(super) fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Result<Self> {
        let (albedo_texture, albedo_view, albedo_mips) = upload_texture(
            device,
            queue,
            include_bytes!("../../assets/textures/snow_02_diff_2k.jpg"),
            "Snow 02 Albedo",
            wgpu::TextureFormat::Rgba8UnormSrgb,
        )?;
        let (normal_texture, normal_view, normal_mips) = upload_texture(
            device,
            queue,
            include_bytes!("../../assets/textures/snow_02_nor_gl_2k.jpg"),
            "Snow 02 Normal",
            wgpu::TextureFormat::Rgba8Unorm,
        )?;
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Snow Material Sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            lod_min_clamp: 0.0,
            lod_max_clamp: (albedo_mips.max(normal_mips) - 1) as f32,
            compare: None,
            anisotropy_clamp: 1,
            border_color: None,
        });
        Ok(Self {
            _albedo_texture: albedo_texture,
            _normal_texture: normal_texture,
            albedo_view,
            normal_view,
            sampler,
        })
    }
}

fn upload_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    bytes: &[u8],
    label: &str,
    format: wgpu::TextureFormat,
) -> Result<(wgpu::Texture, wgpu::TextureView, u32)> {
    let decoded = image::load_from_memory(bytes)
        .with_context(|| format!("Не удалось декодировать текстуру {label}"))?
        .to_rgba8();
    let width = decoded.width();
    let height = decoded.height();
    anyhow::ensure!(width > 0 && height > 0, "Текстура {label} имеет нулевой размер");
    let mip_count = 32 - width.max(height).leading_zeros();
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: mip_count,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let mut mip = decoded;
    for level in 0..mip_count {
        let mip_width = mip.width();
        let mip_height = mip.height();
        queue.write_texture(
            wgpu::ImageCopyTexture {
                texture: &texture,
                mip_level: level,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            mip.as_raw(),
            wgpu::ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(mip_width * 4),
                rows_per_image: Some(mip_height),
            },
            wgpu::Extent3d {
                width: mip_width,
                height: mip_height,
                depth_or_array_layers: 1,
            },
        );
        if mip_width == 1 && mip_height == 1 {
            break;
        }
        mip = resize(
            &mip,
            (mip_width / 2).max(1),
            (mip_height / 2).max(1),
            FilterType::Lanczos3,
        );
    }
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    Ok((texture, view, mip_count))
}
