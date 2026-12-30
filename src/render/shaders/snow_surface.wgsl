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
@group(0) @binding(2) var snow_albedo: texture_2d<f32>;
@group(0) @binding(3) var snow_normal_map: texture_2d<f32>;
@group(0) @binding(4) var snow_sampler: sampler;

struct VertexInput {
    @location(0) position: vec2<f32>,
}
struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_position: vec3<f32>,
    @location(1) normal: vec3<f32>,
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
    let warp_x = value_noise(p * 0.018 + seed_offset * 0.37 + vec2<f32>(7.3, 2.1));
    let warp_z = value_noise(p * 0.018 + seed_offset * 0.41 + vec2<f32>(23.8, 17.4));
    let warped = p + vec2<f32>((warp_x - 0.5) * 22.0, (warp_z - 0.5) * 22.0);
    let continent = value_noise(warped * 0.012 + seed_offset * 0.8 + vec2<f32>(13.7, 4.2));
    let rotated = vec2<f32>(p.x * 0.8 - p.y * 0.6, p.x * 0.6 + p.y * 0.8);
    let regional = value_noise(rotated * 0.038 + vec2<f32>(5.1, 17.3) + seed_offset * 1.4);
    let ridge_field = value_noise(rotated * 0.025 + vec2<f32>(29.4, 11.8) + seed_offset * 1.9);
    let ridge = 1.0 - abs(ridge_field * 2.0 - 1.0);
    let mountain_mask = smoothstep(0.46, 0.70, continent);
    let lowland_mask = (1.0 - mountain_mask) * (1.0 - smoothstep(0.40, 0.72, regional));
    let fine_rotated = vec2<f32>(p.x * 0.36 + p.y * 0.93, -p.x * 0.93 + p.y * 0.36);
    let fine = value_noise(fine_rotated * 0.22 + vec2<f32>(5.1, 17.3) + seed_offset * 2.8);
    return -1.4
        + (continent - 0.5) * 5.8
        + (regional - 0.5) * 2.8
        + (ridge - 0.38) * mountain_mask * 4.2
        - lowland_mask * 1.35
        + (fine - 0.5) * 0.30;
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
fn snow_uv(p: vec2<f32>) -> vec2<f32> {
    let rotated = vec2<f32>(p.x * 0.8660254 - p.y * 0.5, p.x * 0.5 + p.y * 0.8660254);
    return rotated * 0.22 + vec2<f32>(u.params.w * 0.73, u.params.w * 0.41);
}
fn mapped_snow_normal(p: vec2<f32>, base_normal: vec3<f32>) -> vec3<f32> {
    let tangent_sample = textureSample(snow_normal_map, snow_sampler, snow_uv(p)).xyz * 2.0 - vec3<f32>(1.0);
    let tangent = normalize(vec3<f32>(1.0, 0.0, 0.0) - base_normal * base_normal.x);
    let bitangent = normalize(cross(tangent, base_normal));
    return normalize(tangent * tangent_sample.x + bitangent * tangent_sample.y + base_normal * tangent_sample.z);
}
@vertex
fn vs_main(input: VertexInput) -> VertexOutput {
    let world_xz = input.position + u.world.xy;
    let normal_step = 0.5744125;
    let center_height = surface_height(world_xz);
    let right_height = surface_height(world_xz + vec2<f32>(normal_step, 0.0));
    let up_height = surface_height(world_xz + vec2<f32>(0.0, normal_step));
    let normal = normalize(vec3<f32>(center_height - right_height, normal_step, center_height - up_height));
    let world = vec3<f32>(world_xz.x, center_height, world_xz.y);
    var output: VertexOutput;
    output.clip_position = u.view_projection * vec4<f32>(world, 1.0);
    output.world_position = world;
    output.normal = normal;
    return output;
}
@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    let p = input.world_position.xz;
    let uv = snow_uv(p);
    let texture_color = textureSample(snow_albedo, snow_sampler, uv).rgb;
    let texture_tint = clamp(texture_color * vec3<f32>(1.55, 1.50, 1.43), vec3<f32>(0.55), vec3<f32>(1.0));
    let normal = mapped_snow_normal(p, normalize(input.normal));
    let phase = fract(u.params.z / 600.0 + 0.25);
    let sun_angle = phase * 6.28318530718;
    let sun = normalize(vec3<f32>(cos(sun_angle), sin(sun_angle), 0.18));
    let daylight = smoothstep(-0.15, 0.12, sun.y);
    let moonlight = (1.0 - daylight) * 0.24;
    let view_direction = normalize(u.camera.xyz - input.world_position);
    let diffuse = max(dot(normal, sun), 0.0) * daylight + max(dot(normal, -sun), 0.0) * moonlight;
    let snow_day = vec3<f32>(0.83, 0.89, 0.96);
    let snow_night = vec3<f32>(0.43, 0.54, 0.72);
    let snow_color = mix(snow_night, snow_day, daylight) * texture_tint;
    let ambient = mix(0.20, 0.39, daylight);
    var lit = snow_color * (ambient + diffuse * 0.72);
    let half_vector = normalize(sun + view_direction);
    let snow_sheen = pow(max(dot(normal, half_vector), 0.0), 54.0) * daylight * 0.085;
    lit += vec3<f32>(0.88, 0.94, 1.0) * snow_sheen;
    let view_distance = distance(input.world_position, u.camera.xyz);
    if (u.params.y > 0.5) {
        let to_pixel = normalize(input.world_position - u.camera.xyz);
        let cone = dot(to_pixel, normalize(u.forward.xyz));
        let beam = smoothstep(0.94, 0.985, cone) * (1.0 - smoothstep(2.0, 24.0, view_distance));
        let flashlight_diffuse = max(dot(normal, -to_pixel), 0.0);
        lit += vec3<f32>(0.78, 0.86, 1.0) * beam * (0.62 + flashlight_diffuse * 0.32);
    }
    let fog = smoothstep(u.params.x * 0.32, u.params.x, view_distance);
    let fog_color = mix(vec3<f32>(0.035, 0.055, 0.095), vec3<f32>(0.72, 0.82, 0.89), daylight);
    return vec4<f32>(frostfall_post_process(lit, fog_color, fog), 1.0);
}
