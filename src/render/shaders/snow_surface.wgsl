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
    let basin_field = value_noise(warped * 0.028 + vec2<f32>(19.2, 31.6) + seed_offset * 2.3);
    let basin_mask = smoothstep(0.62, 0.84, basin_field);
    let fine_rotated = vec2<f32>(p.x * 0.36 + p.y * 0.93, -p.x * 0.93 + p.y * 0.36);
    let fine = value_noise(fine_rotated * 0.22 + vec2<f32>(5.1, 17.3) + seed_offset * 2.8);
    let detail_rotated = vec2<f32>(p.x * 0.6 + p.y * 0.8, -p.x * 0.8 + p.y * 0.6);
    let detail = value_noise(detail_rotated * 0.68 + vec2<f32>(29.4, 11.8) + seed_offset * 3.7);
    return -1.4
        + (continent - 0.5) * 5.8
        + (regional - 0.5) * 2.8
        + (ridge - 0.38) * mountain_mask * 4.2
        - basin_mask * (1.0 - mountain_mask * 0.55) * 1.35
        + (fine - 0.5) * 0.30
        + (detail - 0.5) * 0.10;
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
    let normal_step = 0.68;
    let left = surface_height(world_xz - vec2<f32>(normal_step, 0.0));
    let right = surface_height(world_xz + vec2<f32>(normal_step, 0.0));
    let down = surface_height(world_xz - vec2<f32>(0.0, normal_step));
    let up = surface_height(world_xz + vec2<f32>(0.0, normal_step));
    let normal = normalize(vec3<f32>(left - right, normal_step * 2.0, down - up));
    let world = vec3<f32>(world_xz.x, -1.4 + terrain_base(world_xz) + h, world_xz.y);
    var output: VertexOutput;
    output.clip_position = u.view_projection * vec4<f32>(world, 1.0);
    output.world_position = world;
    output.normal = normal;
    output.terrain_height = h;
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
    let cavity = smoothstep(0.01, 0.26, depth);
    let grain_variation = 0.94 + (grain - 0.5) * 0.17;
    let snow_day = vec3<f32>(0.83, 0.89, 0.96);
    let snow_night = vec3<f32>(0.43, 0.54, 0.72);
    let snow_color = mix(snow_night, snow_day, daylight) * grain_variation;
    let cold_shadow = vec3<f32>(0.34, 0.47, 0.66);
    let cavity_color = mix(snow_color, cold_shadow, cavity * 0.30);
    let ambient = mix(0.105, 0.39, daylight);
    var lit = cavity_color * (ambient + diffuse * 0.72) * (1.0 - cavity * 0.07);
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
    return vec4<f32>(frostfall_post_process(lit, fog_color, fog), 1.0);
}
