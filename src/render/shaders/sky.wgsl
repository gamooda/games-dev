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
