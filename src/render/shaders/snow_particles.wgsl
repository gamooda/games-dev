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
