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
