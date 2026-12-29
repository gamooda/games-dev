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
