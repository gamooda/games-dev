fn sun_direction(time: f32) -> vec3<f32> {
    let phase = fract(time / 600.0 + 0.25);
    let angle = phase * 6.28318530718;
    return normalize(vec3<f32>(cos(angle), sin(angle), 0.18));
}
