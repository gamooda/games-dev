fn frostfall_post_process(color: vec3<f32>, fog_color: vec3<f32>, fog_amount: f32) -> vec3<f32> {
    return mix(color, fog_color, fog_amount);
}
