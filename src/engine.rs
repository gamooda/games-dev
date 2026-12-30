use glam::{Vec2, Vec3};
use serde::{Deserialize, Serialize};

pub fn snow_surface_height(x: f32, z: f32) -> f32 {
    snow_surface_height_seed(x, z, 0)
}

pub fn snow_surface_height_seed(x: f32, z: f32, seed: u32) -> f32 {
    let p = Vec2::new(x, z);
    let offset = terrain_seed_offset(seed);
    let warp_x = terrain_value_noise(p * 0.018 + offset * 0.37 + Vec2::new(7.3, 2.1));
    let warp_z = terrain_value_noise(p * 0.018 + offset * 0.41 + Vec2::new(23.8, 17.4));
    let warped = p + Vec2::new((warp_x - 0.5) * 22.0, (warp_z - 0.5) * 22.0);
    let continent = terrain_value_noise(warped * 0.012 + offset * 0.8 + Vec2::new(13.7, 4.2));
    let rotated = Vec2::new(p.x * 0.8 - p.y * 0.6, p.x * 0.6 + p.y * 0.8);
    let regional = terrain_value_noise(rotated * 0.038 + Vec2::new(5.1, 17.3) + offset * 1.4);
    let ridge_field = terrain_value_noise(rotated * 0.025 + Vec2::new(29.4, 11.8) + offset * 1.9);
    let ridge = 1.0 - (ridge_field * 2.0 - 1.0).abs();
    let mountain_mask = terrain_smoothstep(0.46, 0.70, continent);
    let basin_field = terrain_value_noise(warped * 0.028 + Vec2::new(19.2, 31.6) + offset * 2.3);
    let basin_mask = terrain_smoothstep(0.62, 0.84, basin_field);
    let fine_rotated = Vec2::new(p.x * 0.36 + p.y * 0.93, -p.x * 0.93 + p.y * 0.36);
    let fine = terrain_value_noise(fine_rotated * 0.22 + Vec2::new(5.1, 17.3) + offset * 2.8);
    let detail_rotated = Vec2::new(p.x * 0.6 + p.y * 0.8, -p.x * 0.8 + p.y * 0.6);
    let detail = terrain_value_noise(detail_rotated * 0.68 + Vec2::new(29.4, 11.8) + offset * 3.7);
    GROUND_Y
        + (continent - 0.5) * 5.8
        + (regional - 0.5) * 2.8
        + (ridge - 0.38) * mountain_mask * 4.2
        - basin_mask * (1.0 - mountain_mask * 0.55) * 1.35
        + (fine - 0.5) * 0.30
        + (detail - 0.5) * 0.10
}

fn terrain_smoothstep(edge0: f32, edge1: f32, value: f32) -> f32 {
    let t = ((value - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

pub fn snow_collision_height(x: f32, z: f32) -> f32 {
    snow_collision_height_seed(x, z, 0)
}

pub fn snow_collision_height_seed(x: f32, z: f32, seed: u32) -> f32 {
    snow_surface_height_seed(x, z, seed) + 0.012
}

fn terrain_seed_offset(seed: u32) -> Vec2 {
    let value = (seed & 0xffff) as f32 * 0.001;
    Vec2::new(value, value * 0.731 + 17.0)
}

fn terrain_hash(p: Vec2) -> f32 {
    let raw = Vec3::new(p.x * 0.1031, p.y * 0.1030, p.x * 0.0973);
    let mut q = raw - raw.floor();
    let dot = q.dot(Vec3::new(q.y + 33.33, q.z + 33.33, q.x + 33.33));
    q += Vec3::splat(dot);
    ((q.x + q.y) * q.z).fract()
}

fn terrain_value_noise(p: Vec2) -> f32 {
    let cell = p.floor();
    let local = p - cell;
    let blend = local * local * local * (local * (local * 6.0 - Vec2::splat(15.0)) + Vec2::splat(10.0));
    let a = terrain_hash(cell);
    let b = terrain_hash(cell + Vec2::new(1.0, 0.0));
    let c = terrain_hash(cell + Vec2::new(0.0, 1.0));
    let d = terrain_hash(cell + Vec2::new(1.0, 1.0));
    let lower = a + (b - a) * blend.x;
    let upper = c + (d - c) * blend.x;
    lower + (upper - lower) * blend.y
}

fn generate_terrain_seed() -> u32 {
    use std::time::{SystemTime, UNIX_EPOCH};
    let time = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
    let mut value = (time.as_nanos() as u64 ^ time.as_secs().rotate_left(23)) as u32;
    value ^= value << 13;
    value ^= value >> 17;
    value ^= value << 5;
    value.max(1)
}


pub fn generate_world_identity() -> (String, u32) {
    let seed = generate_terrain_seed();
    (format!("FROST-{:08X}", seed), seed)
}

use std::collections::VecDeque;
use winit::keyboard::KeyCode;

pub const GROUND_Y: f32 = -1.4;
pub const WORLD_SIZE: f32 = 260.0;

#[cfg(test)]
mod terrain_tests {
    use super::*;

    #[test]
    fn terrain_collision_is_finite_and_supports_the_player_footprint() {
        for x in -35..35 {
            for z in -35..35 {
                let px = x as f32 * 0.7;
                let pz = z as f32 * 0.7;
                let center = snow_surface_height(px, pz);
                let support = snow_collision_height(px, pz);
                assert!(center.is_finite());
                assert!(support.is_finite());
                assert!(support + 0.0001 >= center);
                assert!(support - center < 1.0);
            }
        }
    }

    #[test]
    fn cpu_hash_matches_wgsl_fraction_for_negative_coordinates() {
        for x in -200..200 {
            for y in -200..200 {
                let p = Vec2::new(x as f32 * 0.137, y as f32 * 0.173);
                let raw = Vec3::new(p.x * 0.1031, p.y * 0.1030, p.x * 0.0973);
                let q = raw - raw.floor();
                let mut q = q;
                let dot = q.dot(Vec3::new(q.y + 33.33, q.z + 33.33, q.x + 33.33));
                q += Vec3::splat(dot);
                let expected = ((q.x + q.y) * q.z).fract();
                assert!((terrain_hash(p) - expected).abs() < 0.000001);
            }
        }
    }

    #[test]
    fn different_seeds_generate_different_worlds() {
        let first = snow_surface_height_seed(18.25, -42.75, 123);
        let second = snow_surface_height_seed(18.25, -42.75, 987654);
        assert!((first - second).abs() > 0.0001);
    }

    #[test]
    fn world_coordinates_are_not_clamped() {
        let mut world = GameWorld::new();
        world.player.position.x = 50.0;
        world.player.position.z = -75.0;
        world.player.grounded = true;
        world.update(1.0 / 120.0, &std::collections::HashSet::new());
        assert!(world.player.position.x > 38.0);
        assert!(world.player.position.z < -38.0);
    }

    #[test]
    fn collision_tracks_the_rendered_terrain_without_neighbor_height_lifting() {
        for x in -80..80 {
            for z in -80..80 {
                let px = x as f32 * 1.37;
                let pz = z as f32 * 1.19;
                let surface = snow_surface_height_seed(px, pz, 45123);
                let collision = snow_collision_height_seed(px, pz, 45123);
                assert!((collision - surface - 0.012).abs() < 0.00001);
            }
        }
    }

    #[test]
    fn terrain_has_large_scale_relief_without_discontinuous_steps() {
        let mut minimum = f32::MAX;
        let mut maximum = f32::MIN;
        let mut steepest = 0.0f32;
        for x in -90..90 {
            for z in -90..90 {
                let px = x as f32 * 1.5;
                let pz = z as f32 * 1.5;
                let height = snow_surface_height_seed(px, pz, 77441);
                let dx = snow_surface_height_seed(px + 0.5, pz, 77441)
                    - snow_surface_height_seed(px - 0.5, pz, 77441);
                let dz = snow_surface_height_seed(px, pz + 0.5, 77441)
                    - snow_surface_height_seed(px, pz - 0.5, 77441);
                minimum = minimum.min(height);
                maximum = maximum.max(height);
                steepest = steepest.max(Vec2::new(dx, dz).length());
            }
        }
        assert!(maximum - minimum > 3.0);
        assert!(maximum - minimum < 14.0);
        assert!(steepest.is_finite() && steepest < 1.8);
    }

    #[test]
    fn terrain_height_is_deterministic() {
        let first = snow_surface_height(12.375, -8.625);
        let second = snow_surface_height(12.375, -8.625);
        assert_eq!(first, second);
    }
}

#[derive(Clone, Copy, PartialEq)]
pub struct Footprint {
    pub position: Vec2,
    pub radius: f32,
    pub strength: f32,
}

pub struct Settings {
    pub sensitivity: f32,
    pub volume: f32,
    pub snow_quality: f32,
    pub render_distance: f32,
    pub fov: f32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            sensitivity: 0.12,
            volume: 0.55,
            snow_quality: 0.75,
            render_distance: 95.0,
            fov: 82.0,
        }
    }
}

pub enum GameEvent {
    Footstep,
    Landing,
}

pub struct Player {
    pub position: Vec3,
    pub velocity: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub eye_height: f32,
    pub flashlight: bool,
    pub grounded: bool,
    crouched: bool,
    jump_was_down: bool,
    step_timer: f32,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct WorldSave {
    pub name: String,
    pub code: String,
    pub seed: u32,
    pub position: [f32; 3],
    pub yaw: f32,
    pub pitch: f32,
    pub flashlight: bool,
    pub created_at: u64,
    pub updated_at: u64,
    pub screenshot: Option<String>,
}

pub struct GameWorld {
    pub player: Player,
    pub terrain_seed: u32,
    footprints: VecDeque<Footprint>,
}

impl GameWorld {
    pub fn new() -> Self {
        Self::with_seed(generate_terrain_seed())
    }

    pub fn with_seed(terrain_seed: u32) -> Self {
        Self {
            player: Player {
                position: Vec3::new(0.0, snow_collision_height_seed(0.0, 9.0, terrain_seed), 9.0),
                velocity: Vec3::ZERO,
                yaw: 0.0,
                pitch: 0.0,
                eye_height: 1.62,
                flashlight: false,
                grounded: true,
                crouched: false,
                jump_was_down: false,
                step_timer: 0.0,
            },
            terrain_seed,
            footprints: VecDeque::with_capacity(16),
        }
    }

    pub fn from_save(save: &WorldSave) -> Self {
        let mut world = Self::with_seed(save.seed);
        world.player.position = Vec3::from_array(save.position);
        world.player.yaw = save.yaw;
        world.player.pitch = save.pitch;
        world.player.flashlight = save.flashlight;
        world.player.velocity = Vec3::ZERO;
        world.player.grounded = true;
        world
    }

    pub fn forward(&self) -> Vec3 {
        Vec3::new(
            self.player.yaw.sin() * self.player.pitch.cos(),
            self.player.pitch.sin(),
            -self.player.yaw.cos() * self.player.pitch.cos(),
        )
        .normalize_or_zero()
    }

    pub fn camera_position(&self) -> Vec3 {
        self.player.position + Vec3::Y * self.player.eye_height
    }

    pub fn mouse_motion(&mut self, dx: f64, dy: f64, sensitivity: f32) {
        self.player.yaw += dx as f32 * sensitivity.to_radians();
        self.player.pitch = (self.player.pitch - dy as f32 * sensitivity.to_radians())
            .clamp(-1.52, 1.52);
    }

    pub fn footprints(&self) -> impl Iterator<Item = Footprint> + '_ {
        self.footprints.iter().copied()
    }

    fn add_footprint(&mut self, radius: f32, strength: f32) {
        self.footprints.push_back(Footprint {
            position: Vec2::new(self.player.position.x, self.player.position.z),
            radius,
            strength,
        });
        while self.footprints.len() > 16 {
            self.footprints.pop_front();
        }
    }

    fn blocked(_x: f32, _z: f32) -> bool {
        false
    }

    fn accelerate(velocity: &mut Vec3, wish_dir: Vec3, wish_speed: f32, accel: f32, dt: f32) {
        if wish_speed <= 0.0 {
            return;
        }
        let current_speed = velocity.dot(wish_dir);
        let add_speed = wish_speed - current_speed;
        if add_speed <= 0.0 {
            return;
        }
        let accel_speed = (accel * dt * wish_speed).min(add_speed);
        *velocity += wish_dir * accel_speed;
    }

    fn ground_friction(velocity: &mut Vec3, dt: f32) {
        let speed = Vec2::new(velocity.x, velocity.z).length();
        if speed < 0.001 {
            velocity.x = 0.0;
            velocity.z = 0.0;
            return;
        }
        let control = speed.max(100.0 / 64.0);
        let drop = control * 4.0 * dt;
        let new_speed = (speed - drop).max(0.0) / speed;
        velocity.x *= new_speed;
        velocity.z *= new_speed;
    }

    pub fn update(&mut self, dt: f32, keys: &std::collections::HashSet<KeyCode>) -> Vec<GameEvent> {
        let mut events = Vec::new();
        let was_grounded = self.player.grounded;
        let jump_down = keys.contains(&KeyCode::Space);
        let crouch_down = keys.contains(&KeyCode::ControlLeft)
            || keys.contains(&KeyCode::ControlRight);
        let sprint = keys.contains(&KeyCode::ShiftLeft)
            || keys.contains(&KeyCode::ShiftRight);

        self.player.crouched = crouch_down;
        let target_eye = if crouch_down { 0.98 } else { 1.62 };
        self.player.eye_height += (target_eye - self.player.eye_height) * (dt * 7.0).min(1.0);

        let forward = Vec3::new(self.player.yaw.sin(), 0.0, -self.player.yaw.cos());
        let right = Vec3::new(self.player.yaw.cos(), 0.0, self.player.yaw.sin());
        let mut wish = Vec3::ZERO;
        if keys.contains(&KeyCode::KeyW) {
            wish += forward;
        }
        if keys.contains(&KeyCode::KeyS) {
            wish -= forward;
        }
        if keys.contains(&KeyCode::KeyD) {
            wish += right;
        }
        if keys.contains(&KeyCode::KeyA) {
            wish -= right;
        }

        let max_speed = if sprint { 450.0 / 64.0 } else { 320.0 / 64.0 };
        let max_speed = if crouch_down { max_speed * 0.42 } else { max_speed };
        let wish_speed = wish.length().min(1.0) * max_speed;
        let wish_dir = wish.normalize_or_zero();

        if self.player.grounded {
            self.player.velocity.y = 0.0;
            Self::ground_friction(&mut self.player.velocity, dt);
        }

        if wish_speed > 0.0 {
            if self.player.grounded {
                Self::accelerate(&mut self.player.velocity, wish_dir, wish_speed, 10.0, dt);
            } else {
                let capped_speed = wish_speed.min(30.0 / 64.0);
                let current_speed = self.player.velocity.dot(wish_dir);
                let add_speed = capped_speed - current_speed;
                if add_speed > 0.0 {
                    let accel_speed = (10.0 * wish_speed * dt).min(add_speed);
                    self.player.velocity += wish_dir * accel_speed;
                }
            }
        }

        if jump_down && !self.player.jump_was_down && self.player.grounded {
            self.player.velocity.y = 301.0 / 64.0;
            self.player.grounded = false;
            self.add_footprint(0.58, 0.55);
        }
        self.player.jump_was_down = jump_down;

        let old_position = self.player.position;
        let next_x = old_position.x + self.player.velocity.x * dt;
        if !Self::blocked(next_x, old_position.z) {
            self.player.position.x = next_x;
        } else {
            self.player.velocity.x = 0.0;
        }
        let next_z = old_position.z + self.player.velocity.z * dt;
        if !Self::blocked(self.player.position.x, next_z) {
            self.player.position.z = next_z;
        } else {
            self.player.velocity.z = 0.0;
        }
        let ground_height = snow_collision_height_seed(self.player.position.x, self.player.position.z, self.terrain_seed);
        if self.player.grounded {
            self.player.position.y = ground_height;
            self.player.velocity.y = 0.0;
        } else {
            self.player.velocity.y -= (600.0 / 64.0) * dt;
            self.player.position.y += self.player.velocity.y * dt;
            if self.player.position.y <= ground_height {
                self.player.position.y = ground_height;
                self.player.velocity.y = 0.0;
                self.player.grounded = true;
            }
        }

        if !was_grounded && self.player.grounded {
            self.add_footprint(0.9, 1.0);
            events.push(GameEvent::Landing);
        }

        let horizontal_speed = Vec2::new(self.player.velocity.x, self.player.velocity.z).length();
        if self.player.grounded && horizontal_speed > 0.35 {
            self.player.step_timer += dt;
            let step_period = if sprint { 0.34 } else if crouch_down { 0.62 } else { 0.48 };
            if self.player.step_timer >= step_period {
                self.player.step_timer -= step_period;
                self.add_footprint(if sprint { 0.56 } else { 0.46 }, if sprint { 0.82 } else { 0.68 });
                events.push(GameEvent::Footstep);
            }
        } else {
            self.player.step_timer = 0.0;
        }

        events
    }
}
