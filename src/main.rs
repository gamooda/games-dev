#![cfg_attr(not(test), windows_subsystem = "windows")]

mod audio;
mod diagnostics;
mod engine;
mod render;

use anyhow::{Context, Result};
use audio::Audio;
use engine::{GameEvent, GameWorld, Settings};
use render::Renderer;
use std::collections::HashSet;
use std::sync::Arc;
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::event::{DeviceEvent, ElementState, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Window, WindowId};

struct App {
    window: Option<Arc<Window>>,
    renderer: Option<Renderer>,
    world: GameWorld,
    settings: Settings,
    keys: HashSet<KeyCode>,
    audio: Option<Audio>,
    paused: bool,
    settings_open: bool,
    exit_requested: bool,
    last_update: Instant,
    accumulator: f32,
}

impl App {
    fn new() -> Self {
        Self {
            window: None,
            renderer: None,
            world: GameWorld::new(),
            settings: Settings::default(),
            keys: HashSet::new(),
            audio: match Audio::new() {
                Ok(audio) => Some(audio),
                Err(error) => {
                    diagnostics::log_error("Аудиосистема недоступна", &format!("{error:#}"));
                    None
                }
            },
            paused: false,
            settings_open: false,
            exit_requested: false,
            last_update: Instant::now(),
            accumulator: 0.0,
        }
    }

    fn capture_mouse(&self, capture: bool) {
        if let Some(window) = &self.window {
            if capture {
                let _ = window
                    .set_cursor_grab(CursorGrabMode::Locked)
                    .or_else(|_| window.set_cursor_grab(CursorGrabMode::Confined));
                window.set_cursor_visible(false);
            } else {
                let _ = window.set_cursor_grab(CursorGrabMode::None);
                window.set_cursor_visible(true);
            }
        }
    }

    fn key_event(&mut self, event: winit::event::KeyEvent) {
        let PhysicalKey::Code(code) = event.physical_key else {
            return;
        };
        match event.state {
            ElementState::Pressed => {
                self.keys.insert(code);
                if event.repeat {
                    return;
                }
                match code {
                    KeyCode::Escape => {
                        self.paused = !self.paused;
                        self.settings_open = false;
                        self.capture_mouse(!self.paused);
                    }
                    KeyCode::KeyF if !self.paused => {
                        self.world.player.flashlight = !self.world.player.flashlight;
                    }
                    _ => {}
                }
            }
            ElementState::Released => {
                self.keys.remove(&code);
            }
        }
    }

    fn update(&mut self, dt: f32) {
        if self.paused {
            return;
        }
        for event in self.world.update(dt, &self.keys) {
            if let Some(audio) = &self.audio {
                match event {
                    GameEvent::Footstep => audio.footstep(),
                    GameEvent::Landing => audio.landing(),
                }
            }
        }
    }

    fn render(&mut self, event_loop: &ActiveEventLoop) {
        let Some(window) = self.window.clone() else {
            return;
        };
        let old_paused = self.paused;
        if let Some(renderer) = &mut self.renderer {
            if let Err(error) = renderer.render(
                &window,
                &self.world,
                &mut self.settings,
                &mut self.paused,
                &mut self.settings_open,
                &mut self.exit_requested,
            ) {
                diagnostics::report_error("Ошибка рендеринга Frostfall", &format!("{error:#}"));
                self.exit_requested = true;
            }
        }
        if old_paused != self.paused {
            self.capture_mouse(!self.paused);
        }
        if let Some(audio) = &self.audio {
            audio.set_volume(self.settings.volume);
        }
        if self.exit_requested {
            event_loop.exit();
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let attributes = Window::default_attributes()
            .with_title("Frostfall")
            .with_inner_size(winit::dpi::LogicalSize::new(1280.0, 720.0))
            .with_min_inner_size(winit::dpi::LogicalSize::new(960.0, 540.0));
        let window = match event_loop.create_window(attributes) {
            Ok(window) => Arc::new(window),
            Err(error) => {
                diagnostics::report_error("Ошибка создания окна Frostfall", &format!("{error:#}"));
                event_loop.exit();
                return;
            }
        };
        match pollster::block_on(Renderer::new(window.clone())) {
            Ok(renderer) => {
                self.renderer = Some(renderer);
                self.window = Some(window);
                self.capture_mouse(true);
                self.last_update = Instant::now();
            }
            Err(error) => {
                diagnostics::report_error("Ошибка запуска графического движка Frostfall", &format!("{error:#}"));
                event_loop.exit();
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, window_id: WindowId, event: WindowEvent) {
        if self.window.as_ref().map(|window| window.id()) != Some(window_id) {
            return;
        }
        if let (Some(window), Some(renderer)) = (&self.window, &mut self.renderer) {
            renderer.handle_window_event(window, &event);
        }
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                if let Some(renderer) = &mut self.renderer {
                    renderer.resize(size.width, size.height);
                }
            }
            WindowEvent::Focused(false) => self.capture_mouse(false),
            WindowEvent::Focused(true) if !self.paused => self.capture_mouse(true),
            WindowEvent::KeyboardInput { event, .. } => self.key_event(event),
            WindowEvent::RedrawRequested => self.render(event_loop),
            _ => {}
        }
    }

    fn device_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        _device_id: winit::event::DeviceId,
        event: DeviceEvent,
    ) {
        if self.paused {
            return;
        }
        if let DeviceEvent::MouseMotion { delta } = event {
            self.world
                .mouse_motion(delta.0, delta.1, self.settings.sensitivity);
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        event_loop.set_control_flow(ControlFlow::Poll);
        let now = Instant::now();
        let elapsed = (now - self.last_update).as_secs_f32().min(0.1);
        self.last_update = now;
        self.accumulator += elapsed;
        let fixed_step = 1.0 / 120.0;
        while self.accumulator >= fixed_step {
            self.update(fixed_step);
            self.accumulator -= fixed_step;
        }
        if let Some(window) = &self.window {
            window.request_redraw();
        }
    }
}

fn main() {
    diagnostics::install_panic_hook();
    diagnostics::log_info("Запуск Frostfall");
    if let Err(error) = run() {
        diagnostics::report_error("Frostfall не удалось запустить", &format!("{error:#}"));
    }
}

fn run() -> Result<()> {
    let event_loop = EventLoop::new().context("Не удалось создать цикл событий Windows")?;
    let mut app = App::new();
    event_loop.run_app(&mut app).context("Ошибка основного цикла приложения")?;
    Ok(())
}
