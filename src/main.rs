#![cfg_attr(not(test), windows_subsystem = "windows")]

mod audio;
mod diagnostics;
mod engine;
mod render;
mod storage;

use anyhow::{Context, Result};
use audio::Audio;
use engine::{GameEvent, GameWorld, Settings, WorldSave};
use render::{MenuAction, MenuModel, MenuScreen, Renderer};
use std::collections::HashSet;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use winit::application::ApplicationHandler;
use winit::event::{DeviceEvent, ElementState, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Window, WindowId};

struct App {
    window: Option<Arc<Window>>,
    renderer: Option<Renderer>,
    world: GameWorld,
    current_world: Option<WorldSave>,
    menu: MenuModel,
    settings: Settings,
    keys: HashSet<KeyCode>,
    audio: Option<Audio>,
    exit_requested: bool,
    last_update: Instant,
    accumulator: f32,
    window_focused: bool,
    cursor_captured: bool,
    capture_pending: bool,
    last_capture_attempt: Instant,
}

impl App {
    fn new() -> Self {
        Self {
            window: None,
            renderer: None,
            world: GameWorld::new(),
            current_world: None,
            menu: MenuModel::new(storage::load_worlds()),
            settings: Settings::default(),
            keys: HashSet::new(),
            audio: match Audio::new() {
                Ok(audio) => Some(audio),
                Err(error) => {
                    diagnostics::log_error("Аудиосистема недоступна", &format!("{error:#}"));
                    None
                }
            },
            exit_requested: false,
            last_update: Instant::now(),
            accumulator: 0.0,
            window_focused: false,
            cursor_captured: false,
            capture_pending: false,
            last_capture_attempt: Instant::now(),
        }
    }

    fn capture_mouse(&mut self, capture: bool) {
        let Some(window) = self.window.clone() else {
            return;
        };
        if !capture {
            self.capture_pending = false;
            self.cursor_captured = false;
            let _ = window.set_cursor_grab(CursorGrabMode::None);
            window.set_cursor_visible(true);
            return;
        }
        if !self.window_focused || self.menu.screen != MenuScreen::InGame {
            self.capture_pending = self.menu.screen == MenuScreen::InGame;
            return;
        }
        self.last_capture_attempt = Instant::now();
        let result = window.set_cursor_grab(CursorGrabMode::Locked)
            .or_else(|_| window.set_cursor_grab(CursorGrabMode::Confined));
        match result {
            Ok(()) => {
                self.cursor_captured = true;
                self.capture_pending = false;
                window.set_cursor_visible(false);
            }
            Err(error) => {
                self.cursor_captured = false;
                self.capture_pending = true;
                window.set_cursor_visible(true);
                diagnostics::log_error("Не удалось захватить курсор", &format!("{error}"));
            }
        }
    }

    fn timestamp() -> u64 {
        SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs()
    }

    fn make_save(&self, name: String, code: String, seed: u32) -> WorldSave {
        let now = Self::timestamp();
        WorldSave {
            name,
            code,
            seed,
            position: self.world.player.position.to_array(),
            yaw: self.world.player.yaw,
            pitch: self.world.player.pitch,
            flashlight: self.world.player.flashlight,
            created_at: now,
            updated_at: now,
            screenshot: None,
        }
    }

    fn persist_current_world(&mut self, screenshot: Option<String>) {
        let Some(mut save) = self.current_world.clone() else {
            return;
        };
        save.position = self.world.player.position.to_array();
        save.yaw = self.world.player.yaw;
        save.pitch = self.world.player.pitch;
        save.flashlight = self.world.player.flashlight;
        save.updated_at = Self::timestamp();
        if let Some(path) = screenshot {
            save.screenshot = Some(path);
        }
        match storage::save_world(&save) {
            Ok(()) => {
                self.current_world = Some(save);
                self.menu.worlds = storage::load_worlds();
            }
            Err(error) => diagnostics::log_error("Не удалось сохранить мир", &format!("{error:#}")),
        }
    }

    fn handle_menu_action(&mut self) {
        let Some(action) = self.menu.action.take() else {
            return;
        };
        match action {
            MenuAction::CreateWorld { name, code, seed } => {
                self.world = GameWorld::with_seed(seed);
                let save = self.make_save(name, code, seed);
                if let Err(error) = storage::save_world(&save) {
                    diagnostics::log_error("Не удалось создать мир", &format!("{error:#}"));
                }
                self.current_world = Some(save);
                self.menu.worlds = storage::load_worlds();
                self.menu.screen = MenuScreen::InGame;
                self.capture_mouse(true);
            }
            MenuAction::LoadWorld(code) => {
                if let Some(save) = self.menu.worlds.iter().find(|entry| entry.code == code).cloned() {
                    self.world = GameWorld::from_save(&save);
                    self.current_world = Some(save);
                    self.menu.screen = MenuScreen::InGame;
                    self.capture_mouse(true);
                }
            }
            MenuAction::RenameWorld { code, name } => {
                if let Some(mut save) = self.menu.worlds.iter().find(|entry| entry.code == code).cloned() {
                    save.name = name;
                    save.updated_at = Self::timestamp();
                    if let Err(error) = storage::save_world(&save) {
                        diagnostics::log_error("Не удалось переименовать мир", &format!("{error:#}"));
                    } else {
                        if self.current_world.as_ref().map(|world| world.code.as_str()) == Some(code.as_str()) {
                            self.current_world = Some(save);
                        }
                        self.menu.worlds = storage::load_worlds();
                        self.menu.screen = MenuScreen::WorldList;
                    }
                }
            }
            MenuAction::SaveAndExit => {
                self.menu.screen = MenuScreen::Snapshot;
                self.capture_mouse(false);
            }
            MenuAction::Quit => {
                if self.menu.screen == MenuScreen::InGame {
                    self.persist_current_world(None);
                }
                self.exit_requested = true;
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
                        match self.menu.screen {
                            MenuScreen::InGame => self.menu.screen = MenuScreen::Pause,
                            MenuScreen::Pause | MenuScreen::PauseSettings => self.menu.screen = MenuScreen::InGame,
                            _ => {}
                        }
                        self.capture_mouse(self.menu.screen == MenuScreen::InGame);
                    }
                    KeyCode::KeyF if self.menu.screen == MenuScreen::InGame => {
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
        if self.menu.screen != MenuScreen::InGame {
            return;
        }
        for event in self.world.update(dt, &self.keys) {
            if let Some(audio) = &mut self.audio {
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
        let snapshot_frame = self.menu.screen == MenuScreen::Snapshot;
        if let Some(renderer) = &mut self.renderer {
            if let Err(error) = renderer.render(&window, &self.world, &mut self.settings, &mut self.menu) {
                diagnostics::report_error("Ошибка рендеринга Frostfall", &format!("{error:#}"));
                self.exit_requested = true;
            }
        }
        self.handle_menu_action();
        if snapshot_frame {
            let screenshot = self.current_world.as_ref()
                .and_then(|save| storage::capture_window(&window, &save.code));
            self.persist_current_world(screenshot);
            self.current_world = None;
            self.menu.worlds = storage::load_worlds();
            self.menu.screen = MenuScreen::WorldList;
            self.capture_mouse(false);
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
                self.window_focused = true;
                self.capture_mouse(false);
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
            WindowEvent::CloseRequested => {
                self.persist_current_world(None);
                event_loop.exit();
            }
            WindowEvent::Resized(size) => {
                if let Some(renderer) = &mut self.renderer {
                    renderer.resize(size.width, size.height);
                }
            }
            WindowEvent::Focused(false) => {
                self.window_focused = false;
                self.keys.clear();
                self.capture_mouse(false);
            }
            WindowEvent::Focused(true) => {
                self.window_focused = true;
                if self.menu.screen == MenuScreen::InGame {
                    self.capture_mouse(true);
                }
            }
            WindowEvent::MouseInput { button: MouseButton::Left, state: ElementState::Pressed, .. }
                if self.menu.screen == MenuScreen::InGame && !self.cursor_captured =>
            {
                self.capture_mouse(true);
            }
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
        if self.menu.screen != MenuScreen::InGame || !self.window_focused || !self.cursor_captured {
            return;
        }
        if let DeviceEvent::MouseMotion { delta } = event {
            self.world.mouse_motion(delta.0, delta.1, self.settings.sensitivity);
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
        if self.capture_pending
            && self.window_focused
            && now.duration_since(self.last_capture_attempt) >= Duration::from_millis(250)
        {
            self.capture_mouse(true);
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
