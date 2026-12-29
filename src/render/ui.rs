use crate::engine::{generate_world_identity, Settings, WorldSave};
use glam::Vec3;
use std::collections::HashMap;
use egui::{Align2, Color32, Id, LayerId, Order, Stroke};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum MenuScreen {
    MainMenu,
    WorldList,
    CreateWorld,
    RenameWorld,
    MainSettings,
    Pause,
    PauseSettings,
    InGame,
    Snapshot,
}

pub enum MenuAction {
    CreateWorld { name: String, code: String, seed: u32 },
    LoadWorld(String),
    RenameWorld { code: String, name: String },
    SaveAndExit,
    Quit,
}

pub struct MenuModel {
    pub screen: MenuScreen,
    pub action: Option<MenuAction>,
    pub worlds: Vec<WorldSave>,
    pub create_name: String,
    pub create_code: String,
    pub create_seed: u32,
    pub selected_code: String,
    pub rename_name: String,
}

impl MenuModel {
    pub fn new(worlds: Vec<WorldSave>) -> Self {
        Self {
            screen: MenuScreen::MainMenu,
            action: None,
            worlds,
            create_name: String::new(),
            create_code: String::new(),
            create_seed: 0,
            selected_code: String::new(),
            rename_name: String::new(),
        }
    }
}

pub(super) struct UiState<'a> {
    pub(super) menu: &'a mut MenuModel,
    pub(super) settings: &'a mut Settings,
    pub(super) flashlight: bool,
    pub(super) position: Vec3,
    pub(super) time_of_day: f32,
    pub(super) thumbnails: &'a HashMap<String, egui::TextureHandle>,
}

pub(super) fn draw_ui(ctx: &egui::Context, state: &mut UiState<'_>) {
    let mut style = (*ctx.style()).clone();
    style.spacing.item_spacing = egui::vec2(8.0, 8.0);
    style.visuals.window_rounding = egui::Rounding::same(0.0);
    style.visuals.widgets.noninteractive.bg_fill = Color32::from_rgb(31, 35, 39);
    style.visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0, Color32::from_rgb(82, 88, 94));
    style.visuals.widgets.inactive.bg_fill = Color32::from_rgb(66, 71, 76);
    style.visuals.widgets.inactive.bg_stroke = Stroke::new(1.0, Color32::from_rgb(130, 136, 141));
    style.visuals.widgets.hovered.bg_fill = Color32::from_rgb(91, 103, 112);
    style.visuals.widgets.hovered.bg_stroke = Stroke::new(1.0, Color32::from_rgb(190, 199, 205));
    style.visuals.widgets.active.bg_fill = Color32::from_rgb(43, 49, 54);
    style.visuals.widgets.active.bg_stroke = Stroke::new(1.0, Color32::from_rgb(205, 211, 216));
    style.visuals.widgets.inactive.rounding = egui::Rounding::same(0.0);
    style.visuals.widgets.hovered.rounding = egui::Rounding::same(0.0);
    style.visuals.widgets.active.rounding = egui::Rounding::same(0.0);
    style.visuals.override_text_color = Some(Color32::from_rgb(230, 234, 237));
    ctx.set_style(style);

    let screen = state.menu.screen;
    if screen == MenuScreen::Snapshot {
        return;
    }
    let painter = ctx.layer_painter(LayerId::new(Order::Foreground, Id::new("hud")));
    if screen == MenuScreen::InGame {
        let center = ctx.screen_rect().center();
        painter.line_segment(
            [center - egui::vec2(7.0, 0.0), center - egui::vec2(2.0, 0.0)],
            Stroke::new(1.3, Color32::from_white_alpha(220)),
        );
        painter.line_segment(
            [center + egui::vec2(2.0, 0.0), center + egui::vec2(7.0, 0.0)],
            Stroke::new(1.3, Color32::from_white_alpha(220)),
        );
        painter.line_segment(
            [center - egui::vec2(0.0, 7.0), center - egui::vec2(0.0, 2.0)],
            Stroke::new(1.3, Color32::from_white_alpha(220)),
        );
        painter.line_segment(
            [center + egui::vec2(0.0, 2.0), center + egui::vec2(0.0, 7.0)],
            Stroke::new(1.3, Color32::from_white_alpha(220)),
        );
        egui::Area::new(Id::new("game_status"))
            .anchor(Align2::LEFT_TOP, egui::vec2(18.0, 16.0))
            .show(ctx, |ui| {
                egui::Frame::none()
                    .fill(Color32::from_rgba_unmultiplied(23, 27, 31, 218))
                    .stroke(Stroke::new(1.0, Color32::from_rgb(105, 113, 119)))
                    .inner_margin(egui::Margin::same(9.0))
                    .rounding(egui::Rounding::same(0.0))
                    .show(ui, |ui| {
                        ui.label(egui::RichText::new("FROSTFALL").strong().color(Color32::from_rgb(240, 244, 247)));
                        ui.label(if state.flashlight { "ФОНАРИК: ВКЛ" } else { "ФОНАРИК: ВЫКЛ" });
                        ui.label(format!("ПОЗИЦИЯ: {:.1} / {:.1}", state.position.x, state.position.z));
                        let minute = ((state.time_of_day / 600.0 * 1440.0 + 720.0) as u32) % 1440;
                        ui.label(format!("ВРЕМЯ: {:02}:{:02}  •  КОЛЁСИКО", minute / 60, minute % 60));
                    });
            });
        return;
    }

    painter.rect_filled(ctx.screen_rect(), 0.0, Color32::from_rgba_unmultiplied(5, 8, 12, 224));
    match screen {
        MenuScreen::MainMenu => {
            egui::Area::new(Id::new("main_menu"))
                .anchor(Align2::CENTER_CENTER, egui::Vec2::ZERO)
                .show(ctx, |ui| {
                    egui::Frame::none()
                        .fill(Color32::from_rgba_unmultiplied(28, 32, 36, 248))
                        .stroke(Stroke::new(1.0, Color32::from_rgb(105, 113, 119)))
                        .inner_margin(egui::Margin::same(24.0))
                        .rounding(egui::Rounding::same(0.0))
                        .show(ui, |ui| {
                            ui.set_width(420.0);
                            ui.vertical_centered(|ui| {
                                ui.label(egui::RichText::new("FROSTFALL").size(32.0).strong().color(Color32::from_rgb(242, 246, 249)));
                                ui.label(egui::RichText::new("БЕСКОНЕЧНЫЙ СНЕЖНЫЙ МИР").size(12.0).color(Color32::from_rgb(166, 179, 188)));
                                ui.add_space(24.0);
                                if source_button(ui, "НОВАЯ ИГРА", [350.0, 44.0]).clicked() {
                                    state.menu.screen = MenuScreen::WorldList;
                                }
                                if source_button(ui, "НАСТРОЙКИ", [350.0, 40.0]).clicked() {
                                    state.menu.screen = MenuScreen::MainSettings;
                                }
                                if source_button(ui, "ВЫХОД", [350.0, 40.0]).clicked() {
                                    state.menu.action = Some(MenuAction::Quit);
                                }
                                ui.add_space(5.0);
                                ui.label(egui::RichText::new("FROSTFALL • PROCEDURAL WORLD").size(10.0).color(Color32::from_rgb(130, 143, 152)));
                            });
                        });
                });
        }
        MenuScreen::WorldList => {
            egui::Area::new(Id::new("world_list"))
                .anchor(Align2::CENTER_CENTER, egui::Vec2::ZERO)
                .show(ctx, |ui| {
                    egui::Frame::none()
                        .fill(Color32::from_rgba_unmultiplied(28, 32, 36, 248))
                        .stroke(Stroke::new(1.0, Color32::from_rgb(105, 113, 119)))
                        .inner_margin(egui::Margin::same(20.0))
                        .rounding(egui::Rounding::same(0.0))
                        .show(ui, |ui| {
                            ui.set_width(700.0);
                            ui.vertical_centered(|ui| {
                                ui.label(egui::RichText::new("МИРЫ").size(25.0).strong());
                                ui.label(egui::RichText::new("Выберите сохранённый мир или создайте новый").size(12.0).color(Color32::from_rgb(166, 179, 188)));
                            });
                            ui.add_space(14.0);
                            if state.menu.worlds.is_empty() {
                                ui.add_space(34.0);
                                ui.vertical_centered(|ui| {
                                    ui.label(egui::RichText::new("СОХРАНЁННЫХ МИРОВ ПОКА НЕТ").color(Color32::from_rgb(153, 164, 172)));
                                    ui.label("Создайте новый мир, чтобы начать исследование.");
                                });
                                ui.add_space(34.0);
                            } else {
                                egui::ScrollArea::vertical().max_height(370.0).show(ui, |ui| {
                                    for save in state.menu.worlds.clone() {
                                        egui::Frame::none()
                                            .fill(Color32::from_rgb(37, 42, 47))
                                            .stroke(Stroke::new(1.0, Color32::from_rgb(79, 87, 94)))
                                            .inner_margin(egui::Margin::same(9.0))
                                            .show(ui, |ui| {
                                                ui.horizontal(|ui| {
                                                    let texture = save.screenshot.as_ref().and_then(|path| state.thumbnails.get(path));
                                                    if let Some(texture) = texture {
                                                        ui.add(egui::Image::new((texture.id(), egui::vec2(156.0, 88.0))));
                                                    } else {
                                                        let (rect, _) = ui.allocate_exact_size(egui::vec2(156.0, 88.0), egui::Sense::hover());
                                                        ui.painter().rect_filled(rect, 0.0, Color32::from_rgb(57, 68, 78));
                                                        ui.painter().text(rect.center(), Align2::CENTER_CENTER, "FROSTFALL", egui::FontId::proportional(12.0), Color32::from_rgb(178, 193, 204));
                                                    }
                                                    ui.vertical(|ui| {
                                                        ui.label(egui::RichText::new(&save.name).size(17.0).strong());
                                                        ui.label(egui::RichText::new(format!("КОД: {}", save.code)).size(11.0).color(Color32::from_rgb(162, 174, 183)));
                                                        ui.label(egui::RichText::new(format!("СОЗДАН: {}", save.created_at)).size(10.0).color(Color32::from_rgb(132, 145, 154)));
                                                        ui.horizontal(|ui| {
                                                            if source_button(ui, "ИГРАТЬ", [96.0, 30.0]).clicked() {
                                                                state.menu.action = Some(MenuAction::LoadWorld(save.code.clone()));
                                                            }
                                                            if source_button(ui, "ИЗМЕНИТЬ", [110.0, 30.0]).clicked() {
                                                                state.menu.selected_code = save.code.clone();
                                                                state.menu.rename_name = save.name.clone();
                                                                state.menu.screen = MenuScreen::RenameWorld;
                                                            }
                                                            if source_button(ui, "КОПИРОВАТЬ КОД", [145.0, 30.0]).clicked() {
                                                                let code = save.code.clone();
                                                                ui.output_mut(|output| output.copied_text = code);
                                                            }
                                                        });
                                                    });
                                                });
                                            });
                                        ui.add_space(7.0);
                                    }
                                });
                            }
                            ui.add_space(10.0);
                            ui.horizontal(|ui| {
                                if source_button(ui, "СОЗДАТЬ", [220.0, 40.0]).clicked() {
                                    let (code, seed) = generate_world_identity();
                                    state.menu.create_name.clear();
                                    state.menu.create_code = code;
                                    state.menu.create_seed = seed;
                                    state.menu.screen = MenuScreen::CreateWorld;
                                }
                                if source_button(ui, "НАЗАД", [150.0, 40.0]).clicked() {
                                    state.menu.screen = MenuScreen::MainMenu;
                                }
                            });
                        });
                });
        }
        MenuScreen::CreateWorld => {
            egui::Area::new(Id::new("create_world"))
                .anchor(Align2::CENTER_CENTER, egui::Vec2::ZERO)
                .show(ctx, |ui| {
                    egui::Frame::none()
                        .fill(Color32::from_rgba_unmultiplied(28, 32, 36, 248))
                        .stroke(Stroke::new(1.0, Color32::from_rgb(105, 113, 119)))
                        .inner_margin(egui::Margin::same(22.0))
                        .rounding(egui::Rounding::same(0.0))
                        .show(ui, |ui| {
                            ui.set_width(430.0);
                            ui.vertical_centered(|ui| {
                                ui.label(egui::RichText::new("СОЗДАНИЕ МИРА").size(23.0).strong());
                                ui.add_space(14.0);
                                ui.label("НАЗВАНИЕ МИРА");
                                ui.add(egui::TextEdit::singleline(&mut state.menu.create_name).desired_width(350.0).hint_text("Например, Северный предел"));
                                ui.add_space(12.0);
                                ui.label(egui::RichText::new("УНИКАЛЬНЫЙ КОД МИРА").size(11.0).strong().color(Color32::from_rgb(168, 181, 190)));
                                ui.horizontal(|ui| {
                                    ui.label(egui::RichText::new(&state.menu.create_code).size(16.0).strong().monospace());
                                    if source_button(ui, "КОПИРОВАТЬ", [120.0, 30.0]).clicked() {
                                        let code = state.menu.create_code.clone();
                                        ui.output_mut(|output| output.copied_text = code);
                                    }
                                });
                                ui.label(egui::RichText::new("Код создаётся один раз и не меняется.").size(10.0).color(Color32::from_rgb(143, 155, 164)));
                                ui.add_space(16.0);
                                if source_button(ui, "СОЗДАТЬ МИР", [350.0, 42.0]).clicked() && !state.menu.create_name.trim().is_empty() {
                                    state.menu.action = Some(MenuAction::CreateWorld {
                                        name: state.menu.create_name.trim().to_string(),
                                        code: state.menu.create_code.clone(),
                                        seed: state.menu.create_seed,
                                    });
                                }
                                if source_button(ui, "ОТМЕНА", [350.0, 36.0]).clicked() {
                                    state.menu.screen = MenuScreen::WorldList;
                                }
                            });
                        });
                });
        }
        MenuScreen::RenameWorld => {
            egui::Area::new(Id::new("rename_world"))
                .anchor(Align2::CENTER_CENTER, egui::Vec2::ZERO)
                .show(ctx, |ui| {
                    egui::Frame::none()
                        .fill(Color32::from_rgba_unmultiplied(28, 32, 36, 248))
                        .stroke(Stroke::new(1.0, Color32::from_rgb(105, 113, 119)))
                        .inner_margin(egui::Margin::same(22.0))
                        .rounding(egui::Rounding::same(0.0))
                        .show(ui, |ui| {
                            ui.set_width(430.0);
                            ui.vertical_centered(|ui| {
                                ui.label(egui::RichText::new("ИЗМЕНИТЬ МИР").size(23.0).strong());
                                ui.add_space(14.0);
                                ui.label("НАЗВАНИЕ МИРА");
                                ui.add(egui::TextEdit::singleline(&mut state.menu.rename_name).desired_width(350.0));
                                ui.add_space(12.0);
                                ui.label(egui::RichText::new("КОД МИРА — НЕИЗМЕНЯЕМЫЙ").size(11.0).color(Color32::from_rgb(168, 181, 190)));
                                ui.horizontal(|ui| {
                                    ui.label(egui::RichText::new(&state.menu.selected_code).monospace());
                                    if source_button(ui, "КОПИРОВАТЬ", [120.0, 30.0]).clicked() {
                                        let code = state.menu.selected_code.clone();
                                        ui.output_mut(|output| output.copied_text = code);
                                    }
                                });
                                ui.add_space(16.0);
                                if source_button(ui, "СОХРАНИТЬ НАЗВАНИЕ", [350.0, 40.0]).clicked() && !state.menu.rename_name.trim().is_empty() {
                                    state.menu.action = Some(MenuAction::RenameWorld {
                                        code: state.menu.selected_code.clone(),
                                        name: state.menu.rename_name.trim().to_string(),
                                    });
                                }
                                if source_button(ui, "ОТМЕНА", [350.0, 36.0]).clicked() {
                                    state.menu.screen = MenuScreen::WorldList;
                                }
                            });
                        });
                });
        }
        MenuScreen::MainSettings | MenuScreen::PauseSettings => {
            let from_pause = screen == MenuScreen::PauseSettings;
            egui::Area::new(Id::new("settings_menu"))
                .anchor(Align2::CENTER_CENTER, egui::Vec2::ZERO)
                .show(ctx, |ui| {
                    egui::Frame::none()
                        .fill(Color32::from_rgba_unmultiplied(28, 32, 36, 248))
                        .stroke(Stroke::new(1.0, Color32::from_rgb(105, 113, 119)))
                        .inner_margin(egui::Margin::same(20.0))
                        .rounding(egui::Rounding::same(0.0))
                        .show(ui, |ui| {
                            ui.set_width(390.0);
                            ui.vertical_centered(|ui| {
                                ui.label(egui::RichText::new("НАСТРОЙКИ").size(24.0).strong());
                                ui.add_space(14.0);
                                draw_settings_contents(ui, state.settings);
                                ui.add_space(12.0);
                                if source_button(ui, "НАЗАД", [320.0, 38.0]).clicked() {
                                    state.menu.screen = if from_pause { MenuScreen::Pause } else { MenuScreen::MainMenu };
                                }
                            });
                        });
                });
        }
        MenuScreen::Pause => {
            egui::Area::new(Id::new("pause_menu"))
                .anchor(Align2::CENTER_CENTER, egui::Vec2::ZERO)
                .show(ctx, |ui| {
                    egui::Frame::none()
                        .fill(Color32::from_rgba_unmultiplied(28, 32, 36, 246))
                        .stroke(Stroke::new(1.0, Color32::from_rgb(105, 113, 119)))
                        .inner_margin(egui::Margin::same(20.0))
                        .rounding(egui::Rounding::same(0.0))
                        .show(ui, |ui| {
                            ui.set_width(390.0);
                            ui.vertical_centered(|ui| {
                                ui.label(egui::RichText::new("FROSTFALL").size(27.0).strong());
                                ui.label(egui::RichText::new("МЕНЮ ПАУЗЫ").size(13.0).color(Color32::from_rgb(174, 183, 190)));
                                ui.add_space(18.0);
                                if source_button(ui, "ПРОДОЛЖИТЬ ИГРУ", [320.0, 40.0]).clicked() {
                                    state.menu.screen = MenuScreen::InGame;
                                }
                                if source_button(ui, "НАСТРОЙКИ", [320.0, 40.0]).clicked() {
                                    state.menu.screen = MenuScreen::PauseSettings;
                                }
                                if source_button(ui, "СОХРАНИТЬ И ВЫЙТИ", [320.0, 40.0]).clicked() {
                                    state.menu.action = Some(MenuAction::SaveAndExit);
                                }
                                ui.add_space(8.0);
                                ui.label(egui::RichText::new("WASD — движение    Мышь — обзор").size(11.0).color(Color32::from_rgb(165, 174, 181)));
                            });
                        });
                });
        }
        MenuScreen::InGame | MenuScreen::Snapshot => {}
    }
}

fn draw_settings_contents(ui: &mut egui::Ui, settings: &mut Settings) {
    source_slider(ui, "ЧУВСТВИТЕЛЬНОСТЬ МЫШИ", &mut settings.sensitivity, 0.03..=0.35, 0.01, 2);
    source_slider(ui, "ГРОМКОСТЬ ЗВУКА", &mut settings.volume, 0.0..=1.0, 0.01, 2);
    source_slider(ui, "КАЧЕСТВО СНЕГА", &mut settings.snow_quality, 0.1..=1.0, 0.05, 2);
    source_slider(ui, "ДАЛЬНОСТЬ ПРОРИСОВКИ", &mut settings.render_distance, 35.0..=150.0, 1.0, 0);
    source_slider(ui, "ПОЛЕ ЗРЕНИЯ", &mut settings.fov, 65.0..=110.0, 1.0, 0);
}

fn source_button(ui: &mut egui::Ui, label: &str, size: [f32; 2]) -> egui::Response {
    ui.add_sized(
        size,
        egui::Button::new(egui::RichText::new(label).size(14.0).strong())
            .fill(Color32::from_rgb(66, 71, 76))
            .stroke(Stroke::new(1.0, Color32::from_rgb(132, 139, 145)))
            .rounding(egui::Rounding::same(0.0)),
    )
}

fn source_slider(
    ui: &mut egui::Ui,
    label: &str,
    value: &mut f32,
    range: std::ops::RangeInclusive<f32>,
    step: f64,
    decimals: usize,
) {
    ui.vertical(|ui| {
        ui.set_width(340.0);
        ui.label(egui::RichText::new(label).size(12.0).strong().color(Color32::from_rgb(211, 218, 223)));
        ui.horizontal(|ui| {
            let response = ui.add_sized(
                [260.0, 20.0],
                egui::Slider::new(value, range.clone()).show_value(false),
            );
            let min = *range.start();
            let max = *range.end();
            for index in 0..11 {
                let x = response.rect.left() + response.rect.width() * index as f32 / 10.0;
                let y = response.rect.bottom() - 1.0;
                ui.painter().line_segment(
                    [egui::pos2(x, y), egui::pos2(x, y + if index % 5 == 0 { 5.0 } else { 3.0 })],
                    Stroke::new(1.0, Color32::from_rgb(155, 163, 169)),
                );
            }
            ui.add_sized(
                [66.0, 22.0],
                egui::DragValue::new(value)
                    .speed(step)
                    .range(min..=max)
                    .fixed_decimals(decimals),
            );
        });
    });
}
