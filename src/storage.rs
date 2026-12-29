use crate::engine::WorldSave;
use anyhow::{Context, Result};
use std::fs;
use std::path::{Path, PathBuf};
use winit::window::Window;

fn root() -> PathBuf {
    let base = std::env::var_os("LOCALAPPDATA")
        .or_else(|| std::env::var_os("APPDATA"))
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::current_exe().ok().and_then(|path| path.parent().map(Path::to_path_buf)).unwrap_or_else(|| PathBuf::from(".")));
    base.join("Frostfall").join("worlds")
}

fn world_dir(code: &str) -> PathBuf {
    root().join(code)
}

pub fn load_worlds() -> Vec<WorldSave> {
    let mut worlds = Vec::new();
    let Ok(entries) = fs::read_dir(root()) else {
        return worlds;
    };
    for entry in entries.flatten() {
        let path = entry.path().join("world.json");
        let Ok(bytes) = fs::read(path) else {
            continue;
        };
        if let Ok(save) = serde_json::from_slice::<WorldSave>(&bytes) {
            worlds.push(save);
        }
    }
    worlds.sort_by(|a, b| b.updated_at.cmp(&a.updated_at));
    worlds
}

pub fn save_world(save: &WorldSave) -> Result<()> {
    let directory = world_dir(&save.code);
    fs::create_dir_all(&directory).with_context(|| format!("Не удалось создать папку мира {}", save.code))?;
    let data = serde_json::to_vec_pretty(save).context("Не удалось сериализовать сохранение мира")?;
    fs::write(directory.join("world.json"), data).context("Не удалось записать сохранение мира")
}

#[cfg(target_os = "windows")]
pub fn capture_window(window: &Window, code: &str) -> Option<String> {
    use raw_window_handle::{HasWindowHandle, RawWindowHandle};
    use windows_sys::Win32::Graphics::Gdi::{
        BitBlt, CreateCompatibleBitmap, CreateCompatibleDC, DeleteDC, DeleteObject, GetDC,
        GetDIBits, ReleaseDC, SelectObject, BITMAPINFO, BITMAPINFOHEADER, BI_RGB,
        DIB_RGB_COLORS, SRCCOPY,
    };

    let handle = window.window_handle().ok()?.as_raw();
    let hwnd = match handle {
        RawWindowHandle::Win32(value) => value.hwnd.get() as windows_sys::Win32::Foundation::HWND,
        _ => return None,
    };
    let size = window.inner_size();
    let width = size.width.max(1);
    let height = size.height.max(1);
    let width_i32 = i32::try_from(width).ok()?;
    let height_i32 = i32::try_from(height).ok()?;

    unsafe {
        let window_dc = GetDC(hwnd);
        if window_dc.is_null() {
            return None;
        }
        let memory_dc = CreateCompatibleDC(window_dc);
        if memory_dc.is_null() {
            ReleaseDC(hwnd, window_dc);
            return None;
        }
        let bitmap = CreateCompatibleBitmap(window_dc, width_i32, height_i32);
        if bitmap.is_null() {
            DeleteDC(memory_dc);
            ReleaseDC(hwnd, window_dc);
            return None;
        }
        let old_bitmap = SelectObject(memory_dc, bitmap);
        if old_bitmap.is_null() {
            DeleteObject(bitmap);
            DeleteDC(memory_dc);
            ReleaseDC(hwnd, window_dc);
            return None;
        }
        let copied = BitBlt(memory_dc, 0, 0, width_i32, height_i32, window_dc, 0, 0, SRCCOPY);
        let mut info: BITMAPINFO = std::mem::zeroed();
        info.bmiHeader = BITMAPINFOHEADER {
            biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
            biWidth: width_i32,
            biHeight: -height_i32,
            biPlanes: 1,
            biBitCount: 32,
            biCompression: BI_RGB,
            biSizeImage: 0,
            biXPelsPerMeter: 0,
            biYPelsPerMeter: 0,
            biClrUsed: 0,
            biClrImportant: 0,
        };
        let mut pixels = vec![0u8; width as usize * height as usize * 4];
        let lines = GetDIBits(
            memory_dc,
            bitmap,
            0,
            height,
            pixels.as_mut_ptr().cast(),
            &mut info,
            DIB_RGB_COLORS,
        );
        SelectObject(memory_dc, old_bitmap);
        DeleteObject(bitmap);
        DeleteDC(memory_dc);
        ReleaseDC(hwnd, window_dc);
        if copied == 0 || lines == 0 {
            return None;
        }
        for pixel in pixels.chunks_exact_mut(4) {
            pixel.swap(0, 2);
            pixel[3] = 255;
        }
        let image = image::RgbaImage::from_raw(width, height, pixels)?;
        let directory = world_dir(code);
        if fs::create_dir_all(&directory).is_err() {
            return None;
        }
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .ok()?
            .as_secs();
        let path = directory.join(format!("screenshot-{stamp}.png"));
        image.save(&path).ok()?;
        Some(path.to_string_lossy().to_string())
    }
}

#[cfg(not(target_os = "windows"))]
pub fn capture_window(_window: &Window, _code: &str) -> Option<String> {
    None
}
