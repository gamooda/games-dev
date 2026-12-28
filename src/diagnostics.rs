use std::backtrace::Backtrace;
use std::ffi::c_void;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

static LOG_LOCK: Mutex<()> = Mutex::new(());

#[cfg(windows)]
#[link(name = "user32")]
unsafe extern "system" {
    fn MessageBoxW(
        window: *mut c_void,
        text: *const u16,
        caption: *const u16,
        kind: u32,
    ) -> i32;
}

fn log_path() -> PathBuf {
    std::env::current_exe()
        .ok()
        .and_then(|path| path.parent().map(|parent| parent.join("crash.log")))
        .unwrap_or_else(|| PathBuf::from("crash.log"))
}

fn append_log(level: &str, message: &str) {
    let _guard = LOG_LOCK.lock().unwrap_or_else(|error| error.into_inner());
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0);
    let line = format!("[{timestamp}] [{level}] {message}\n");
    let path = log_path();
    if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(&path) {
        let _ = file.write_all(line.as_bytes());
        let _ = file.sync_all();
        return;
    }
    if let Ok(directory) = std::env::current_dir() {
        let fallback = directory.join("crash.log");
        if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(fallback) {
            let _ = file.write_all(line.as_bytes());
            let _ = file.sync_all();
        }
    }
}

pub fn log_info(message: &str) {
    append_log("INFO", message);
}

pub fn log_error(stage: &str, message: &str) {
    append_log("ERROR", &format!("{stage}: {message}"));
}

pub fn show_error(title: &str, message: &str) {
    #[cfg(windows)]
    {
        let text = message.encode_utf16().chain(std::iter::once(0)).collect::<Vec<_>>();
        let caption = title.encode_utf16().chain(std::iter::once(0)).collect::<Vec<_>>();
        unsafe {
            MessageBoxW(std::ptr::null_mut(), text.as_ptr(), caption.as_ptr(), 0x10);
        }
    }
    #[cfg(not(windows))]
    {
        eprintln!("{title}: {message}");
    }
}

pub fn report_error(title: &str, message: &str) {
    let details = format!("{message}\n\nBacktrace:\n{}", Backtrace::force_capture());
    append_log("FATAL", &format!("{title}: {details}"));
    show_error(title, message);
}

pub fn install_panic_hook() {
    std::panic::set_hook(Box::new(|info| {
        let payload = info
            .payload()
            .downcast_ref::<&str>()
            .map(|value| (*value).to_owned())
            .or_else(|| info.payload().downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "Неизвестная паника".to_owned());
        let location = info
            .location()
            .map(|location| format!("{}:{}:{}", location.file(), location.line(), location.column()))
            .unwrap_or_else(|| "Место падения неизвестно".to_owned());
        let details = format!(
            "Сообщение: {payload}\nМесто: {location}\nBacktrace:\n{}",
            Backtrace::force_capture()
        );
        append_log("PANIC", &details);
        show_error("Frostfall — критическая ошибка", &format!("{payload}\n\nМесто: {location}\n\nПодробности записаны в crash.log."));
    }));
}
