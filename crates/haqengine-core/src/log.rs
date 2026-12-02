//! A small log file that rolls over at a size cap, keeping one previous file. Never fails and never
//! panics: any I/O error turns it off.

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

/// Size at which the log moves to `<name>.1` (replacing the previous one) and a new log starts.
pub const LOG_CAP_BYTES: u64 = 1_048_576;

struct Sink {
    path: PathBuf,
    file: File,
    cap: u64,
}

impl Sink {
    /// Rolls the file over until `len` more bytes fit under the cap. Two rounds at most: one to
    /// follow another process's rollover, one to roll the file it followed into.
    fn make_room(&mut self, len: u64) -> bool {
        for _ in 0..2 {
            match self.file.metadata() {
                Ok(m) if m.len() > 0 && m.len() + len > self.cap => {
                    if self.roll().is_err() {
                        return false;
                    }
                }
                Ok(_) => return true,
                Err(_) => return false,
            }
        }
        true
    }

    /// Moves the full log aside and opens a fresh one. When another process already did that,
    /// only follows it to the new file.
    fn roll(&mut self) -> std::io::Result<()> {
        if still_at_path(&self.file, &self.path) {
            std::fs::rename(&self.path, previous_path(&self.path))?;
        }
        self.file = open_append(&self.path)?;
        Ok(())
    }
}

fn open_append(path: &Path) -> std::io::Result<File> {
    OpenOptions::new().create(true).append(true).open(path)
}

/// `<name>.1` next to `path`.
pub fn previous_path(path: &Path) -> PathBuf {
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(".1");
    path.with_file_name(name)
}

#[cfg(unix)]
fn still_at_path(file: &File, path: &Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    match (file.metadata(), std::fs::metadata(path)) {
        (Ok(a), Ok(b)) => a.dev() == b.dev() && a.ino() == b.ino(),
        _ => false,
    }
}

#[cfg(not(unix))]
fn still_at_path(_: &File, path: &Path) -> bool {
    path.exists()
}

/// Appends timestamped lines to one file, rolling it over at a size cap. Several processes may
/// share the file; each follows a rollover done by another.
pub struct Logger {
    sink: Mutex<Option<Sink>>,
}

impl Logger {
    /// Opens (or creates) the log at `path`. With `None`, or on any error, the logger is off.
    pub fn open(path: Option<&Path>, cap_bytes: u64) -> Logger {
        let sink = path.and_then(|p| {
            if let Some(parent) = p.parent() {
                std::fs::create_dir_all(parent).ok()?;
            }
            let file = open_append(p).ok()?;
            Some(Sink { path: p.to_path_buf(), file, cap: cap_bytes })
        });
        Logger { sink: Mutex::new(sink) }
    }

    /// A logger that writes nothing.
    pub fn disabled() -> Logger {
        Logger { sink: Mutex::new(None) }
    }

    /// Writes one line, rolling the file over first when the line would pass the cap. Does
    /// nothing when the logger is off.
    pub fn log(&self, msg: &str) {
        let mut guard = self.sink.lock().unwrap_or_else(|e| e.into_inner());
        let Some(sink) = guard.as_mut() else { return };
        let secs = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
        let line = format!("{secs} {} {msg}\n", std::process::id());
        let ok = sink.make_room(line.len() as u64) && sink.file.write_all(line.as_bytes()).is_ok();
        if !ok {
            *guard = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("haqengine-test-{}-{}", std::process::id(), name));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn logger_writes_lines_and_creates_parent() {
        let path = scratch("write").join("sub").join("a.log");
        let log = Logger::open(Some(&path), LOG_CAP_BYTES);
        log.log("hello");
        let text = fs::read_to_string(&path).unwrap();
        assert!(text.ends_with(" hello\n"), "{text:?}");
    }

    fn old_log(path: &Path) -> PathBuf {
        path.with_file_name(format!("{}.1", path.file_name().unwrap().to_string_lossy()))
    }

    #[test]
    fn logger_rolls_over_at_cap_and_keeps_logging() {
        let path = scratch("roll").join("a.log");
        let log = Logger::open(Some(&path), 64);
        for i in 0..100 {
            log.log(&format!("line {i:03}"));
        }
        let text = fs::read_to_string(&path).unwrap();
        assert!(text.len() as u64 <= 64, "len {}", text.len());
        assert!(text.ends_with(" line 099\n"), "{text:?}");
        assert!(fs::read_to_string(old_log(&path)).unwrap().contains(" line "));
        assert!(!text.contains("limit"));
    }

    #[test]
    fn logger_keeps_one_old_log() {
        let path = scratch("one-old").join("a.log");
        let log = Logger::open(Some(&path), 64);
        for _ in 0..200 {
            log.log("0123456789");
        }
        let names: Vec<String> =
            fs::read_dir(path.parent().unwrap()).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
        let mut names = names;
        names.sort();
        assert_eq!(names, ["a.log", "a.log.1"]);
    }

    #[test]
    fn logger_starts_fresh_when_the_file_is_already_full() {
        let path = scratch("full").join("a.log");
        fs::write(&path, "x".repeat(100)).unwrap();
        let log = Logger::open(Some(&path), 64);
        log.log("first");
        assert!(fs::read_to_string(&path).unwrap().ends_with(" first\n"));
        assert_eq!(fs::read_to_string(old_log(&path)).unwrap(), "x".repeat(100));
    }

    #[test]
    fn another_process_follows_the_new_log_after_a_rollover() {
        let path = scratch("two").join("a.log");
        let a = Logger::open(Some(&path), 64);
        let b = Logger::open(Some(&path), 64);
        for _ in 0..10 {
            a.log("0123456789");
        }
        b.log("from-b");
        a.log("from-a");
        let text = fs::read_to_string(&path).unwrap();
        assert!(text.contains(" from-b\n") && text.contains(" from-a\n"), "{text:?}");
        assert!(!fs::read_to_string(old_log(&path)).unwrap().contains("from-"));
    }

    #[test]
    fn logger_unwritable_path_is_silent() {
        let dir = scratch("unwritable");
        let file = dir.join("file.txt");
        fs::write(&file, "x").unwrap();
        let log = Logger::open(Some(&file.join("a.log")), LOG_CAP_BYTES);
        log.log("x");
        Logger::disabled().log("x");
        Logger::open(None, LOG_CAP_BYTES).log("x");
    }
}
