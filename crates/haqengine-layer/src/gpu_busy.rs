//! Reads the GPU's busy percent from sysfs on a thread of its own, so presents never touch a file.

use haqengine_core::load_cap::parse_busy;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

/// Time between two reads.
const READ_EVERY: Duration = Duration::from_millis(200);
/// Readings averaged.
const SAMPLES: usize = 10;
/// A reading older than this is not fresh.
const FRESH_FOR: Duration = Duration::from_secs(1);

struct Shared {
    epoch: Instant,
    average_bits: AtomicU32,
    updated_ms: AtomicU64,
}

/// The averaged busy percent, published by the reader thread.
pub struct GpuBusy {
    shared: Arc<Shared>,
}

static READER: OnceLock<Option<GpuBusy>> = OnceLock::new();

/// The process-wide reader, started on first use; `None` when no busy file exists or the thread
/// cannot start.
pub fn reader() -> Option<&'static GpuBusy> {
    READER.get_or_init(GpuBusy::start).as_ref()
}

impl GpuBusy {
    fn start() -> Option<GpuBusy> {
        let path = find_busy_file(Path::new("/sys/class/drm"))?;
        let shared = Arc::new(Shared { epoch: Instant::now(), average_bits: AtomicU32::new(0), updated_ms: AtomicU64::new(u64::MAX) });
        let theirs = Arc::clone(&shared);
        std::thread::Builder::new().name("haqengine-gpu-busy".into()).spawn(move || read_loop(&theirs, &path)).ok()?;
        Some(GpuBusy { shared })
    }

    /// The mean busy percent over the last two seconds, or `None` without a fresh reading.
    pub fn busy(&self) -> Option<f32> {
        let updated = self.shared.updated_ms.load(Ordering::Acquire);
        if updated == u64::MAX {
            return None;
        }
        let age = (self.shared.epoch.elapsed().as_millis() as u64).saturating_sub(updated);
        (Duration::from_millis(age) <= FRESH_FOR).then(|| f32::from_bits(self.shared.average_bits.load(Ordering::Acquire)))
    }
}

/// The first `card*/device/gpu_busy_percent` under `drm`.
pub fn find_busy_file(drm: &Path) -> Option<PathBuf> {
    let mut cards: Vec<PathBuf> = std::fs::read_dir(drm)
        .ok()?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("card") && !n.contains('-')))
        .collect();
    cards.sort();
    cards.into_iter().map(|c| c.join("device/gpu_busy_percent")).find(|f| f.is_file())
}

fn read_loop(shared: &Shared, path: &Path) {
    let mut samples = std::collections::VecDeque::with_capacity(SAMPLES);
    loop {
        if let Some(b) = std::fs::read_to_string(path).ok().as_deref().and_then(parse_busy) {
            if samples.len() == SAMPLES {
                samples.pop_front();
            }
            samples.push_back(b);
            let mean = samples.iter().sum::<f32>() / samples.len() as f32;
            shared.average_bits.store(mean.to_bits(), Ordering::Release);
            shared.updated_ms.store(shared.epoch.elapsed().as_millis() as u64, Ordering::Release);
        }
        std::thread::sleep(READ_EVERY);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_the_first_card_with_a_busy_file() {
        let root = std::env::temp_dir().join(format!("haqengine-drm-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        for dir in ["card0/device", "card1/device", "card1-eDP-1"] {
            std::fs::create_dir_all(root.join(dir)).expect("dir");
        }
        assert_eq!(find_busy_file(&root), None);
        std::fs::write(root.join("card1/device/gpu_busy_percent"), "42\n").expect("write");
        assert_eq!(find_busy_file(&root), Some(root.join("card1/device/gpu_busy_percent")));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn missing_drm_directory_means_no_reader() {
        assert_eq!(find_busy_file(Path::new("/nonexistent/haqengine-drm")), None);
    }
}
