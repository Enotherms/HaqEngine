//! Lowers the real-frame cap slowly while the GPU stays busier than a target, and raises it again
//! when room returns, so a saturated game holds a steady rate instead of dropping frames.

use std::time::{Duration, Instant};

/// The lowest and highest GPU busy target `HAQENGINE_LOAD_CAP` and `load_cap` accept (0 is off).
pub const LOAD_TARGET_RANGE: std::ops::RangeInclusive<u32> = 50..=98;
/// Shortest time between two decisions.
pub const DECIDE_EVERY: Duration = Duration::from_secs(2);
/// The load cap never goes below this.
pub const LOAD_FLOOR_FPS: u32 = 20;
/// Busy this far above the target lowers the cap.
pub const OVER_BY: f32 = 3.0;
/// Busy this far below the target raises it.
pub const UNDER_BY: f32 = 8.0;
/// A real-frame rate measured over windows of this length.
pub const RATE_WINDOW: Duration = Duration::from_secs(1);

/// The load cap's state.
#[derive(Debug, Clone)]
pub struct LoadCap {
    target: f32,
    cap: Option<u32>,
    last: Option<Instant>,
}

impl LoadCap {
    /// A controller aiming the GPU at `target_busy` percent.
    pub fn new(target_busy: u32) -> LoadCap {
        LoadCap { target: target_busy as f32, cap: None, last: None }
    }

    pub fn cap(&self) -> Option<u32> {
        self.cap
    }

    pub fn target(&self) -> u32 {
        self.target as u32
    }

    /// Updates the cap from the latest busy reading (`None` when no fresh reading exists), the
    /// measured real rate and the highest cap allowed (`ceiling`). Returns the cap in fps, or
    /// `None` when it is not limiting.
    pub fn decide(&mut self, now: Instant, busy: Option<f32>, real_fps: f32, ceiling: u32) -> Option<u32> {
        let Some(busy) = busy else {
            self.cap = None;
            return None;
        };
        if self.last.is_some_and(|l| now.saturating_duration_since(l) < DECIDE_EVERY) {
            return self.cap;
        }
        self.last = Some(now);
        if busy > self.target + OVER_BY {
            let base = self.cap.unwrap_or(real_fps.floor().max(0.0) as u32).min(ceiling);
            let lower = ((base as f32 * 0.95).ceil() as u32).min(base.saturating_sub(1));
            self.cap = Some(lower.max(LOAD_FLOOR_FPS));
        } else if busy < self.target - UNDER_BY {
            if let Some(c) = self.cap {
                let higher = ((c as f32 * 1.03).ceil() as u32).max(c + 1);
                self.cap = (higher < ceiling).then_some(higher);
            }
        }
        self.cap
    }
}

/// The real-frame rate over the last completed window.
#[derive(Debug, Clone, Default)]
pub struct RateMeter {
    start: Option<Instant>,
    frames: u32,
    fps: f32,
}

impl RateMeter {
    pub fn frame(&mut self, at: Instant) {
        let Some(start) = self.start else {
            self.start = Some(at);
            return;
        };
        self.frames += 1;
        let elapsed = at.saturating_duration_since(start);
        if elapsed >= RATE_WINDOW {
            self.fps = self.frames as f32 / elapsed.as_secs_f32();
            self.start = Some(at);
            self.frames = 0;
        }
    }

    pub fn fps(&self) -> f32 {
        self.fps
    }
}

/// Reads a `gpu_busy_percent` file's text.
pub fn parse_busy(text: &str) -> Option<f32> {
    text.trim().parse::<u32>().ok().filter(|&b| b <= 100).map(|b| b as f32)
}

/// The cap in force: the lower of the user's cap and the load cap; 0 when neither is set.
pub fn combined_cap(user: u32, load: Option<u32>) -> u32 {
    match (user, load) {
        (0, None) => 0,
        (0, Some(l)) => l,
        (u, None) => u,
        (u, Some(l)) => u.min(l),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn secs(s: u64) -> Duration {
        Duration::from_secs(s)
    }

    #[test]
    fn no_reading_means_no_cap() {
        let mut c = LoadCap::new(90);
        let t = Instant::now();
        assert_eq!(c.decide(t, Some(99.0), 30.0, 240), Some(29));
        assert_eq!(c.decide(t + secs(2), None, 30.0, 240), None);
    }

    #[test]
    fn overload_lowers_by_at_most_5_percent() {
        let t = Instant::now();
        let mut c = LoadCap::new(90);
        assert_eq!(c.decide(t, Some(99.0), 30.4, 240), Some(29));
        assert_eq!(c.decide(t + secs(2), Some(99.0), 29.0, 240), Some(28));
        let mut c = LoadCap::new(90);
        assert_eq!(c.decide(t, Some(99.0), 100.0, 240), Some(95));
    }

    #[test]
    fn overload_starts_from_the_user_cap_when_lower() {
        let t = Instant::now();
        let mut c = LoadCap::new(90);
        assert_eq!(c.decide(t, Some(99.0), 60.0, 30), Some(29));
    }

    #[test]
    fn floor_is_20() {
        let t = Instant::now();
        let mut c = LoadCap::new(90);
        let mut cap = None;
        for k in 0..40 {
            cap = c.decide(t + secs(2 * k), Some(100.0), 30.0, 240);
        }
        assert_eq!(cap, Some(LOAD_FLOOR_FPS));
    }

    #[test]
    fn spare_room_raises_and_releases() {
        let t = Instant::now();
        let mut c = LoadCap::new(90);
        c.decide(t, Some(99.0), 30.0, 30);
        assert_eq!(c.cap(), Some(29));
        assert_eq!(c.decide(t + secs(2), Some(70.0), 29.0, 30), None, "29 + 1 reaches the ceiling");
        let mut c = LoadCap::new(90);
        c.decide(t, Some(99.0), 50.0, 240);
        assert_eq!(c.cap(), Some(48));
        assert_eq!(c.decide(t + secs(2), Some(70.0), 47.0, 240), Some(50));
    }

    #[test]
    fn decides_at_most_every_2s() {
        let t = Instant::now();
        let mut c = LoadCap::new(90);
        assert_eq!(c.decide(t, Some(99.0), 30.0, 240), Some(29));
        assert_eq!(c.decide(t + Duration::from_millis(1900), Some(99.0), 29.0, 240), Some(29));
        assert_eq!(c.decide(t + secs(2), Some(99.0), 29.0, 240), Some(28));
    }

    #[test]
    fn deadband_holds() {
        let t = Instant::now();
        let mut c = LoadCap::new(90);
        c.decide(t, Some(99.0), 30.0, 240);
        for k in 1..10 {
            assert_eq!(c.decide(t + secs(2 * k), Some(88.0), 29.0, 240), Some(29));
        }
        let mut idle = LoadCap::new(90);
        assert_eq!(idle.decide(t, Some(10.0), 30.0, 240), None, "nothing to release");
    }

    #[test]
    fn rate_meter_counts_whole_windows() {
        let t = Instant::now();
        let mut m = RateMeter::default();
        for k in 0..=30 {
            m.frame(t + Duration::from_secs_f64(k as f64 / 30.0));
        }
        assert!((m.fps() - 30.0).abs() < 0.01, "{}", m.fps());
    }

    #[test]
    fn busy_parsing() {
        assert_eq!(parse_busy("97\n"), Some(97.0));
        assert_eq!(parse_busy("101"), None);
        assert_eq!(parse_busy("x"), None);
    }

    #[test]
    fn combined_cap_takes_the_lower() {
        assert_eq!(combined_cap(0, None), 0);
        assert_eq!(combined_cap(0, Some(27)), 27);
        assert_eq!(combined_cap(30, None), 30);
        assert_eq!(combined_cap(30, Some(27)), 27);
        assert_eq!(combined_cap(25, Some(27)), 25);
    }
}
