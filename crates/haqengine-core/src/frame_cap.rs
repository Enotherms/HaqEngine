//! A real-frame cap held by the engine: each frame is released on an absolute deadline one interval
//! after the last, so the rate stays even; a frame that is already late is never held back.

use std::time::{Duration, Instant};

/// The lowest and highest cap `HAQENGINE_CAP` and `cap` accept (0 turns the cap off).
pub const CAP_RANGE: std::ops::RangeInclusive<u32> = 10..=240;

/// Releases real frames at most `fps` times a second.
#[derive(Debug, Clone)]
pub struct FrameCap {
    interval: Duration,
    next: Option<Instant>,
}

impl FrameCap {
    /// A cap at `fps` frames a second (at least 1).
    pub fn new(fps: u32) -> FrameCap {
        FrameCap { interval: interval(fps), next: None }
    }

    pub fn fps(&self) -> u32 {
        (1.0 / self.interval.as_secs_f64()).round() as u32
    }

    /// Changes the rate; the next deadline stays where it is, so a change never releases a burst.
    pub fn set_fps(&mut self, fps: u32) {
        self.interval = interval(fps);
    }

    /// Moves the pending deadline later, so the screen has less queued ahead of the next frame.
    pub fn delay(&mut self, by: Duration) {
        if let Some(next) = self.next.as_mut() {
            *next += by;
        }
    }

    /// How long to hold the frame arriving at `now`, and moves the deadline on.
    pub fn wait(&mut self, now: Instant) -> Duration {
        let Some(next) = self.next else {
            self.next = Some(now + self.interval);
            return Duration::ZERO;
        };
        if now > next + self.interval {
            self.next = Some(now + self.interval);
            return Duration::ZERO;
        }
        self.next = Some(next + self.interval);
        next.saturating_duration_since(now)
    }
}

/// A wait for the screen this short is left alone.
const SCREEN_WAIT_SLACK: Duration = Duration::from_millis(2);
const MAX_DRAIN_STEP: Duration = Duration::from_millis(1);

/// How much later to make the next deadline after waiting `acquire_wait` for a free image: a
/// quarter of the excess over the slack, one millisecond at most. It never moves a deadline
/// earlier, so the frame rate cannot rise above the cap.
pub fn drain_delay(acquire_wait: Duration) -> Duration {
    (acquire_wait.saturating_sub(SCREEN_WAIT_SLACK) / 4).min(MAX_DRAIN_STEP)
}

fn interval(fps: u32) -> Duration {
    Duration::from_secs_f64(1.0 / fps.max(1) as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ms(v: f64) -> Duration {
        Duration::from_secs_f64(v / 1000.0)
    }

    fn close(a: Duration, b: Duration) -> bool {
        a.abs_diff(b) < Duration::from_micros(2)
    }

    #[test]
    fn delay_moves_the_pending_deadline() {
        let t0 = Instant::now();
        let mut c = FrameCap::new(50);
        c.delay(ms(5.0));
        assert_eq!(c.wait(t0), Duration::ZERO, "no deadline yet to move");
        c.delay(ms(3.0));
        let w = c.wait(t0 + ms(10.0));
        assert!(close(w, ms(13.0)), "{w:?}");
    }

    #[test]
    fn short_screen_waits_do_not_delay_the_cap() {
        assert_eq!(drain_delay(ms(0.0)), Duration::ZERO);
        assert_eq!(drain_delay(ms(2.0)), Duration::ZERO);
    }

    #[test]
    fn long_screen_waits_delay_the_cap_in_small_steps() {
        assert!(close(drain_delay(ms(4.0)), ms(0.5)));
        assert!(close(drain_delay(ms(10.0)), ms(1.0)));
        assert!(close(drain_delay(ms(100.0)), ms(1.0)));
    }

    #[test]
    fn first_frame_does_not_wait() {
        let mut c = FrameCap::new(30);
        assert_eq!(c.wait(Instant::now()), Duration::ZERO);
    }

    #[test]
    fn fast_game_is_held_to_the_interval() {
        let t0 = Instant::now();
        let mut c = FrameCap::new(30);
        c.wait(t0);
        let mut t = t0;
        for k in 1..=10 {
            t += ms(10.0);
            let w = c.wait(t);
            assert!(close((t + w) - t0, ms(33.333_333 * k as f64)), "frame {k}");
            t += w;
        }
    }

    #[test]
    fn slightly_late_frame_keeps_phase() {
        let t0 = Instant::now();
        let mut c = FrameCap::new(30);
        c.wait(t0);
        assert_eq!(c.wait(t0 + ms(40.0)), Duration::ZERO);
        let w = c.wait(t0 + ms(50.0));
        assert!(close(w, ms(66.666_667 - 50.0)), "{w:?}");
    }

    #[test]
    fn very_late_frame_rebases() {
        let t0 = Instant::now();
        let mut c = FrameCap::new(30);
        c.wait(t0);
        assert_eq!(c.wait(t0 + ms(200.0)), Duration::ZERO);
        let w = c.wait(t0 + ms(210.0));
        assert!(close(w, ms(233.333_333 - 210.0)), "{w:?}");
    }

    #[test]
    fn slower_game_never_waits() {
        let t0 = Instant::now();
        let mut c = FrameCap::new(30);
        let mut t = t0;
        for _ in 0..50 {
            assert_eq!(c.wait(t), Duration::ZERO);
            t += ms(40.0);
        }
    }

    #[test]
    fn fps_change_keeps_deadline() {
        let t0 = Instant::now();
        let mut c = FrameCap::new(30);
        c.wait(t0);
        c.set_fps(20);
        assert_eq!(c.fps(), 20);
        let w = c.wait(t0 + ms(5.0));
        assert!(close(w, ms(33.333_333 - 5.0)), "the pending deadline holds: {w:?}");
        let w = c.wait(t0 + ms(40.0));
        assert!(close(w, ms(83.333_333 - 40.0)), "then the new interval: {w:?}");
    }
}
