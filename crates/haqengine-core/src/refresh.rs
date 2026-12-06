//! The display refresh rate, read from when consecutive presents reach the screen.

use std::collections::VecDeque;
use std::time::Instant;

/// Intervals remembered; older ones are forgotten so a rate change shows within a few seconds.
pub const REFRESH_SAMPLES: usize = 120;
/// Intervals needed before a rate is reported.
pub const REFRESH_MIN_SAMPLES: usize = 30;
const SHORTEST_MS: f32 = 3.0;
const LONGEST_MS: f32 = 50.0;

/// Times between consecutive presents reaching the screen.
#[derive(Default)]
pub struct RefreshMeter {
    last: Option<(u64, Instant)>,
    intervals: VecDeque<f32>,
}

impl RefreshMeter {
    /// Notes that present `id` reached the screen at `at`.
    pub fn shown(&mut self, id: u64, at: Instant) {
        if let Some((last_id, last_at)) = self.last {
            let ms = at.saturating_duration_since(last_at).as_secs_f32() * 1000.0;
            if id == last_id + 1 && (SHORTEST_MS..=LONGEST_MS).contains(&ms) {
                if self.intervals.len() == REFRESH_SAMPLES {
                    self.intervals.pop_front();
                }
                self.intervals.push_back(ms);
            }
        }
        self.last = Some((id, at));
    }

    /// The refresh rate in whole hertz, from the mean of the middle half of the known intervals,
    /// once enough are known.
    pub fn hz(&self) -> Option<u32> {
        if self.intervals.len() < REFRESH_MIN_SAMPLES {
            return None;
        }
        let mut sorted: Vec<f32> = self.intervals.iter().copied().collect();
        sorted.sort_by(f32::total_cmp);
        let quarter = sorted.len() / 4;
        let middle = &sorted[quarter..sorted.len() - quarter];
        let mean = middle.iter().sum::<f32>() / middle.len() as f32;
        Some((1000.0 / mean).round() as u32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn feed(m: &mut RefreshMeter, t: &mut Instant, id: &mut u64, n: usize, ms: f64) {
        for _ in 0..n {
            *id += 1;
            *t += Duration::from_secs_f64(ms / 1000.0);
            m.shown(*id, *t);
        }
    }

    #[test]
    fn steady_60_hz_reads_60() {
        let (mut m, mut t, mut id) = (RefreshMeter::default(), Instant::now(), 0);
        feed(&mut m, &mut t, &mut id, 40, 1000.0 / 60.0);
        assert_eq!(m.hz(), Some(60));
    }

    #[test]
    fn needs_30_samples() {
        let (mut m, mut t, mut id) = (RefreshMeter::default(), Instant::now(), 0);
        feed(&mut m, &mut t, &mut id, 21, 1000.0 / 60.0);
        assert_eq!(m.hz(), None);
    }

    #[test]
    fn skipped_ids_and_long_gaps_are_ignored() {
        let (mut m, mut t) = (RefreshMeter::default(), Instant::now());
        for k in 0..40u64 {
            t += Duration::from_micros(16_667);
            m.shown(k * 2, t);
        }
        let mut id = 1000;
        feed(&mut m, &mut t, &mut id, 40, 60.0);
        assert_eq!(m.hz(), None);
    }

    #[test]
    fn follows_a_rate_change() {
        let (mut m, mut t, mut id) = (RefreshMeter::default(), Instant::now(), 0);
        feed(&mut m, &mut t, &mut id, 120, 1000.0 / 60.0);
        assert_eq!(m.hz(), Some(60));
        feed(&mut m, &mut t, &mut id, 130, 1000.0 / 40.0);
        assert_eq!(m.hz(), Some(40));
    }

    #[test]
    fn jitter_rounds_to_whole_hz() {
        let (mut m, mut t, mut id) = (RefreshMeter::default(), Instant::now(), 0);
        for k in 0..60 {
            let ms = 1000.0 / 90.0 + if k % 2 == 0 { 0.4 } else { -0.4 };
            feed(&mut m, &mut t, &mut id, 1, ms);
        }
        assert_eq!(m.hz(), Some(90));
    }
}
