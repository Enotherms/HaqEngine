//! The display refresh rate, read from when consecutive presents reach the screen.

use std::collections::VecDeque;
use std::time::Instant;

/// Intervals remembered; older ones are forgotten so a rate change shows within a few seconds.
pub const REFRESH_SAMPLES: usize = 120;
/// Intervals needed before a rate is reported.
pub const REFRESH_MIN_SAMPLES: usize = 30;
/// Intervals up to this multiple of the low percentile count as one refresh.
pub const CLUSTER_SPREAD: f32 = 1.25;
/// One-refresh intervals needed before a rate is reported.
pub const CLUSTER_MIN_SAMPLES: usize = 10;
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

    /// The refresh rate in whole hertz, once enough intervals are known. Under FIFO no two
    /// presents reach the screen less than one refresh apart, while gaps between bursts are longer:
    /// the rate comes from the mean of the shortest cluster (intervals within
    /// [`CLUSTER_SPREAD`] of the low percentile).
    pub fn hz(&self) -> Option<u32> {
        if self.intervals.len() < REFRESH_MIN_SAMPLES {
            return None;
        }
        let mut sorted: Vec<f32> = self.intervals.iter().copied().collect();
        sorted.sort_by(f32::total_cmp);
        let low = sorted[sorted.len() / 5];
        let cluster: Vec<f32> = sorted.iter().copied().filter(|&ms| ms <= low * CLUSTER_SPREAD).collect();
        if cluster.len() < CLUSTER_MIN_SAMPLES {
            return None;
        }
        let mean = cluster.iter().sum::<f32>() / cluster.len() as f32;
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
    fn bursts_with_gaps_read_the_refresh() {
        let (mut m, mut t, mut id) = (RefreshMeter::default(), Instant::now(), 0);
        for _ in 0..40 {
            feed(&mut m, &mut t, &mut id, 1, 1000.0 / 90.0);
            feed(&mut m, &mut t, &mut id, 1, 40.0 - 1000.0 / 90.0);
        }
        assert_eq!(m.hz(), Some(90), "2 presents per 40 ms at 90 Hz");
        let (mut m, mut t, mut id) = (RefreshMeter::default(), Instant::now(), 0);
        for _ in 0..30 {
            feed(&mut m, &mut t, &mut id, 2, 1000.0 / 60.0);
            feed(&mut m, &mut t, &mut id, 1, 1000.0 / 30.0);
        }
        assert_eq!(m.hz(), Some(60), "3x at 20 fps with one doubled gap");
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
