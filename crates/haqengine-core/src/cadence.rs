//! Chooses the whole multiplier whose real frame rate (refresh / m) the game holds, so every shown
//! frame lands one refresh after the last. Each real frame still gets exactly m - 1 generated
//! frames; only m changes, and only after whole windows of evidence.

use crate::pacing::MAX_MULTIPLIER;
use std::collections::VecDeque;
use std::time::{Duration, Instant};

/// Real frames are judged in windows of this length.
pub const WINDOW: Duration = Duration::from_secs(1);
/// A pause longer than this (loading, a menu, the game hidden) restarts the evidence.
pub const GAP: Duration = Duration::from_millis(250);
/// Shortest time between two step changes. Ending a failed trial is not held back.
pub const MIN_HOLD: Duration = Duration::from_secs(2);
/// A window whose rate is below this share of the needed rate misses it.
pub const MISS: f32 = 0.93;
/// A window at or above this share of the needed rate holds it.
pub const HOLD: f32 = 0.97;
/// A lower multiplier is tried only when the game's own work fits in this share of its frame time.
pub const WORK_ROOM: f32 = 0.85;
/// A lower multiplier counts as kept only after holding this long; stepping back up sooner counts
/// as a failed trial, so a game that hovers between two rates does not flip back and forth.
pub const KEPT_AFTER: Duration = Duration::from_secs(20);
/// Wait after each failed trial, by failure count (the last repeats).
pub const BACKOFF: [Duration; 4] = [Duration::from_secs(5), Duration::from_secs(15), Duration::from_secs(30), Duration::from_secs(60)];

const MIN_MULTIPLIER: u32 = 2;
const MISSES_TO_STEP_UP: u32 = 2;
const HOLDS_TO_TRY_DOWN: usize = 3;
const PASSES_TO_ACCEPT: u32 = 2;
const REFRESH_SLACK_HZ: u32 = 2;

/// A multiplier change and the window that caused it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Change {
    pub from: u32,
    pub to: u32,
    pub real_fps: f32,
    pub need_fps: f32,
    /// A lower multiplier on trial: it returns if the game cannot hold it.
    pub trial: bool,
}

struct Trial {
    from: u32,
    passes: u32,
    /// The first window after the switch is still the game adjusting to the new pace.
    settling: bool,
}

/// Per-swapchain multiplier choice, fed once per real frame.
pub struct Ladder {
    max: u32,
    m: u32,
    refresh: u32,
    last_frame: Option<Instant>,
    window_start: Option<Instant>,
    frames: u32,
    work_ms: Vec<f32>,
    rates: VecDeque<f32>,
    misses: u32,
    last_change: Option<Instant>,
    trial: Option<Trial>,
    failures: u32,
    retry_at: Option<Instant>,
    /// When the last trial passed; until `KEPT_AFTER` later, stepping back up is a failure.
    accepted_at: Option<Instant>,
}

impl Ladder {
    /// A ladder from 2 to `max` (at most [`MAX_MULTIPLIER`]) starting at `start`.
    pub fn new(max: u32, start: u32) -> Ladder {
        let max = max.clamp(MIN_MULTIPLIER, MAX_MULTIPLIER);
        Ladder {
            max,
            m: start.clamp(MIN_MULTIPLIER, max),
            refresh: 0,
            last_frame: None,
            window_start: None,
            frames: 0,
            work_ms: Vec::new(),
            rates: VecDeque::new(),
            misses: 0,
            last_change: None,
            trial: None,
            failures: 0,
            retry_at: None,
            accepted_at: None,
        }
    }

    pub fn multiplier(&self) -> u32 {
        self.m
    }

    fn restart_evidence(&mut self, at: Option<Instant>) {
        self.window_start = at;
        self.frames = 0;
        self.work_ms.clear();
        self.rates.clear();
        self.misses = 0;
    }

    /// Notes a real frame presented at `at` after `work` of the game's own time, with the display
    /// at `refresh_hz`. Returns the change when the multiplier moves.
    pub fn frame(&mut self, at: Instant, work: Duration, refresh_hz: u32) -> Option<Change> {
        if refresh_hz == 0 {
            return None;
        }
        if self.refresh.abs_diff(refresh_hz) >= REFRESH_SLACK_HZ {
            self.refresh = refresh_hz;
            self.restart_evidence(None);
        }
        let stalled = self.last_frame.is_some_and(|l| at.saturating_duration_since(l) > GAP);
        self.last_frame = Some(at);
        if stalled {
            self.restart_evidence(Some(at));
            return None;
        }
        let Some(start) = self.window_start else {
            self.window_start = Some(at);
            return None;
        };
        self.frames += 1;
        self.work_ms.push(work.as_secs_f32() * 1000.0);
        let elapsed = at.saturating_duration_since(start);
        if elapsed < WINDOW {
            return None;
        }
        let rate = self.frames as f32 / elapsed.as_secs_f32();
        let work_ms = median(&mut self.work_ms);
        self.window_start = Some(at);
        self.frames = 0;
        self.work_ms.clear();
        self.judge(at, rate, work_ms)
    }

    fn need(&self, m: u32) -> f32 {
        self.refresh as f32 / m as f32
    }

    fn judge(&mut self, at: Instant, rate: f32, work_ms: f32) -> Option<Change> {
        let need = self.need(self.m);
        if let Some(trial) = self.trial.as_mut() {
            if trial.settling {
                trial.settling = false;
                return None;
            }
            if rate < MISS * need {
                let to = trial.from;
                self.trial = None;
                self.failures += 1;
                self.retry_at = Some(at + BACKOFF[(self.failures as usize - 1).min(BACKOFF.len() - 1)]);
                return Some(self.change(at, to, rate, false));
            }
            trial.passes += 1;
            if trial.passes >= PASSES_TO_ACCEPT {
                self.trial = None;
                self.accepted_at = Some(at);
            }
            return None;
        }
        if self.accepted_at.is_some_and(|a| at.saturating_duration_since(a) >= KEPT_AFTER) {
            self.accepted_at = None;
            self.failures = 0;
        }
        if self.rates.len() == HOLDS_TO_TRY_DOWN {
            self.rates.pop_front();
        }
        self.rates.push_back(rate);
        self.misses = if rate < MISS * need { self.misses + 1 } else { 0 };
        let held = self.last_change.is_none_or(|c| at.saturating_duration_since(c) >= MIN_HOLD);
        if !held {
            return None;
        }
        if self.misses >= MISSES_TO_STEP_UP && self.m < self.max {
            if self.accepted_at.take().is_some() {
                self.failures += 1;
                self.retry_at = Some(at + BACKOFF[(self.failures as usize - 1).min(BACKOFF.len() - 1)]);
            }
            return Some(self.change(at, self.m + 1, rate, false));
        }
        let holding = self.rates.len() == HOLDS_TO_TRY_DOWN && self.rates.iter().all(|&r| r >= HOLD * need);
        let lower_frame_ms = 1000.0 / self.need(self.m - 1).max(f32::MIN_POSITIVE);
        let room = work_ms < WORK_ROOM * lower_frame_ms;
        let may_retry = self.retry_at.is_none_or(|r| at >= r);
        if self.m > MIN_MULTIPLIER && holding && room && may_retry {
            self.trial = Some(Trial { from: self.m, passes: 0, settling: true });
            return Some(self.change(at, self.m - 1, rate, true));
        }
        None
    }

    fn change(&mut self, at: Instant, to: u32, rate: f32, trial: bool) -> Change {
        let c = Change { from: self.m, to, real_fps: rate, need_fps: self.need(to), trial };
        self.m = to;
        self.last_change = Some(at);
        self.rates.clear();
        self.misses = 0;
        c
    }
}

fn median(values: &mut [f32]) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(f32::total_cmp);
    values[values.len() / 2]
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Run {
        ladder: Ladder,
        t: Instant,
        changes: Vec<(Duration, Change)>,
        began: Instant,
    }

    impl Run {
        fn new(max: u32, start: u32) -> Run {
            let t = Instant::now();
            Run { ladder: Ladder::new(max, start), t, changes: Vec::new(), began: t }
        }
        fn feed(&mut self, fps: f64, secs: f64, work_ms: f64, hz: u32) {
            let step = Duration::from_secs_f64(1.0 / fps);
            let n = (secs * fps).round() as usize;
            for _ in 0..n {
                self.t += step;
                if let Some(c) = self.ladder.frame(self.t, Duration::from_secs_f64(work_ms / 1000.0), hz) {
                    self.changes.push((self.t - self.began, c));
                }
            }
        }
        fn feed_to(&mut self, fps: f64, until: Duration, work_ms: f64, hz: u32) {
            let left = until.saturating_sub(self.t - self.began).as_secs_f64();
            self.feed(fps, left, work_ms, hz);
        }
        fn feed_until_change(&mut self, fps: f64, max_secs: f64, work_ms: f64, hz: u32) -> Option<(Duration, Change)> {
            let before = self.changes.len();
            let step = Duration::from_secs_f64(1.0 / fps);
            for _ in 0..(max_secs * fps).round() as usize {
                self.t += step;
                if let Some(c) = self.ladder.frame(self.t, Duration::from_secs_f64(work_ms / 1000.0), hz) {
                    self.changes.push((self.t - self.began, c));
                }
                if self.changes.len() > before {
                    return self.changes.last().copied();
                }
            }
            None
        }
        fn pause(&mut self, d: Duration) {
            self.t += d;
        }
        fn moves(&self) -> Vec<(u32, u32, bool)> {
            self.changes.iter().map(|(_, c)| (c.from, c.to, c.trial)).collect()
        }
    }

    #[test]
    fn holds_2x_when_game_keeps_30_at_60hz() {
        let mut r = Run::new(3, 2);
        r.feed(30.0, 10.0, 25.0, 60);
        assert!(r.changes.is_empty());
        assert_eq!(r.ladder.multiplier(), 2);
    }

    #[test]
    fn steps_up_when_game_cannot_hold() {
        let mut r = Run::new(3, 2);
        r.feed(27.0, 4.0, 36.0, 60);
        assert_eq!(r.moves(), [(2, 3, false)]);
        let (at, c) = r.changes[0];
        assert!(at <= Duration::from_millis(3100), "stepped at {at:?}");
        assert!((c.need_fps - 20.0).abs() < 1e-3);
        r.feed(20.0, 10.0, 36.0, 60);
        assert_eq!(r.moves(), [(2, 3, false)]);
    }

    #[test]
    fn never_above_max() {
        let mut r = Run::new(2, 2);
        r.feed(15.0, 10.0, 60.0, 60);
        assert!(r.changes.is_empty());
        let mut r = Run::new(9, 9);
        assert_eq!(r.ladder.multiplier(), MAX_MULTIPLIER);
        r.feed(10.0, 10.0, 90.0, 60);
        assert!(r.changes.is_empty());
    }

    #[test]
    fn stall_is_not_a_miss() {
        let mut r = Run::new(3, 2);
        r.feed(30.0, 1.5, 25.0, 60);
        r.pause(Duration::from_millis(400));
        r.feed(30.0, 0.9, 25.0, 60);
        r.pause(Duration::from_millis(400));
        r.feed(30.0, 3.0, 25.0, 60);
        assert!(r.changes.is_empty());
    }

    #[test]
    fn tries_down_when_work_leaves_room() {
        let mut r = Run::new(3, 3);
        r.feed(20.0, 3.1, 12.0, 60);
        assert_eq!(r.moves(), [(3, 2, true)]);
        assert_eq!(r.ladder.multiplier(), 2);
    }

    #[test]
    fn no_trial_when_work_needs_the_time() {
        let mut r = Run::new(3, 3);
        r.feed(20.0, 10.0, 33.0, 60);
        assert!(r.changes.is_empty());
    }

    #[test]
    fn failed_trial_returns_and_backs_off() {
        let ms = Duration::from_millis;
        let mut r = Run::new(3, 3);
        r.feed(20.0, 3.1, 12.0, 60);
        assert_eq!(r.moves(), [(3, 2, true)]);
        let tried = r.changes[0].0;
        r.feed(26.0, 2.5, 12.0, 60);
        assert_eq!(r.moves(), [(3, 2, true), (2, 3, false)]);
        let back = r.changes[1].0;
        assert!(back - tried <= ms(2100), "the window after the switch settles, the next one decides");
        r.feed_to(20.0, back + BACKOFF[0] - ms(100), 12.0, 60);
        assert_eq!(r.changes.len(), 2, "no trial inside the 5 s back-off");
        let (at, c) = r.feed_until_change(20.0, 2.0, 12.0, 60).expect("trial after the back-off");
        assert!(c.trial && at - back >= BACKOFF[0]);
        r.feed(26.0, 2.5, 12.0, 60);
        assert_eq!(r.changes.len(), 4);
        let back2 = r.changes[3].0;
        r.feed_to(20.0, back2 + BACKOFF[1] - ms(100), 12.0, 60);
        assert_eq!(r.changes.len(), 4, "second failure waits 15 s");
        let (at, c) = r.feed_until_change(20.0, 2.0, 12.0, 60).expect("trial after the longer back-off");
        assert!(c.trial && at - back2 >= BACKOFF[1]);
    }

    #[test]
    fn the_window_right_after_a_trial_switch_is_not_judged() {
        let mut r = Run::new(3, 3);
        r.feed(20.0, 3.1, 12.0, 60);
        assert_eq!(r.moves(), [(3, 2, true)]);
        r.feed(21.0, 1.0, 12.0, 60);
        r.feed(30.0, 4.0, 12.0, 60);
        assert_eq!(r.moves(), [(3, 2, true)], "the game needed a second to speed up; the trial still passes");
        assert_eq!(r.ladder.multiplier(), 2);
    }

    #[test]
    fn accepted_trial_clears_failures() {
        let ms = Duration::from_millis;
        let mut r = Run::new(3, 3);
        r.feed(20.0, 3.1, 12.0, 60);
        r.feed(26.0, 2.5, 12.0, 60);
        let back = r.changes[1].0;
        r.feed_to(20.0, back + BACKOFF[0] - ms(100), 12.0, 60);
        let (_, c) = r.feed_until_change(20.0, 2.0, 12.0, 60).expect("second trial");
        assert!(c.trial);
        r.feed(30.0, 3.0, 12.0, 60);
        assert_eq!(r.ladder.multiplier(), 2);
        assert_eq!(r.changes.len(), 3, "trial accepted");
        r.feed(30.0, KEPT_AFTER.as_secs_f64() + 1.0, 12.0, 60);
        r.feed(26.0, 2.5, 12.0, 60);
        assert_eq!(r.moves().last(), Some(&(2, 3, false)));
        let up = r.changes.last().unwrap().0;
        let (at, c) = r.feed_until_change(20.0, 4.5, 12.0, 60).expect("trial again");
        assert!(c.trial && at - up < BACKOFF[0], "2x was kept long enough, so failures were cleared");
    }

    #[test]
    fn hovering_between_two_rates_backs_off_instead_of_flipping() {
        let ms = Duration::from_millis;
        let mut r = Run::new(3, 3);
        r.feed(20.0, 3.1, 12.0, 60);
        assert_eq!(r.moves(), [(3, 2, true)]);
        r.feed(30.0, 4.0, 12.0, 60);
        assert_eq!(r.ladder.multiplier(), 2, "the trial passed");
        r.feed(26.0, 3.5, 12.0, 60);
        assert_eq!(r.ladder.multiplier(), 3, "then the game fell short again");
        let up = r.changes.last().unwrap().0;
        r.feed_to(20.0, up + BACKOFF[0] - ms(100), 12.0, 60);
        assert_eq!(r.changes.len(), 2, "stepping up soon after a passed trial counts as a failure");
        let mut flips = r.changes.len();
        for _ in 0..4 {
            if let Some((at, c)) = r.feed_until_change(20.0, 70.0, 12.0, 60) {
                assert!(c.trial);
                r.feed(30.0, 4.0, 12.0, 60);
                r.feed(26.0, 3.5, 12.0, 60);
                assert!(at - up >= BACKOFF[0]);
            }
            flips = r.changes.len();
        }
        let span = r.changes.last().unwrap().0 - r.changes[0].0;
        assert!(span >= BACKOFF[0] + BACKOFF[1] + BACKOFF[2], "waits grow: {} changes over {span:?}", flips);
    }

    #[test]
    fn one_step_change_per_2s() {
        let mut r = Run::new(4, 2);
        for _ in 0..6 {
            r.feed(27.0, 1.0, 36.0, 60);
            r.feed(14.0, 1.0, 10.0, 60);
        }
        let steps: Vec<Duration> = r.changes.iter().filter(|(_, c)| c.to > c.from).map(|(t, _)| *t).collect();
        for w in steps.windows(2) {
            assert!(w[1] - w[0] >= MIN_HOLD);
        }
    }

    #[test]
    fn refresh_change_restarts_evidence_and_keeps_m() {
        let mut r = Run::new(3, 2);
        r.feed(30.0, 1.9, 25.0, 60);
        r.feed(20.0, 1.5, 25.0, 40);
        assert!(r.changes.is_empty(), "20 fps holds 2x at 40 Hz");
        assert_eq!(r.ladder.multiplier(), 2);
        r.feed(18.0, 3.0, 40.0, 40);
        assert_eq!(r.moves(), [(2, 3, false)]);
        assert!((r.changes[0].1.need_fps - 40.0 / 3.0).abs() < 1e-3);
    }

    #[test]
    fn unknown_refresh_changes_nothing() {
        let mut r = Run::new(3, 2);
        r.feed(10.0, 10.0, 90.0, 0);
        assert!(r.changes.is_empty());
    }
}
