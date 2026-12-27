//! Per-frame limits on real frames: the automatic multiplier, the engine cap and the load cap.

use crate::framegen::{GenState, effective_multiplier};
use crate::state::LOG;
use haqengine_core::cadence::{Change, Ladder};
use haqengine_core::config::Live;
use haqengine_core::frame_cap::FrameCap;
use haqengine_core::load_cap::{LoadCap, combined_cap};
use haqengine_core::{Cadence, Mode};
use std::time::{Duration, Instant};

/// The multiplier the automatic cadence starts at: the lowest, so real frames come first and a
/// higher one is used only when the game cannot hold this one.
pub const CADENCE_START: u32 = 2;

/// Real frames after which a still-unknown refresh is reported as unavailable.
pub const REFRESH_WAIT_FRAMES: u64 = 300;

/// Whether the automatic cadence has to give up on measuring the refresh: presents are not watched
/// for this swapchain, or nothing was measured after [`REFRESH_WAIT_FRAMES`] real frames (the
/// device has no present waits).
pub fn cadence_unavailable(watch_off: bool, real_frames: u64) -> bool {
    watch_off || real_frames >= REFRESH_WAIT_FRAMES
}

/// The refresh the automatic cadence works with: the configured one, else the measured one.
pub fn cadence_refresh(configured: Option<u32>, measured: Option<u32>) -> Option<u32> {
    configured.or(measured)
}

/// The log text for a cadence change.
pub fn cadence_line(c: &Change, hz: u32) -> String {
    format!(
        "cadence {}x -> {}x (real {:.1} fps; {}x needs {:.1} fps at {hz} Hz{})",
        c.from,
        c.to,
        c.real_fps,
        c.to,
        c.need_fps,
        if c.trial { ", trial" } else { "" }
    )
}

/// Feeds one real frame to the automatic cadence and applies a multiplier change it makes.
/// `created` is the multiplier the swapchain has images for. Battery only: Quality and copy mode make one generated frame at any multiplier.
pub fn cadence_step(st: &mut GenState, id: u64, start: Instant, live: Live, created: u32) {
    if live.cadence != Cadence::Auto || st.configured_multiplier < 2 || st.mode != Mode::Battery {
        st.ladder = None;
        return;
    }
    if st.ladder.is_none() {
        let ladder = Ladder::new(st.configured_multiplier, CADENCE_START);
        st.live_multiplier = effective_multiplier(ladder.multiplier(), created);
        st.ladder = Some(ladder);
    }
    let measured = st.watch.as_ref().and_then(|w| w.refresh_hz());
    let Some(hz) = cadence_refresh(live.refresh, measured) else {
        if cadence_unavailable(st.watch_off, st.stats.real) && !st.cadence_off_logged {
            st.cadence_off_logged = true;
            LOG.log(&format!(
                "swapchain {id}: cadence stays at {}x (no display refresh known; set refresh in conf.toml to choose it)",
                st.live_multiplier
            ));
        }
        return;
    };
    let Some(last) = st.stats.last_present else { return };
    let work = game_work(start, last, st.slept_after);
    let Some(ladder) = st.ladder.as_mut() else { return };
    if let Some(c) = ladder.frame(start, work, hz) {
        st.live_multiplier = effective_multiplier(c.to, created);
        LOG.log(&format!("swapchain {id}: {}", cadence_line(&c, hz)));
    }
}

/// Whether the cap's sleep comes after the present instead of before it.
pub fn holds_after_present(low_latency: bool, cap_fps: u32) -> bool {
    low_latency && cap_fps > 0
}

/// The game's own time for a frame arriving at `start`: since the last present, without the
/// sleep that followed it.
pub fn game_work(start: Instant, last_present: Instant, slept_after: Duration) -> Duration {
    start.saturating_duration_since(last_present).saturating_sub(slept_after)
}

/// The cap for this frame: the user's `cap`, lowered by the load cap while the GPU stays busier
/// than `load_cap` percent.
pub fn cap_now(st: &mut GenState, id: u64, now: Instant, live: Live) -> u32 {
    if live.load_cap == 0 {
        st.load_cap = None;
        st.load_cap_shown = None;
        return live.cap;
    }
    let Some(reader) = crate::gpu_busy::reader() else {
        if !st.load_cap_off_logged {
            st.load_cap_off_logged = true;
            LOG.log(&format!("swapchain {id}: load cap off (no GPU busy reading on this system)"));
        }
        return live.cap;
    };
    if st.rate.fps() <= 0.0 {
        return live.cap;
    }
    if st.load_cap.as_ref().is_none_or(|l| l.target() != live.load_cap) {
        st.load_cap = Some(LoadCap::new(live.load_cap));
    }
    let busy = reader.busy();
    let ceiling = if live.cap > 0 { live.cap } else { *haqengine_core::frame_cap::CAP_RANGE.end() };
    let fps = st.rate.fps();
    let load = st.load_cap.as_mut().and_then(|l| l.decide(now, busy, fps, ceiling));
    if load != st.load_cap_shown {
        st.load_cap_shown = load;
        let gpu = busy.map_or("no reading".to_string(), |b| format!("gpu {b:.0}%"));
        match load {
            Some(fps) => LOG.log(&format!("swapchain {id}: load cap {fps} fps ({gpu})")),
            None => LOG.log(&format!("swapchain {id}: load cap released ({gpu})")),
        }
    }
    combined_cap(live.cap, load)
}

/// The `held` stage sample: the engine cap's sleep alone, only with timing on and a cap active.
pub fn held_sample(timing: bool, capped: bool, slept: std::time::Duration) -> Option<u32> {
    (timing && capped).then(|| slept.as_micros().min(u32::MAX as u128) as u32)
}

fn cap_note() -> &'static str {
    if crate::state::SETTINGS.low_latency { ", low latency" } else { "" }
}

/// Holds this real frame until the engine cap's deadline (`cap_fps` 0 is no cap) and returns when
/// the rest of the present starts.
pub fn hold_to_cap(st: &mut GenState, id: u64, cap_fps: u32, start: Instant) -> Instant {
    match (cap_fps, st.engine_cap.as_mut()) {
        (0, None) => return start,
        (0, Some(_)) => {
            st.engine_cap = None;
            LOG.log(&format!("swapchain {id}: engine cap off"));
            return start;
        }
        (fps, Some(c)) if c.fps() != fps => {
            c.set_fps(fps);
            LOG.log(&format!("swapchain {id}: engine cap {fps} fps{}", cap_note()));
        }
        (fps, None) => {
            st.engine_cap = Some(FrameCap::new(fps));
            LOG.log(&format!("swapchain {id}: engine cap {fps} fps{}", cap_note()));
        }
        _ => {}
    }
    let Some(cap) = st.engine_cap.as_mut() else { return start };
    let before = Instant::now();
    let wait = cap.wait(before);
    if wait.is_zero() {
        if let Some(us) = held_sample(crate::state::SETTINGS.timing, true, wait) {
            st.stats.stages.held.push(us);
        }
        return start;
    }
    std::thread::sleep(wait);
    let after = Instant::now();
    if let Some(us) = held_sample(crate::state::SETTINGS.timing, true, after - before) {
        st.stats.stages.held.push(us);
    }
    after
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cap_holds_after_the_present_only_in_low_latency_with_a_cap() {
        assert!(holds_after_present(true, 45));
        assert!(!holds_after_present(true, 0));
        assert!(!holds_after_present(false, 45));
    }

    #[test]
    fn game_time_leaves_out_the_sleep_after_the_last_present() {
        let ms = std::time::Duration::from_millis;
        let last = Instant::now();
        assert_eq!(game_work(last + ms(22), last, ms(0)), ms(22));
        assert_eq!(game_work(last + ms(22), last, ms(12)), ms(10));
        assert_eq!(game_work(last + ms(5), last, ms(12)), ms(0));
    }

    #[test]
    fn held_counts_only_the_cap_sleep_when_timing() {
        let ms = std::time::Duration::from_micros;
        assert_eq!(held_sample(true, true, ms(16_500)), Some(16_500));
        assert_eq!(held_sample(true, true, ms(0)), Some(0));
        assert_eq!(held_sample(true, false, ms(0)), None);
        assert_eq!(held_sample(false, true, ms(16_500)), None);
    }

    #[test]
    fn cadence_refresh_prefers_the_configured_rate() {
        assert_eq!(cadence_refresh(Some(60), Some(90)), Some(60));
        assert_eq!(cadence_refresh(None, Some(90)), Some(90));
        assert_eq!(cadence_refresh(None, None), None);
    }

    #[test]
    fn cadence_gives_up_on_refresh_without_a_watch_or_after_a_wait() {
        assert!(cadence_unavailable(true, 0));
        assert!(!cadence_unavailable(false, REFRESH_WAIT_FRAMES - 1));
        assert!(cadence_unavailable(false, REFRESH_WAIT_FRAMES));
        assert_eq!(Ladder::new(4, CADENCE_START).multiplier(), 2);
    }

    #[test]
    fn cadence_line_reads_well() {
        let c = Change { from: 2, to: 3, real_fps: 26.44, need_fps: 20.0, trial: false };
        assert_eq!(cadence_line(&c, 60), "cadence 2x -> 3x (real 26.4 fps; 3x needs 20.0 fps at 60 Hz)");
        let t = Change { from: 3, to: 2, real_fps: 20.0, need_fps: 30.0, trial: true };
        assert!(cadence_line(&t, 60).ends_with(", trial)"));
    }
}
