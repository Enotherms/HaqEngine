//! Generated pixels that are wrong by definition: both real frames agree on the pixel, the
//! generated frame between them does not. Used only for debug snapshots.

use std::fmt;

use crate::image::Image;
use crate::packed::{PackedFormat, unpack};
use crate::reference::LUMA;

/// Largest luma difference (8-bit levels) at which the two real frames still agree on a pixel.
pub const AGREE8: u32 = 4;
/// Luma difference (8-bit levels) from the current frame above which a generated pixel is a glitch.
pub const GLITCH8: u32 = 32;
/// Share of glitch pixels above which a snapshot is taken by itself.
pub const SNAPSHOT_FRACTION: f32 = 0.002;
/// Shortest time between two automatic snapshots.
pub const SNAPSHOT_GAP_MS: u64 = 3000;
/// Most automatic snapshots in one run.
pub const MAX_AUTO_SNAPSHOTS: u32 = 20;

/// Luma of a packed pixel in 8-bit levels.
pub fn luma8(f: PackedFormat, word: u32) -> u32 {
    let [r, g, b, _] = unpack(f, word);
    let l = LUMA[0] * r + LUMA[1] * g + LUMA[2] * b;
    (l.clamp(0.0, 1.0) * 255.0 + 0.5).floor() as u32
}

/// Whether the generated pixel `out` is a glitch between the real pixels `prev` and `cur`.
pub fn is_glitch(f: PackedFormat, prev: u32, cur: u32, out: u32) -> bool {
    let (p, c, o) = (luma8(f, prev), luma8(f, cur), luma8(f, out));
    p.abs_diff(c) <= AGREE8 && o.abs_diff(c) > GLITCH8
}

/// Glitch pixels of `out` between `prev` and `cur` (all the same size).
pub fn count_glitches(f: PackedFormat, prev: &Image<u32>, cur: &Image<u32>, out: &Image<u32>) -> u32 {
    let pixels = prev.data.iter().zip(&cur.data).zip(&out.data);
    pixels.filter(|&((&p, &c), &o)| is_glitch(f, p, c, o)).count() as u32
}

/// More than `SNAPSHOT_FRACTION` of the pixels glitch.
pub fn is_spike(glitches: u32, pixels: u32) -> bool {
    pixels > 0 && glitches as f32 > SNAPSHOT_FRACTION * pixels as f32
}

/// Decides when a glitch count is worth an automatic snapshot.
#[derive(Debug, Default)]
pub struct SnapshotGate {
    last_ms: Option<u64>,
    taken: u32,
}

impl SnapshotGate {
    pub fn new() -> Self {
        SnapshotGate::default()
    }

    /// The 1-based number of the snapshot to take for this count, or `None`.
    pub fn offer(&mut self, glitches: u32, pixels: u32, now_ms: u64) -> Option<u32> {
        let spike = is_spike(glitches, pixels);
        let rested = self.last_ms.is_none_or(|last| now_ms.saturating_sub(last) >= SNAPSHOT_GAP_MS);
        if !spike || !rested || self.taken >= MAX_AUTO_SNAPSHOTS {
            return None;
        }
        self.last_ms = Some(now_ms);
        self.taken += 1;
        Some(self.taken)
    }
}

/// Frames an armed capture waits for one that still glitches.
pub const CAPTURE_TRIES: u32 = 8;

/// What to do with the frame just submitted while a capture is armed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaptureStep {
    /// Save this frame as snapshot `n`.
    Take(u32),
    Wait,
    /// The glitch is gone; snapshot `n` is not taken.
    GiveUp(u32),
}

/// A snapshot the gate asked for, waiting for a frame that itself glitches, so the saved frames
/// are the ones that were counted.
#[derive(Debug)]
pub struct Capture {
    number: u32,
    tries_left: u32,
}

impl Capture {
    pub fn new(number: u32) -> Self {
        Capture { number, tries_left: CAPTURE_TRIES }
    }

    /// `glitches` is the count of the frame just submitted, `None` when it did not run the count.
    pub fn frame(&mut self, glitches: Option<u32>, pixels: u32) -> CaptureStep {
        if glitches.is_some_and(|g| is_spike(g, pixels)) {
            return CaptureStep::Take(self.number);
        }
        self.tries_left = self.tries_left.saturating_sub(1);
        if self.tries_left == 0 { CaptureStep::GiveUp(self.number) } else { CaptureStep::Wait }
    }
}

/// Where each saved image sits in the staging buffer a snapshot is copied into.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StagingLayout {
    /// `(file name, byte offset, byte length)` for prev, cur, out (packed u32) and flow (rg32f).
    pub parts: [(&'static str, u64, u64); 4],
    /// Bytes the whole buffer needs.
    pub size: u64,
}

/// The staging layout for a `w`×`h` frame with a `flow_w`×`flow_h` level-0 flow. Each part starts
/// on a multiple of its texel size (4 bytes packed, 8 bytes flow), as image-to-buffer copies need.
pub fn staging_layout(w: u32, h: u32, flow_w: u32, flow_h: u32) -> StagingLayout {
    let px = w as u64 * h as u64 * 4;
    let flow = flow_w as u64 * flow_h as u64 * 8;
    let flow_at = (3 * px).next_multiple_of(8);
    StagingLayout { parts: [("prev", 0, px), ("cur", px, px), ("out", 2 * px, px), ("flow", flow_at, flow)], size: flow_at + flow }
}

/// Who owns the staging buffer: free, holding the frame of one slot until its count is read, or
/// being written to disk.
#[derive(Debug, Default)]
pub struct Staging {
    held: Option<usize>,
    writing: bool,
}

impl Staging {
    /// The GPU may copy a new frame into the buffer.
    pub fn can_stage(&self) -> bool {
        self.held.is_none() && !self.writing
    }

    /// The frame recorded for `slot` was copied into the buffer.
    pub fn staged(&mut self, slot: usize) {
        self.held = Some(slot);
    }

    /// The buffer holds the frame of `slot`.
    pub fn holds(&self, slot: usize) -> bool {
        self.held == Some(slot)
    }

    /// The held frame is not wanted.
    pub fn release(&mut self) {
        self.held = None;
    }

    /// The held frame is being written; the buffer stays busy until `written`.
    pub fn start_writing(&mut self) {
        self.held = None;
        self.writing = true;
    }

    /// The writer has finished; the buffer is free again.
    pub fn written(&mut self) {
        self.writing = false;
    }
}

/// A level-0 flow block moves a lot when `|x| + |y|` reaches this many flow units.
pub const BIG_MOTION: f32 = 8.0;
/// Share of still pixels from which a frame looks like a menu.
pub const MENU_STILL: f32 = 0.40;
/// Share of blocks with large motion from which a mostly still frame looks like a menu.
pub const MENU_BIG: f32 = 0.10;

/// Share of flow blocks that move a lot (`BIG_MOTION`); 0 for no blocks.
pub fn big_motion_share(flow: &[[f32; 2]]) -> f32 {
    if flow.is_empty() {
        return 0.0;
    }
    let big = flow.iter().filter(|v| v[0].abs() + v[1].abs() >= BIG_MOTION).count();
    big as f32 / flow.len() as f32
}

/// A frame that is mostly still while a large part of it moves a lot, as a menu with a sliding
/// panel or a scrolling list.
pub fn is_menu_like(still: u32, pixels: u32, big: f32) -> bool {
    pixels > 0 && still as f32 >= MENU_STILL * pixels as f32 && big >= MENU_BIG
}

/// `is_menu_like` on whole counts, as the GPU decides it: `still` of `pixels` still pixels and
/// `big` of `blocks` flow blocks moving at least `BIG_MOTION`.
pub fn menu_like_counts(still: u32, pixels: u32, big: u32, blocks: u32) -> bool {
    pixels > 0 && blocks > 0 && still as u64 * 10 >= pixels as u64 * 4 && big as u64 * 10 >= blocks as u64
}

/// Flow blocks that move a lot (`BIG_MOTION`).
pub fn big_blocks(flow: &crate::flow::Flow) -> u32 {
    flow.data.iter().filter(|v| v[0].abs() + v[1].abs() >= BIG_MOTION).count() as u32
}

/// Menu-like frames over one log window, with the frames that were mostly still and the largest
/// big-motion share among them.
#[derive(Debug, Default)]
pub struct MenuWindow {
    menu_like: u64,
    still_heavy: u64,
    big_max: f32,
}

impl MenuWindow {
    pub fn add(&mut self, still: u32, pixels: u32, big: f32) {
        if pixels == 0 || (still as f32) < MENU_STILL * pixels as f32 {
            return;
        }
        self.still_heavy += 1;
        self.big_max = self.big_max.max(big);
        if is_menu_like(still, pixels, big) {
            self.menu_like += 1;
        }
    }

    pub fn clear(&mut self) {
        *self = MenuWindow::default();
    }
}

impl fmt::Display for MenuWindow {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, ", menu-like {}, still-heavy {} big max {:.1}%", self.menu_like, self.still_heavy, self.big_max * 100.0)
    }
}

/// Glitch counts over one log window.
#[derive(Debug, Default)]
pub struct GlitchWindow {
    max_share: f32,
    over: u64,
}

impl GlitchWindow {
    pub fn add(&mut self, glitches: u32, pixels: u32) {
        if pixels == 0 {
            return;
        }
        let share = glitches as f32 / pixels as f32;
        self.max_share = self.max_share.max(share);
        if is_spike(glitches, pixels) {
            self.over += 1;
        }
    }

    pub fn clear(&mut self) {
        *self = GlitchWindow::default();
    }
}

impl fmt::Display for GlitchWindow {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, ", glitch max {:.2}%, over {}", self.max_share * 100.0, self.over)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::packed::pack;

    fn gray(f: PackedFormat, level: u32) -> u32 {
        let v = level as f32 / 255.0;
        pack(f, [v, v, v, 1.0])
    }

    #[test]
    fn luma8_matches_shader_weights() {
        let f = PackedFormat::Rgba8;
        assert_eq!(luma8(f, pack(f, [1.0, 1.0, 1.0, 1.0])), 255);
        assert_eq!(luma8(f, pack(f, [1.0, 0.0, 0.0, 1.0])), 54);
        assert_eq!(luma8(f, pack(f, [0.0, 1.0, 0.0, 1.0])), 182);
        assert_eq!(luma8(f, pack(f, [0.0, 0.0, 1.0, 1.0])), 18);
        let b = PackedFormat::Bgra8;
        assert_eq!(luma8(b, pack(b, [1.0, 0.0, 0.0, 1.0])), 54);
        let t = PackedFormat::A2b10g10r10;
        assert_eq!(luma8(t, pack(t, [1.0, 1.0, 1.0, 1.0])), 255);
    }

    #[test]
    fn static_pixel_with_wrong_output_is_a_glitch() {
        let f = PackedFormat::Rgba8;
        assert!(is_glitch(f, gray(f, 100), gray(f, 100), gray(f, 140)));
        assert!(!is_glitch(f, gray(f, 100), gray(f, 100), gray(f, 132)));
    }

    #[test]
    fn changing_pixel_is_never_a_glitch() {
        let f = PackedFormat::Rgba8;
        assert!(!is_glitch(f, gray(f, 100), gray(f, 105), gray(f, 200)));
    }

    #[test]
    fn count_glitches_counts_a_square() {
        let f = PackedFormat::Rgba8;
        let base = Image::new(64, 48, gray(f, 90));
        let mut out = base.clone();
        for y in 20..27 {
            for x in 5..15 {
                out.set(x, y, gray(f, 255));
            }
        }
        assert_eq!(count_glitches(f, &base, &base, &out), 70);
    }

    #[test]
    fn gate_takes_a_spike_then_waits() {
        let mut g = SnapshotGate::new();
        let px = 1_000_000;
        assert_eq!(g.offer(2001, px, 0), Some(1));
        assert_eq!(g.offer(2001, px, 1000), None);
        assert_eq!(g.offer(2001, px, 3000), Some(2));
        assert_eq!(g.offer(2000, px, 9000), None);
    }

    #[test]
    fn gate_stops_at_the_cap() {
        let mut g = SnapshotGate::new();
        let taken: Vec<Option<u32>> = (0..25u64).map(|i| g.offer(5000, 1_000_000, i * SNAPSHOT_GAP_MS)).collect();
        let want: Vec<Option<u32>> = (1..=20).map(Some).chain(std::iter::repeat_n(None, 5)).collect();
        assert_eq!(taken, want);
    }

    #[test]
    fn capture_takes_the_first_frame_that_still_glitches() {
        let mut c = Capture::new(3);
        assert_eq!(c.frame(None, 1_000_000), CaptureStep::Wait);
        assert_eq!(c.frame(Some(100), 1_000_000), CaptureStep::Wait);
        assert_eq!(c.frame(Some(2001), 1_000_000), CaptureStep::Take(3));
    }

    #[test]
    fn capture_gives_up_when_the_glitch_is_gone() {
        let mut c = Capture::new(4);
        for _ in 1..CAPTURE_TRIES {
            assert_eq!(c.frame(Some(0), 1_000_000), CaptureStep::Wait);
        }
        assert_eq!(c.frame(Some(0), 1_000_000), CaptureStep::GiveUp(4));
    }

    #[test]
    fn window_suffix() {
        let mut w = GlitchWindow::default();
        w.add(100, 100_000);
        w.add(310, 100_000);
        w.add(5, 100_000);
        assert_eq!(w.to_string(), ", glitch max 0.31%, over 1");
        w.clear();
        assert_eq!(w.to_string(), ", glitch max 0.00%, over 0");
    }

    #[test]
    fn big_motion_share_counts_blocks() {
        let mut flow = vec![[0.0f32, 0.0]; 81 * 51];
        for v in flow.iter_mut().take(413) {
            *v = [0.0, -37.0];
        }
        flow[500] = [4.0, -4.0];
        flow[501] = [3.0, -4.0];
        let share = big_motion_share(&flow);
        assert!((share - 414.0 / (81.0 * 51.0)).abs() < 1e-6, "{share}");
        assert_eq!(big_motion_share(&[]), 0.0);
    }

    #[test]
    fn menu_rule_needs_a_large_moving_part() {
        assert!(!menu_like_counts(990, 1000, 5, 4000));
        assert!(menu_like_counts(400, 1000, 400, 4000));
        assert!(!menu_like_counts(399, 1000, 400, 4000));
        assert!(!menu_like_counts(400, 1000, 399, 4000));
    }

    #[test]
    fn integer_rule_agrees_with_the_share_rule() {
        for (still, big) in [(608, 862), (679, 898), (8, 2770), (75, 2329), (119, 4), (990, 200)] {
            assert_eq!(menu_like_counts(still, 1000, big, 4000), is_menu_like(still, 1000, big as f32 / 4000.0), "{still} {big}");
        }
    }

    #[test]
    fn big_blocks_counts_flow_blocks() {
        let mut flow = crate::flow::Flow::new(9, 5, [0.0, 0.0]);
        flow.set(0, 0, [8.0, 0.0]);
        flow.set(1, 0, [4.0, -4.0]);
        flow.set(2, 0, [7.99, 0.0]);
        flow.set(8, 4, [0.0, -37.0]);
        assert_eq!(big_blocks(&flow), 3);
    }

    #[test]
    fn menu_rule_matches_the_snapshots() {
        assert!(is_menu_like(608, 1000, 0.2155));
        assert!(is_menu_like(679, 1000, 0.2245));
        assert!(!is_menu_like(8, 1000, 0.6925));
        assert!(!is_menu_like(75, 1000, 0.5822));
        assert!(!is_menu_like(119, 1000, 0.001));
        assert!(!is_menu_like(990, 1000, 0.05));
    }

    #[test]
    fn menu_window_suffix() {
        let mut w = MenuWindow::default();
        w.add(608, 1000, 0.216);
        w.add(500, 1000, 0.05);
        w.add(8, 1000, 0.70);
        assert_eq!(w.to_string(), ", menu-like 1, still-heavy 2 big max 21.6%");
        w.clear();
        assert_eq!(w.to_string(), ", menu-like 0, still-heavy 0 big max 0.0%");
    }

    #[test]
    fn staging_layout_matches_dump_files() {
        let l = staging_layout(1281, 801, 81, 51);
        let px = 1281 * 801 * 4;
        let flow_at = 3 * px + 4;
        assert_eq!(l.parts, [("prev", 0, px), ("cur", px, px), ("out", 2 * px, px), ("flow", flow_at, 81 * 51 * 8)]);
        assert_eq!(l.size, flow_at + 81 * 51 * 8);
    }

    #[test]
    fn every_part_starts_on_its_texel_size() {
        for (w, h) in [(1280, 800), (1281, 801), (1, 1), (3, 5)] {
            let l = staging_layout(w, h, w.div_ceil(16), h.div_ceil(16));
            for &(name, offset, _) in &l.parts {
                let texel = if name == "flow" { 8 } else { 4 };
                assert_eq!(offset % texel, 0, "{name} at {offset} for {w}x{h}");
            }
        }
    }

    #[test]
    fn only_the_staged_slot_is_judged() {
        let mut s = Staging::default();
        assert!(s.can_stage());
        s.staged(1);
        assert!(!s.can_stage());
        assert!(!s.holds(0));
        assert!(s.holds(1));
    }

    #[test]
    fn nothing_is_staged_without_interpolation() {
        let s = Staging::default();
        assert!(!s.holds(0) && !s.holds(1));
    }

    #[test]
    fn staging_is_busy_until_the_writer_ends() {
        let mut s = Staging::default();
        s.staged(0);
        s.start_writing();
        assert!(!s.holds(0));
        assert!(!s.can_stage());
        s.written();
        assert!(s.can_stage());
    }

    #[test]
    fn a_released_slot_frees_the_staging() {
        let mut s = Staging::default();
        s.staged(2);
        s.release();
        assert!(s.can_stage() && !s.holds(2));
    }
}
