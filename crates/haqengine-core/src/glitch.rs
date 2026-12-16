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
        let spike = pixels > 0 && glitches as f32 > SNAPSHOT_FRACTION * pixels as f32;
        let rested = self.last_ms.is_none_or(|last| now_ms.saturating_sub(last) >= SNAPSHOT_GAP_MS);
        if !spike || !rested || self.taken >= MAX_AUTO_SNAPSHOTS {
            return None;
        }
        self.last_ms = Some(now_ms);
        self.taken += 1;
        Some(self.taken)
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
        if share > SNAPSHOT_FRACTION {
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
    fn window_suffix() {
        let mut w = GlitchWindow::default();
        w.add(100, 100_000);
        w.add(310, 100_000);
        w.add(5, 100_000);
        assert_eq!(w.to_string(), ", glitch max 0.31%, over 1");
        w.clear();
        assert_eq!(w.to_string(), ", glitch max 0.00%, over 0");
    }
}
