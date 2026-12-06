//! Whether HaqEngine's GPU memory fits in what the driver says is still free, leaving room for the
//! game.

/// Room always left for the game: the larger of this and a tenth of the heap's budget.
pub const RESERVE_BYTES: u64 = 256 << 20;
/// Generous bytes per swapchain pixel for one swapchain's generation resources.
pub const BYTES_PER_PIXEL: u64 = 32;

/// Whether `need` bytes fit in a heap with `budget` bytes allowed and `usage` already used, after
/// the reserve.
pub fn memory_fits(budget: u64, usage: u64, need: u64) -> bool {
    let reserve = RESERVE_BYTES.max(budget / 10);
    budget.saturating_sub(usage).saturating_sub(reserve) >= need
}

/// The memory to check for before making a `width` x `height` swapchain's generation resources.
pub fn generation_bytes(width: u32, height: u32) -> u64 {
    width as u64 * height as u64 * BYTES_PER_PIXEL
}

/// Bytes as whole mebibytes, for the log.
pub fn mib(bytes: u64) -> u64 {
    bytes >> 20
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1 << 20;

    #[test]
    fn memory_fits_keeps_a_reserve() {
        assert!(memory_fits(1024 * MIB, 600 * MIB, 100 * MIB));
        assert!(!memory_fits(1024 * MIB, 700 * MIB, 100 * MIB), "only 324 MiB free, 256 MiB reserved");
        assert!(!memory_fits(8192 * MIB, 7000 * MIB, 400 * MIB), "a tenth of a big heap is reserved");
        assert!(memory_fits(8192 * MIB, 7000 * MIB, 300 * MIB));
        assert!(!memory_fits(100 * MIB, 200 * MIB, 1), "usage over budget never fits");
    }

    #[test]
    fn generation_estimate_scales_with_pixels() {
        assert_eq!(generation_bytes(1280, 800), 1280 * 800 * BYTES_PER_PIXEL);
        assert_eq!(mib(generation_bytes(1280, 800)), 31);
    }
}
