//! Decides, per swapchain, whether HaqEngine generates frames and how the swapchain must change.

use ash::vk;
use haqengine_core::MAX_MULTIPLIER;

/// What HaqEngine does with one swapchain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SwapchainPlan {
    pub generate: bool,
    pub reason: &'static str,
    /// Frames shown per real frame this swapchain can hold (1 when not generating).
    pub multiplier: u32,
    pub min_image_count: u32,
    pub image_usage: vk::ImageUsageFlags,
    pub present_mode: vk::PresentModeKHR,
    /// The surface's own minimum image count, for the log: a spare acquire is only guaranteed to
    /// complete while the swapchain has more images than this beyond those already acquired.
    pub surface_min: u32,
}

/// Like `plan_swapchain`, also given the modes the game lists in `VkSwapchainPresentModesCreateInfoEXT`
/// (`None` when it chains none). Such a game may switch present modes itself on every present.
pub fn plan_swapchain_with(
    ci: &vk::SwapchainCreateInfoKHR,
    caps: &vk::SurfaceCapabilitiesKHR,
    multiplier: u32,
    queue_can_transfer: bool,
    game_present_modes: Option<&[vk::PresentModeKHR]>,
    extra: Option<u32>,
) -> SwapchainPlan {
    let fifo_only = |modes: &[vk::PresentModeKHR]| {
        modes.contains(&vk::PresentModeKHR::FIFO)
            && modes.iter().all(|m| matches!(*m, vk::PresentModeKHR::FIFO | vk::PresentModeKHR::FIFO_RELAXED))
    };
    if multiplier >= 2 && game_present_modes.is_some_and(|m| !fifo_only(m)) {
        return SwapchainPlan {
            generate: false,
            reason: "game present modes include non-FIFO (swapchain_maintenance1)",
            multiplier: 1,
            min_image_count: ci.min_image_count,
            image_usage: ci.image_usage,
            present_mode: ci.present_mode,
            surface_min: caps.min_image_count,
        };
    }
    plan_swapchain(ci, caps, multiplier, queue_can_transfer, extra)
}

/// The fewest images generating at 2x may use: one on screen, one the game draws into, one spare.
pub const LEAN_MIN_IMAGES: u32 = 3;

/// Images a swapchain needs to generate at `multiplier` when the game asks for `game_min`: at 2x
/// no more than the game's own count (at least `LEAN_MIN_IMAGES`), so one fewer frame waits for
/// the screen; at 3x and 4x one extra image per extra generated frame.
///
/// The 2x count does not add the surface's minimum: when the surface asks for 3 itself, the spare
/// acquire has no forward-progress guarantee and relies on the compositor releasing an image
/// within `ACQUIRE_TIMEOUT_NS` (it skips that frame otherwise). Measured on the Deck to cut one
/// refresh of delay with no extra skips; `HAQENGINE_EXTRA_IMAGES=1` restores the extra image.
pub fn images_for(multiplier: u32, game_min: u32) -> u32 {
    if multiplier <= 2 { game_min.max(LEAN_MIN_IMAGES) } else { game_min + multiplier - 1 }
}

/// The multiplier a swapchain asks for: the setting for Battery (also when Quality is unavailable
/// and Battery runs instead), at most 2 for Quality and copy mode, which present one generated frame.
pub fn engine_multiplier(mode: haqengine_core::Mode, battery_format: bool, quality_ok: bool, multiplier: u32) -> u32 {
    use haqengine_core::Mode;
    match mode {
        Mode::Battery if battery_format => multiplier,
        Mode::Quality if battery_format && !quality_ok => multiplier,
        _ => multiplier.min(2),
    }
}

/// Plans a swapchain from the game's create info and the surface capabilities. `extra`
/// (`HAQENGINE_EXTRA_IMAGES`) replaces the image count with the game's count plus that many, at
/// least one more than the multiplier and at most the surface maximum.
pub fn plan_swapchain(
    ci: &vk::SwapchainCreateInfoKHR,
    caps: &vk::SurfaceCapabilitiesKHR,
    multiplier: u32,
    queue_can_transfer: bool,
    extra: Option<u32>,
) -> SwapchainPlan {
    let copy = vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
    let off = |reason| SwapchainPlan {
        generate: false,
        reason,
        multiplier: 1,
        min_image_count: ci.min_image_count,
        image_usage: ci.image_usage,
        present_mode: ci.present_mode,
        surface_min: caps.min_image_count,
    };
    if multiplier < 2 {
        return off("multiplier 1");
    }
    if ci.image_color_space != vk::ColorSpaceKHR::SRGB_NONLINEAR {
        return off("HDR colour space: pass-through until M8");
    }
    if !caps.supported_usage_flags.contains(copy) {
        return off("surface cannot copy images");
    }
    if !queue_can_transfer {
        return off("present queue cannot transfer");
    }
    let max = if caps.max_image_count == 0 { u32::MAX } else { caps.max_image_count };
    let Some(fits) = (2..=multiplier.min(MAX_MULTIPLIER)).rev().find(|&m| images_for(m, ci.min_image_count) <= max) else {
        return off("no room for a spare image");
    };
    let reason = match (fits < multiplier.min(MAX_MULTIPLIER), fits) {
        (false, _) => "generating",
        (true, 2) => "generating at 2x: no room for more images",
        (true, _) => "generating at 3x: no room for more images",
    };
    SwapchainPlan {
        generate: true,
        reason,
        multiplier: fits,
        min_image_count: match extra {
            Some(e) => (ci.min_image_count + e).max(fits + 1).min(max),
            None => images_for(fits, ci.min_image_count),
        },
        image_usage: ci.image_usage | copy,
        present_mode: vk::PresentModeKHR::FIFO,
        surface_min: caps.min_image_count,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ci(min: u32, mode: vk::PresentModeKHR) -> vk::SwapchainCreateInfoKHR<'static> {
        vk::SwapchainCreateInfoKHR {
            min_image_count: min,
            image_usage: vk::ImageUsageFlags::COLOR_ATTACHMENT,
            image_color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
            present_mode: mode,
            ..Default::default()
        }
    }

    fn caps(max: u32, usage: vk::ImageUsageFlags) -> vk::SurfaceCapabilitiesKHR {
        vk::SurfaceCapabilitiesKHR { min_image_count: 2, max_image_count: max, supported_usage_flags: usage, ..Default::default() }
    }

    fn all_usage() -> vk::ImageUsageFlags {
        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST
    }

    fn assert_unchanged(p: &SwapchainPlan, c: &vk::SwapchainCreateInfoKHR) {
        assert!(!p.generate);
        assert_eq!(p.min_image_count, c.min_image_count);
        assert_eq!(p.image_usage, c.image_usage);
        assert_eq!(p.present_mode, c.present_mode);
    }

    #[test]
    fn only_battery_asks_for_more_than_two() {
        use haqengine_core::Mode;
        assert_eq!(engine_multiplier(Mode::Battery, true, true, 3), 3);
        assert_eq!(engine_multiplier(Mode::Quality, true, true, 3), 2);
        assert_eq!(engine_multiplier(Mode::Quality, true, false, 4), 4, "quality unavailable runs battery");
        assert_eq!(engine_multiplier(Mode::Copy, true, true, 3), 2);
        assert_eq!(engine_multiplier(Mode::Battery, false, true, 3), 2, "unsupported format copies");
        assert_eq!(engine_multiplier(Mode::Battery, true, true, 1), 1);
    }

    #[test]
    fn plan_counts_images_per_multiplier() {
        let c = ci(3, vk::PresentModeKHR::FIFO);
        for (m, images) in [(2, 3), (3, 5), (4, 6)] {
            let p = plan_swapchain(&c, &caps(8, all_usage()), m, true, None);
            assert!(p.generate);
            assert_eq!((p.multiplier, p.min_image_count), (m, images), "{m}");
        }
    }

    #[test]
    fn plan_falls_back_when_no_room_for_three() {
        let c = ci(3, vk::PresentModeKHR::FIFO);
        let p = plan_swapchain(&c, &caps(4, all_usage()), 3, true, None);
        assert!(p.generate);
        assert_eq!((p.multiplier, p.min_image_count), (2, 3));
        assert_eq!(p.reason, "generating at 2x: no room for more images");
        let p = plan_swapchain(&c, &caps(5, all_usage()), 4, true, None);
        assert_eq!((p.multiplier, p.min_image_count, p.reason), (3, 5, "generating at 3x: no room for more images"));
    }

    #[test]
    fn plan_at_max_three_falls_back_to_lean_two_x() {
        let c = ci(3, vk::PresentModeKHR::FIFO);
        let p = plan_swapchain(&c, &caps(3, all_usage()), 3, true, None);
        assert!(p.generate);
        assert_eq!((p.multiplier, p.min_image_count), (2, 3));
    }

    #[test]
    fn plan_off_at_multiplier_1() {
        let c = ci(3, vk::PresentModeKHR::FIFO);
        let p = plan_swapchain(&c, &caps(8, all_usage()), 1, true, None);
        assert_unchanged(&p, &c);
        assert_eq!(p.reason, "multiplier 1");
    }

    #[test]
    fn plan_off_for_hdr_colour_space() {
        let mut c = ci(3, vk::PresentModeKHR::FIFO);
        c.image_color_space = vk::ColorSpaceKHR::HDR10_ST2084_EXT;
        let p = plan_swapchain(&c, &caps(8, all_usage()), 2, true, None);
        assert_unchanged(&p, &c);
        assert!(p.reason.contains("HDR"));
    }

    #[test]
    fn plan_off_without_transfer_usage() {
        let c = ci(3, vk::PresentModeKHR::FIFO);
        let p = plan_swapchain(&c, &caps(8, vk::ImageUsageFlags::COLOR_ATTACHMENT), 2, true, None);
        assert_unchanged(&p, &c);
        assert_eq!(p.reason, "surface cannot copy images");
    }

    #[test]
    fn plan_off_without_transfer_queue() {
        let c = ci(3, vk::PresentModeKHR::FIFO);
        let p = plan_swapchain(&c, &caps(8, all_usage()), 2, false, None);
        assert_unchanged(&p, &c);
        assert_eq!(p.reason, "present queue cannot transfer");
    }

    #[test]
    fn plan_at_max_three_generates_lean() {
        let c = ci(3, vk::PresentModeKHR::FIFO);
        let p = plan_swapchain(&c, &caps(3, all_usage()), 2, true, None);
        assert!(p.generate);
        assert_eq!((p.multiplier, p.min_image_count), (2, 3));
    }

    #[test]
    fn plan_off_without_room_for_a_spare() {
        let c = ci(2, vk::PresentModeKHR::FIFO);
        let p = plan_swapchain(&c, &caps(2, all_usage()), 2, true, None);
        assert_unchanged(&p, &c);
        assert_eq!(p.reason, "no room for a spare image");
    }

    #[test]
    fn plan_reports_the_surface_minimum() {
        let mut k = caps(8, all_usage());
        k.min_image_count = 3;
        let c = ci(3, vk::PresentModeKHR::FIFO);
        assert_eq!(plan_swapchain(&c, &k, 2, true, None).surface_min, 3);
        assert_eq!(plan_swapchain(&c, &k, 1, true, None).surface_min, 3);
    }

    #[test]
    fn lean_never_drops_below_three() {
        assert_eq!(images_for(2, 2), 3);
        assert_eq!(images_for(2, 3), 3);
        assert_eq!(images_for(2, 5), 5);
        let p = plan_swapchain(&ci(2, vk::PresentModeKHR::FIFO), &caps(8, all_usage()), 2, true, None);
        assert_eq!((p.multiplier, p.min_image_count), (2, 3));
    }

    #[test]
    fn three_x_and_four_x_keep_their_extra_images() {
        assert_eq!(images_for(3, 3), 5);
        assert_eq!(images_for(4, 3), 6);
    }

    #[test]
    fn extra_override_is_clamped() {
        let c = ci(3, vk::PresentModeKHR::FIFO);
        let p = plan_swapchain(&c, &caps(8, all_usage()), 2, true, Some(1));
        assert_eq!(p.min_image_count, 4, "1 restores the old count");
        let p = plan_swapchain(&c, &caps(8, all_usage()), 3, true, Some(0));
        assert_eq!(p.min_image_count, 4, "never below m + 1");
        let p = plan_swapchain(&c, &caps(5, all_usage()), 2, true, Some(8));
        assert_eq!(p.min_image_count, 5, "never above the surface maximum");
    }

    #[test]
    fn plan_off_when_game_present_modes_include_non_fifo() {
        let c = ci(3, vk::PresentModeKHR::FIFO);
        for list in [
            &[vk::PresentModeKHR::FIFO, vk::PresentModeKHR::MAILBOX][..],
            &[vk::PresentModeKHR::IMMEDIATE][..],
            &[vk::PresentModeKHR::FIFO_RELAXED][..],
        ] {
            let p = plan_swapchain_with(&c, &caps(8, all_usage()), 2, true, Some(list), None);
            assert_unchanged(&p, &c);
            assert!(p.reason.contains("present modes"), "{list:?}");
        }
    }

    #[test]
    fn plan_generates_when_game_present_modes_are_fifo_only() {
        let c = ci(3, vk::PresentModeKHR::FIFO);
        for list in [&[vk::PresentModeKHR::FIFO][..], &[vk::PresentModeKHR::FIFO, vk::PresentModeKHR::FIFO_RELAXED][..]] {
            let p = plan_swapchain_with(&c, &caps(8, all_usage()), 2, true, Some(list), None);
            assert!(p.generate, "{list:?}");
            assert_eq!(p.present_mode, vk::PresentModeKHR::FIFO);
        }
        assert!(plan_swapchain_with(&c, &caps(8, all_usage()), 2, true, None, None).generate);
    }

    #[test]
    fn plan_unlimited_max_image_count_is_ok() {
        let c = ci(3, vk::PresentModeKHR::FIFO);
        assert!(plan_swapchain(&c, &caps(0, all_usage()), 2, true, None).generate);
    }

    #[test]
    fn plan_forces_fifo_when_generating() {
        let c = ci(3, vk::PresentModeKHR::MAILBOX);
        let p = plan_swapchain(&c, &caps(8, all_usage()), 2, true, None);
        assert!(p.generate);
        assert_eq!(p.reason, "generating");
        assert_eq!(p.present_mode, vk::PresentModeKHR::FIFO);
        assert_eq!(p.min_image_count, 3);
        assert!(p.image_usage.contains(all_usage()));
    }
}
