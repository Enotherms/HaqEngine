//! Copies the status panel onto presented images: one small host-visible buffer per frame slot,
//! filled on the CPU after the slot's fence signals, then copied onto each image of the present.

use crate::framegen::{shown_multiplier, GenState};
use crate::state::{DeviceData, LOG};
use ash::vk;
use haqengine_core::overlay::{panel_size, pixel_bytes, Panel, MAX_CHARS};
use haqengine_core::PackedFormat;
use std::time::Instant;

/// How often the overlay's panel is rendered again.
const OVERLAY_REFRESH: std::time::Duration = std::time::Duration::from_millis(500);

/// Distance of the panel from the image's top-left corner, in pixels.
pub const MARGIN: u32 = 8;
/// The largest scale the buffers are sized for.
pub const MAX_SCALE: u32 = 3;

struct Staging {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    mapped: *mut u8,
}

/// Per-slot staging buffers for the panel.
pub struct OverlayBuffers {
    slots: Vec<Staging>,
    capacity: u64,
}

// SAFETY: the mapped pointers are only written while the owning swapchain's state lock is held.
unsafe impl Send for OverlayBuffers {}

impl OverlayBuffers {
    /// Buffers for `slots` slots, each big enough for the largest panel.
    ///
    /// # Safety
    /// `d` must be a live device and `memory` its physical device's memory properties.
    pub unsafe fn create(d: &ash::Device, memory: &vk::PhysicalDeviceMemoryProperties, slots: usize) -> Result<OverlayBuffers, vk::Result> {
        let (w, h) = panel_size(MAX_CHARS, MAX_SCALE);
        let capacity = w as u64 * h as u64 * 4;
        let mut made = OverlayBuffers { slots: Vec::with_capacity(slots), capacity };
        for _ in 0..slots {
            match create_one(d, memory, capacity) {
                Ok(s) => made.slots.push(s),
                Err(e) => {
                    made.destroy(d);
                    return Err(e);
                }
            }
        }
        Ok(made)
    }

    /// # Safety
    /// No submitted work may still read the buffers.
    pub unsafe fn destroy(&self, d: &ash::Device) {
        for s in &self.slots {
            d.unmap_memory(s.memory);
            d.destroy_buffer(s.buffer, None);
            d.free_memory(s.memory, None);
        }
    }

    /// Writes `panel` into slot `slot`'s buffer and records copies of it onto `images` (all in
    /// `PRESENT_SRC_KHR`, left there). Returns false when the panel does not fit.
    ///
    /// # Safety
    /// The slot's previous work must have finished; `cmd` is recording; `images` belong to `d`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn record(
        &self,
        d: &ash::Device,
        cmd: vk::CommandBuffer,
        slot: usize,
        panel: &Panel,
        bgra: bool,
        extent: vk::Extent2D,
        images: &[vk::Image],
    ) -> bool {
        let Some(s) = self.slots.get(slot) else { return false };
        let bytes = panel.pixels.len() as u64 * 4;
        if bytes > self.capacity || !fits(panel, extent) {
            return false;
        }
        let out = std::slice::from_raw_parts_mut(s.mapped, bytes as usize);
        for (px, chunk) in panel.pixels.iter().zip(out.chunks_exact_mut(4)) {
            chunk.copy_from_slice(&pixel_bytes(*px, bgra));
        }
        let range = vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1);
        let barrier = |image, old, new, src, dst| {
            vk::ImageMemoryBarrier::default()
                .image(image)
                .old_layout(old)
                .new_layout(new)
                .src_access_mask(src)
                .dst_access_mask(dst)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .subresource_range(range)
        };
        let to_copy: Vec<vk::ImageMemoryBarrier> = images
            .iter()
            .map(|&i| {
                barrier(
                    i,
                    vk::ImageLayout::PRESENT_SRC_KHR,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::AccessFlags::MEMORY_WRITE,
                    vk::AccessFlags::TRANSFER_WRITE,
                )
            })
            .collect();
        let host =
            vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::HOST_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_READ);
        d.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::ALL_COMMANDS | vk::PipelineStageFlags::HOST,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[host],
            &[],
            &to_copy,
        );
        let region = vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1))
            .image_offset(vk::Offset3D { x: MARGIN as i32, y: MARGIN as i32, z: 0 })
            .image_extent(vk::Extent3D { width: panel.width, height: panel.height, depth: 1 });
        for &i in images {
            d.cmd_copy_buffer_to_image(cmd, s.buffer, i, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[region]);
        }
        let to_present: Vec<vk::ImageMemoryBarrier> = images
            .iter()
            .map(|&i| {
                barrier(
                    i,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::PRESENT_SRC_KHR,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::empty(),
                )
            })
            .collect();
        d.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::BOTTOM_OF_PIPE,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &to_present,
        );
        true
    }
}

/// Draws the status panel onto `images` after the frame's own work. Turns itself off for the
/// swapchain, with one log line, when the format or size does not allow it.
#[allow(clippy::too_many_arguments)]
pub unsafe fn record_overlay(
    st: &mut GenState,
    id: u64,
    device: &DeviceData,
    cmd: vk::CommandBuffer,
    slot: usize,
    images: &[vk::Image],
    format: Option<PackedFormat>,
    extent: vk::Extent2D,
) {
    if st.overlay_off {
        return;
    }
    let bgra = match format {
        Some(PackedFormat::Bgra8) => true,
        Some(PackedFormat::Rgba8) => false,
        _ => {
            st.overlay_off = true;
            LOG.log(&format!("swapchain {id}: overlay off (needs an 8-bit BGRA or RGBA swapchain)"));
            return;
        }
    };
    if st.overlay.is_none() {
        let slots = st.ready.as_ref().map_or(0, |r| r.slots.len());
        let memory = device.instance.instance.get_physical_device_memory_properties(device.physical_device);
        match OverlayBuffers::create(&device.device, &memory, slots) {
            Ok(b) => st.overlay = Some(b),
            Err(e) => {
                st.overlay_off = true;
                LOG.log(&format!("swapchain {id}: overlay off (staging buffers: {e:?})"));
                return;
            }
        }
    }
    let now = Instant::now();
    let stale = st.overlay_panel.as_ref().is_none_or(|(_, at)| now.saturating_duration_since(*at) >= OVERLAY_REFRESH);
    if stale {
        let gpu = st.stats.gpu_cost.summary().map(|g| g.mean_ms);
        let text = haqengine_core::overlay::overlay_text(st.rate.fps(), shown_multiplier(st.mode, st.live_multiplier), gpu);
        let panel = haqengine_core::overlay::render_panel(&text, haqengine_core::overlay::overlay_scale(extent.height));
        st.overlay_panel = Some((panel, now));
    }
    let (Some(buffers), Some((panel, _))) = (st.overlay.as_ref(), st.overlay_panel.as_ref()) else { return };
    if !buffers.record(&device.device, cmd, slot, panel, bgra, extent, images) {
        st.overlay_off = true;
        LOG.log(&format!("swapchain {id}: overlay off (the panel does not fit {}x{})", extent.width, extent.height));
    }
}

/// Whether `panel` fits inside an image of `extent` at the margin.
pub fn fits(panel: &Panel, extent: vk::Extent2D) -> bool {
    panel.width + MARGIN <= extent.width && panel.height + MARGIN <= extent.height
}

unsafe fn create_one(d: &ash::Device, memory: &vk::PhysicalDeviceMemoryProperties, size: u64) -> Result<Staging, vk::Result> {
    let buffer = d.create_buffer(&vk::BufferCreateInfo::default().size(size).usage(vk::BufferUsageFlags::TRANSFER_SRC), None)?;
    let req = d.get_buffer_memory_requirements(buffer);
    let flags = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let Some(kind) = (0..memory.memory_type_count)
        .find(|&i| req.memory_type_bits & (1 << i) != 0 && memory.memory_types[i as usize].property_flags.contains(flags))
    else {
        d.destroy_buffer(buffer, None);
        return Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY);
    };
    let memory = match d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(kind), None) {
        Ok(m) => m,
        Err(e) => {
            d.destroy_buffer(buffer, None);
            return Err(e);
        }
    };
    let mapped = d.bind_buffer_memory(buffer, memory, 0).and_then(|_| d.map_memory(memory, 0, size, vk::MemoryMapFlags::empty()));
    match mapped {
        Ok(p) => Ok(Staging { buffer, memory, mapped: p as *mut u8 }),
        Err(e) => {
            d.destroy_buffer(buffer, None);
            d.free_memory(memory, None);
            Err(e)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use haqengine_core::overlay::render_panel;

    #[test]
    fn panel_fits_only_with_its_margin() {
        let p = render_panel("HQ 2X 30/60 FPS GPU 1.8MS", 2);
        assert!(fits(&p, vk::Extent2D { width: 1280, height: 800 }));
        assert!(!fits(&p, vk::Extent2D { width: p.width + MARGIN - 1, height: 800 }));
        assert!(!fits(&p, vk::Extent2D { width: 1280, height: p.height }));
    }
}
