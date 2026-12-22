//! Battery-mode frame generation inside the layer: per-swapchain GPU resources and the commands
//! that turn two real frames into the frame between them.

use crate::pipelines::{Pass, Pipelines};
use crate::state::DeviceData;
use ash::vk;
use haqengine_core::PackedFormat;
use haqengine_core::flow::{BLOCK, LEVELS, level_radius};
use haqengine_core::glitch::{Staging, StagingLayout, big_motion_share, staging_layout};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// Luma pyramid sizes for a frame: half resolution, then halving, rounding up.
pub fn level_sizes(w: u32, h: u32) -> [(u32, u32); LEVELS] {
    let mut out = [(0, 0); LEVELS];
    let (mut lw, mut lh) = (w, h);
    for size in out.iter_mut() {
        (lw, lh) = (lw.div_ceil(2), lh.div_ceil(2));
        *size = (lw, lh);
    }
    out
}

/// Blocks per pyramid level.
pub fn flow_sizes(levels: &[(u32, u32); LEVELS]) -> [(u32, u32); LEVELS] {
    levels.map(|(w, h)| (w.div_ceil(BLOCK), h.div_ceil(BLOCK)))
}

/// Which of the two frame slots holds the current frame; the other holds the previous one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Parity(u8);

impl Parity {
    pub fn new() -> Self {
        Parity(0)
    }
    pub fn cur(&self) -> usize {
        self.0 as usize
    }
    pub fn prev(&self) -> usize {
        1 - self.0 as usize
    }
    pub fn advance(&mut self) {
        self.0 = 1 - self.0;
    }
}

impl Default for Parity {
    fn default() -> Self {
        Self::new()
    }
}

/// What a battery present does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BatteryStep {
    /// Build the frame between the previous and the current real frame.
    Interpolate,
    /// No usable previous frame: show a copy and keep this frame as the next one's previous.
    CopyAndPrime,
}

/// Whether `slot` holds a value not read yet, marking it read.
fn take_flag(flags: &mut [bool], slot: usize) -> bool {
    flags.get_mut(slot).is_some_and(|f| std::mem::replace(f, false))
}

/// Whether a frame recorded at `step` runs the glitch count: only when it interpolates and
/// snapshots are on.
pub fn glitch_pass_runs(step: BatteryStep, check: bool) -> bool {
    step == BatteryStep::Interpolate && check
}

/// Whether a frame recorded at `step` is copied into the snapshot staging buffer: only an
/// interpolated frame, while a capture wants one, when the buffer exists and is free.
pub fn stages(step: BatteryStep, stage: bool, can_stage: bool, has_buffer: bool) -> bool {
    step == BatteryStep::Interpolate && stage && can_stage && has_buffer
}

pub fn battery_step(has_prev: bool, extent_changed: bool) -> BatteryStep {
    if has_prev && !extent_changed { BatteryStep::Interpolate } else { BatteryStep::CopyAndPrime }
}

const RAW_OUT: usize = 2;
const PYR_BASE: usize = 3;
const FLOW_BASE: usize = PYR_BASE + 2 * LEVELS;
const MEDIAN_BASE: usize = FLOW_BASE + LEVELS;
const DUMMY: usize = MEDIAN_BASE + LEVELS - 1;
const COUNTERS: usize = DUMMY + 1;
/// No-match pixels per 16×16 tile, one band of rows per output (read by the fixup's fallback).
const TILES: usize = COUNTERS + 1;
/// Glitch pixels of the first generated frame, 1×1 (debug snapshots only).
const GLITCHES: usize = TILES + 1;
const IMAGE_COUNT: usize = GLITCHES + 1;
/// Outputs after the first live past the fixed images: output `k >= 1` is `IMAGE_COUNT + k - 1`.
fn out_image(k: usize) -> usize {
    if k == 0 { RAW_OUT } else { IMAGE_COUNT + k - 1 }
}

/// Generated frames per real frame that Battery prepares output images for at multiplier `m`.
pub fn outputs_for_multiplier(m: u32) -> usize {
    (m.saturating_sub(1) as usize).clamp(1, haqengine_core::MAX_GENERATED)
}
/// Bytes per frame slot of the change-count readback.
const READBACK_STRIDE: usize = 16;

/// The readback's mapping; only touched under the swapchain's state lock.
struct Mapped(*mut u8);
unsafe impl Send for Mapped {}

/// Byte offset and length of `slot`'s level-0 flow (rg32f, `w`×`h` blocks) in the flow readback.
pub fn flow_part(slot: usize, w: u32, h: u32) -> (u64, u64) {
    let len = w as u64 * h as u64 * 8;
    (slot as u64 * len, len)
}

/// A mapped host-visible, coherent buffer of `size` bytes for GPU copies the CPU reads,
/// preferring cached memory.
///
/// # Safety
/// `d` must be live.
unsafe fn host_buffer(
    d: &ash::Device,
    memory: &vk::PhysicalDeviceMemoryProperties,
    size: u64,
) -> Result<(vk::Buffer, vk::DeviceMemory, Mapped), vk::Result> {
    let buffer = d.create_buffer(&vk::BufferCreateInfo::default().size(size).usage(vk::BufferUsageFlags::TRANSFER_DST), None)?;
    let req = d.get_buffer_memory_requirements(buffer);
    let coherent = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let find = |flags: vk::MemoryPropertyFlags| {
        (0..memory.memory_type_count)
            .find(|&i| req.memory_type_bits & (1 << i) != 0 && memory.memory_types[i as usize].property_flags.contains(flags))
    };
    let Some(kind) = find(coherent | vk::MemoryPropertyFlags::HOST_CACHED).or_else(|| find(coherent)) else {
        d.destroy_buffer(buffer, None);
        return Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY);
    };
    let mem = match d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(kind), None) {
        Ok(m) => m,
        Err(e) => {
            d.destroy_buffer(buffer, None);
            return Err(e);
        }
    };
    match d.bind_buffer_memory(buffer, mem, 0).and_then(|_| d.map_memory(mem, 0, size, vk::MemoryMapFlags::empty())) {
        Ok(ptr) => Ok((buffer, mem, Mapped(ptr as *mut u8))),
        Err(e) => {
            d.destroy_buffer(buffer, None);
            d.free_memory(mem, None);
            Err(e)
        }
    }
}

/// Each slot's level-0 flow, copied for the CPU when snapshots are on.
struct FlowReadback {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    mapped: Mapped,
    width: u32,
    height: u32,
}

/// The host-visible buffer an armed capture copies its frames into, and the thread that writes
/// a kept frame to disk. Exists only when snapshots are on.
struct SnapshotStaging {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    mapped: Mapped,
    layout: StagingLayout,
    state: Staging,
    writer: Option<std::thread::JoinHandle<()>>,
    done: Arc<AtomicBool>,
}

impl SnapshotStaging {
    /// # Safety
    /// `d` must be live.
    unsafe fn create(
        d: &ash::Device,
        memory: &vk::PhysicalDeviceMemoryProperties,
        layout: StagingLayout,
    ) -> Result<SnapshotStaging, vk::Result> {
        let (buffer, memory, mapped) = host_buffer(d, memory, layout.size)?;
        Ok(SnapshotStaging {
            buffer,
            memory,
            mapped,
            layout,
            state: Staging::default(),
            writer: None,
            done: Arc::new(AtomicBool::new(false)),
        })
    }

    /// Marks the buffer free again once the writer thread has ended.
    fn poll_writer(&mut self) {
        if self.done.swap(false, Ordering::AcqRel) {
            if let Some(w) = self.writer.take() {
                let _ = w.join();
            }
            self.state.written();
        }
    }

    /// # Safety
    /// The GPU must be done with the buffer.
    unsafe fn destroy(&mut self, d: &ash::Device) {
        if let Some(w) = self.writer.take() {
            let _ = w.join();
        }
        d.unmap_memory(self.memory);
        d.destroy_buffer(self.buffer, None);
        d.free_memory(self.memory, None);
    }
}

/// Writes one staged frame as `prev.raw`, `cur.raw`, `out.raw`, `flow.raw` and `meta.txt`, the
/// files [`BatteryResources::dump`] writes.
fn write_snapshot(dir: &std::path::Path, bytes: &[u8], layout: &StagingLayout, meta: &str) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    for &(name, offset, len) in &layout.parts {
        std::fs::write(dir.join(format!("{name}.raw")), &bytes[offset as usize..(offset + len) as usize])?;
    }
    std::fs::write(dir.join("meta.txt"), meta)
}

fn pyr(parity: usize, level: usize) -> usize {
    PYR_BASE + parity * LEVELS + level
}

/// One layer-owned storage image, kept in `GENERAL` layout.
pub struct BatImage {
    pub image: vk::Image,
    pub memory: vk::DeviceMemory,
    pub view: vk::ImageView,
    pub width: u32,
    pub height: u32,
}

/// Images and descriptor sets for one swapchain, created on its first battery present.
pub struct BatteryResources {
    images: Vec<BatImage>,
    pool: vk::DescriptorPool,
    luma_sets: [vk::DescriptorSet; 2],
    reduce_sets: [[vk::DescriptorSet; LEVELS - 1]; 2],
    match_sets: [[vk::DescriptorSet; LEVELS]; 2],
    median_sets: [vk::DescriptorSet; LEVELS - 1],
    warp_sets: [[vk::DescriptorSet; haqengine_core::MAX_GENERATED]; 2],
    fixup_sets: [[vk::DescriptorSet; haqengine_core::MAX_GENERATED]; 2],
    glitch_sets: [vk::DescriptorSet; 2],
    outputs: usize,
    readback: vk::Buffer,
    readback_memory: vk::DeviceMemory,
    mapped: Mapped,
    readback_valid: Vec<bool>,
    /// Slots whose last recorded frame ran the glitch count.
    glitch_valid: Vec<bool>,
    extent: vk::Extent2D,
    format: PackedFormat,
    parity: Parity,
    has_prev: bool,
    initialized: bool,
    snapshot: Option<SnapshotStaging>,
    flow_readback: Option<FlowReadback>,
    /// Slots whose last recorded frame copied its flow and was not read yet.
    flow_valid: Vec<bool>,
}

unsafe fn create_image(
    d: &ash::Device,
    memory: &vk::PhysicalDeviceMemoryProperties,
    format: vk::Format,
    width: u32,
    height: u32,
) -> Result<BatImage, vk::Result> {
    let image = d.create_image(
        &vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D { width, height, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST)
            .initial_layout(vk::ImageLayout::UNDEFINED),
        None,
    )?;
    let req = d.get_image_memory_requirements(image);
    let Some(kind) = (0..memory.memory_type_count).find(|&i| {
        req.memory_type_bits & (1 << i) != 0
            && memory.memory_types[i as usize].property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
    }) else {
        d.destroy_image(image, None);
        return Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY);
    };
    let mem = match d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(kind), None) {
        Ok(m) => m,
        Err(e) => {
            d.destroy_image(image, None);
            return Err(e);
        }
    };
    if let Err(e) = d.bind_image_memory(image, mem, 0) {
        d.destroy_image(image, None);
        d.free_memory(mem, None);
        return Err(e);
    }
    let view = match d.create_image_view(
        &vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .subresource_range(color_range()),
        None,
    ) {
        Ok(v) => v,
        Err(e) => {
            d.destroy_image(image, None);
            d.free_memory(mem, None);
            return Err(e);
        }
    };
    Ok(BatImage { image, memory: mem, view, width, height })
}

unsafe fn destroy_image(d: &ash::Device, img: &BatImage) {
    d.destroy_image_view(img.view, None);
    d.destroy_image(img.image, None);
    d.free_memory(img.memory, None);
}

fn color_range() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1)
}

unsafe fn write_set(d: &ash::Device, set: vk::DescriptorSet, views: &[vk::ImageView]) {
    let infos: Vec<[vk::DescriptorImageInfo; 1]> =
        views.iter().map(|v| [vk::DescriptorImageInfo::default().image_view(*v).image_layout(vk::ImageLayout::GENERAL)]).collect();
    let writes: Vec<vk::WriteDescriptorSet> = infos
        .iter()
        .enumerate()
        .map(|(i, info)| {
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(i as u32)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(info)
        })
        .collect();
    d.update_descriptor_sets(&writes, &[]);
}

unsafe fn allocate(d: &ash::Device, pool: vk::DescriptorPool, pass: &Pass, count: usize) -> Result<Vec<vk::DescriptorSet>, vk::Result> {
    let layouts = vec![pass.set_layout; count];
    d.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&layouts))
}

fn groups(w: u32, h: u32) -> (u32, u32) {
    (w.div_ceil(8), h.div_ceil(8))
}

/// Workgroups for the blend, whose 8×8 threads each handle a 2×2 pixel quad.
fn blend_groups(w: u32, h: u32) -> (u32, u32) {
    (w.div_ceil(16), h.div_ceil(16))
}

/// Push-constant bytes for 2 words, without allocating.
pub fn push2(a: [u8; 4], b: [u8; 4]) -> [u8; 8] {
    let mut out = [0u8; 8];
    out[..4].copy_from_slice(&a);
    out[4..].copy_from_slice(&b);
    out
}

/// Push-constant bytes for 3 words, without allocating.
pub fn push3(a: [u8; 4], b: [u8; 4], c: [u8; 4]) -> [u8; 12] {
    let mut out = [0u8; 12];
    out[..4].copy_from_slice(&a);
    out[4..8].copy_from_slice(&b);
    out[8..].copy_from_slice(&c);
    out
}

/// Push-constant bytes for 6 words, without allocating.
pub fn push6(w: [[u8; 4]; 6]) -> [u8; 24] {
    let mut out = [0u8; 24];
    for (i, word) in w.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(word);
    }
    out
}

unsafe fn memory_barrier(d: &ash::Device, cmd: vk::CommandBuffer, src: vk::PipelineStageFlags, dst: vk::PipelineStageFlags) {
    let barrier = vk::MemoryBarrier::default()
        .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
        .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
    d.cmd_pipeline_barrier(cmd, src, dst, vk::DependencyFlags::empty(), &[barrier], &[], &[]);
}

#[allow(clippy::too_many_arguments)]
unsafe fn image_barrier(
    d: &ash::Device,
    cmd: vk::CommandBuffer,
    image: vk::Image,
    old: vk::ImageLayout,
    new: vk::ImageLayout,
    src_access: vk::AccessFlags,
    dst_access: vk::AccessFlags,
    src_stage: vk::PipelineStageFlags,
    dst_stage: vk::PipelineStageFlags,
) {
    let barrier = vk::ImageMemoryBarrier::default()
        .image(image)
        .old_layout(old)
        .new_layout(new)
        .src_access_mask(src_access)
        .dst_access_mask(dst_access)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .subresource_range(color_range());
    d.cmd_pipeline_barrier(cmd, src_stage, dst_stage, vk::DependencyFlags::empty(), &[], &[], &[barrier]);
}

unsafe fn dispatch(d: &ash::Device, cmd: vk::CommandBuffer, pass: &Pass, set: vk::DescriptorSet, push: &[u8], g: (u32, u32)) {
    d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pass.pipeline);
    d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, pass.layout, 0, &[set], &[]);
    d.cmd_push_constants(cmd, pass.layout, vk::ShaderStageFlags::COMPUTE, 0, push);
    d.cmd_dispatch(cmd, g.0, g.1, 1);
}

impl BatteryResources {
    /// # Safety
    /// `device` must be live and `pipelines` created on it.
    pub unsafe fn create(
        device: &DeviceData,
        pipelines: &Pipelines,
        extent: vk::Extent2D,
        format: PackedFormat,
        slots: usize,
        outputs: usize,
        snapshots: bool,
    ) -> Result<BatteryResources, vk::Result> {
        let outputs = outputs.clamp(1, haqengine_core::MAX_GENERATED);
        let d = &device.device;
        let memory = device.instance.instance.get_physical_device_memory_properties(device.physical_device);
        let levels = level_sizes(extent.width, extent.height);
        let flows = flow_sizes(&levels);
        let mut specs: Vec<(vk::Format, u32, u32)> = Vec::with_capacity(IMAGE_COUNT);
        for _ in 0..3 {
            specs.push((vk::Format::R32_UINT, extent.width, extent.height));
        }
        for _ in 0..2 {
            for &(w, h) in &levels {
                specs.push((vk::Format::R32_SFLOAT, w, h));
            }
        }
        for &(w, h) in &flows {
            specs.push((vk::Format::R32G32_SFLOAT, w, h));
        }
        for &(w, h) in &flows[1..] {
            specs.push((vk::Format::R32G32_SFLOAT, w, h));
        }
        specs.push((vk::Format::R32G32_SFLOAT, 1, 1));
        specs.push((vk::Format::R32_UINT, 2, haqengine_core::MAX_GENERATED as u32));
        let tile = haqengine_core::blend::TILE;
        specs.push((
            vk::Format::R32_UINT,
            extent.width.div_ceil(tile),
            extent.height.div_ceil(tile) * haqengine_core::MAX_GENERATED as u32,
        ));
        specs.push((vk::Format::R32_UINT, 1, 1));
        for _ in 1..outputs {
            specs.push((vk::Format::R32_UINT, extent.width, extent.height));
        }
        let mut images: Vec<BatImage> = Vec::with_capacity(IMAGE_COUNT + outputs - 1);
        for (f, w, h) in specs {
            match create_image(d, &memory, f, w, h) {
                Ok(img) => images.push(img),
                Err(e) => {
                    for img in &images {
                        destroy_image(d, img);
                    }
                    return Err(e);
                }
            }
        }
        let sizes = [vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_IMAGE).descriptor_count(160)];
        let pool = match d.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(40).pool_sizes(&sizes), None) {
            Ok(p) => p,
            Err(e) => {
                for img in &images {
                    destroy_image(d, img);
                }
                return Err(e);
            }
        };
        let sets = (|| -> Result<_, vk::Result> {
            let luma = allocate(d, pool, &pipelines.luma, 2)?;
            let reduce = allocate(d, pool, &pipelines.reduce, 2 * (LEVELS - 1))?;
            let matching = allocate(d, pool, &pipelines.block_match, 2 * LEVELS)?;
            let median = allocate(d, pool, &pipelines.median, LEVELS - 1)?;
            let warp = allocate(d, pool, &pipelines.warp, 2 * outputs)?;
            let fixup = allocate(d, pool, &pipelines.fixup, 2 * outputs)?;
            let glitch = allocate(d, pool, &pipelines.glitch, 2)?;
            Ok((luma, reduce, matching, median, warp, fixup, glitch))
        })();
        let (luma, reduce, matching, median, warp, fixup, glitch) = match sets {
            Ok(s) => s,
            Err(e) => {
                d.destroy_descriptor_pool(pool, None);
                for img in &images {
                    destroy_image(d, img);
                }
                return Err(e);
            }
        };
        let mut res = BatteryResources {
            images,
            pool,
            luma_sets: [luma[0], luma[1]],
            reduce_sets: [[vk::DescriptorSet::null(); LEVELS - 1]; 2],
            match_sets: [[vk::DescriptorSet::null(); LEVELS]; 2],
            median_sets: [vk::DescriptorSet::null(); LEVELS - 1],
            warp_sets: [[vk::DescriptorSet::null(); haqengine_core::MAX_GENERATED]; 2],
            fixup_sets: [[vk::DescriptorSet::null(); haqengine_core::MAX_GENERATED]; 2],
            glitch_sets: [glitch[0], glitch[1]],
            outputs,
            readback: vk::Buffer::null(),
            readback_memory: vk::DeviceMemory::null(),
            mapped: Mapped(std::ptr::null_mut()),
            readback_valid: vec![false; slots],
            glitch_valid: vec![false; slots],
            extent,
            format,
            parity: Parity::new(),
            has_prev: false,
            initialized: false,
            snapshot: None,
            flow_readback: None,
            flow_valid: vec![false; slots],
        };
        for p in 0..2 {
            for l in 1..LEVELS {
                res.reduce_sets[p][l - 1] = reduce[p * (LEVELS - 1) + l - 1];
            }
            for l in 0..LEVELS {
                res.match_sets[p][l] = matching[p * LEVELS + l];
            }
            for k in 0..outputs {
                res.warp_sets[p][k] = warp[p * outputs + k];
                res.fixup_sets[p][k] = fixup[p * outputs + k];
            }
        }
        res.median_sets.copy_from_slice(&median[..LEVELS - 1]);
        res.write_sets(d);
        if let Err(e) = res.create_readback(d, &memory) {
            res.destroy(d);
            return Err(e);
        }
        if snapshots {
            let layout = staging_layout(extent.width, extent.height, flows[0].0, flows[0].1);
            match SnapshotStaging::create(d, &memory, layout) {
                Ok(s) => res.snapshot = Some(s),
                Err(e) => crate::state::LOG.log(&format!("snapshots: no staging memory ({e:?}), auto snapshots off")),
            }
            let (fw, fh) = flows[0];
            match host_buffer(d, &memory, flow_part(slots.max(1), fw, fh).0) {
                Ok((buffer, memory, mapped)) => res.flow_readback = Some(FlowReadback { buffer, memory, mapped, width: fw, height: fh }),
                Err(e) => crate::state::LOG.log(&format!("snapshots: no flow readback ({e:?})")),
            }
        }
        Ok(res)
    }

    unsafe fn create_readback(&mut self, d: &ash::Device, memory: &vk::PhysicalDeviceMemoryProperties) -> Result<(), vk::Result> {
        let size = (self.readback_valid.len().max(1) * READBACK_STRIDE) as u64;
        self.readback = d.create_buffer(&vk::BufferCreateInfo::default().size(size).usage(vk::BufferUsageFlags::TRANSFER_DST), None)?;
        let req = d.get_buffer_memory_requirements(self.readback);
        let flags = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let kind = (0..memory.memory_type_count)
            .find(|&i| req.memory_type_bits & (1 << i) != 0 && memory.memory_types[i as usize].property_flags.contains(flags))
            .ok_or(vk::Result::ERROR_OUT_OF_HOST_MEMORY)?;
        self.readback_memory =
            d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(kind), None)?;
        d.bind_buffer_memory(self.readback, self.readback_memory, 0)?;
        self.mapped = Mapped(d.map_memory(self.readback_memory, 0, size, vk::MemoryMapFlags::empty())? as *mut u8);
        Ok(())
    }

    /// The change counts of the frame last recorded in `slot`, once that slot's fence has
    /// signalled; `None` before the slot was ever used.
    pub fn counts(&self, slot: usize) -> Option<haqengine_core::frame_change::ChangeCounts> {
        if !self.readback_valid.get(slot).copied().unwrap_or(false) || self.mapped.0.is_null() {
            return None;
        }
        let words = unsafe { std::slice::from_raw_parts(self.mapped.0.add(slot * READBACK_STRIDE) as *const u32, 2) };
        Some(haqengine_core::frame_change::ChangeCounts {
            disagree: words[0],
            still: words[1],
            pixels: self.extent.width * self.extent.height,
        })
    }

    /// The glitch count of the frame last recorded in `slot`, once that slot's fence has signalled;
    /// `None` when that frame did not run the count or the count was taken.
    pub fn glitches(&self, slot: usize) -> Option<u32> {
        let valid = self.readback_valid.get(slot).copied().unwrap_or(false) && self.glitch_valid.get(slot).copied().unwrap_or(false);
        if !valid || self.mapped.0.is_null() {
            return None;
        }
        Some(unsafe { *(self.mapped.0.add(slot * READBACK_STRIDE + 8) as *const u32) })
    }

    /// Share of `slot`'s flow blocks with large motion, for the frame last recorded there once its
    /// fence has signalled; each frame's share is returned only once.
    pub fn take_big_share(&mut self, slot: usize) -> Option<f32> {
        let f = self.flow_readback.as_ref()?;
        if !take_flag(&mut self.flow_valid, slot) {
            return None;
        }
        let (offset, len) = flow_part(slot, f.width, f.height);
        let flow = unsafe { std::slice::from_raw_parts(f.mapped.0.add(offset as usize) as *const [f32; 2], len as usize / 8) };
        Some(big_motion_share(flow))
    }

    /// Whether the staging buffer holds the frame last recorded in `slot`.
    pub fn staged_slot_is(&mut self, slot: usize) -> bool {
        self.snapshot.as_mut().is_some_and(|s| {
            s.poll_writer();
            s.state.holds(slot)
        })
    }

    /// Drops the staged frame so the next armed frame can be staged.
    pub fn release_staging(&mut self) {
        if let Some(s) = self.snapshot.as_mut() {
            s.state.release();
        }
    }

    /// Writes the staged frame to `dir` on a thread; the buffer stays busy until it is done.
    /// Call only after the staged slot's fence has signalled. The thread reads the mapping, which
    /// stays valid because `destroy` joins the thread before unmapping.
    pub fn write_staged(&mut self, dir: std::path::PathBuf, n: u32) {
        let f0 = &self.images[FLOW_BASE];
        let meta = format!("{} {} {} {} {}\n", self.extent.width, self.extent.height, self.format.code(), f0.width, f0.height);
        let Some(s) = self.snapshot.as_mut() else { return };
        s.state.start_writing();
        s.done.store(false, Ordering::Release);
        let (addr, layout, done) = (s.mapped.0 as usize, s.layout, Arc::clone(&s.done));
        let spawned = std::thread::Builder::new().name("haqengine-snapshot".into()).spawn(move || {
            let start = std::time::Instant::now();
            let bytes = unsafe { std::slice::from_raw_parts(addr as *const u8, layout.size as usize) };
            let r = write_snapshot(&dir, bytes, &layout, &meta);
            let ms = start.elapsed().as_millis();
            match r {
                Ok(()) => crate::state::LOG.log(&format!("auto snapshot {n}: written in {ms} ms")),
                Err(e) => crate::state::LOG.log(&format!("auto snapshot {n}: writing failed after {ms} ms: {e}")),
            }
            done.store(true, Ordering::Release);
        });
        match spawned {
            Ok(h) => s.writer = Some(h),
            Err(e) => {
                crate::state::LOG.log(&format!("auto snapshot {n}: no writer thread: {e}"));
                s.state.written();
            }
        }
    }

    /// Like [`Self::glitches`], but each frame's count is returned only once.
    pub fn take_glitches(&mut self, slot: usize) -> Option<u32> {
        let g = self.glitches(slot)?;
        take_flag(&mut self.glitch_valid, slot).then_some(g)
    }

    unsafe fn write_sets(&self, d: &ash::Device) {
        let v = |i: usize| self.images[i].view;
        for p in 0..2 {
            let q = 1 - p;
            write_set(d, self.luma_sets[p], &[v(p), v(pyr(p, 0))]);
            for l in 1..LEVELS {
                write_set(d, self.reduce_sets[p][l - 1], &[v(pyr(p, l - 1)), v(pyr(p, l))]);
            }
            for (l, &set) in self.match_sets[p].iter().enumerate() {
                let coarse = if l + 1 < LEVELS { v(MEDIAN_BASE + l) } else { v(DUMMY) };
                write_set(d, set, &[v(pyr(q, l)), v(pyr(p, l)), coarse, v(FLOW_BASE + l)]);
            }
            for k in 0..self.outputs {
                let out = v(out_image(k));
                write_set(d, self.warp_sets[p][k], &[v(q), v(p), v(FLOW_BASE), out, v(pyr(q, 0)), v(pyr(p, 0)), v(COUNTERS), v(TILES)]);
                write_set(d, self.fixup_sets[p][k], &[v(COUNTERS), v(p), out, v(q), v(TILES)]);
            }
            write_set(d, self.glitch_sets[p], &[v(q), v(p), v(out_image(0)), v(GLITCHES)]);
        }
        for l in 1..LEVELS {
            write_set(d, self.median_sets[l - 1], &[v(FLOW_BASE + l), v(MEDIAN_BASE + l - 1)]);
        }
    }

    /// # Safety
    /// The GPU must be done with these resources.
    pub unsafe fn destroy(&mut self, d: &ash::Device) {
        if let Some(mut s) = self.snapshot.take() {
            s.destroy(d);
        }
        if let Some(f) = self.flow_readback.take() {
            d.unmap_memory(f.memory);
            d.destroy_buffer(f.buffer, None);
            d.free_memory(f.memory, None);
        }
        if !self.mapped.0.is_null() {
            d.unmap_memory(self.readback_memory);
        }
        if self.readback != vk::Buffer::null() {
            d.destroy_buffer(self.readback, None);
        }
        if self.readback_memory != vk::DeviceMemory::null() {
            d.free_memory(self.readback_memory, None);
        }
        d.destroy_descriptor_pool(self.pool, None);
        for img in &self.images {
            destroy_image(d, img);
        }
    }

    /// Records the battery pass into `cmd` (already begun): copies the game image in, builds its
    /// pyramid and flow, and writes each spare image `k` (interpolated at `t = (k + 1) / (n + 1)`
    /// for `n` spares, or a copy when there is no previous frame). With no spares (a still screen)
    /// it still blends once at the first output's time so the change counts stay current. Leaves the
    /// swapchain images in `PRESENT_SRC_KHR`.
    ///
    /// # Safety
    /// `cmd` must be recording; `game` and `spares` must be images of this swapchain, at most
    /// `outputs` spares.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn record(
        &mut self,
        d: &ash::Device,
        cmd: vk::CommandBuffer,
        p: &Pipelines,
        game: vk::Image,
        spares: &[vk::Image],
        slot: usize,
        stamps: Option<(vk::QueryPool, u32)>,
        check_glitches: bool,
        stage: bool,
    ) -> BatteryStep {
        let stamp = |i: u32| {
            if let Some((pool, base)) = stamps {
                d.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, pool, base + i);
            }
        };
        let spares = &spares[..spares.len().min(self.outputs)];
        use vk::{AccessFlags as A, ImageLayout as L, PipelineStageFlags as S};
        if !self.initialized {
            let barriers: Vec<vk::ImageMemoryBarrier> = self
                .images
                .iter()
                .map(|img| {
                    vk::ImageMemoryBarrier::default()
                        .image(img.image)
                        .old_layout(L::UNDEFINED)
                        .new_layout(L::GENERAL)
                        .dst_access_mask(A::MEMORY_READ | A::MEMORY_WRITE)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .subresource_range(color_range())
                })
                .collect();
            d.cmd_pipeline_barrier(cmd, S::TOP_OF_PIPE, S::TRANSFER | S::COMPUTE_SHADER, vk::DependencyFlags::empty(), &[], &[], &barriers);
            self.initialized = true;
        }
        let step = battery_step(self.has_prev, false);
        let cur = self.parity.cur();
        let (w, h) = (self.extent.width, self.extent.height);
        let full = vk::ImageCopy::default()
            .src_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1))
            .dst_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1))
            .extent(vk::Extent3D { width: w, height: h, depth: 1 });

        image_barrier(d, cmd, game, L::PRESENT_SRC_KHR, L::TRANSFER_SRC_OPTIMAL, A::empty(), A::TRANSFER_READ, S::TRANSFER, S::TRANSFER);
        memory_barrier(d, cmd, S::COMPUTE_SHADER | S::TRANSFER, S::TRANSFER | S::COMPUTE_SHADER);
        d.cmd_copy_image(cmd, game, L::TRANSFER_SRC_OPTIMAL, self.images[cur].image, L::GENERAL, &[full]);
        memory_barrier(d, cmd, S::TRANSFER, S::COMPUTE_SHADER);

        let levels = level_sizes(w, h);
        let flows = flow_sizes(&levels);
        let fmt = self.format.code();
        dispatch(
            d,
            cmd,
            &p.luma,
            self.luma_sets[cur],
            &push3(w.to_le_bytes(), h.to_le_bytes(), fmt.to_le_bytes()),
            groups(levels[0].0, levels[0].1),
        );
        for l in 1..LEVELS {
            memory_barrier(d, cmd, S::COMPUTE_SHADER, S::COMPUTE_SHADER);
            let (iw, ih) = levels[l - 1];
            dispatch(
                d,
                cmd,
                &p.reduce,
                self.reduce_sets[cur][l - 1],
                &push2(iw.to_le_bytes(), ih.to_le_bytes()),
                groups(levels[l].0, levels[l].1),
            );
        }

        stamp(1);
        for &spare in spares {
            image_barrier(d, cmd, spare, L::UNDEFINED, L::TRANSFER_DST_OPTIMAL, A::empty(), A::TRANSFER_WRITE, S::TRANSFER, S::TRANSFER);
        }
        if step == BatteryStep::Interpolate {
            for l in (0..LEVELS).rev() {
                memory_barrier(d, cmd, S::COMPUTE_SHADER, S::COMPUTE_SHADER);
                let (lw, lh) = levels[l];
                let (bw, bh) = flows[l];
                let has_coarse = l + 1 < LEVELS;
                let (cw, ch) = if has_coarse { flows[l + 1] } else { (1, 1) };
                let radius = level_radius(l);
                let push = push6([
                    lw.to_le_bytes(),
                    lh.to_le_bytes(),
                    cw.to_le_bytes(),
                    ch.to_le_bytes(),
                    radius.to_le_bytes(),
                    (has_coarse as u32).to_le_bytes(),
                ]);
                dispatch(d, cmd, &p.block_match, self.match_sets[cur][l], &push, (bw, bh));
                if l > 0 {
                    memory_barrier(d, cmd, S::COMPUTE_SHADER, S::COMPUTE_SHADER);
                    dispatch(d, cmd, &p.median, self.median_sets[l - 1], &push2(bw.to_le_bytes(), bh.to_le_bytes()), groups(bw, bh));
                }
            }
            stamp(2);
            memory_barrier(d, cmd, S::COMPUTE_SHADER, S::TRANSFER);
            let check = glitch_pass_runs(step, check_glitches);
            let cleared: &[usize] = if check { &[COUNTERS, TILES, GLITCHES] } else { &[COUNTERS, TILES] };
            for &image in cleared {
                d.cmd_clear_color_image(
                    cmd,
                    self.images[image].image,
                    L::GENERAL,
                    &vk::ClearColorValue { uint32: [0; 4] },
                    &[color_range()],
                );
            }
            memory_barrier(d, cmd, S::TRANSFER, S::COMPUTE_SHADER);
            let threshold = haqengine_core::frame_change::cut_threshold_pixels(w * h);
            let blends = spares.len().max(1);
            let m = blends as u32 + 1;
            for (k, t) in haqengine_core::blend_times(m).enumerate() {
                let row = k as u32;
                let push = [
                    w.to_le_bytes(),
                    h.to_le_bytes(),
                    flows[0].0.to_le_bytes(),
                    flows[0].1.to_le_bytes(),
                    t.to_le_bytes(),
                    fmt.to_le_bytes(),
                    row.to_le_bytes(),
                ];
                dispatch(d, cmd, &p.warp, self.warp_sets[cur][k], push.as_flattened(), blend_groups(w, h));
            }
            stamp(3);
            memory_barrier(d, cmd, S::COMPUTE_SHADER, S::COMPUTE_SHADER);
            for ((k, &set), t) in self.fixup_sets[cur][..blends].iter().enumerate().zip(haqengine_core::blend_times(m)) {
                let fix = [
                    w.to_le_bytes(),
                    h.to_le_bytes(),
                    threshold.to_le_bytes(),
                    (k as u32).to_le_bytes(),
                    t.to_le_bytes(),
                    fmt.to_le_bytes(),
                ];
                dispatch(d, cmd, &p.fixup, set, fix.as_flattened(), groups(w, h));
            }
            stamp(4);
            if check {
                memory_barrier(d, cmd, S::COMPUTE_SHADER, S::COMPUTE_SHADER);
                dispatch(
                    d,
                    cmd,
                    &p.glitch,
                    self.glitch_sets[cur],
                    &push3(w.to_le_bytes(), h.to_le_bytes(), fmt.to_le_bytes()),
                    groups(w, h),
                );
            }
            memory_barrier(d, cmd, S::COMPUTE_SHADER, S::TRANSFER);
            if slot < self.readback_valid.len() {
                let region = vk::BufferImageCopy::default()
                    .buffer_offset((slot * READBACK_STRIDE) as u64)
                    .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1))
                    .image_extent(vk::Extent3D { width: 2, height: 1, depth: 1 });
                d.cmd_copy_image_to_buffer(cmd, self.images[COUNTERS].image, L::GENERAL, self.readback, &[region]);
                if check {
                    let one = region.buffer_offset((slot * READBACK_STRIDE + 8) as u64).image_extent(vk::Extent3D {
                        width: 1,
                        height: 1,
                        depth: 1,
                    });
                    d.cmd_copy_image_to_buffer(cmd, self.images[GLITCHES].image, L::GENERAL, self.readback, &[one]);
                }
                self.flow_valid[slot] = false;
                if let (true, Some(f)) = (check, self.flow_readback.as_ref()) {
                    let flow = &self.images[FLOW_BASE];
                    let region = vk::BufferImageCopy::default()
                        .buffer_offset(flow_part(slot, f.width, f.height).0)
                        .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1))
                        .image_extent(vk::Extent3D { width: flow.width, height: flow.height, depth: 1 });
                    d.cmd_copy_image_to_buffer(cmd, flow.image, L::GENERAL, f.buffer, &[region]);
                    self.flow_valid[slot] = true;
                }
                if let Some(snap) = self.snapshot.as_mut().filter(|s| stages(step, stage, s.state.can_stage(), true)) {
                    let sources = [self.parity.prev(), cur, RAW_OUT, FLOW_BASE];
                    for (&index, &(_, offset, _)) in sources.iter().zip(&snap.layout.parts) {
                        let img = &self.images[index];
                        let region = vk::BufferImageCopy::default()
                            .buffer_offset(offset)
                            .image_subresource(
                                vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1),
                            )
                            .image_extent(vk::Extent3D { width: img.width, height: img.height, depth: 1 });
                        d.cmd_copy_image_to_buffer(cmd, img.image, L::GENERAL, snap.buffer, &[region]);
                    }
                    snap.state.staged(slot);
                }
                let to_host = vk::MemoryBarrier::default().src_access_mask(A::TRANSFER_WRITE).dst_access_mask(A::HOST_READ);
                d.cmd_pipeline_barrier(cmd, S::TRANSFER, S::HOST, vk::DependencyFlags::empty(), &[to_host], &[], &[]);
                self.readback_valid[slot] = true;
                self.glitch_valid[slot] = check;
            }
            for (k, &spare) in spares.iter().enumerate() {
                d.cmd_copy_image(cmd, self.images[out_image(k)].image, L::GENERAL, spare, L::TRANSFER_DST_OPTIMAL, &[full]);
            }
        } else {
            if slot < self.readback_valid.len() {
                self.readback_valid[slot] = false;
                self.glitch_valid[slot] = false;
                self.flow_valid[slot] = false;
            }
            for &spare in spares {
                d.cmd_copy_image(cmd, game, L::TRANSFER_SRC_OPTIMAL, spare, L::TRANSFER_DST_OPTIMAL, &[full]);
            }
        }
        for &spare in spares {
            image_barrier(
                d,
                cmd,
                spare,
                L::TRANSFER_DST_OPTIMAL,
                L::PRESENT_SRC_KHR,
                A::TRANSFER_WRITE,
                A::empty(),
                S::TRANSFER,
                S::BOTTOM_OF_PIPE,
            );
        }
        image_barrier(
            d,
            cmd,
            game,
            L::TRANSFER_SRC_OPTIMAL,
            L::PRESENT_SRC_KHR,
            A::TRANSFER_READ,
            A::empty(),
            S::TRANSFER,
            S::BOTTOM_OF_PIPE,
        );
        step
    }

    /// Debug snapshot: after this frame's submit (same queue), copies the previous and current real
    /// frames, the generated frame and the level-0 flow to files in `dir`. Waits for the GPU.
    ///
    /// # Safety
    /// Call after this frame's commands were submitted to `queue` and before `submitted()`.
    pub unsafe fn dump(
        &self,
        device: &DeviceData,
        pool: vk::CommandPool,
        queue: vk::Queue,
        dir: &std::path::Path,
    ) -> Result<(), vk::Result> {
        let d = &device.device;
        let memory = device.instance.instance.get_physical_device_memory_properties(device.physical_device);
        let flow0 = FLOW_BASE;
        let picks = [(self.parity.prev(), "prev", 4u64), (self.parity.cur(), "cur", 4), (RAW_OUT, "out", 4), (flow0, "flow", 8)];
        let mut buffers: Vec<(vk::Buffer, vk::DeviceMemory, u64, &str)> = Vec::new();
        let result = (|| -> Result<(), vk::Result> {
            for &(index, name, bpp) in &picks {
                let img = &self.images[index];
                let size = img.width as u64 * img.height as u64 * bpp;
                let buffer =
                    d.create_buffer(&vk::BufferCreateInfo::default().size(size).usage(vk::BufferUsageFlags::TRANSFER_DST), None)?;
                let req = d.get_buffer_memory_requirements(buffer);
                let flags = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
                let Some(kind) = (0..memory.memory_type_count)
                    .find(|&i| req.memory_type_bits & (1 << i) != 0 && memory.memory_types[i as usize].property_flags.contains(flags))
                else {
                    d.destroy_buffer(buffer, None);
                    return Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY);
                };
                let mem = d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(kind), None)?;
                d.bind_buffer_memory(buffer, mem, 0)?;
                buffers.push((buffer, mem, size, name));
            }
            let cmd = d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default().command_pool(pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1),
            )?[0];
            if let Some(set) = device.set_loader_data {
                let _ = set(d.handle(), vk::Handle::as_raw(cmd) as *mut std::ffi::c_void);
            }
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
            memory_barrier(d, cmd, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::TRANSFER);
            for (i, &(index, _, _)) in picks.iter().enumerate() {
                let img = &self.images[index];
                let region = vk::BufferImageCopy::default()
                    .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1))
                    .image_extent(vk::Extent3D { width: img.width, height: img.height, depth: 1 });
                d.cmd_copy_image_to_buffer(cmd, img.image, vk::ImageLayout::GENERAL, buffers[i].0, &[region]);
            }
            let to_host =
                vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ);
            d.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[to_host],
                &[],
                &[],
            );
            d.end_command_buffer(cmd)?;
            let fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
            let cmds = [cmd];
            let submitted = d.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&cmds)], fence);
            let waited = submitted.and_then(|_| d.wait_for_fences(&[fence], true, 2_000_000_000));
            d.destroy_fence(fence, None);
            d.free_command_buffers(pool, &cmds);
            waited?;
            let _ = std::fs::create_dir_all(dir);
            for &(_, mem, size, name) in &buffers {
                let ptr = d.map_memory(mem, 0, size, vk::MemoryMapFlags::empty())?;
                let bytes = std::slice::from_raw_parts(ptr as *const u8, size as usize);
                let _ = std::fs::write(dir.join(format!("{name}.raw")), bytes);
                d.unmap_memory(mem);
            }
            let f0 = &self.images[flow0];
            let meta = format!("{} {} {} {} {}\n", self.extent.width, self.extent.height, self.format.code(), f0.width, f0.height);
            let _ = std::fs::write(dir.join("meta.txt"), meta);
            Ok(())
        })();
        for (buffer, mem, _, _) in buffers {
            d.destroy_buffer(buffer, None);
            d.free_memory(mem, None);
        }
        result
    }

    /// Call after the recorded commands were submitted: the current frame becomes the previous one.
    pub fn submitted(&mut self) {
        self.parity.advance();
        self.has_prev = true;
    }

    /// Call when a present skipped battery work: the next frame starts over with a copy.
    pub fn forget_previous(&mut self) {
        self.has_prev = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flow_part_places_each_slot() {
        assert_eq!(flow_part(0, 81, 51), (0, 81 * 51 * 8));
        assert_eq!(flow_part(2, 81, 51), (2 * 81 * 51 * 8, 81 * 51 * 8));
    }

    #[test]
    fn only_an_interpolated_frame_is_staged() {
        assert!(stages(BatteryStep::Interpolate, true, true, true));
        assert!(!stages(BatteryStep::CopyAndPrime, true, true, true));
        assert!(!stages(BatteryStep::Interpolate, false, true, true));
        assert!(!stages(BatteryStep::Interpolate, true, false, true));
        assert!(!stages(BatteryStep::Interpolate, true, true, false));
    }

    #[test]
    fn a_glitch_value_is_read_once() {
        let mut flags = vec![false, true];
        assert!(take_flag(&mut flags, 1));
        assert!(!take_flag(&mut flags, 1));
        assert!(!take_flag(&mut flags, 0));
        assert!(!take_flag(&mut flags, 5));
    }

    #[test]
    fn glitch_pass_only_when_snapshots_on() {
        assert!(!glitch_pass_runs(BatteryStep::Interpolate, false));
        assert!(glitch_pass_runs(BatteryStep::Interpolate, true));
        assert!(!glitch_pass_runs(BatteryStep::CopyAndPrime, true));
    }

    #[test]
    fn readback_has_room_for_the_glitch_word() {
        const { assert!(READBACK_STRIDE >= 12) };
    }

    #[test]
    fn level_sizes_1280x800() {
        assert_eq!(level_sizes(1280, 800), [(640, 400), (320, 200), (160, 100), (80, 50)]);
        assert_eq!(level_sizes(1281, 801), [(641, 401), (321, 201), (161, 101), (81, 51)]);
    }

    #[test]
    fn flow_sizes_match_blocks() {
        assert_eq!(flow_sizes(&level_sizes(1280, 800)), [(80, 50), (40, 25), (20, 13), (10, 7)]);
        assert_eq!(flow_sizes(&level_sizes(1281, 801)), [(81, 51), (41, 26), (21, 13), (11, 7)]);
    }

    #[test]
    fn parity_alternates_and_skip_keeps_prev() {
        let mut p = Parity::new();
        assert_ne!(p.cur(), p.prev());
        let first = p.cur();
        p.advance();
        assert_eq!(p.prev(), first);
        assert_ne!(p.cur(), first);
        p.advance();
        assert_eq!(p.cur(), first);
    }

    #[test]
    fn push_bytes_are_little_endian_in_order() {
        assert_eq!(push2(1u32.to_le_bytes(), 2u32.to_le_bytes()), [1, 0, 0, 0, 2, 0, 0, 0]);
        assert_eq!(push3(1u32.to_le_bytes(), 2u32.to_le_bytes(), 0.5f32.to_le_bytes())[8..], 0.5f32.to_le_bytes());
        let six = push6([1u32, 2, 3, 4, 5, 6].map(u32::to_le_bytes));
        assert_eq!(six[20..], 6u32.to_le_bytes());
        assert_eq!(six[..4], 1u32.to_le_bytes());
    }

    #[test]
    fn battery_state_resets_on_new_extent() {
        assert_eq!(battery_step(true, false), BatteryStep::Interpolate);
        assert_eq!(battery_step(false, false), BatteryStep::CopyAndPrime);
        assert_eq!(battery_step(true, true), BatteryStep::CopyAndPrime);
    }
}
