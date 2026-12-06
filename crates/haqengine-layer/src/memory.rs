//! Asks the driver how much GPU memory is still free (`VK_EXT_memory_budget`) before HaqEngine
//! allocates, so generation turns off cleanly instead of filling memory.

use crate::state::DeviceData;
use ash::vk;
use haqengine_core::memory::{generation_bytes, memory_fits, mib};

/// Budget and usage of every device-local heap, or `None` when the device cannot report them.
unsafe fn device_local_heaps(device: &DeviceData) -> Option<Vec<(u64, u64)>> {
    let instance = &device.instance;
    if instance.api_version < vk::API_VERSION_1_1 {
        return None;
    }
    let pd = device.physical_device;
    let props = instance.instance.get_physical_device_properties(pd);
    if props.api_version < vk::API_VERSION_1_1 {
        return None;
    }
    let exts = instance.instance.enumerate_device_extension_properties(pd).ok()?;
    let supported = exts.iter().any(|e| e.extension_name_as_c_str().is_ok_and(|n| n == ash::ext::memory_budget::NAME));
    if !supported {
        return None;
    }
    let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
    let mut props2 = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
    instance.instance.get_physical_device_memory_properties2(pd, &mut props2);
    let memory = props2.memory_properties;
    Some(
        (0..memory.memory_heap_count as usize)
            .filter(|&h| memory.memory_heaps[h].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .map(|h| (budget.heap_budget[h], budget.heap_usage[h]))
            .collect(),
    )
}

/// Whether a `extent` swapchain's generation resources fit in free GPU memory. `Err` carries the
/// log text when they do not; a device that cannot report its budget is not checked.
///
/// # Safety
/// `device` must be live.
pub unsafe fn check_generation(device: &DeviceData, extent: vk::Extent2D) -> Result<(), String> {
    let Some(heaps) = device_local_heaps(device) else { return Ok(()) };
    let need = generation_bytes(extent.width, extent.height);
    if heaps.is_empty() || heaps.iter().any(|&(budget, usage)| memory_fits(budget, usage, need)) {
        return Ok(());
    }
    let free = heaps.iter().map(|&(b, u)| b.saturating_sub(u)).max().unwrap_or(0);
    Err(format!("not enough free GPU memory (need about {} MiB plus a reserve, {} MiB free)", mib(need), mib(free)))
}
