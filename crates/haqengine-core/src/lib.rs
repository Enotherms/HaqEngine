//! Platform-independent parts of HaqEngine: settings, logging and handle bookkeeping.

pub mod blend;
pub mod cadence;
pub mod config;
pub mod flow;
pub mod frame_cap;
pub mod frame_change;
pub mod fsr3_flow;
pub mod fsr3_interp;
pub mod glitch;
pub mod handle_map;
pub mod image;
pub mod load_cap;
pub mod log;
pub mod memory;
pub mod overlay;
pub mod pacing;
pub mod packed;
pub mod phases;
pub mod quality;
pub mod reference;
pub mod refresh;
pub mod settings;
pub mod stats;

pub use handle_map::HandleMap;
pub use image::{Image, Rgba8, checker, gradient, noise, shift};
pub use log::{LOG_CAP_BYTES, Logger};
pub use pacing::{MAX_GENERATED, MAX_MULTIPLIER, blend_times};
pub use packed::PackedFormat;
pub use reference::{CompareReport, Mismatch, blend, compare_f32, compare_rg32f, compare_rgba8, luma_downsample};
pub use settings::{Cadence, Mode, Settings, process_name};
pub use stats::{FrameStats, STATS_CAPACITY, Summary, should_log};
