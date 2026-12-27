//! Settings read from the environment at load time.

use std::path::PathBuf;

/// How generated frames are made.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// Motion-compensated interpolation (block matching + warp).
    Battery,
    /// The real frame shown twice (M1).
    Copy,
    /// FSR 3 optical flow at half resolution with HaqEngine's per-pixel blend (M4).
    Quality,
}

/// How the multiplier is chosen.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Cadence {
    /// The configured multiplier, always.
    #[default]
    Fixed,
    /// The whole multiplier, up to the configured one, whose real frame rate the game holds at the
    /// display's refresh.
    Auto,
}

/// The lowest and highest refresh rate `HAQENGINE_REFRESH` and `refresh` accept.
pub const REFRESH_RANGE: std::ops::RangeInclusive<u32> = 20..=240;

/// The cadence name used in the file and in `HAQENGINE_CADENCE`.
pub fn parse_cadence(name: &str) -> Option<Cadence> {
    match name.trim().to_ascii_lowercase().as_str() {
        "fixed" => Some(Cadence::Fixed),
        "auto" => Some(Cadence::Auto),
        _ => None,
    }
}

/// Settings HaqEngine reads once when it loads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Settings {
    /// Where to write the log, or `None` for no log.
    pub log_path: Option<PathBuf>,
    /// Frames shown per real frame: 1 (pass-through) to `MAX_MULTIPLIER`.
    pub multiplier: u32,
    /// Set when the requested multiplier was clamped.
    pub multiplier_note: Option<String>,
    pub mode: Mode,
    /// Set when `HAQENGINE_MODE` held an unknown value.
    pub mode_note: Option<String>,
    /// Notes from reading `conf.toml` at start.
    pub config_notes: Vec<String>,
    /// Whether generated presents wait for the screen so at most one frame queues ahead
    /// (`HAQENGINE_PACING=0` or `off` turns it off; presents are still watched and timed).
    pub pacing: bool,
    /// Whether a menu-like frame shows the current frame instead of a generated one
    /// (`HAQENGINE_MENU=0` or `off` turns it off).
    pub menu: bool,
    /// `HAQENGINE_EXTRA_IMAGES`: images added to the game's own count when generating, replacing
    /// the planner's choice (0 to 8; `None` keeps the planner's choice).
    pub extra_images: Option<u32>,
    /// Set when `HAQENGINE_EXTRA_IMAGES` held an unusable value.
    pub extra_images_note: Option<String>,
    /// Measure-only mode (`HAQENGINE_MEASURE=1`): every present passes through untouched and the
    /// real frame rate is logged, so a game can be measured while another engine generates.
    pub measure: bool,
    /// Set when measure-only mode overrides a requested multiplier.
    pub measure_note: Option<String>,
    /// `HAQENGINE_LOW_LATENCY=1`: with a cap, wait after presenting instead of before, so the
    /// game starts its next frame later.
    pub low_latency: bool,
    /// `HAQENGINE_TIMING=1`: log Battery's GPU time per phase.
    pub timing: bool,
    /// `HAQENGINE_CADENCE`: fixed (default) or auto.
    pub cadence: Cadence,
    /// `HAQENGINE_REFRESH`: the display refresh in hertz, instead of measuring it.
    pub refresh: Option<u32>,
    /// Set when `HAQENGINE_CADENCE` or `HAQENGINE_REFRESH` held an unknown value.
    pub cadence_note: Option<String>,
    /// `HAQENGINE_CAP`: the engine frame cap in fps (0 is off).
    pub cap: u32,
    /// Set when `HAQENGINE_CAP` held an unknown value.
    pub cap_note: Option<String>,
    /// `HAQENGINE_LOAD_CAP`: the GPU busy percent the load cap aims for (0 is off).
    pub load_cap: u32,
    /// Set when `HAQENGINE_LOAD_CAP` held an unknown value.
    pub load_cap_note: Option<String>,
    /// `HAQENGINE_OVERLAY=1`: draw the status overlay.
    pub overlay: bool,
}

impl Settings {
    /// Builds settings from an environment lookup (normally `std::env::var`).
    pub fn from_lookup(get: impl Fn(&str) -> Option<String>) -> Settings {
        let non_empty = |k: &str| get(k).filter(|v| !v.is_empty());
        let log_path = match non_empty("HAQENGINE_LOG").as_deref() {
            Some("0") | Some("off") => None,
            Some(path) => Some(PathBuf::from(path)),
            None => non_empty("XDG_STATE_HOME")
                .map(PathBuf::from)
                .or_else(|| non_empty("HOME").map(|h| PathBuf::from(h).join(".local/state")))
                .map(|base| base.join("haqengine/haqengine.log")),
        };
        let (multiplier, multiplier_note) = match get("HAQENGINE_MULTIPLIER").as_deref().map(str::trim) {
            None => (1, None),
            Some(v) => match v.parse::<u32>() {
                Ok(m @ 1..=crate::pacing::MAX_MULTIPLIER) => (m, None),
                _ => (1, Some(format!("unknown HAQENGINE_MULTIPLIER {v:?}; using 1"))),
            },
        };
        let (mode, mode_note) = match get("HAQENGINE_MODE").map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            None | Some("") | Some("battery") => (Mode::Battery, None),
            Some("copy") => (Mode::Copy, None),
            Some("quality") => (Mode::Quality, None),
            Some(other) => (Mode::Battery, Some(format!("unknown HAQENGINE_MODE {other:?}; using battery"))),
        };
        let pacing = !matches!(get("HAQENGINE_PACING").map(|v| v.trim().to_ascii_lowercase()).as_deref(), Some("0") | Some("off"));
        let menu = !matches!(get("HAQENGINE_MENU").map(|v| v.trim().to_ascii_lowercase()).as_deref(), Some("0") | Some("off"));
        let (extra_images, extra_images_note) = match get("HAQENGINE_EXTRA_IMAGES") {
            None => (None, None),
            Some(v) => match v.trim().parse::<u32>() {
                Ok(n @ 0..=8) => (Some(n), None),
                _ => (None, Some(format!("unknown HAQENGINE_EXTRA_IMAGES {v:?}; using the default"))),
            },
        };
        let measure =
            matches!(get("HAQENGINE_MEASURE").map(|v| v.trim().to_ascii_lowercase()).as_deref(), Some("1") | Some("on") | Some("true"));
        let measure_note = measure_note(measure, multiplier);
        let low_latency =
            matches!(get("HAQENGINE_LOW_LATENCY").map(|v| v.trim().to_ascii_lowercase()).as_deref(), Some("1") | Some("on") | Some("true"));
        let timing =
            matches!(get("HAQENGINE_TIMING").map(|v| v.trim().to_ascii_lowercase()).as_deref(), Some("1") | Some("on") | Some("true"));
        let mut cadence_note = None;
        let cadence = match get("HAQENGINE_CADENCE").filter(|v| !v.trim().is_empty()) {
            None => Cadence::Fixed,
            Some(v) => parse_cadence(&v).unwrap_or_else(|| {
                cadence_note = Some(format!("unknown HAQENGINE_CADENCE {v:?}; using fixed"));
                Cadence::Fixed
            }),
        };
        let refresh = match get("HAQENGINE_REFRESH").map(|v| v.trim().to_string()).filter(|v| !v.is_empty()) {
            None => None,
            Some(v) => match v.parse::<u32>() {
                Ok(hz) if REFRESH_RANGE.contains(&hz) => Some(hz),
                _ => {
                    cadence_note = Some(format!("unknown HAQENGINE_REFRESH {v:?}; measuring the refresh instead"));
                    None
                }
            },
        };
        let (cap, cap_note) = match get("HAQENGINE_CAP").map(|v| v.trim().to_string()).filter(|v| !v.is_empty()) {
            None => (0, None),
            Some(v) => match v.parse::<u32>() {
                Ok(fps) if fps == 0 || crate::frame_cap::CAP_RANGE.contains(&fps) => (fps, None),
                _ => (0, Some(format!("unknown HAQENGINE_CAP {v:?}; no engine cap"))),
            },
        };
        let (load_cap, load_cap_note) = match get("HAQENGINE_LOAD_CAP").map(|v| v.trim().to_string()).filter(|v| !v.is_empty()) {
            None => (0, None),
            Some(v) => match v.parse::<u32>() {
                Ok(b) if b == 0 || crate::load_cap::LOAD_TARGET_RANGE.contains(&b) => (b, None),
                _ => (0, Some(format!("unknown HAQENGINE_LOAD_CAP {v:?}; no load cap"))),
            },
        };
        let overlay =
            matches!(get("HAQENGINE_OVERLAY").map(|v| v.trim().to_ascii_lowercase()).as_deref(), Some("1") | Some("on") | Some("true"));
        Settings {
            log_path,
            multiplier,
            multiplier_note,
            mode,
            mode_note,
            config_notes: Vec::new(),
            pacing,
            menu,
            extra_images,
            extra_images_note,
            measure,
            measure_note,
            low_latency,
            timing,
            cadence,
            refresh,
            cadence_note,
            cap,
            cap_note,
            load_cap,
            load_cap_note,
            overlay,
        }
    }
}

impl Settings {
    /// Settings from the environment over the config file's profile for `process`: a variable that
    /// is set wins, otherwise the game's section, then `[default]`, then the built-in values.
    pub fn from_lookup_and_file(get: impl Fn(&str) -> Option<String>, file: Option<&crate::config::FileConfig>, process: &str) -> Settings {
        let profile = crate::config::resolve(file, process, get("HAQENGINE_PROFILE").as_deref().filter(|p| !p.is_empty()));
        let set = |k: &str| get(k).is_some_and(|v| !v.trim().is_empty());
        let (mode_set, multiplier_set) = (set("HAQENGINE_MODE"), set("HAQENGINE_MULTIPLIER"));
        let (cadence_set, refresh_set) = (set("HAQENGINE_CADENCE"), set("HAQENGINE_REFRESH"));
        let (cap_set, load_cap_set) = (set("HAQENGINE_CAP"), set("HAQENGINE_LOAD_CAP"));
        let overlay_set = set("HAQENGINE_OVERLAY");
        let mut s = Settings::from_lookup(get);
        if !cap_set {
            s.cap = profile.cap.unwrap_or(0);
        }
        if !load_cap_set {
            s.load_cap = profile.load_cap.unwrap_or(0);
        }
        if !overlay_set {
            s.overlay = profile.overlay.unwrap_or(false);
        }
        if !cadence_set {
            s.cadence = profile.cadence.unwrap_or_default();
        }
        if !refresh_set {
            s.refresh = profile.refresh;
        }
        if !mode_set {
            s.mode = profile.mode.unwrap_or(Mode::Battery);
        }
        if !multiplier_set {
            s.multiplier = profile.multiplier.unwrap_or(1);
        }
        s.measure_note = measure_note(s.measure, s.multiplier);
        s
    }
}

impl Settings {
    /// Warnings about the environment, to log once when HaqEngine loads.
    pub fn notes(&self) -> Vec<String> {
        self.mode_note
            .iter()
            .chain(self.multiplier_note.iter())
            .chain(self.measure_note.iter())
            .chain(self.cadence_note.iter())
            .chain(self.cap_note.iter())
            .chain(self.extra_images_note.iter())
            .chain(self.load_cap_note.iter())
            .chain(self.config_notes.iter())
            .cloned()
            .collect()
    }
}

fn measure_note(measure: bool, multiplier: u32) -> Option<String> {
    (measure && multiplier >= 2).then(|| "HAQENGINE_MEASURE set: generation off, measuring only".to_string())
}

/// Turns the contents of `/proc/self/comm` into a process name.
pub fn process_name(comm: &str) -> String {
    let name = comm.trim();
    if name.is_empty() { "unknown".to_string() } else { name.to_string() }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        move |k| pairs.iter().find(|(n, _)| *n == k).map(|(_, v)| v.to_string())
    }

    #[test]
    fn settings_log_off() {
        assert_eq!(Settings::from_lookup(env(&[("HAQENGINE_LOG", "off"), ("HOME", "/home/deck")])).log_path, None);
        assert_eq!(Settings::from_lookup(env(&[("HAQENGINE_LOG", "0"), ("HOME", "/home/deck")])).log_path, None);
    }

    #[test]
    fn settings_log_explicit_path() {
        assert_eq!(Settings::from_lookup(env(&[("HAQENGINE_LOG", "/tmp/x.log")])).log_path, Some(PathBuf::from("/tmp/x.log")));
    }

    #[test]
    fn settings_log_default_prefers_xdg_state() {
        assert_eq!(
            Settings::from_lookup(env(&[("XDG_STATE_HOME", "/s"), ("HOME", "/home/deck")])).log_path,
            Some(PathBuf::from("/s/haqengine/haqengine.log"))
        );
        assert_eq!(
            Settings::from_lookup(env(&[("HOME", "/home/deck")])).log_path,
            Some(PathBuf::from("/home/deck/.local/state/haqengine/haqengine.log"))
        );
        assert_eq!(Settings::from_lookup(env(&[])).log_path, None);
    }

    #[test]
    fn multiplier_defaults_to_1() {
        assert_eq!(Settings::from_lookup(env(&[])).multiplier, 1);
    }

    #[test]
    fn multiplier_accepts_1_to_4() {
        for m in 1..=4u32 {
            let s = Settings::from_lookup(env(&[("HAQENGINE_MULTIPLIER", &m.to_string())]));
            assert_eq!((s.multiplier, s.multiplier_note), (m, None), "{m}");
        }
    }

    #[test]
    fn multiplier_rejects_5_and_garbage_with_note() {
        for v in ["5", "0", "x"] {
            let s = Settings::from_lookup(env(&[("HAQENGINE_MULTIPLIER", v)]));
            assert_eq!(s.multiplier, 1, "{v}");
            assert!(s.multiplier_note.is_some(), "{v}");
        }
    }

    #[test]
    fn multiplier_rejects_garbage() {
        for v in ["0", "9", "x", "", "-2"] {
            assert_eq!(Settings::from_lookup(env(&[("HAQENGINE_MULTIPLIER", v)])).multiplier, 1, "{v}");
        }
    }

    #[test]
    fn low_latency_is_off_unless_asked_for() {
        assert!(!Settings::from_lookup(env(&[])).low_latency);
        assert!(!Settings::from_lookup(env(&[("HAQENGINE_LOW_LATENCY", "0")])).low_latency);
        assert!(Settings::from_lookup(env(&[("HAQENGINE_LOW_LATENCY", "1")])).low_latency);
        assert!(Settings::from_lookup(env(&[("HAQENGINE_LOW_LATENCY", "on")])).low_latency);
    }

    #[test]
    fn timing_flag_parses() {
        assert!(Settings::from_lookup(env(&[("HAQENGINE_TIMING", "1")])).timing);
        assert!(Settings::from_lookup(env(&[("HAQENGINE_TIMING", "on")])).timing);
        assert!(!Settings::from_lookup(env(&[("HAQENGINE_TIMING", "0")])).timing);
        assert!(!Settings::from_lookup(env(&[])).timing);
    }

    #[test]
    fn measure_flag_parses() {
        for v in ["1", "on", "true", " ON "] {
            assert!(Settings::from_lookup(env(&[("HAQENGINE_MEASURE", v)])).measure, "{v}");
        }
        for v in ["0", "", "off"] {
            assert!(!Settings::from_lookup(env(&[("HAQENGINE_MEASURE", v)])).measure, "{v}");
        }
        assert!(!Settings::from_lookup(env(&[])).measure);
    }

    #[test]
    fn measure_note_covers_a_multiplier_from_the_file() {
        let file =
            crate::config::FileConfig { default: crate::config::Profile { multiplier: Some(2), ..Default::default() }, games: Vec::new() };
        let s = Settings::from_lookup_and_file(env(&[("HAQENGINE_MEASURE", "1")]), Some(&file), "game");
        assert!(s.notes().iter().any(|n| n.contains("measuring only")), "{:?}", s.notes());
    }

    #[test]
    fn measure_mode_wins_over_multiplier() {
        let s = Settings::from_lookup(env(&[("HAQENGINE_MEASURE", "1"), ("HAQENGINE_MULTIPLIER", "2")]));
        assert!(s.measure);
        assert!(s.notes().iter().any(|n| n.contains("measuring only")), "{:?}", s.notes());
        assert!(Settings::from_lookup(env(&[("HAQENGINE_MEASURE", "1")])).notes().is_empty());
    }

    #[test]
    fn extra_images_reads_a_small_count() {
        assert_eq!(Settings::from_lookup(env(&[])).extra_images, None);
        assert_eq!(Settings::from_lookup(env(&[("HAQENGINE_EXTRA_IMAGES", "1")])).extra_images, Some(1));
        assert_eq!(Settings::from_lookup(env(&[("HAQENGINE_EXTRA_IMAGES", " 0 ")])).extra_images, Some(0));
        let s = Settings::from_lookup(env(&[("HAQENGINE_EXTRA_IMAGES", "9")]));
        assert_eq!(s.extra_images, None);
        assert!(s.notes().iter().any(|n| n.contains("HAQENGINE_EXTRA_IMAGES")), "{:?}", s.notes());
    }

    #[test]
    fn menu_fallback_is_on_unless_turned_off() {
        assert!(Settings::from_lookup(env(&[])).menu);
        assert!(Settings::from_lookup(env(&[("HAQENGINE_MENU", "1")])).menu);
        for v in ["0", "off", "OFF"] {
            assert!(!Settings::from_lookup(env(&[("HAQENGINE_MENU", v)])).menu, "{v}");
        }
    }

    #[test]
    fn pacing_is_on_unless_turned_off() {
        assert!(Settings::from_lookup(env(&[])).pacing);
        assert!(Settings::from_lookup(env(&[("HAQENGINE_PACING", "1")])).pacing);
        for v in ["0", "off", "OFF"] {
            assert!(!Settings::from_lookup(env(&[("HAQENGINE_PACING", v)])).pacing, "{v}");
        }
    }

    #[test]
    fn mode_defaults_to_battery() {
        let s = Settings::from_lookup(env(&[]));
        assert_eq!(s.mode, Mode::Battery);
        assert!(s.mode_note.is_none());
    }

    #[test]
    fn mode_parses_copy_and_battery() {
        assert_eq!(Settings::from_lookup(env(&[("HAQENGINE_MODE", "copy")])).mode, Mode::Copy);
        assert_eq!(Settings::from_lookup(env(&[("HAQENGINE_MODE", "COPY")])).mode, Mode::Copy);
        assert_eq!(Settings::from_lookup(env(&[("HAQENGINE_MODE", "Battery")])).mode, Mode::Battery);
    }

    #[test]
    fn mode_parses_quality() {
        assert_eq!(Settings::from_lookup(env(&[("HAQENGINE_MODE", "quality")])).mode, Mode::Quality);
        assert_eq!(Settings::from_lookup(env(&[("HAQENGINE_MODE", " Quality ")])).mode, Mode::Quality);
        assert!(Settings::from_lookup(env(&[("HAQENGINE_MODE", "quality")])).mode_note.is_none());
    }

    #[test]
    fn mode_rejects_garbage_with_note() {
        let s = Settings::from_lookup(env(&[("HAQENGINE_MODE", "turbo")]));
        assert_eq!(s.mode, Mode::Battery);
        assert!(s.mode_note.unwrap().contains("turbo"));
    }

    #[test]
    fn notes_report_mode_and_multiplier_problems() {
        let s = Settings::from_lookup(env(&[("HAQENGINE_MODE", "cpy"), ("HAQENGINE_MULTIPLIER", "9")]));
        let notes = s.notes();
        assert_eq!(notes.len(), 2);
        assert!(notes.iter().any(|n| n.contains("cpy")));
        assert!(notes.iter().any(|n| n.contains("\"9\"")));
        assert!(Settings::from_lookup(env(&[])).notes().is_empty());
    }

    #[test]
    fn cadence_defaults_to_fixed_without_refresh() {
        let s = Settings::from_lookup(env(&[]));
        assert_eq!((s.cadence, s.refresh), (Cadence::Fixed, None));
        assert!(s.cadence_note.is_none());
    }

    #[test]
    fn cadence_and_refresh_parse() {
        let s = Settings::from_lookup(env(&[("HAQENGINE_CADENCE", "Auto"), ("HAQENGINE_REFRESH", " 60 ")]));
        assert_eq!((s.cadence, s.refresh), (Cadence::Auto, Some(60)));
    }

    #[test]
    fn bad_cadence_and_refresh_are_noted() {
        let s = Settings::from_lookup(env(&[("HAQENGINE_CADENCE", "smooth")]));
        assert_eq!(s.cadence, Cadence::Fixed);
        assert!(s.notes().iter().any(|n| n.contains("smooth")));
        let s = Settings::from_lookup(env(&[("HAQENGINE_REFRESH", "500")]));
        assert_eq!(s.refresh, None);
        assert!(s.notes().iter().any(|n| n.contains("500")));
    }

    #[test]
    fn cap_parses_and_rejects_garbage() {
        assert_eq!(Settings::from_lookup(env(&[])).cap, 0);
        assert_eq!(Settings::from_lookup(env(&[("HAQENGINE_CAP", "30")])).cap, 30);
        let s = Settings::from_lookup(env(&[("HAQENGINE_CAP", "500")]));
        assert_eq!(s.cap, 0);
        assert!(s.notes().iter().any(|n| n.contains("500")));
    }

    #[test]
    fn process_name_trims() {
        assert_eq!(process_name("MonsterHunterWi\n"), "MonsterHunterWi");
        assert_eq!(process_name("\n"), "unknown");
    }
}
