//! `conf.toml`: per-game mode and multiplier, read at start and again whenever the file changes.

use crate::frame_cap::CAP_RANGE;
use crate::load_cap::LOAD_TARGET_RANGE;
use crate::pacing::MAX_MULTIPLIER;
use crate::settings::{Cadence, Mode, REFRESH_RANGE, parse_cadence};

/// Settings one section of the file gives; unset keys fall through to the next level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Profile {
    pub mode: Option<Mode>,
    pub multiplier: Option<u32>,
    pub cadence: Option<Cadence>,
    pub refresh: Option<u32>,
    /// Engine frame cap in fps; 0 turns it off.
    pub cap: Option<u32>,
    /// GPU busy percent the load cap aims for; 0 turns it off.
    pub load_cap: Option<u32>,
    /// Whether the status overlay is drawn.
    pub overlay: Option<bool>,
}

impl Profile {
    fn over(self, base: Profile) -> Profile {
        Profile {
            mode: self.mode.or(base.mode),
            multiplier: self.multiplier.or(base.multiplier),
            cadence: self.cadence.or(base.cadence),
            refresh: self.refresh.or(base.refresh),
            cap: self.cap.or(base.cap),
            load_cap: self.load_cap.or(base.load_cap),
            overlay: self.overlay.or(base.overlay),
        }
    }
}

/// The parsed file: `[default]` and each `[game."name"]` in file order.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct FileConfig {
    pub default: Profile,
    pub games: Vec<(String, Profile)>,
}

/// The mode name used in the file and in `HAQENGINE_MODE`.
pub fn parse_mode(name: &str) -> Option<Mode> {
    match name.trim().to_ascii_lowercase().as_str() {
        "battery" => Some(Mode::Battery),
        "copy" => Some(Mode::Copy),
        "quality" => Some(Mode::Quality),
        _ => None,
    }
}

enum Value {
    Text(String),
    Number(i64),
}

fn strip_comment(line: &str) -> &str {
    let mut quoted = false;
    for (i, c) in line.char_indices() {
        match c {
            '"' => quoted = !quoted,
            '#' if !quoted => return &line[..i],
            _ => {}
        }
    }
    line
}

fn parse_value(raw: &str) -> Option<Value> {
    let raw = raw.trim();
    if let Some(rest) = raw.strip_prefix('"') {
        let text = rest.strip_suffix('"')?;
        return (!text.contains('"')).then(|| Value::Text(text.to_string()));
    }
    raw.parse::<i64>().ok().map(Value::Number)
}

/// Parses the supported subset of TOML: `[default]` and `[game."name"]` sections holding
/// `mode = "battery" | "copy" | "quality"`, `multiplier = 1..=4`, `cadence = "fixed" | "auto"`,
/// `refresh = 20..=240`, `cap = 0 | 10..=240`, `load_cap = 0 | 50..=98` and
/// `overlay = 0 | 1`, with `#` comments. Unknown
/// sections and keys are skipped with a note; a malformed line or a bad mode or multiplier is an
/// error naming its line number, so a half-finished edit never replaces good settings.
pub fn parse_config(text: &str) -> Result<(FileConfig, Vec<String>), String> {
    let mut config = FileConfig::default();
    let mut notes = Vec::new();
    let mut section: Option<Option<usize>> = None;
    for (n, line) in text.lines().enumerate() {
        let n = n + 1;
        let line = strip_comment(line).trim();
        if line.is_empty() {
            continue;
        }
        if let Some(head) = line.strip_prefix('[') {
            let name = head.strip_suffix(']').ok_or(format!("line {n}: section header without ']'"))?.trim();
            section = if name == "default" {
                Some(None)
            } else if let Some(game) = name.strip_prefix("game.").and_then(|g| g.strip_prefix('"')).and_then(|g| g.strip_suffix('"')) {
                config.games.push((game.to_string(), Profile::default()));
                Some(Some(config.games.len() - 1))
            } else {
                notes.push(format!("config line {n}: unknown section [{name}] ignored"));
                None
            };
            continue;
        }
        let (key, raw) = line.split_once('=').ok_or(format!("line {n}: expected key = value"))?;
        let key = key.trim();
        let value = parse_value(raw).ok_or(format!("line {n}: bad value {:?}", raw.trim()))?;
        let Some(target) = section else { continue };
        let profile = match target {
            None => &mut config.default,
            Some(i) => &mut config.games[i].1,
        };
        match (key, value) {
            ("mode", Value::Text(t)) => match parse_mode(&t) {
                Some(m) => profile.mode = Some(m),
                None => return Err(format!("line {n}: unknown mode {t:?}")),
            },
            ("multiplier", Value::Number(m)) if (1..=MAX_MULTIPLIER as i64).contains(&m) => profile.multiplier = Some(m as u32),
            ("cadence", Value::Text(t)) => match parse_cadence(&t) {
                Some(c) => profile.cadence = Some(c),
                None => return Err(format!("line {n}: unknown cadence {t:?}, expected \"fixed\" or \"auto\"")),
            },
            ("refresh", Value::Number(hz)) if u32::try_from(hz).is_ok_and(|h| REFRESH_RANGE.contains(&h)) => {
                profile.refresh = Some(hz as u32)
            }
            ("cap", Value::Number(fps)) if fps == 0 || u32::try_from(fps).is_ok_and(|f| CAP_RANGE.contains(&f)) => {
                profile.cap = Some(fps as u32)
            }
            ("cap", _) => return Err(format!("line {n}: bad cap, expected 0 (off) or 10..240")),
            ("load_cap", Value::Number(b)) if b == 0 || u32::try_from(b).is_ok_and(|b| LOAD_TARGET_RANGE.contains(&b)) => {
                profile.load_cap = Some(b as u32)
            }
            ("overlay", Value::Number(v @ (0 | 1))) => profile.overlay = Some(v == 1),
            ("overlay", _) => return Err(format!("line {n}: bad overlay, expected 0 or 1")),
            ("load_cap", _) => return Err(format!("line {n}: bad load_cap, expected 0 (off) or a GPU busy percent 50..98")),
            ("cadence" | "refresh", _) => {
                return Err(format!("line {n}: bad {key}, expected cadence = \"fixed\" | \"auto\" or refresh = 20..240"));
            }
            ("mode" | "multiplier", _) => {
                return Err(format!(
                    "line {n}: bad {key}, expected mode = \"battery\" | \"copy\" | \"quality\" or multiplier = 1..{MAX_MULTIPLIER}"
                ));
            }
            _ => notes.push(format!("config line {n}: unknown key {key:?} ignored")),
        }
    }
    Ok((config, notes))
}

/// Linux keeps at most this many bytes of a process name in `/proc/self/comm`.
const COMM_LEN: usize = 15;

/// The profile for this process: `[default]`, overlaid by the game section chosen by
/// `HAQENGINE_PROFILE` (exact name), else the one named exactly like the process, else, when the
/// name is 15 bytes long and so may have been cut by Linux, the first whose name starts with it.
pub fn resolve(file: Option<&FileConfig>, process: &str, profile_env: Option<&str>) -> Profile {
    let Some(file) = file else { return Profile::default() };
    let game = match profile_env {
        Some(name) => file.games.iter().find(|(g, _)| g == name),
        None if process.is_empty() => None,
        None => file
            .games
            .iter()
            .find(|(g, _)| g == process)
            .or_else(|| file.games.iter().find(|(g, _)| process.len() == COMM_LEN && g.starts_with(process))),
    };
    game.map_or(file.default, |(_, p)| p.over(file.default))
}

/// The settings that can change while a game runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Live {
    pub mode: Mode,
    pub multiplier: u32,
    pub cadence: Cadence,
    pub refresh: Option<u32>,
    /// Engine frame cap in fps; 0 is off.
    pub cap: u32,
    /// GPU busy percent the load cap aims for; 0 is off.
    pub load_cap: u32,
    /// Whether the status overlay is drawn.
    pub overlay: bool,
}

/// Applies a re-read file to the running settings. A file that failed to parse keeps `current`; a
/// multiplier above `cap` (what the swapchain was created for) is held at `cap` until the game
/// recreates its swapchain. Unset keys fall back to the built-in defaults (Battery, 1). Returns the
/// new settings and a note to log, if any.
pub fn apply_reload(current: Live, reloaded: Result<Profile, String>, cap: u32) -> (Live, Option<String>) {
    let profile = match reloaded {
        Ok(p) => p,
        Err(e) => {
            return (current, Some(format!("config not applied ({e}); keeping mode {:?} multiplier {}", current.mode, current.multiplier)));
        }
    };
    let wanted = profile.multiplier.unwrap_or(1);
    let multiplier = wanted.min(cap.max(1));
    let note =
        (multiplier < wanted).then(|| format!("multiplier {wanted} applies after the game recreates its swapchain; using {multiplier}"));
    (
        Live {
            mode: profile.mode.unwrap_or(Mode::Battery),
            multiplier,
            cadence: profile.cadence.unwrap_or_default(),
            refresh: profile.refresh,
            cap: profile.cap.unwrap_or(0),
            load_cap: profile.load_cap.unwrap_or(0),
            overlay: profile.overlay.unwrap_or(false),
        },
        note,
    )
}

/// The shortest time between two looks at the config file.
pub const WATCH_EVERY: std::time::Duration = std::time::Duration::from_millis(16);

/// Where the config file lives: `$XDG_CONFIG_HOME/haqengine/conf.toml`, else
/// `$HOME/.config/haqengine/conf.toml`.
pub fn config_path(get: impl Fn(&str) -> Option<String>) -> Option<std::path::PathBuf> {
    let non_empty = |k: &str| get(k).filter(|v| !v.is_empty());
    non_empty("XDG_CONFIG_HOME")
        .map(std::path::PathBuf::from)
        .or_else(|| non_empty("HOME").map(|h| std::path::PathBuf::from(h).join(".config")))
        .map(|base| base.join("haqengine/conf.toml"))
}

type Stamp = (std::time::SystemTime, u64);

fn stamp(path: &std::path::Path) -> Option<Stamp> {
    let m = std::fs::metadata(path).ok()?;
    Some((m.modified().ok()?, m.len()))
}

/// Notices edits to the config file by its timestamp and size, looking at most every
/// `WATCH_EVERY` (no watcher thread).
#[derive(Debug)]
pub struct ConfigWatch {
    path: std::path::PathBuf,
    seen: Option<Stamp>,
    /// A change seen on the last look, read only if the next look finds it unchanged.
    settling: Option<Stamp>,
    next_look: std::time::Instant,
}

impl ConfigWatch {
    /// Starts watching; the file as it is now counts as already read.
    pub fn new(path: std::path::PathBuf, now: std::time::Instant) -> ConfigWatch {
        let seen = stamp(&path);
        ConfigWatch { path, seen, settling: None, next_look: now + WATCH_EVERY }
    }

    /// The file's new contents once a change has stayed the same for two looks in a row, so a
    /// file caught mid-save is not read. A removed, unreadable or empty file is not a change.
    pub fn poll(&mut self, now: std::time::Instant) -> Option<String> {
        if now < self.next_look {
            return None;
        }
        self.next_look = now + WATCH_EVERY;
        let current = stamp(&self.path)?;
        if self.seen == Some(current) {
            self.settling = None;
            return None;
        }
        if self.settling != Some(current) {
            self.settling = Some(current);
            return None;
        }
        self.settling = None;
        let text = std::fs::read_to_string(&self.path).ok()?;
        self.seen = Some(current);
        if text.trim().is_empty() {
            return None;
        }
        Some(text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settings::{Mode, Settings};

    const SAMPLE: &str = r#"
# HaqEngine settings
[default]
mode = "battery"
multiplier = 2

[game."Client-Win64-Shipping"]
multiplier = 3

[game."MonsterHunterWilds.exe"]
mode = "quality"
"#;

    fn parsed(text: &str) -> FileConfig {
        parse_config(text).expect("parses").0
    }

    #[test]
    fn parses_default_and_game_sections() {
        let c = parsed(SAMPLE);
        assert_eq!(c.default, Profile { mode: Some(Mode::Battery), multiplier: Some(2), ..Profile::default() });
        assert_eq!(c.games.len(), 2);
        assert_eq!(c.games[0], ("Client-Win64-Shipping".to_string(), Profile { mode: None, multiplier: Some(3), ..Profile::default() }));
        assert_eq!(c.games[1].1.mode, Some(Mode::Quality));
    }

    #[test]
    fn comments_blank_lines_and_unknown_keys() {
        let (c, notes) = parse_config("\n# hi\n[default]\nmultiplier = 3 # inline\nspeed = 9\n[other]\nx = 1\n").expect("parses");
        assert_eq!(c.default.multiplier, Some(3));
        assert_eq!(notes.len(), 2, "{notes:?}");
        assert!(notes.iter().any(|n| n.contains("speed")));
        assert!(notes.iter().any(|n| n.contains("other")));
    }

    #[test]
    fn bad_values_reject_the_file() {
        assert!(parse_config("[default]\nmultiplier = 7\n").unwrap_err().contains("line 2"));
        assert!(parse_config("[default]\nmode = \"turbo\"\n").unwrap_err().contains("turbo"));
        assert!(parse_config("[default]\nmode = 2\n").unwrap_err().contains("line 2"));
    }

    #[test]
    fn syntax_error_reports_line() {
        let e = parse_config("[default]\nmultiplier = 2\nmode = \"battery\n").unwrap_err();
        assert!(e.contains("line 3"), "{e}");
        assert!(parse_config("[default\n").unwrap_err().contains("line 1"));
        assert!(parse_config("multiplier\n").unwrap_err().contains("line 1"));
    }

    #[test]
    fn empty_file_means_defaults() {
        let (c, notes) = parse_config("").expect("parses");
        assert_eq!(c, FileConfig::default());
        assert!(notes.is_empty());
        assert_eq!(resolve(Some(&c), "game", None), Profile::default());
    }

    #[test]
    fn game_matches_truncated_comm() {
        let c = parsed(SAMPLE);
        assert_eq!(
            resolve(Some(&c), "Client-Win64-Sh", None),
            Profile { mode: Some(Mode::Battery), multiplier: Some(3), ..Profile::default() }
        );
        assert_eq!(resolve(Some(&c), "vkcube", None), Profile { mode: Some(Mode::Battery), multiplier: Some(2), ..Profile::default() });
        assert_eq!(resolve(None, "vkcube", None), Profile::default());
    }

    #[test]
    fn a_short_complete_name_needs_an_exact_match() {
        let (c, _) = parse_config("[game.\"GameLauncher.exe\"]\nmultiplier = 4\n[game.\"Game\"]\nmultiplier = 3\n").expect("parses");
        assert_eq!(resolve(Some(&c), "Game", None).multiplier, Some(3));
        assert_eq!(resolve(Some(&c), "Gam", None).multiplier, None, "a name under 15 bytes is complete, not cut");
        assert_eq!(resolve(Some(&c), "GameLauncher.ex", None).multiplier, Some(4), "15 bytes may be a cut name");
    }

    #[test]
    fn profile_env_selects_by_exact_name() {
        let c = parsed(SAMPLE);
        assert_eq!(resolve(Some(&c), "vkcube", Some("MonsterHunterWilds.exe")).mode, Some(Mode::Quality));
        assert_eq!(resolve(Some(&c), "vkcube", Some("MonsterHunter")).mode, Some(Mode::Battery), "exact name only");
    }

    #[test]
    fn env_overrides_file_at_start() {
        let c = parsed(SAMPLE);
        let none = |_: &str| None;
        let s = Settings::from_lookup_and_file(none, Some(&c), "Client-Win64-Sh");
        assert_eq!((s.mode, s.multiplier), (Mode::Battery, 3));
        let env = |k: &str| (k == "HAQENGINE_MULTIPLIER").then(|| "2".to_string());
        let s = Settings::from_lookup_and_file(env, Some(&c), "Client-Win64-Sh");
        assert_eq!(s.multiplier, 2);
        let env = |k: &str| (k == "HAQENGINE_PROFILE").then(|| "MonsterHunterWilds.exe".to_string());
        assert_eq!(Settings::from_lookup_and_file(env, Some(&c), "vkcube").mode, Mode::Quality);
        let s = Settings::from_lookup_and_file(none, None, "vkcube");
        assert_eq!((s.mode, s.multiplier), (Mode::Battery, 1));
    }

    #[test]
    fn bad_config_keeps_previous() {
        let current =
            Live { mode: Mode::Battery, multiplier: 3, cadence: Cadence::Fixed, refresh: None, cap: 0, load_cap: 0, overlay: false };
        let (live, note) = apply_reload(current, Err("line 2: missing =".into()), 3);
        assert_eq!(live, current);
        assert!(note.unwrap().contains("line 2"));
    }

    #[test]
    fn reload_applies_profile_and_falls_back_to_built_in() {
        let current =
            Live { mode: Mode::Battery, multiplier: 3, cadence: Cadence::Fixed, refresh: None, cap: 0, load_cap: 0, overlay: false };
        let (live, note) = apply_reload(current, Ok(Profile { mode: Some(Mode::Copy), multiplier: Some(2), ..Profile::default() }), 3);
        assert_eq!(
            (live, note),
            (Live { mode: Mode::Copy, multiplier: 2, cadence: Cadence::Fixed, refresh: None, cap: 0, load_cap: 0, overlay: false }, None)
        );
        let (live, _) = apply_reload(current, Ok(Profile::default()), 3);
        assert_eq!(
            live,
            Live { mode: Mode::Battery, multiplier: 1, cadence: Cadence::Fixed, refresh: None, cap: 0, load_cap: 0, overlay: false }
        );
    }

    #[test]
    fn multiplier_above_cap_is_clamped_with_note() {
        let current =
            Live { mode: Mode::Battery, multiplier: 2, cadence: Cadence::Fixed, refresh: None, cap: 0, load_cap: 0, overlay: false };
        let (live, note) = apply_reload(current, Ok(Profile { mode: None, multiplier: Some(4), ..Profile::default() }), 2);
        assert_eq!(live.multiplier, 2);
        assert!(note.unwrap().contains("multiplier 4 applies after the game recreates its swapchain"));
    }

    fn watch_dir(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("haqengine-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        dir
    }

    #[test]
    fn config_poll_throttles_and_detects_change() {
        let dir = watch_dir("watch");
        let path = dir.join("conf.toml");
        std::fs::write(&path, "[default]\nmultiplier = 2\n").expect("write");
        let t0 = std::time::Instant::now();
        let look = |k: u32| t0 + k * WATCH_EVERY;
        let mut w = ConfigWatch::new(path.clone(), t0);
        assert_eq!(w.poll(look(1)), None, "the file seen at start is not a change");
        std::fs::write(&path, "[default]\nmultiplier = 3\n").expect("write");
        assert_eq!(w.poll(look(1) + WATCH_EVERY / 2), None, "throttled");
        assert_eq!(w.poll(look(2)), None, "a change waits one more look to settle");
        assert_eq!(w.poll(look(3)).as_deref(), Some("[default]\nmultiplier = 3\n"));
        assert_eq!(w.poll(look(4)), None, "unchanged");
        std::fs::remove_file(&path).expect("remove");
        assert_eq!(w.poll(look(5)), None, "a removed file changes nothing");
        assert_eq!(w.poll(look(6)), None);
        std::fs::write(&path, "[default]\nmode = \"copy\"\n").expect("write");
        assert_eq!(w.poll(look(7)), None);
        assert!(w.poll(look(8)).is_some(), "a file created later is read");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn config_poll_ignores_an_empty_file_mid_save() {
        let dir = watch_dir("empty");
        let path = dir.join("conf.toml");
        std::fs::write(&path, "[default]\nmultiplier = 3\n").expect("write");
        let t0 = std::time::Instant::now();
        let look = |k: u32| t0 + k * WATCH_EVERY;
        let mut w = ConfigWatch::new(path.clone(), t0);
        std::fs::write(&path, "").expect("truncate");
        for k in 1..=4 {
            assert_eq!(w.poll(look(k)), None, "an empty file is never applied (look {k})");
        }
        std::fs::write(&path, "[default]\nmultiplier = 2\n").expect("write");
        assert_eq!(w.poll(look(5)), None);
        assert_eq!(w.poll(look(6)).as_deref(), Some("[default]\nmultiplier = 2\n"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn config_poll_waits_while_the_file_keeps_changing() {
        let dir = watch_dir("growing");
        let path = dir.join("conf.toml");
        std::fs::write(&path, "").expect("write");
        let t0 = std::time::Instant::now();
        let look = |k: u32| t0 + k * WATCH_EVERY;
        let mut w = ConfigWatch::new(path.clone(), t0);
        std::fs::write(&path, "[default]\n").expect("write");
        assert_eq!(w.poll(look(1)), None);
        std::fs::write(&path, "[default]\nmultiplier = 3\n").expect("write");
        assert_eq!(w.poll(look(2)), None, "still being written");
        assert_eq!(w.poll(look(3)).as_deref(), Some("[default]\nmultiplier = 3\n"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn config_reads_cadence_and_refresh() {
        let c = parsed("[default]\ncadence = \"auto\"\n[game.\"MonsterHunterWi\"]\nrefresh = 60\n");
        assert_eq!(c.default.cadence, Some(Cadence::Auto));
        let p = resolve(Some(&c), "MonsterHunterWi", None);
        assert_eq!((p.cadence, p.refresh), (Some(Cadence::Auto), Some(60)));
    }

    #[test]
    fn config_rejects_bad_cadence_and_refresh() {
        assert!(parse_config("[default]\ncadence = \"smooth\"\n").unwrap_err().contains("line 2"));
        assert!(parse_config("[default]\ncadence = 1\n").unwrap_err().contains("line 2"));
        assert!(parse_config("[default]\nrefresh = 10\n").unwrap_err().contains("line 2"));
        assert!(parse_config("[default]\nrefresh = 241\n").unwrap_err().contains("line 2"));
        assert!(parse_config("[default]\nrefresh = -60\n").unwrap_err().contains("line 2"));
    }

    #[test]
    fn env_cadence_overrides_file() {
        let c = parsed("[default]\ncadence = \"auto\"\nrefresh = 90\n");
        let s = Settings::from_lookup_and_file(|_: &str| None, Some(&c), "game");
        assert_eq!((s.cadence, s.refresh), (Cadence::Auto, Some(90)));
        let env = |k: &str| match k {
            "HAQENGINE_CADENCE" => Some("fixed".to_string()),
            "HAQENGINE_REFRESH" => Some("60".to_string()),
            _ => None,
        };
        let s = Settings::from_lookup_and_file(env, Some(&c), "game");
        assert_eq!((s.cadence, s.refresh), (Cadence::Fixed, Some(60)));
    }

    #[test]
    fn reload_carries_cadence_and_refresh() {
        let current =
            Live { mode: Mode::Battery, multiplier: 2, cadence: Cadence::Fixed, refresh: None, cap: 0, load_cap: 0, overlay: false };
        let p = Profile { multiplier: Some(3), cadence: Some(Cadence::Auto), refresh: Some(60), ..Profile::default() };
        let (live, _) = apply_reload(current, Ok(p), 4);
        assert_eq!((live.cadence, live.refresh), (Cadence::Auto, Some(60)));
        let (live, _) = apply_reload(live, Ok(Profile::default()), 4);
        assert_eq!((live.cadence, live.refresh), (Cadence::Fixed, None));
    }

    #[test]
    fn config_reads_cap() {
        assert_eq!(parsed("[default]\ncap = 30\n").default.cap, Some(30));
        assert_eq!(parsed("[default]\ncap = 0\n").default.cap, Some(0));
        for bad in ["cap = 5", "cap = 241", "cap = -1", "cap = \"30\""] {
            assert!(parse_config(&format!("[default]\n{bad}\n")).unwrap_err().contains("line 2"), "{bad}");
        }
        let (live, _) = apply_reload(
            Live { mode: Mode::Battery, multiplier: 2, cadence: Cadence::Fixed, refresh: None, cap: 0, load_cap: 0, overlay: false },
            Ok(Profile { cap: Some(30), ..Profile::default() }),
            4,
        );
        assert_eq!(live.cap, 30);
    }

    #[test]
    fn config_reads_load_cap() {
        assert_eq!(parsed("[default]\nload_cap = 90\n").default.load_cap, Some(90));
        assert_eq!(parsed("[default]\nload_cap = 0\n").default.load_cap, Some(0));
        for bad in ["load_cap = 40", "load_cap = 99", "load_cap = \"90\""] {
            assert!(parse_config(&format!("[default]\n{bad}\n")).unwrap_err().contains("line 2"), "{bad}");
        }
        let c = parsed("[default]\nload_cap = 85\n");
        assert_eq!(Settings::from_lookup_and_file(|_: &str| None, Some(&c), "g").load_cap, 85);
        let env = |k: &str| (k == "HAQENGINE_LOAD_CAP").then(|| "0".to_string());
        assert_eq!(Settings::from_lookup_and_file(env, Some(&c), "g").load_cap, 0);
    }

    #[test]
    fn config_reads_overlay() {
        assert_eq!(parsed("[default]\noverlay = 1\n").default.overlay, Some(true));
        assert_eq!(parsed("[default]\noverlay = 0\n").default.overlay, Some(false));
        assert!(parse_config("[default]\noverlay = 2\n").unwrap_err().contains("line 2"));
        let c = parsed("[default]\noverlay = 1\n");
        assert!(Settings::from_lookup_and_file(|_: &str| None, Some(&c), "g").overlay);
        let env = |k: &str| (k == "HAQENGINE_OVERLAY").then(|| "0".to_string());
        assert!(!Settings::from_lookup_and_file(env, Some(&c), "g").overlay);
    }

    #[test]
    fn env_cap_overrides_file() {
        let c = parsed("[default]\ncap = 30\n");
        assert_eq!(Settings::from_lookup_and_file(|_: &str| None, Some(&c), "g").cap, 30);
        let env = |k: &str| (k == "HAQENGINE_CAP").then(|| "0".to_string());
        assert_eq!(Settings::from_lookup_and_file(env, Some(&c), "g").cap, 0);
    }

    #[test]
    fn config_path_prefers_xdg() {
        let env =
            |pairs: &'static [(&'static str, &'static str)]| move |k: &str| pairs.iter().find(|(n, _)| *n == k).map(|(_, v)| v.to_string());
        assert_eq!(config_path(env(&[("XDG_CONFIG_HOME", "/x"), ("HOME", "/h")])), Some("/x/haqengine/conf.toml".into()));
        assert_eq!(config_path(env(&[("HOME", "/h")])), Some("/h/.config/haqengine/conf.toml".into()));
        assert_eq!(config_path(env(&[])), None);
    }
}
