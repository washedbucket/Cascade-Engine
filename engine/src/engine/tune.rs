//! The tuning tool: reads and sets the power and clock knobs that limit inference speed, for as many systems as
//! possible. CPUs: the Linux cpufreq governor, energy preference and turbo; FreeBSD's hwpstate energy preference;
//! NetBSD's target frequency; OpenBSD's perfpolicy; macOS low power mode; Windows power plans. GPUs: NVIDIA power
//! limits through nvidia-smi (Linux and Windows), AMD performance level and power cap and Intel boost clocks through
//! the Linux DRM sysfs files. Apple GPUs have no user knobs; that is said plainly.
//!
//! Every knob records the command or file write that puts the old value back, and `apply` saves those to
//! `.cascade/tune.json` before changing anything, so `restore` undoes a run exactly. Nothing is written blind:
//! firmware-level unlocks are left out.

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::process::Command;

/// What the knobs are set for.
#[doc = " What the knobs are set for."]
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum, Serialize)]
pub enum Preset {
    /// Highest clocks and power limits: fastest inference, more heat and noise.
    #[doc = " Highest clocks and power limits: fastest inference, more heat and noise."]
    Performance,
    /// The system defaults with turbo on.
    #[doc = " The system defaults with turbo on."]
    Balanced,
    /// Lower power limits and no turbo: cooler and quieter, slower.
    #[doc = " Lower power limits and no turbo: cooler and quieter, slower."]
    Quiet,
}

/// One way to change a setting: a file write (sysfs) or a command.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Action {
    Write { path: PathBuf, value: String },
    Run { argv: Vec<String> },
}

impl Action {
    fn run(argv: &[&str]) -> Self {
        Action::Run { argv: argv.iter().map(|s| s.to_string()).collect() }
    }

    /// What the action sets, without the value: a file, or a command up to its last argument.
    fn setting(&self) -> String {
        match self {
            Action::Write { path, .. } => path.display().to_string(),
            Action::Run { argv } if argv[0] == "sysctl" => argv[1].split('=').next().unwrap_or_default().to_string(),
            Action::Run { argv } => argv[..argv.len() - 1].join(" "),
        }
    }

    fn describe(&self) -> String {
        match self {
            Action::Write { path, value } => format!("echo {value} > {}", path.display()),
            Action::Run { argv } => argv.join(" "),
        }
    }

    fn perform(&self) -> Result<()> {
        match self {
            Action::Write { path, value } => {
                std::fs::write(path, value).with_context(|| format!("writing {} (needs root)", path.display()))
            }
            Action::Run { argv } => {
                let status = Command::new(&argv[0])
                    .args(&argv[1..])
                    .status()
                    .with_context(|| format!("starting {}", argv[0]))?;
                if !status.success() {
                    bail!("{} exited with {status} (it may need root or administrator rights)", argv.join(" "));
                }
                Ok(())
            }
        }
    }
}

/// One setting on one device: its value now, the value the preset wants, and how to get there and back.
#[derive(Debug, Clone, Serialize)]
pub struct Knob {
    pub device: String,
    pub name: String,
    pub current: String,
    pub target: String,
    pub apply: Vec<Action>,
    pub revert: Vec<Action>,
}

impl Knob {
    fn changes(&self) -> bool {
        !self.apply.is_empty() && self.current != self.target
    }
}

/// Something found that has no knob the tool sets, said in a sentence.
#[derive(Debug, Clone, Serialize)]
pub struct Note {
    pub device: String,
    pub text: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct Survey {
    pub preset: Preset,
    pub knobs: Vec<Knob>,
    pub notes: Vec<Note>,
}

/// The root the sysfs paths hang from; tests point it at a fake tree.
fn root() -> PathBuf {
    std::env::var_os("CASCADE_TUNE_ROOT").map_or_else(|| PathBuf::from("/"), PathBuf::from)
}

fn read(path: &Path) -> Option<String> {
    std::fs::read_to_string(path).ok().map(|s| s.trim().to_string())
}

fn output(argv: &[&str]) -> Option<String> {
    let out = Command::new(argv[0]).args(&argv[1..]).output().ok()?;
    out.status.success().then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
}

fn children(dir: &Path, keep: impl Fn(&str) -> bool) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|entry| entry.file_name().to_str().is_some_and(&keep))
        .map(|entry| entry.path())
        .collect();
    out.sort();
    out
}

/// One knob that is the same file on many devices (every CPU's governor): set together, reverted one by one.
fn uniform(device: &str, name: &str, paths: &[PathBuf], target: impl Fn(&Path) -> Option<String>) -> Option<Knob> {
    let mut current = Vec::new();
    let (mut apply, mut revert) = (Vec::new(), Vec::new());
    let mut wanted = None;
    for path in paths {
        let Some(now) = read(path) else { continue };
        let Some(goal) = target(path) else { continue };
        if now != goal {
            apply.push(Action::Write { path: path.clone(), value: goal.clone() });
            revert.push(Action::Write { path: path.clone(), value: now.clone() });
        }
        if !current.contains(&now) {
            current.push(now);
        }
        wanted = Some(goal);
    }
    let target = wanted?;
    Some(Knob { device: device.into(), name: name.into(), current: current.join(", "), target, apply, revert })
}

fn first_available(path: &Path, options: &[&str]) -> Option<String> {
    let available = read(path)?;
    let available: Vec<&str> = available.split_whitespace().collect();
    options.iter().find(|option| available.contains(option)).map(|option| option.to_string())
}

fn linux_cpu(preset: Preset, knobs: &mut Vec<Knob>, notes: &mut Vec<Note>) {
    let cpu = root().join("sys/devices/system/cpu");
    let policies: Vec<PathBuf> = children(&cpu, |name| name.starts_with("cpu") && name[3..].parse::<u32>().is_ok())
        .into_iter()
        .map(|dir| dir.join("cpufreq"))
        .filter(|dir| dir.is_dir())
        .collect();
    if policies.is_empty() {
        notes.push(Note {
            device: "cpu".into(),
            text: "no cpufreq driver: the clocks are set by firmware or a hypervisor".into(),
        });
    }
    let governors: Vec<PathBuf> = policies.iter().map(|dir| dir.join("scaling_governor")).collect();
    let wanted: &[&str] = match preset {
        Preset::Performance => &["performance"],
        Preset::Balanced => &["schedutil", "ondemand", "powersave"],
        Preset::Quiet => &["powersave", "conservative"],
    };
    knobs.extend(uniform("cpu", "governor", &governors, |path| {
        first_available(&path.with_file_name("scaling_available_governors"), wanted)
    }));
    let preferences: Vec<PathBuf> = policies.iter().map(|dir| dir.join("energy_performance_preference")).collect();
    let wanted: &[&str] = match preset {
        Preset::Performance => &["performance"],
        Preset::Balanced => &["balance_performance", "default"],
        Preset::Quiet => &["power", "balance_power"],
    };
    knobs.extend(uniform("cpu", "energy preference", &preferences, |path| {
        first_available(&path.with_file_name("energy_performance_available_preferences"), wanted)
    }));
    // intel_pstate says "no turbo", the generic cpufreq core says "boost"; they mean opposite things.
    let turbo_on = preset != Preset::Quiet;
    let intel = cpu.join("intel_pstate/no_turbo");
    let generic = cpu.join("cpufreq/boost");
    if intel.exists() {
        knobs.extend(uniform("cpu", "turbo (intel_pstate no_turbo)", &[intel], |_| {
            Some(if turbo_on { "0" } else { "1" }.into())
        }));
    } else if generic.exists() {
        knobs.extend(uniform("cpu", "turbo (boost)", &[generic], |_| Some(if turbo_on { "1" } else { "0" }.into())));
    }
}

const NVIDIA: &str = "0x10de";
const AMD: &str = "0x1002";
const INTEL: &str = "0x8086";

fn linux_gpus(preset: Preset, knobs: &mut Vec<Knob>, notes: &mut Vec<Note>) {
    let drm = root().join("sys/class/drm");
    for card in children(&drm, |name| name.starts_with("card") && name[4..].parse::<u32>().is_ok()) {
        let name = card.file_name().unwrap().to_string_lossy().to_string();
        let device = card.join("device");
        match read(&device.join("vendor")).as_deref() {
            Some(AMD) => amd(&name, &device, preset, knobs),
            Some(INTEL) => intel(&name, &card, preset, knobs, notes),
            // nvidia-smi covers it, on Linux and Windows alike
            Some(NVIDIA) => {}
            Some(other) => {
                notes.push(Note { device: name, text: format!("GPU vendor {other} has no clock knobs the tool knows") })
            }
            None => {}
        }
    }
}

fn amd(name: &str, device: &Path, preset: Preset, knobs: &mut Vec<Knob>) {
    let level = device.join("power_dpm_force_performance_level");
    let goal = match preset {
        Preset::Performance => "high",
        Preset::Balanced => "auto",
        Preset::Quiet => "low",
    };
    knobs.extend(uniform(name, "performance level", &[level], |_| Some(goal.into())));
    // The power cap is in microwatts; the default is what the board ships with.
    for hwmon in children(&device.join("hwmon"), |n| n.starts_with("hwmon")) {
        let cap = hwmon.join("power1_cap");
        let number = |file: &str| read(&hwmon.join(file)).and_then(|s| s.parse::<u64>().ok());
        let (Some(max), Some(default)) =
            (number("power1_cap_max"), number("power1_cap_default").or(number("power1_cap")))
        else {
            continue;
        };
        let min = number("power1_cap_min").unwrap_or(0);
        let goal = match preset {
            Preset::Performance => max,
            Preset::Balanced => default,
            Preset::Quiet => (default * 7 / 10).max(min),
        };
        knobs.extend(uniform(name, "power cap (µW)", &[cap], |_| Some(goal.to_string())));
    }
}

fn intel(name: &str, card: &Path, preset: Preset, knobs: &mut Vec<Knob>, notes: &mut Vec<Note>) {
    // i915 names the clock limits gt_*_freq_mhz; RP0 is the highest the part allows, RP1 its efficient clock.
    let i915 = |file: &str| card.join(file);
    if i915("gt_RP0_freq_mhz").exists() {
        let (Some(rp0), Some(rp1)) = (read(&i915("gt_RP0_freq_mhz")), read(&i915("gt_RP1_freq_mhz"))) else { return };
        let goal = if preset == Preset::Quiet { rp1 } else { rp0.clone() };
        knobs.extend(uniform(name, "max clock (MHz)", &[i915("gt_max_freq_mhz")], |_| Some(goal.clone())));
        knobs.extend(uniform(name, "boost clock (MHz)", &[i915("gt_boost_freq_mhz")], |_| Some(goal.clone())));
        return;
    }
    // The xe driver keeps them per tile and GT, as max_freq with rp0/rpe beside it.
    let tiles = children(&card.join("device"), |n| n.starts_with("tile"));
    let frequencies: Vec<PathBuf> = tiles
        .iter()
        .flat_map(|tile| children(tile, |n| n.starts_with("gt")))
        .map(|gt| gt.join("freq0"))
        .filter(|dir| dir.join("rp0_freq").exists())
        .collect();
    if frequencies.is_empty() {
        notes.push(Note { device: name.into(), text: "Intel GPU without exposed clock limits".into() });
        return;
    }
    let maxima: Vec<PathBuf> = frequencies.iter().map(|dir| dir.join("max_freq")).collect();
    knobs.extend(uniform(name, "max clock (MHz)", &maxima, |path| {
        read(&path.with_file_name(if preset == Preset::Quiet { "rpe_freq" } else { "rp0_freq" }))
    }));
}

/// NVIDIA through nvidia-smi, the same on Linux and Windows.
fn nvidia(preset: Preset, knobs: &mut Vec<Knob>, notes: &mut Vec<Note>) {
    let Some(table) = output(&[
        "nvidia-smi",
        "--query-gpu=index,name,power.limit,power.default_limit,power.min_limit,power.max_limit,persistence_mode",
        "--format=csv,noheader,nounits",
    ]) else {
        return;
    };
    for line in table.lines() {
        let fields: Vec<&str> = line.split(',').map(str::trim).collect();
        if fields.len() < 7 {
            continue;
        }
        let (index, name) = (fields[0], fields[1]);
        let device = format!("nvidia{index} ({name})");
        let watts = |field: &str| field.parse::<f64>().ok();
        let (Some(now), Some(default), Some(min), Some(max)) =
            (watts(fields[2]), watts(fields[3]), watts(fields[4]), watts(fields[5]))
        else {
            notes.push(Note {
                device,
                text: "power limit cannot be changed on this card (laptop or locked board)".into(),
            });
            continue;
        };
        let goal = match preset {
            Preset::Performance => max,
            Preset::Balanced => default,
            Preset::Quiet => (default * 0.7).max(min),
        };
        let format = |w: f64| format!("{w:.0}");
        knobs.push(Knob {
            device: device.clone(),
            name: "power limit (W)".into(),
            current: format(now),
            target: format(goal),
            apply: vec![Action::run(&["nvidia-smi", "-i", index, "-pl", &format(goal)])],
            revert: vec![Action::run(&["nvidia-smi", "-i", index, "-pl", &format(now)])],
        });
        // Persistence keeps the limit set while no program holds the card; it only exists on Linux.
        if cfg!(target_os = "linux") {
            let goal = if preset == Preset::Performance { "Enabled" } else { fields[6] };
            let flag = |state: &str| if state == "Enabled" { "1" } else { "0" }.to_string();
            knobs.push(Knob {
                device,
                name: "persistence mode".into(),
                current: fields[6].into(),
                target: goal.into(),
                apply: vec![Action::run(&["nvidia-smi", "-i", index, "-pm", &flag(goal)])],
                revert: vec![Action::run(&["nvidia-smi", "-i", index, "-pm", &flag(fields[6])])],
            });
        }
    }
}

fn sysctl_knob(device: &str, name: &str, key: &str, goal: Option<String>) -> Option<Knob> {
    let now = output(&["sysctl", "-n", key])?;
    let goal = goal?;
    Some(Knob {
        device: device.into(),
        name: name.into(),
        current: now.clone(),
        target: goal.clone(),
        apply: vec![Action::Run { argv: vec!["sysctl".into(), format!("{key}={goal}")] }],
        revert: vec![Action::Run { argv: vec!["sysctl".into(), format!("{key}={now}")] }],
    })
}

fn bsd_cpu(preset: Preset, knobs: &mut Vec<Knob>, notes: &mut Vec<Note>) {
    if cfg!(target_os = "freebsd") {
        // hwpstate_intel's energy preference runs 0 (performance) to 100 (power saving).
        let goal = match preset {
            Preset::Performance => "0",
            Preset::Balanced => "50",
            Preset::Quiet => "100",
        };
        let cores = output(&["sysctl", "-n", "hw.ncpu"]).and_then(|n| n.parse::<usize>().ok()).unwrap_or(1);
        for core in 0..cores {
            knobs.extend(sysctl_knob(
                "cpu",
                &format!("energy preference (cpu{core})"),
                &format!("dev.hwpstate_intel.{core}.epp"),
                Some(goal.into()),
            ));
        }
        if knobs.is_empty() {
            notes.push(Note {
                device: "cpu".into(),
                text: "no hwpstate_intel: run powerd (powerd_flags=\"-a hiadaptive\") for clock scaling".into(),
            });
        }
    } else if cfg!(target_os = "netbsd") {
        let available = output(&["sysctl", "-n", "machdep.cpu.frequency.available"]).unwrap_or_default();
        let mut levels: Vec<u64> = available.split_whitespace().filter_map(|s| s.parse().ok()).collect();
        levels.sort_unstable();
        let goal = match preset {
            Preset::Performance => levels.last(),
            Preset::Balanced => None,
            Preset::Quiet => levels.first(),
        };
        knobs.extend(sysctl_knob(
            "cpu",
            "target frequency (MHz)",
            "machdep.cpu.frequency.target",
            goal.map(|f| f.to_string()),
        ));
        if preset == Preset::Balanced {
            notes.push(Note {
                device: "cpu".into(),
                text: "for balanced clocks on NetBSD run estd (estd=YES in rc.conf)".into(),
            });
        }
    } else if cfg!(target_os = "openbsd") {
        let goal = match preset {
            Preset::Performance => "high",
            Preset::Balanced | Preset::Quiet => "auto",
        };
        knobs.extend(sysctl_knob("cpu", "perfpolicy", "hw.perfpolicy", Some(goal.into())));
    } else if cfg!(target_os = "dragonfly") {
        notes.push(Note {
            device: "cpu".into(),
            text: "DragonFly scales clocks with powerd; set powerd_enable=YES".into(),
        });
    }
}

fn macos(preset: Preset, knobs: &mut Vec<Knob>, notes: &mut Vec<Note>) {
    let settings = output(&["pmset", "-g"]).unwrap_or_default();
    let now = settings
        .lines()
        .find_map(|line| line.trim().strip_prefix("lowpowermode").map(|v| v.trim().to_string()))
        .unwrap_or_else(|| "0".into());
    let goal = if preset == Preset::Quiet { "1" } else { "0" };
    knobs.push(Knob {
        device: "system".into(),
        name: "low power mode".into(),
        current: now.clone(),
        target: goal.into(),
        apply: vec![Action::run(&["pmset", "-a", "lowpowermode", goal])],
        revert: vec![Action::run(&["pmset", "-a", "lowpowermode", &now])],
    });
    if cfg!(target_arch = "aarch64") {
        notes.push(Note {
            device: "gpu".into(),
            text: "Apple GPUs have no user power or clock limits; low power mode is the only knob".into(),
        });
    }
}

fn windows(preset: Preset, knobs: &mut Vec<Knob>) {
    /// The three plans every Windows install has.
    const HIGH: &str = "8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c";
    const BALANCED: &str = "381b4222-f694-41f0-9685-ff5bb260df2e";
    const SAVER: &str = "a1841308-3541-4fab-bc81-f71556f20b4a";
    let Some(active) = output(&["powercfg", "/getactivescheme"]) else { return };
    let now = active
        .split_whitespace()
        .find(|word| word.len() == 36 && word.matches('-').count() == 4)
        .unwrap_or(BALANCED)
        .to_string();
    let goal = match preset {
        Preset::Performance => HIGH,
        Preset::Balanced => BALANCED,
        Preset::Quiet => SAVER,
    };
    knobs.push(Knob {
        device: "system".into(),
        name: "power plan".into(),
        current: now.clone(),
        target: goal.into(),
        apply: vec![Action::run(&["powercfg", "/setactive", goal])],
        revert: vec![Action::run(&["powercfg", "/setactive", &now])],
    });
}

/// Reads every knob this system has and what the preset would set it to.
pub fn survey(preset: Preset) -> Survey {
    let (mut knobs, mut notes) = (Vec::new(), Vec::new());
    if cfg!(target_os = "linux") || std::env::var_os("CASCADE_TUNE_ROOT").is_some() {
        linux_cpu(preset, &mut knobs, &mut notes);
        linux_gpus(preset, &mut knobs, &mut notes);
    }
    if cfg!(any(target_os = "freebsd", target_os = "netbsd", target_os = "openbsd", target_os = "dragonfly")) {
        bsd_cpu(preset, &mut knobs, &mut notes);
    }
    if cfg!(target_os = "macos") {
        macos(preset, &mut knobs, &mut notes);
    }
    if cfg!(windows) {
        windows(preset, &mut knobs);
    }
    nvidia(preset, &mut knobs, &mut notes);
    Survey { preset, knobs, notes }
}

fn state_file(workspace: &Path) -> PathBuf {
    workspace.join(".cascade/tune.json")
}

/// Sets every knob that differs from the preset. The way back is saved first; values already saved are kept, so
/// applying twice still restores what was there before the first run.
pub fn apply(workspace: &Path, survey: &Survey, dry_run: bool) -> Result<Vec<String>> {
    let changing: Vec<&Knob> = survey.knobs.iter().filter(|knob| knob.changes()).collect();
    let mut report = Vec::new();
    if dry_run {
        changing
            .iter()
            .flat_map(|knob| &knob.apply)
            .for_each(|action| report.push(format!("would run: {}", action.describe())));
        return Ok(report);
    }
    let state = state_file(workspace);
    let mut saved: Vec<Action> =
        std::fs::read(&state).ok().and_then(|bytes| serde_json::from_slice(&bytes).ok()).unwrap_or_default();
    let before = saved.len();
    for action in changing.iter().flat_map(|knob| &knob.revert) {
        if !saved.iter().any(|old| old.setting() == action.setting()) {
            saved.push(action.clone());
        }
    }
    if saved.len() != before {
        std::fs::create_dir_all(state.parent().unwrap())?;
        std::fs::write(&state, serde_json::to_vec_pretty(&saved)?)?;
    }
    for knob in changing {
        for action in &knob.apply {
            match action.perform() {
                Ok(()) => report.push(format!("{} {}: {} -> {}", knob.device, knob.name, knob.current, knob.target)),
                Err(error) => report.push(format!("{} {}: not changed: {error:#}", knob.device, knob.name)),
            }
        }
    }
    Ok(report)
}

/// Puts back every value saved by the first `apply`.
pub fn restore(workspace: &Path) -> Result<Vec<String>> {
    let state = state_file(workspace);
    let Ok(bytes) = std::fs::read(&state) else { return Ok(vec!["nothing to restore".into()]) };
    let actions: Vec<Action> = serde_json::from_slice(&bytes)?;
    let mut report = Vec::new();
    let mut failed = false;
    for action in &actions {
        match action.perform() {
            Ok(()) => report.push(format!("restored: {}", action.describe())),
            Err(error) => {
                failed = true;
                report.push(format!("not restored: {error:#}"));
            }
        }
    }
    if !failed {
        std::fs::remove_file(&state)?;
    }
    Ok(report)
}

#[derive(clap::Subcommand, Debug)]
pub enum TuneCommand {
    /// Every power and clock knob found, its value now and what the preset would set.
    #[doc = " Every power and clock knob found, its value now and what the preset would set."]
    Status {
        #[arg(long, value_enum, default_value_t = Preset::Performance)]
        preset: Preset,
        #[arg(long)]
        json: bool,
    },
    /// Sets the knobs for a preset; the old values are saved for `restore`.
    #[doc = " Sets the knobs for a preset; the old values are saved for `restore`."]
    Apply {
        #[arg(value_enum, default_value_t = Preset::Performance)]
        preset: Preset,
        #[arg(long)]
        dry_run: bool,
    },
    /// Puts back the values from before the first `apply`.
    #[doc = " Puts back the values from before the first `apply`."]
    Restore,
}

pub fn handle(workspace: &Path, command: TuneCommand) -> Result<()> {
    let lines = match command {
        TuneCommand::Status { preset, json } => {
            let survey = survey(preset);
            if json {
                println!("{}", serde_json::to_string_pretty(&survey)?);
                return Ok(());
            }
            let mut lines: Vec<String> = survey
                .knobs
                .iter()
                .map(|knob| {
                    let mark = if knob.changes() { "->" } else { "==" };
                    format!("{}: {}: {} {mark} {}", knob.device, knob.name, knob.current, knob.target)
                })
                .collect();
            lines.extend(survey.notes.iter().map(|note| format!("{}: {}", note.device, note.text)));
            if lines.is_empty() {
                lines.push("no power or clock knobs found on this system".into());
            }
            lines
        }
        TuneCommand::Apply { preset, dry_run } => apply(workspace, &survey(preset), dry_run)?,
        TuneCommand::Restore => restore(workspace)?,
    };
    lines.iter().for_each(|line| println!("{line}"));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn put(root: &Path, path: &str, value: &str) {
        let path = root.join(path);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, value).unwrap();
    }

    /// One test, so the fake root set through the environment is not raced by another test.
    #[test]
    fn sysfs_knobs_apply_and_restore() {
        let fake = extras::tmp::tempdir().unwrap();
        let root = fake.path();
        for cpu in 0..2 {
            let dir = format!("sys/devices/system/cpu/cpu{cpu}/cpufreq");
            put(root, &format!("{dir}/scaling_governor"), "powersave\n");
            put(root, &format!("{dir}/scaling_available_governors"), "performance powersave\n");
            put(root, &format!("{dir}/energy_performance_preference"), "balance_performance\n");
            put(
                root,
                &format!("{dir}/energy_performance_available_preferences"),
                "default performance balance_performance balance_power power\n",
            );
        }
        put(root, "sys/devices/system/cpu/intel_pstate/no_turbo", "1\n");
        put(root, "sys/class/drm/card0/device/vendor", "0x1002\n");
        put(root, "sys/class/drm/card0/device/power_dpm_force_performance_level", "auto\n");
        put(root, "sys/class/drm/card0/device/hwmon/hwmon3/power1_cap", "200000000\n");
        put(root, "sys/class/drm/card0/device/hwmon/hwmon3/power1_cap_max", "250000000\n");
        put(root, "sys/class/drm/card0/device/hwmon/hwmon3/power1_cap_default", "200000000\n");
        put(root, "sys/class/drm/card1/device/vendor", "0x8086\n");
        put(root, "sys/class/drm/card1/gt_RP0_freq_mhz", "1300\n");
        put(root, "sys/class/drm/card1/gt_RP1_freq_mhz", "700\n");
        put(root, "sys/class/drm/card1/gt_max_freq_mhz", "1000\n");
        put(root, "sys/class/drm/card1/gt_boost_freq_mhz", "1000\n");
        put(root, "sys/class/drm/card1-HDMI-A-1/status", "connected\n");
        // SAFETY: no other test reads or writes this variable, and this test sets it once and removes it at the end.
        unsafe { std::env::set_var("CASCADE_TUNE_ROOT", root) };

        let survey = survey(Preset::Performance);
        let find = |device: &str, name: &str| {
            survey.knobs.iter().find(|k| k.device == device && k.name.starts_with(name)).unwrap().clone()
        };
        assert_eq!(find("cpu", "governor").target, "performance");
        assert_eq!(find("cpu", "governor").apply.len(), 2);
        assert_eq!(find("cpu", "energy").target, "performance");
        assert_eq!(find("cpu", "turbo").target, "0");
        assert_eq!(find("card0", "performance level").target, "high");
        assert_eq!(find("card0", "power cap").target, "250000000");
        assert_eq!(find("card1", "max clock").target, "1300");
        assert!(!survey.knobs.iter().any(|k| k.device.contains("HDMI")));

        let quiet = super::survey(Preset::Quiet);
        assert_eq!(quiet.knobs.iter().find(|k| k.name.starts_with("power cap")).unwrap().target, "140000000");
        assert_eq!(
            quiet.knobs.iter().find(|k| k.device == "card1" && k.name.starts_with("max")).unwrap().target,
            "700"
        );

        let workspace = extras::tmp::tempdir().unwrap();
        let dry = apply(workspace.path(), &survey, true).unwrap();
        assert!(dry.iter().all(|line| line.starts_with("would run")));
        assert_eq!(read(&root.join("sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")).unwrap(), "powersave");

        apply(workspace.path(), &survey, false).unwrap();
        assert_eq!(read(&root.join("sys/devices/system/cpu/cpu1/cpufreq/scaling_governor")).unwrap(), "performance");
        assert_eq!(read(&root.join("sys/class/drm/card0/device/hwmon/hwmon3/power1_cap")).unwrap(), "250000000");
        // A second apply must not overwrite the saved values with the tuned ones, but adds the knobs it alone changes.
        apply(workspace.path(), &super::survey(Preset::Quiet), false).unwrap();
        restore(workspace.path()).unwrap();
        unsafe { std::env::remove_var("CASCADE_TUNE_ROOT") };
        assert_eq!(read(&root.join("sys/devices/system/cpu/cpu1/cpufreq/scaling_governor")).unwrap(), "powersave");
        assert_eq!(read(&root.join("sys/devices/system/cpu/intel_pstate/no_turbo")).unwrap(), "1");
        assert_eq!(read(&root.join("sys/class/drm/card1/gt_max_freq_mhz")).unwrap(), "1000");
        assert_eq!(read(&root.join("sys/class/drm/card0/device/power_dpm_force_performance_level")).unwrap(), "auto");
        assert!(!workspace.path().join(".cascade/tune.json").exists());
    }
}
