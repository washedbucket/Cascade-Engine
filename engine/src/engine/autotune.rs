//! `cascade engine autotune <model>`: measures this machine and keeps the fastest thread count, row split and prompt
//! batch, the way Magnitude tunes its kernels on the chip they run on. Each candidate is a short benchmark in a fresh
//! process (the knobs are read once per process); a change is kept only when it is clearly faster. None of the three
//! knobs changes which products are computed, only how they are divided among threads and batches. The result is
//! saved for this processor and read by `knob` wherever the same environment variable is not set by hand.

use std::collections::BTreeMap;
use std::sync::OnceLock;

#[cfg(feature = "native")]
const KNOBS: [&str; 3] = ["CASCADE_THREADS", "CASCADE_ROW_CHUNK", "CASCADE_PREFILL_BATCH"];

/// The value of a tuning variable: the environment's, else the one autotune saved for this processor.
/// `CASCADE_AUTOTUNE=off` ignores saved values.
pub fn knob(name: &str) -> Option<String> {
    std::env::var(name).ok().or_else(|| saved().get(name).cloned())
}

fn saved() -> &'static BTreeMap<String, String> {
    static SAVED: OnceLock<BTreeMap<String, String>> = OnceLock::new();
    SAVED.get_or_init(|| {
        #[cfg(feature = "native")]
        if std::env::var("CASCADE_AUTOTUNE").map_or(true, |v| v.trim() != "off")
            && let Ok(text) = std::fs::read_to_string(native::file())
            && let Ok(mut all) = serde_json::from_str::<BTreeMap<String, BTreeMap<String, String>>>(&text)
            && let Some(mut found) = all.remove(&native::machine())
        {
            // Only the known knobs, and only numbers: the file is data, not a way to set arbitrary variables.
            found.retain(|name, value| KNOBS.contains(&name.as_str()) && value.parse::<usize>().is_ok());
            return found;
        }
        BTreeMap::new()
    })
}

#[cfg(feature = "native")]
pub use native::run;

#[cfg(feature = "native")]
mod native {
    use super::KNOBS;
    use anyhow::{Context, Result, ensure};
    use std::collections::BTreeMap;
    use std::path::{Path, PathBuf};
    use std::time::{Duration, Instant};

    /// A candidate must beat the best so far by this much; smaller gaps are measurement noise.
    const MARGIN: f64 = 1.04;
    const BUDGET: Duration = Duration::from_secs(90);

    pub fn file() -> PathBuf {
        extras::fs::root().join("autotune.json")
    }

    /// The processor the saved values belong to: another machine sharing the data folder tunes for itself.
    pub fn machine() -> String {
        let hardware = crate::hardware::monitor(&extras::fs::root());
        format!("{} x{}", hardware.cpu_name.trim(), hardware.logical_cores)
    }

    #[derive(serde::Serialize)]
    pub struct Report {
        pub machine: String,
        pub kept: BTreeMap<String, String>,
        pub baseline: (f64, f64),
        pub tuned: (f64, f64),
        pub tried: Vec<(String, String, f64)>,
    }

    /// Prompt and decode tokens per second of one short benchmark with `env` set, in a fresh process.
    fn measure(model: &Path, env: &BTreeMap<String, String>) -> Result<(f64, f64)> {
        // The same command line as this one with `autotune` replaced by `bench`, whatever precedes it.
        let mut args: Vec<String> = std::env::args().skip(1).take_while(|a| a != "autotune").collect();
        args.extend([
            "bench".into(),
            model.display().to_string(),
            "--tokens".into(),
            "32".into(),
            "--prompt-tokens".into(),
            "128".into(),
        ]);
        let mut command = std::process::Command::new(std::env::current_exe()?);
        command.args(args).env("CASCADE_AUTOTUNE", "off").stderr(std::process::Stdio::null());
        for name in KNOBS {
            command.env_remove(name);
        }
        let output = command.envs(env).output().context("could not start the benchmark")?;
        ensure!(output.status.success(), "the benchmark failed");
        let text = String::from_utf8_lossy(&output.stdout);
        let stats: serde_json::Value =
            serde_json::from_str(&text[text.find('{').context("the benchmark printed no result")?..])?;
        let read = |key: &str| stats[key].as_f64().with_context(|| format!("the benchmark result has no {key}"));
        Ok((read("prefill_tokens_per_second")?, read("decode_tokens_per_second")?))
    }

    pub fn run(model: &Path) -> Result<Report> {
        let started = Instant::now();
        let hardware = crate::hardware::monitor(&extras::fs::root());
        let logical = hardware.logical_cores.max(1);
        let physical = hardware.physical_cores.unwrap_or(logical).clamp(1, logical);
        let mut threads = vec![physical, logical, (physical / 2).max(1)];
        threads.dedup();
        let candidates: [(&str, Vec<usize>, bool); 3] = [
            ("CASCADE_THREADS", threads, false),
            ("CASCADE_ROW_CHUNK", vec![8, 16, 32, 64], false),
            ("CASCADE_PREFILL_BATCH", vec![32, 64, 256], true),
        ];
        let mut kept = BTreeMap::new();
        let baseline = measure(model, &kept)?;
        let mut best = baseline;
        let mut tried = Vec::new();
        'knobs: for (name, values, by_prompt) in candidates {
            for value in values {
                if started.elapsed() > BUDGET {
                    break 'knobs;
                }
                let mut trial = kept.clone();
                trial.insert(name.to_string(), value.to_string());
                let Ok(speed) = measure(model, &trial) else { continue };
                // Threads and row splits are judged by decoding, the prompt batch by prompt speed; neither may cost
                // the other side more than the margin.
                let (gain, other) =
                    if by_prompt { (speed.0 / best.0, speed.1 / best.1) } else { (speed.1 / best.1, speed.0 / best.0) };
                tried.push((name.to_string(), value.to_string(), gain));
                if gain > MARGIN && other * MARGIN > 1.0 {
                    kept = trial;
                    best = speed;
                }
            }
        }
        let path = file();
        let mut all: BTreeMap<String, BTreeMap<String, String>> =
            std::fs::read_to_string(&path).ok().and_then(|text| serde_json::from_str(&text).ok()).unwrap_or_default();
        all.insert(machine(), kept.clone());
        if let Some(folder) = path.parent() {
            std::fs::create_dir_all(folder)?;
        }
        std::fs::write(&path, serde_json::to_string_pretty(&all)?)
            .with_context(|| format!("could not save {}", path.display()))?;
        Ok(Report { machine: machine(), kept, baseline, tuned: best, tried })
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_environment_wins_over_saved_values() {
        // SAFETY: no other test reads this variable.
        unsafe { std::env::set_var("CASCADE_ROW_CHUNK_TEST_ONLY", "7") };
        assert_eq!(super::knob("CASCADE_ROW_CHUNK_TEST_ONLY").as_deref(), Some("7"));
        assert_eq!(super::knob("CASCADE_NOT_A_KNOB"), None);
    }
}
