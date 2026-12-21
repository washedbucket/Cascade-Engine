# Tuning power and clock limits

`cascade engine tune` reads and sets the power and clock limits that slow inference down. Each run picks one of
three presets:

- `performance`: highest clocks and power limits.
- `balanced`: system defaults, with turbo on.
- `quiet`: lower limits and no turbo.

```
cascade engine tune status --preset performance   # each knob: value now -> value the preset sets
cascade engine tune apply performance --dry-run    # the exact file writes and commands
sudo cascade engine tune apply performance
sudo cascade engine tune restore                   # puts back the values from before the first apply
```

## What each system offers

| System | Knobs |
| --- | --- |
| Linux | Per-CPU cpufreq governor and energy-performance preference. Turbo: `intel_pstate/no_turbo` or `cpufreq/boost`. |
| FreeBSD | `dev.hwpstate_intel.N.epp`, from 0 (performance) to 100 (power saving). Without it, the tool points to powerd. |
| NetBSD | `machdep.cpu.frequency.target`, set to the highest or lowest available level. Balanced mode points to estd. |
| OpenBSD | `hw.perfpolicy`: `high` or `auto`. |
| DragonFly | Only points to powerd. |
| macOS | `pmset lowpowermode`. |
| Windows | The built-in power plans: High performance, Balanced and Power saver. |
| NVIDIA (Linux, Windows) | Power limit through `nvidia-smi -pl`, using the max, default or 70% of default. Persistence mode on Linux. |
| AMD (Linux) | `power_dpm_force_performance_level`: high, auto or low. hwmon `power1_cap`: max, default or 70%. |
| Intel GPU (Linux) | i915: `gt_max_freq_mhz` and `gt_boost_freq_mhz`, set to RP0 or RP1. xe: `max_freq` per GT, set to rp0 or rpe. |
| Apple GPU | No user knobs; the report says so. |

## Restoring

Before `apply` changes anything, it writes the command or file write that puts each old value back. These are saved
in `.cascade/tune.json`.

- Applying again keeps the values already saved, and adds only knobs that are new to this run.
- `restore` therefore returns the machine to how it was before the first run.

Knobs that fail, for example without root, are reported and left unchanged.

Firmware-level unlocks are not included. They can damage hardware, and no such card was available to test on.
