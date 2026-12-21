//! Hardware detection: processor, memory, GPUs and the chip, and a live monitor for Settings.

#[cfg(feature = "native")]
mod nvml;
pub mod soc;

use serde::Serialize;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};
use sysinfo::{MemoryRefreshKind, RefreshKind, System};

/// The browser build has no operating system to ask: memory comes from what the page reports (`set_browser_memory`),
/// and the processor and disk readings are empty. This stands in for the parts of `sysinfo` used here.
#[cfg(not(feature = "native"))]
mod sysinfo {
    use std::path::Path;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::Duration;

    pub static TOTAL: AtomicU64 = AtomicU64::new(4 << 30);
    pub static AVAILABLE: AtomicU64 = AtomicU64::new(2 << 30);
    pub const MINIMUM_CPU_UPDATE_INTERVAL: Duration = Duration::from_millis(0);

    pub struct MemoryRefreshKind;
    impl MemoryRefreshKind {
        pub fn nothing() -> Self {
            Self
        }
        pub fn with_ram(self) -> Self {
            self
        }
    }
    pub struct RefreshKind;
    impl RefreshKind {
        pub fn nothing() -> Self {
            Self
        }
        pub fn with_memory(self, _: MemoryRefreshKind) -> Self {
            self
        }
    }
    pub struct Cpu;
    impl Cpu {
        pub fn brand(&self) -> &str {
            ""
        }
        pub fn frequency(&self) -> u64 {
            0
        }
    }
    pub struct System;
    impl System {
        pub fn new() -> Self {
            Self
        }
        pub fn new_with_specifics(_: RefreshKind) -> Self {
            Self
        }
        pub fn refresh_memory_specifics(&mut self, _: MemoryRefreshKind) {}
        pub fn refresh_cpu_all(&mut self) {}
        pub fn total_memory(&self) -> u64 {
            TOTAL.load(Ordering::Relaxed)
        }
        pub fn available_memory(&self) -> u64 {
            AVAILABLE.load(Ordering::Relaxed)
        }
        pub fn cpus(&self) -> &[Cpu] {
            &[]
        }
        pub fn global_cpu_usage(&self) -> f32 {
            0.0
        }
        pub fn physical_core_count() -> Option<usize> {
            None
        }
    }
    pub struct Disk;
    impl Disk {
        pub fn mount_point(&self) -> &Path {
            Path::new("/")
        }
        pub fn total_space(&self) -> u64 {
            0
        }
        pub fn available_space(&self) -> u64 {
            0
        }
    }
    pub struct Disks(Vec<Disk>);
    impl Disks {
        pub fn new_with_refreshed_list() -> Self {
            Self(Vec::new())
        }
        pub fn list(&self) -> &[Disk] {
            &self.0
        }
    }
}

/// Tells the browser build how much memory it may use (from `navigator.deviceMemory` and the storage estimate).
#[cfg(not(feature = "native"))]
pub fn set_browser_memory(total: u64, available: u64) {
    sysinfo::TOTAL.store(total, std::sync::atomic::Ordering::Relaxed);
    sysinfo::AVAILABLE.store(available, std::sync::atomic::Ordering::Relaxed);
}

const MEMORY_TTL: Duration = Duration::from_secs(2);
const GPU_TTL: Duration = Duration::from_secs(5);

#[derive(Debug, Clone, Serialize)]
pub struct HardwareProfile {
    pub cpu_threads: usize,
    pub ram_bytes: u64,
    pub ram_available_bytes: u64,
    pub gpu: Option<GpuProfile>,
}

#[derive(Debug, Clone, Serialize)]
pub struct GpuProfile {
    pub name: String,
    pub vram_bytes: u64,
    pub vram_free_bytes: u64,
    #[serde(default)]
    pub utilization_percent: Option<u32>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum GpuSource {
    None,
    Nvml,
    Environment,
}

struct Probe {
    system: System,
    profile: HardwareProfile,
    gpu_source: GpuSource,
    memory_at: Instant,
    gpu_at: Instant,
}

fn memory_kind() -> MemoryRefreshKind {
    MemoryRefreshKind::nothing().with_ram()
}

fn probe() -> &'static Mutex<Probe> {
    static PROBE: OnceLock<Mutex<Probe>> = OnceLock::new();
    PROBE.get_or_init(|| {
        let mut system = System::new_with_specifics(RefreshKind::nothing().with_memory(memory_kind()));
        system.refresh_memory_specifics(memory_kind());
        let (gpu, gpu_source) = match query_nvidia() {
            Some(gpu) => (Some(gpu), GpuSource::Nvml),
            None => match environment_gpu() {
                Some(gpu) => (Some(gpu), GpuSource::Environment),
                None => (None, GpuSource::None),
            },
        };
        let now = Instant::now();
        let profile = HardwareProfile {
            cpu_threads: std::thread::available_parallelism().map_or(1, |x| x.get()),
            ram_bytes: system.total_memory(),
            ram_available_bytes: system.available_memory(),
            gpu,
        };
        Mutex::new(Probe { system, profile, gpu_source, memory_at: now, gpu_at: now })
    })
}

pub fn detect() -> HardwareProfile {
    sample(false)
}

pub fn refresh() -> HardwareProfile {
    sample(true)
}

fn sample(force: bool) -> HardwareProfile {
    let mut probe = probe().lock().unwrap_or_else(|e| e.into_inner());
    let now = Instant::now();
    if force || now.duration_since(probe.memory_at) >= MEMORY_TTL {
        probe.system.refresh_memory_specifics(memory_kind());
        probe.profile.ram_available_bytes = probe.system.available_memory();
        probe.memory_at = now;
    }
    if probe.gpu_source == GpuSource::Nvml && (force || now.duration_since(probe.gpu_at) >= GPU_TTL) {
        if let Some(gpu) = query_nvidia() {
            probe.profile.gpu = Some(gpu);
        }
        probe.gpu_at = now;
    }
    probe.profile.clone()
}

/// A live reading for Settings ▸ System: processor load, memory, the disk that holds the workspace and the GPU.
#[derive(Debug, Clone, Serialize)]
pub struct Monitor {
    pub cpu_name: String,
    pub cpu_percent: f32,
    pub cpu_mhz: u64,
    pub logical_cores: usize,
    pub physical_cores: Option<usize>,
    pub ram_bytes: u64,
    pub ram_available_bytes: u64,
    pub disk_mount: String,
    pub disk_bytes: u64,
    pub disk_free_bytes: u64,
    pub gpu: Option<GpuProfile>,
}

fn processor() -> &'static Mutex<(System, Instant)> {
    static CPU: OnceLock<Mutex<(System, Instant)>> = OnceLock::new();
    CPU.get_or_init(|| {
        let mut system = System::new();
        system.refresh_cpu_all();
        Mutex::new((system, Instant::now()))
    })
}

/// Samples the machine; the processor load is measured since the previous call (at least 200 ms apart).
pub fn monitor(path: &std::path::Path) -> Monitor {
    let (cpu_name, cpu_percent, cpu_mhz, logical_cores) = {
        let mut cpu = processor().lock().unwrap_or_else(|e| e.into_inner());
        let since = cpu.1.elapsed();
        if since < sysinfo::MINIMUM_CPU_UPDATE_INTERVAL {
            std::thread::sleep(sysinfo::MINIMUM_CPU_UPDATE_INTERVAL - since);
        }
        cpu.0.refresh_cpu_all();
        cpu.1 = Instant::now();
        let first = cpu.0.cpus().first();
        (
            first.map(|c| c.brand().trim().to_string()).unwrap_or_default(),
            cpu.0.global_cpu_usage().clamp(0.0, 100.0),
            first.map_or(0, |c| c.frequency()),
            cpu.0.cpus().len().max(1),
        )
    };
    let hardware = refresh();
    let disks = sysinfo::Disks::new_with_refreshed_list();
    let path = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let disk = disks
        .list()
        .iter()
        .filter(|d| path.starts_with(d.mount_point()))
        .max_by_key(|d| d.mount_point().as_os_str().len());
    Monitor {
        cpu_name,
        cpu_percent,
        cpu_mhz,
        logical_cores,
        physical_cores: System::physical_core_count(),
        ram_bytes: hardware.ram_bytes,
        ram_available_bytes: hardware.ram_available_bytes,
        disk_mount: disk.map(|d| d.mount_point().display().to_string()).unwrap_or_default(),
        disk_bytes: disk.map_or(0, |d| d.total_space()),
        disk_free_bytes: disk.map_or(0, |d| d.available_space()),
        gpu: hardware.gpu,
    }
}

fn environment_gpu() -> Option<GpuProfile> {
    let name = std::env::var("CASCADE_GPU_NAME").ok()?;
    let vram_bytes = std::env::var("CASCADE_VRAM_BYTES").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let vram_free_bytes =
        std::env::var("CASCADE_VRAM_FREE_BYTES").ok().and_then(|v| v.parse().ok()).unwrap_or(vram_bytes);
    Some(GpuProfile { name, vram_bytes, vram_free_bytes, utilization_percent: None })
}

fn query_nvidia() -> Option<GpuProfile> {
    #[cfg(feature = "native")]
    return nvml::query();
    #[cfg(not(feature = "native"))]
    None
}

/// The GPUs the NVIDIA and AMD drivers list, as the indexes `CUDA_VISIBLE_DEVICES` and `HIP_VISIBLE_DEVICES` take.
pub fn gpu_indexes() -> Vec<usize> {
    #[cfg(feature = "native")]
    {
        let n = nvml::count();
        if n > 0 {
            return (0..n).collect();
        }
        return (0..nvml::hip_count()).collect();
    }
    #[cfg(not(feature = "native"))]
    Vec::new()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn monitor_reads_load_memory_and_the_workspace_disk() {
        let reading = monitor(std::path::Path::new("."));
        assert!((0.0..=100.0).contains(&reading.cpu_percent));
        assert!(reading.logical_cores >= 1);
        assert!(reading.ram_available_bytes <= reading.ram_bytes);
        assert!(reading.disk_free_bytes <= reading.disk_bytes);
    }

    #[test]
    fn static_totals_stay_stable_across_samples() {
        let first = detect();
        let second = refresh();
        assert_eq!(first.ram_bytes, second.ram_bytes);
        assert_eq!(first.cpu_threads, second.cpu_threads);
        assert!(second.ram_available_bytes <= second.ram_bytes);
    }
}
