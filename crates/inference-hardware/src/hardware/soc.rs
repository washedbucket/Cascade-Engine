//! Phone, tablet and laptop systems-on-chip: which chip this is, how its cores are clustered, which
//! instruction-set extensions it has, and which neural accelerator sits next to it. The engine uses the
//! clusters to keep its compute threads on the performance cores (efficiency cores slow a whole matrix
//! product down to their pace) and the accelerator to decide whether the NPU path is worth trying.

use serde::Serialize;
use std::sync::OnceLock;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CoreKind {
    Prime,
    Performance,
    Efficiency,
}

#[derive(Debug, Clone, Serialize)]
pub struct Cluster {
    pub kind: CoreKind,
    pub cpus: Vec<usize>,
    /// Relative capacity (Linux `cpu_capacity`, else the highest frequency in kHz).
    pub capacity: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum NpuApi {
    /// Android Neural Networks API: reaches Qualcomm Hexagon, Google Tensor TPU, MediaTek APU and
    /// Samsung NPU through the vendor drivers.
    Nnapi,
    /// Apple Neural Engine, reachable only through Core ML.
    CoreMl,
    /// Windows on Arm and Linux laptops expose the NPU through the vendor SDK only.
    VendorSdk,
}

#[derive(Debug, Clone, Serialize)]
pub struct Npu {
    pub name: String,
    pub vendor: String,
    /// Vendor figure for int8 throughput, where one is published.
    pub tops: Option<f32>,
    pub api: NpuApi,
}

#[derive(Debug, Clone, Serialize)]
pub struct Soc {
    pub vendor: String,
    pub name: String,
    /// Raw identifiers the name came from (`ro.soc.model`, `hw.machine`, the cpuinfo hardware line).
    pub identifiers: Vec<String>,
    pub clusters: Vec<Cluster>,
    pub features: Vec<String>,
    pub npu: Option<Npu>,
    /// CPU, GPU and NPU share one memory pool (every phone and tablet, Apple silicon Macs).
    pub unified_memory: bool,
}

impl Soc {
    pub fn performance_cpus(&self) -> Vec<usize> {
        self.clusters.iter().filter(|c| c.kind != CoreKind::Efficiency).flat_map(|c| c.cpus.iter().copied()).collect()
    }

    pub fn heterogeneous(&self) -> bool {
        self.clusters.iter().any(|c| c.kind == CoreKind::Efficiency)
            && self.clusters.iter().any(|c| c.kind != CoreKind::Efficiency)
    }

    pub fn has(&self, feature: &str) -> bool {
        self.features.iter().any(|f| f == feature)
    }
}

pub fn detect() -> &'static Soc {
    static SOC: OnceLock<Soc> = OnceLock::new();
    SOC.get_or_init(|| {
        let identifiers = identifiers();
        let clusters = clusters();
        let features = features();
        let chip = identify(&identifiers);
        let mobile = cfg!(any(target_os = "android", target_os = "ios")) || chip.as_ref().is_some_and(|c| c.mobile);
        let unified = mobile || cfg!(all(target_vendor = "apple", target_arch = "aarch64"));
        let (vendor, name, npu) = match chip {
            Some(c) => (c.vendor.to_string(), c.name, c.npu),
            None => (String::new(), identifiers.first().cloned().unwrap_or_default(), None),
        };
        Soc { vendor, name, identifiers, clusters, features, npu, unified_memory: unified }
    })
}

/// Compute threads to use. On x86 under Windows and Linux: one for each physical performance core, since SMT siblings
/// and efficiency cores hold every row split back to their pace. Elsewhere, for a heterogeneous chip: its performance
/// and prime cores. `None` when every logical CPU should be used.
pub fn compute_threads() -> Option<usize> {
    if cfg!(target_arch = "x86_64")
        && let Some(cores) = physical_cores()
    {
        let allowed = std::thread::available_parallelism().map_or(1, |n| n.get());
        return Some(cores.min(allowed));
    }
    let soc = detect();
    if !soc.heterogeneous() {
        return None;
    }
    let count = soc.performance_cpus().len();
    (count >= 2).then_some(count)
}

/// All physical cores: rows are handed out as threads finish, so slower cores add to the total.
#[cfg(target_os = "windows")]
fn physical_cores() -> Option<usize> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetLogicalProcessorInformationEx(relationship: i32, buffer: *mut u8, length: *mut u32) -> i32;
    }
    const PROCESSOR_CORE: i32 = 0;
    let mut length = 0u32;
    // SAFETY: a null buffer with length 0 only asks for the size needed.
    unsafe { GetLogicalProcessorInformationEx(PROCESSOR_CORE, std::ptr::null_mut(), &mut length) };
    let mut buffer = vec![0u8; length as usize];
    // SAFETY: the buffer is `length` bytes long.
    if unsafe { GetLogicalProcessorInformationEx(PROCESSOR_CORE, buffer.as_mut_ptr(), &mut length) } == 0 {
        return None;
    }
    // Each record: relationship (u32), size (u32), flags (u8), efficiency class (u8, higher is faster), ...
    let mut classes = Vec::new();
    let mut at = 0;
    while at + 10 <= length as usize {
        let size = u32::from_ne_bytes(buffer[at + 4..at + 8].try_into().ok()?) as usize;
        if size == 0 {
            break;
        }
        classes.push(buffer[at + 9]);
        at += size;
    }
    Some(classes.len())
}

/// Physical cores of the performance kind on hybrid Intel chips, or all physical cores.
#[cfg(target_os = "linux")]
fn physical_cores() -> Option<usize> {
    let online = std::fs::read_to_string("/sys/devices/cpu_core/cpus")
        .or_else(|_| std::fs::read_to_string("/sys/devices/system/cpu/online"))
        .ok()?;
    let mut cores = std::collections::HashSet::new();
    for range in online.trim().split(',') {
        let (first, last) = range.split_once('-').unwrap_or((range, range));
        for cpu in first.parse::<usize>().ok()?..=last.parse::<usize>().ok()? {
            let siblings = format!("/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list");
            cores.insert(std::fs::read_to_string(siblings).ok()?);
        }
    }
    (!cores.is_empty()).then_some(cores.len())
}

#[cfg(not(any(target_os = "windows", target_os = "linux")))]
fn physical_cores() -> Option<usize> {
    None
}

struct Chip {
    vendor: &'static str,
    name: String,
    npu: Option<Npu>,
    mobile: bool,
}

fn npu(name: &str, vendor: &str, tops: Option<f32>, api: NpuApi) -> Option<Npu> {
    Some(Npu { name: name.to_string(), vendor: vendor.to_string(), tops, api })
}

/// Maps the identifiers a device reports to a known chip. Unknown chips keep their raw identifier as the name.
fn identify(ids: &[String]) -> Option<Chip> {
    for raw in ids {
        let id = raw.trim();
        let lower = id.to_ascii_lowercase();
        if let Some(chip) = apple(id) {
            return Some(chip);
        }
        // Qualcomm: SM8650 is the Snapdragon 8 Gen 3, X1E the Snapdragon X Elite.
        let qualcomm = [
            ("sm8850", "Snapdragon 8 Elite Gen 5", Some(60.0)),
            ("sm8750", "Snapdragon 8 Elite", Some(45.0)),
            ("sm8650", "Snapdragon 8 Gen 3", Some(34.0)),
            ("sm8635", "Snapdragon 8s Gen 3", None),
            ("sm8550", "Snapdragon 8 Gen 2", Some(26.0)),
            ("sm8475", "Snapdragon 8+ Gen 1", None),
            ("sm8450", "Snapdragon 8 Gen 1", None),
            ("sm8350", "Snapdragon 888", Some(26.0)),
            ("sm7675", "Snapdragon 7+ Gen 3", None),
            ("sm7550", "Snapdragon 7 Gen 3", None),
            ("sm7475", "Snapdragon 7+ Gen 2", None),
            ("x1e", "Snapdragon X Elite", Some(45.0)),
            ("x1p", "Snapdragon X Plus", Some(45.0)),
        ];
        for (code, name, tops) in qualcomm {
            if lower.starts_with(code) || lower.contains(&format!("({code}")) {
                let laptop = code.starts_with('x');
                let api = if laptop { NpuApi::VendorSdk } else { NpuApi::Nnapi };
                return Some(Chip {
                    vendor: "Qualcomm",
                    name: name.to_string(),
                    npu: npu("Hexagon NPU", "Qualcomm", tops, api),
                    mobile: !laptop,
                });
            }
        }
        // Google Tensor: board platform names and GS model numbers.
        let tensor = [
            ("gs101", "Tensor"),
            ("gs201", "Tensor G2"),
            ("zuma", "Tensor G3"),
            ("zumapro", "Tensor G4"),
            ("laguna", "Tensor G5"),
            ("malibu", "Tensor G6"),
        ];
        for (code, name) in tensor.iter().rev() {
            if lower == *code || lower.contains(code) {
                return Some(Chip {
                    vendor: "Google",
                    name: name.to_string(),
                    npu: npu("Tensor TPU", "Google", None, NpuApi::Nnapi),
                    mobile: true,
                });
            }
        }
        if lower.starts_with("tensor") {
            return Some(Chip {
                vendor: "Google",
                name: id.to_string(),
                npu: npu("Tensor TPU", "Google", None, NpuApi::Nnapi),
                mobile: true,
            });
        }
        let mediatek = [
            ("mt6993", "Dimensity 9500", Some(100.0)),
            ("mt6991", "Dimensity 9400", Some(50.0)),
            ("mt6989", "Dimensity 9300", Some(48.0)),
            ("mt6985", "Dimensity 9200", None),
            ("mt6983", "Dimensity 9000", None),
            ("mt6897", "Dimensity 8300", None),
            ("mt6886", "Dimensity 7200", None),
        ];
        for (code, name, tops) in mediatek {
            if lower.starts_with(code) {
                return Some(Chip {
                    vendor: "MediaTek",
                    name: name.to_string(),
                    npu: npu("APU", "MediaTek", tops, NpuApi::Nnapi),
                    mobile: true,
                });
            }
        }
        if lower.starts_with("mt6") || lower.starts_with("mt8") {
            return Some(Chip {
                vendor: "MediaTek",
                name: id.to_uppercase(),
                npu: npu("APU", "MediaTek", None, NpuApi::Nnapi),
                mobile: true,
            });
        }
        let exynos = [
            ("s5e9955", "Exynos 2500"),
            ("s5e9945", "Exynos 2400"),
            ("s5e9925", "Exynos 2200"),
            ("exynos2100", "Exynos 2100"),
            ("s5e8845", "Exynos 1480"),
        ];
        for (code, name) in exynos {
            if lower.starts_with(code) {
                return Some(Chip {
                    vendor: "Samsung",
                    name: name.to_string(),
                    npu: npu("Exynos NPU", "Samsung", None, NpuApi::Nnapi),
                    mobile: true,
                });
            }
        }
    }
    None
}

/// Apple chips from the Mac brand string ("Apple M3 Pro") or the iPhone and iPad model identifier.
fn apple(id: &str) -> Option<Chip> {
    let ane = |tops: f32| npu("Apple Neural Engine", "Apple", (tops > 0.0).then_some(tops), NpuApi::CoreMl);
    if let Some(rest) = id.strip_prefix("Apple ") {
        let generation = rest.split_whitespace().next().unwrap_or("");
        let tops = match generation {
            "M1" => 11.0,
            "M2" => 15.8,
            "M3" => 18.0,
            "M4" => 38.0,
            "M5" => 38.0,
            _ => 0.0,
        };
        let mobile = rest.starts_with('A');
        return Some(Chip { vendor: "Apple", name: format!("Apple {rest}"), npu: ane(tops), mobile });
    }
    // iPhone model identifiers: the major number follows the chip.
    let iphone = |major: u32, minor: u32| -> Option<(&'static str, f32)> {
        Some(match (major, minor) {
            (13, _) => ("A14 Bionic", 11.0),
            (14, 2..=5) => ("A15 Bionic", 15.8),
            (14, 6) => ("A15 Bionic", 15.8),
            (14, 7..=8) => ("A15 Bionic", 15.8),
            (15, 2..=5) => ("A16 Bionic", 17.0),
            (16, _) => ("A17 Pro", 35.0),
            (17, 1..=2) => ("A18 Pro", 35.0),
            (17, _) => ("A18", 35.0),
            (18, _) => ("A19", 35.0),
            _ => return None,
        })
    };
    let ipad = |major: u32, minor: u32| -> Option<(&'static str, f32)> {
        Some(match (major, minor) {
            (13, 4..=11) => ("M1", 11.0),
            (13, 16..=17) => ("M1", 11.0),
            (13, 1..=2) => ("A14 Bionic", 11.0),
            (13, 18..=19) => ("A14 Bionic", 11.0),
            (14, 1..=2) => ("A15 Bionic", 15.8),
            (14, 3..=6) => ("M2", 15.8),
            (14, 8..=11) => ("M2", 15.8),
            (15, 7..=8) => ("A16", 17.0),
            (16, 1..=2) => ("A17 Pro", 35.0),
            (16, 3..=6) => ("M4", 38.0),
            (17, _) => ("M5", 38.0),
            _ => return None,
        })
    };
    for (prefix, table) in [("iPhone", &iphone as &dyn Fn(u32, u32) -> Option<(&'static str, f32)>), ("iPad", &ipad)] {
        if let Some(rest) = id.strip_prefix(prefix) {
            let mut parts = rest.split(',');
            let major = parts.next()?.parse().ok()?;
            let minor = parts.next()?.parse().ok()?;
            let (chip, tops) = table(major, minor)?;
            return Some(Chip { vendor: "Apple", name: format!("Apple {chip}"), npu: ane(tops), mobile: true });
        }
    }
    None
}

fn identifiers() -> Vec<String> {
    let mut out = Vec::new();
    #[cfg(target_vendor = "apple")]
    for key in ["machdep.cpu.brand_string", "hw.machine", "hw.model"] {
        if let Some(value) = apple_sysctl::string(key) {
            out.push(value);
        }
    }
    #[cfg(target_os = "android")]
    for key in ["ro.soc.model", "ro.board.platform", "ro.hardware.chipname", "ro.chipname", "ro.hardware"] {
        if let Ok(output) = std::process::Command::new("getprop").arg(key).output() {
            let value = String::from_utf8_lossy(&output.stdout).trim().to_string();
            if !value.is_empty() {
                out.push(value);
            }
        }
    }
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        if let Ok(text) = std::fs::read_to_string("/proc/cpuinfo") {
            for line in text.lines() {
                if let Some((key, value)) = line.split_once(':')
                    && matches!(key.trim(), "Hardware" | "model name")
                    && !value.trim().is_empty()
                {
                    out.push(value.trim().to_string());
                    break;
                }
            }
        }
        if let Ok(text) = std::fs::read_to_string("/proc/device-tree/compatible") {
            out.extend(
                text.split('\0').filter(|s| !s.is_empty()).map(|s| s.rsplit(',').next().unwrap_or(s).to_string()),
            );
        }
    }
    out.dedup();
    out
}

/// Groups CPUs by capacity. On Apple platforms the kernel reports the performance levels directly.
fn clusters() -> Vec<Cluster> {
    #[cfg(target_vendor = "apple")]
    {
        let p = apple_sysctl::number("hw.perflevel0.logicalcpu").unwrap_or(0) as usize;
        let e = apple_sysctl::number("hw.perflevel1.logicalcpu").unwrap_or(0) as usize;
        if p > 0 {
            let mut out = vec![Cluster { kind: CoreKind::Performance, cpus: (0..p).collect(), capacity: 1024 }];
            if e > 0 {
                out.push(Cluster { kind: CoreKind::Efficiency, cpus: (p..p + e).collect(), capacity: 512 });
            }
            return out;
        }
    }
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        let mut capacities: Vec<(usize, u64)> = Vec::new();
        for cpu in 0..1024usize {
            let base = format!("/sys/devices/system/cpu/cpu{cpu}");
            if !std::path::Path::new(&base).exists() {
                break;
            }
            let read = |name: &str| {
                std::fs::read_to_string(format!("{base}/{name}")).ok().and_then(|t| t.trim().parse::<u64>().ok())
            };
            if let Some(value) = read("cpu_capacity").or_else(|| read("cpufreq/cpuinfo_max_freq")) {
                capacities.push((cpu, value));
            }
        }
        if !capacities.is_empty() {
            return group(&capacities);
        }
    }
    let count = std::thread::available_parallelism().map_or(1, |n| n.get());
    vec![Cluster { kind: CoreKind::Performance, cpus: (0..count).collect(), capacity: 0 }]
}

/// Groups (cpu, capacity) pairs: the fastest group is "prime" when it has at most two cores and a
/// faster-than-performance group exists, groups below 60% of the fastest are efficiency cores.
#[cfg_attr(any(target_vendor = "apple", target_arch = "wasm32", windows), allow(dead_code))]
fn group(capacities: &[(usize, u64)]) -> Vec<Cluster> {
    let mut levels: Vec<u64> = capacities.iter().map(|c| c.1).collect();
    levels.sort_unstable_by(|a, b| b.cmp(a));
    levels.dedup();
    let top = levels[0].max(1);
    let mut out: Vec<Cluster> = levels
        .iter()
        .map(|level| Cluster {
            kind: if (*level as f64) < top as f64 * 0.6 { CoreKind::Efficiency } else { CoreKind::Performance },
            cpus: capacities.iter().filter(|c| c.1 == *level).map(|c| c.0).collect(),
            capacity: *level,
        })
        .collect();
    let performance = out.iter().filter(|c| c.kind == CoreKind::Performance).count();
    if performance >= 2 && out[0].cpus.len() <= 2 {
        out[0].kind = CoreKind::Prime;
    }
    out
}

fn features() -> Vec<String> {
    #[allow(unused_mut)]
    let mut out: Vec<String> = Vec::new();
    #[cfg(target_arch = "aarch64")]
    for (name, present) in [
        ("neon", std::arch::is_aarch64_feature_detected!("neon")),
        ("fp16", std::arch::is_aarch64_feature_detected!("fp16")),
        ("dotprod", std::arch::is_aarch64_feature_detected!("dotprod")),
        ("i8mm", std::arch::is_aarch64_feature_detected!("i8mm")),
        ("bf16", std::arch::is_aarch64_feature_detected!("bf16")),
        ("sve", std::arch::is_aarch64_feature_detected!("sve")),
        ("sve2", std::arch::is_aarch64_feature_detected!("sve2")),
    ] {
        if present {
            out.push(name.to_string());
        }
    }
    out
}

/// Keeps the calling thread on the performance cores: CPU affinity on Linux and Android, the
/// user-interactive quality of service on Apple platforms (the scheduler then prefers P-cores).
pub fn pin_current_thread() -> bool {
    let soc = detect();
    if !soc.heterogeneous() {
        return false;
    }
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        let cpus = soc.performance_cpus();
        let mut mask = [0u64; 16];
        for cpu in cpus.iter().filter(|c| **c < 1024) {
            mask[cpu / 64] |= 1 << (cpu % 64);
        }
        unsafe extern "C" {
            fn sched_setaffinity(pid: i32, size: usize, mask: *const u64) -> i32;
        }
        return unsafe { sched_setaffinity(0, std::mem::size_of_val(&mask), mask.as_ptr()) == 0 };
    }
    #[cfg(target_vendor = "apple")]
    {
        unsafe extern "C" {
            fn pthread_set_qos_class_self_np(qos: u32, relative: i32) -> i32;
        }
        const QOS_CLASS_USER_INTERACTIVE: u32 = 0x21;
        return unsafe { pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0) == 0 };
    }
    #[allow(unreachable_code)]
    false
}

#[cfg(target_vendor = "apple")]
mod apple_sysctl {
    use std::ffi::{CString, c_char, c_int, c_void};

    unsafe extern "C" {
        fn sysctlbyname(
            name: *const c_char,
            old: *mut c_void,
            old_len: *mut usize,
            new: *mut c_void,
            new_len: usize,
        ) -> c_int;
    }

    pub fn string(key: &str) -> Option<String> {
        let name = CString::new(key).ok()?;
        let mut len = 0usize;
        unsafe {
            if sysctlbyname(name.as_ptr(), std::ptr::null_mut(), &mut len, std::ptr::null_mut(), 0) != 0 || len == 0 {
                return None;
            }
            let mut buffer = vec![0u8; len];
            if sysctlbyname(name.as_ptr(), buffer.as_mut_ptr().cast(), &mut len, std::ptr::null_mut(), 0) != 0 {
                return None;
            }
            buffer.truncate(len);
            let text = String::from_utf8_lossy(&buffer).trim_end_matches('\0').trim().to_string();
            (!text.is_empty()).then_some(text)
        }
    }

    pub fn number(key: &str) -> Option<i64> {
        let name = CString::new(key).ok()?;
        let mut value = 0i64;
        let mut len = std::mem::size_of::<i64>();
        unsafe {
            if sysctlbyname(name.as_ptr(), (&mut value as *mut i64).cast(), &mut len, std::ptr::null_mut(), 0) != 0 {
                return None;
            }
        }
        Some(if len == 4 { value as i32 as i64 } else { value })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ids(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn known_chips() {
        let chip = identify(&ids(&["SM8650"])).unwrap();
        assert_eq!(chip.name, "Snapdragon 8 Gen 3");
        assert_eq!(chip.npu.unwrap().api, NpuApi::Nnapi);
        assert_eq!(identify(&ids(&["zuma"])).unwrap().name, "Tensor G3");
        assert_eq!(identify(&ids(&["zumapro"])).unwrap().name, "Tensor G4");
        assert_eq!(identify(&ids(&["MT6989"])).unwrap().name, "Dimensity 9300");
        assert_eq!(identify(&ids(&["s5e9945"])).unwrap().name, "Exynos 2400");
        let iphone = identify(&ids(&["iPhone16,1"])).unwrap();
        assert_eq!(iphone.name, "Apple A17 Pro");
        assert!(iphone.mobile);
        assert_eq!(iphone.npu.unwrap().api, NpuApi::CoreMl);
        assert_eq!(identify(&ids(&["iPad16,3"])).unwrap().name, "Apple M4");
        let mac = identify(&ids(&["Apple M3 Pro"])).unwrap();
        assert_eq!(mac.name, "Apple M3 Pro");
        assert!(!mac.mobile);
        assert!(identify(&ids(&["Intel(R) Core(TM) i5"])).is_none());
    }

    #[test]
    fn clusters_from_capacities() {
        // Snapdragon 8 Gen 3 layout: 1 prime, 5 performance, 2 efficiency cores.
        let caps = [(0, 325), (1, 325), (2, 811), (3, 811), (4, 811), (5, 811), (6, 811), (7, 1024)];
        let groups = group(&caps);
        assert_eq!(groups[0].kind, CoreKind::Prime);
        assert_eq!(groups[0].cpus, vec![7]);
        assert_eq!(groups[1].kind, CoreKind::Performance);
        assert_eq!(groups[2].kind, CoreKind::Efficiency);
        assert_eq!(groups[2].cpus, vec![0, 1]);
        let soc = Soc {
            vendor: String::new(),
            name: String::new(),
            identifiers: vec![],
            clusters: groups,
            features: vec![],
            npu: None,
            unified_memory: true,
        };
        assert!(soc.heterogeneous());
        assert_eq!(soc.performance_cpus().len(), 6);
        // A desktop with equal cores is not heterogeneous.
        let even = group(&[(0, 1024), (1, 1024)]);
        assert_eq!(even.len(), 1);
    }
}
