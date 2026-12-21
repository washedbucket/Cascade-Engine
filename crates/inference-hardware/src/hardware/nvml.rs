//! NVIDIA GPUs read through NVML, the library the NVIDIA driver installs (nvml.dll on Windows, libnvidia-ml.so.1 on
//! Linux), loaded at run time, so no tool has to be started and machines without an NVIDIA driver simply have none.

use super::GpuProfile;
use libloading::{Library, Symbol};
use std::ffi::{CStr, c_char, c_int, c_uint, c_void};
use std::sync::OnceLock;

type Device = *mut c_void;

#[repr(C)]
#[derive(Default)]
struct Memory {
    total: u64,
    free: u64,
    used: u64,
}

#[repr(C)]
#[derive(Default)]
struct Utilization {
    gpu: c_uint,
    memory: c_uint,
}

const SUCCESS: c_int = 0;

struct Nvml {
    library: Library,
}

/// The handle is only read after NVML is initialized once; NVML's calls are thread-safe.
unsafe impl Send for Nvml {}
unsafe impl Sync for Nvml {}

fn nvml() -> Option<&'static Nvml> {
    static NVML: OnceLock<Option<Nvml>> = OnceLock::new();
    NVML.get_or_init(|| {
        let names: &[&str] = if cfg!(windows) {
            &["nvml.dll"]
        } else if cfg!(target_os = "linux") {
            &["libnvidia-ml.so.1", "libnvidia-ml.so"]
        } else {
            &[]
        };
        let library = names.iter().find_map(|name| unsafe { Library::new(name).ok() })?;
        let init: Symbol<unsafe extern "C" fn() -> c_int> = unsafe { library.get(b"nvmlInit_v2\0").ok()? };
        (unsafe { init() } == SUCCESS).then_some(())?;
        Some(Nvml { library })
    })
    .as_ref()
}

/// Every NVIDIA GPU's name, memory and load; the one with the most free memory.
pub fn query() -> Option<GpuProfile> {
    let nvml = nvml()?;
    unsafe {
        let count: Symbol<unsafe extern "C" fn(*mut c_uint) -> c_int> =
            nvml.library.get(b"nvmlDeviceGetCount_v2\0").ok()?;
        let handle: Symbol<unsafe extern "C" fn(c_uint, *mut Device) -> c_int> =
            nvml.library.get(b"nvmlDeviceGetHandleByIndex_v2\0").ok()?;
        let name: Symbol<unsafe extern "C" fn(Device, *mut c_char, c_uint) -> c_int> =
            nvml.library.get(b"nvmlDeviceGetName\0").ok()?;
        let memory: Symbol<unsafe extern "C" fn(Device, *mut Memory) -> c_int> =
            nvml.library.get(b"nvmlDeviceGetMemoryInfo\0").ok()?;
        let load: Option<Symbol<unsafe extern "C" fn(Device, *mut Utilization) -> c_int>> =
            nvml.library.get(b"nvmlDeviceGetUtilizationRates\0").ok();
        let mut n: c_uint = 0;
        if count(&mut n) != SUCCESS {
            return None;
        }
        (0..n)
            .filter_map(|i| {
                let mut device: Device = std::ptr::null_mut();
                if handle(i, &mut device) != SUCCESS {
                    return None;
                }
                let mut text = [0 as c_char; 96];
                let label = if name(device, text.as_mut_ptr(), text.len() as c_uint) == SUCCESS {
                    CStr::from_ptr(text.as_ptr()).to_string_lossy().into_owned()
                } else {
                    "NVIDIA GPU".into()
                };
                let mut m = Memory::default();
                if memory(device, &mut m) != SUCCESS {
                    return None;
                }
                let utilization = load.as_ref().and_then(|f| {
                    let mut u = Utilization::default();
                    (f(device, &mut u) == SUCCESS).then_some(u.gpu.min(100))
                });
                Some(GpuProfile {
                    name: label,
                    vram_bytes: m.total,
                    vram_free_bytes: m.free.min(m.total),
                    utilization_percent: utilization,
                })
            })
            .max_by_key(|gpu| gpu.vram_free_bytes)
    }
}

/// How many NVIDIA GPUs the driver lists.
pub fn count() -> usize {
    let Some(nvml) = nvml() else { return 0 };
    unsafe {
        let Ok(count): Result<Symbol<unsafe extern "C" fn(*mut c_uint) -> c_int>, _> =
            nvml.library.get(b"nvmlDeviceGetCount_v2\0")
        else {
            return 0;
        };
        let mut n: c_uint = 0;
        if count(&mut n) == SUCCESS { n as usize } else { 0 }
    }
}

/// How many AMD GPUs the HIP runtime lists, loaded at run time like NVML.
pub fn hip_count() -> usize {
    let names: &[&str] = if cfg!(windows) {
        &["amdhip64.dll", "amdhip64_6.dll"]
    } else if cfg!(target_os = "linux") {
        &["libamdhip64.so", "libamdhip64.so.6"]
    } else {
        &[]
    };
    let Some(library) = names.iter().find_map(|name| unsafe { Library::new(name).ok() }) else { return 0 };
    unsafe {
        let Ok(count): Result<Symbol<unsafe extern "C" fn(*mut c_int) -> c_int>, _> =
            library.get(b"hipGetDeviceCount\0")
        else {
            return 0;
        };
        let mut n: c_int = 0;
        if count(&mut n) == 0 && n > 0 { n as usize } else { 0 }
    }
}
