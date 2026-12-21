//! Neural accelerators on phones and tablets through the Android Neural Networks API: Qualcomm Hexagon,
//! Google Tensor TPU, MediaTek APU and Samsung NPU all sit behind it, each through its vendor driver.
//!
//! The engine hands batched projections (prefill, drafted-token verification) to the accelerator: each
//! weight matrix becomes one compiled fully-connected model with its weights in half precision and a
//! fixed batch, compiled for the accelerator device only, so nothing silently falls back to the CPU
//! driver. Every compiled matrix is checked once against the CPU kernels on a random input and is
//! dropped (the CPU path keeps the work) when they disagree. Single-token decode stays on the CPU:
//! one matrix-vector product per weight is memory bound, and the accelerator round trip costs more
//! than it saves.
//!
//! Off unless `CASCADE_NPU=1` (or `on`/`auto`). `CASCADE_NPU_BUDGET` caps the half-precision weight copies in
//! bytes (default 1.5 GB). The library is opened at run time, so builds for every platform carry this
//! module and only Android finds `libneuralnetworks.so`.

use super::model::Tensor;
use super::quant;
use anyhow::{Context, Result, bail, ensure};
use serde::Serialize;
use std::collections::HashMap;
#[cfg(unix)]
use std::ffi::CString;
use std::ffi::{CStr, c_char, c_int, c_void};
use std::sync::{Mutex, OnceLock};

const OPERAND_INT32: i32 = 1;
const OPERAND_TENSOR_FLOAT16: i32 = 8;
const OPERATION_FULLY_CONNECTED: i32 = 9;
const DEVICE_ACCELERATOR: i32 = 4;
const PREFER_SUSTAINED_SPEED: i32 = 2;
const DEFAULT_BUDGET: u64 = 1536 << 20;
/// Fewer tokens than this stay on the CPU.
pub const MIN_TOKENS: usize = 4;

#[repr(C)]
struct OperandType {
    kind: i32,
    dimension_count: u32,
    dimensions: *const u32,
    scale: f32,
    zero_point: i32,
}

type Handle = *mut c_void;

struct Api {
    _library: Handle,
    get_device_count: unsafe extern "C" fn(*mut u32) -> c_int,
    get_device: unsafe extern "C" fn(u32, *mut Handle) -> c_int,
    device_name: unsafe extern "C" fn(Handle, *mut *const c_char) -> c_int,
    device_type: unsafe extern "C" fn(Handle, *mut i32) -> c_int,
    model_create: unsafe extern "C" fn(*mut Handle) -> c_int,
    model_free: unsafe extern "C" fn(Handle),
    add_operand: unsafe extern "C" fn(Handle, *const OperandType) -> c_int,
    set_operand_value: unsafe extern "C" fn(Handle, i32, *const c_void, usize) -> c_int,
    add_operation: unsafe extern "C" fn(Handle, i32, u32, *const u32, u32, *const u32) -> c_int,
    identify: unsafe extern "C" fn(Handle, u32, *const u32, u32, *const u32) -> c_int,
    model_finish: unsafe extern "C" fn(Handle) -> c_int,
    compile_for: unsafe extern "C" fn(Handle, *const Handle, u32, *mut Handle) -> c_int,
    set_preference: unsafe extern "C" fn(Handle, i32) -> c_int,
    compile_finish: unsafe extern "C" fn(Handle) -> c_int,
    compile_free: unsafe extern "C" fn(Handle),
    execution_create: unsafe extern "C" fn(Handle, *mut Handle) -> c_int,
    set_input: unsafe extern "C" fn(Handle, i32, *const OperandType, *const c_void, usize) -> c_int,
    set_output: unsafe extern "C" fn(Handle, i32, *const OperandType, *mut c_void, usize) -> c_int,
    compute: unsafe extern "C" fn(Handle) -> c_int,
    execution_free: unsafe extern "C" fn(Handle),
}

unsafe impl Send for Api {}
unsafe impl Sync for Api {}

#[cfg(unix)]
mod dl {
    use std::ffi::{c_char, c_int, c_void};
    #[cfg_attr(any(target_os = "linux", target_os = "android"), link(name = "dl"))]
    unsafe extern "C" {
        pub fn dlopen(name: *const c_char, flags: c_int) -> *mut c_void;
        pub fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    }
    pub const RTLD_NOW: c_int = 2;
}

impl Api {
    #[cfg(unix)]
    fn load() -> Result<Self> {
        let name = CString::new("libneuralnetworks.so")?;
        let library = unsafe { dl::dlopen(name.as_ptr(), dl::RTLD_NOW) };
        ensure!(!library.is_null(), "libneuralnetworks.so is not available on this system");
        macro_rules! symbol {
            ($name:literal) => {{
                let text = CString::new($name)?;
                let pointer = unsafe { dl::dlsym(library, text.as_ptr()) };
                ensure!(!pointer.is_null(), concat!("NNAPI has no ", $name));
                unsafe { std::mem::transmute::<*mut c_void, _>(pointer) }
            }};
        }
        Ok(Self {
            _library: library,
            get_device_count: symbol!("ANeuralNetworks_getDeviceCount"),
            get_device: symbol!("ANeuralNetworks_getDevice"),
            device_name: symbol!("ANeuralNetworksDevice_getName"),
            device_type: symbol!("ANeuralNetworksDevice_getType"),
            model_create: symbol!("ANeuralNetworksModel_create"),
            model_free: symbol!("ANeuralNetworksModel_free"),
            add_operand: symbol!("ANeuralNetworksModel_addOperand"),
            set_operand_value: symbol!("ANeuralNetworksModel_setOperandValue"),
            add_operation: symbol!("ANeuralNetworksModel_addOperation"),
            identify: symbol!("ANeuralNetworksModel_identifyInputsAndOutputs"),
            model_finish: symbol!("ANeuralNetworksModel_finish"),
            compile_for: symbol!("ANeuralNetworksCompilation_createForDevices"),
            set_preference: symbol!("ANeuralNetworksCompilation_setPreference"),
            compile_finish: symbol!("ANeuralNetworksCompilation_finish"),
            compile_free: symbol!("ANeuralNetworksCompilation_free"),
            execution_create: symbol!("ANeuralNetworksExecution_create"),
            set_input: symbol!("ANeuralNetworksExecution_setInput"),
            set_output: symbol!("ANeuralNetworksExecution_setOutput"),
            compute: symbol!("ANeuralNetworksExecution_compute"),
            execution_free: symbol!("ANeuralNetworksExecution_free"),
        })
    }

    #[cfg(not(unix))]
    fn load() -> Result<Self> {
        bail!("the Android Neural Networks API exists only on Android")
    }
}

fn check(code: c_int, what: &str) -> Result<()> {
    ensure!(code == 0, "NNAPI {what} failed with code {code}");
    Ok(())
}

#[derive(Debug, Clone, Serialize)]
pub struct DeviceInfo {
    pub name: String,
    pub accelerator: bool,
}

struct Accelerator {
    api: Api,
    device: Handle,
    name: String,
}

unsafe impl Send for Accelerator {}
unsafe impl Sync for Accelerator {}

/// The NNAPI devices of this system (empty off Android).
pub fn devices() -> Vec<DeviceInfo> {
    let Ok(api) = Api::load() else { return Vec::new() };
    list(&api).into_iter().map(|(_, info)| info).collect()
}

fn list(api: &Api) -> Vec<(Handle, DeviceInfo)> {
    let mut count = 0u32;
    if unsafe { (api.get_device_count)(&mut count) } != 0 {
        return Vec::new();
    }
    let mut out = Vec::new();
    for index in 0..count {
        let mut device: Handle = std::ptr::null_mut();
        if unsafe { (api.get_device)(index, &mut device) } != 0 || device.is_null() {
            continue;
        }
        let mut name: *const c_char = std::ptr::null();
        let mut kind = 0i32;
        unsafe {
            (api.device_name)(device, &mut name);
            (api.device_type)(device, &mut kind);
        }
        let name =
            if name.is_null() { String::new() } else { unsafe { CStr::from_ptr(name) }.to_string_lossy().to_string() };
        out.push((device, DeviceInfo { name, accelerator: kind == DEVICE_ACCELERATOR }));
    }
    out
}

pub fn requested() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("CASCADE_NPU")
            .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "auto" | "true"))
            .unwrap_or(false)
    })
}

fn budget() -> u64 {
    std::env::var("CASCADE_NPU_BUDGET").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(DEFAULT_BUDGET)
}

fn accelerator() -> Option<&'static Accelerator> {
    static ACCELERATOR: OnceLock<Option<Accelerator>> = OnceLock::new();
    ACCELERATOR
        .get_or_init(|| {
            if !requested() {
                return None;
            }
            let api = Api::load().ok()?;
            let (device, info) = list(&api).into_iter().find(|(_, info)| info.accelerator)?;
            Some(Accelerator { api, device, name: info.name })
        })
        .as_ref()
}

/// One weight matrix compiled for the accelerator with a fixed batch.
struct Compiled {
    compilation: Handle,
    rows: usize,
    columns: usize,
    batch: usize,
    /// The model reads these until it is freed; they live as long as the compilation.
    _weights: Vec<u16>,
    _bias: Vec<u16>,
    model: Handle,
}

unsafe impl Send for Compiled {}

impl Drop for Compiled {
    fn drop(&mut self) {
        if let Some(acc) = accelerator() {
            unsafe {
                (acc.api.compile_free)(self.compilation);
                (acc.api.model_free)(self.model);
            }
        }
    }
}

enum Slot {
    Ready(Compiled),
    /// Compilation failed, did not fit the budget, or disagreed with the CPU: the CPU keeps this matrix.
    Refused,
}

#[derive(Default)]
struct Cache {
    slots: HashMap<(usize, usize), Slot>,
    bytes: u64,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct NpuStats {
    pub device: Option<String>,
    pub compiled: usize,
    pub refused: usize,
    pub weight_bytes: u64,
    pub runs: u64,
}

fn cache() -> &'static Mutex<Cache> {
    static CACHE: OnceLock<Mutex<Cache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(Cache::default()))
}

static RUNS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub fn stats() -> NpuStats {
    let cache = cache().lock().unwrap_or_else(|e| e.into_inner());
    NpuStats {
        device: accelerator().map(|a| a.name.clone()),
        compiled: cache.slots.values().filter(|s| matches!(s, Slot::Ready(_))).count(),
        refused: cache.slots.values().filter(|s| matches!(s, Slot::Refused)).count(),
        weight_bytes: cache.bytes,
        runs: RUNS.load(std::sync::atomic::Ordering::Relaxed),
    }
}

fn tensor_type(dims: &[u32]) -> OperandType {
    OperandType {
        kind: OPERAND_TENSOR_FLOAT16,
        dimension_count: dims.len() as u32,
        dimensions: dims.as_ptr(),
        scale: 0.0,
        zero_point: 0,
    }
}

fn compile(acc: &Accelerator, weight: &Tensor<'_>, batch: usize) -> Result<Compiled> {
    let api = &acc.api;
    let rows = weight.rows();
    let columns = weight.row_length();
    let stride = weight.row_bytes()?;
    let mut weights = vec![0u16; rows * columns];
    let mut row = vec![0f32; columns];
    for r in 0..rows {
        quant::dequantize(weight.kind, &weight.bytes[r * stride..(r + 1) * stride], &mut row)?;
        for (dst, v) in weights[r * columns..(r + 1) * columns].iter_mut().zip(&row) {
            *dst = quant::f32_to_f16_bits(*v);
        }
    }
    let bias = vec![0u16; rows];
    let input_dims = [batch as u32, columns as u32];
    let weight_dims = [rows as u32, columns as u32];
    let bias_dims = [rows as u32];
    let output_dims = [batch as u32, rows as u32];
    let mut model: Handle = std::ptr::null_mut();
    unsafe {
        check((api.model_create)(&mut model), "model creation")?;
        let built = (|| -> Result<Handle> {
            check((api.add_operand)(model, &tensor_type(&input_dims)), "input operand")?;
            check((api.add_operand)(model, &tensor_type(&weight_dims)), "weight operand")?;
            check((api.add_operand)(model, &tensor_type(&bias_dims)), "bias operand")?;
            let scalar = OperandType {
                kind: OPERAND_INT32,
                dimension_count: 0,
                dimensions: std::ptr::null(),
                scale: 0.0,
                zero_point: 0,
            };
            check((api.add_operand)(model, &scalar), "activation operand")?;
            check((api.add_operand)(model, &tensor_type(&output_dims)), "output operand")?;
            check((api.set_operand_value)(model, 1, weights.as_ptr().cast(), weights.len() * 2), "weights")?;
            check((api.set_operand_value)(model, 2, bias.as_ptr().cast(), bias.len() * 2), "bias")?;
            let fuse_none = 0i32;
            check((api.set_operand_value)(model, 3, (&fuse_none as *const i32).cast(), 4), "activation")?;
            let inputs = [0u32, 1, 2, 3];
            let outputs = [4u32];
            check(
                (api.add_operation)(model, OPERATION_FULLY_CONNECTED, 4, inputs.as_ptr(), 1, outputs.as_ptr()),
                "fully connected",
            )?;
            check((api.identify)(model, 1, [0u32].as_ptr(), 1, [4u32].as_ptr()), "inputs and outputs")?;
            check((api.model_finish)(model), "model finish")?;
            let mut compilation: Handle = std::ptr::null_mut();
            let devices = [acc.device];
            check((api.compile_for)(model, devices.as_ptr(), 1, &mut compilation), "compilation for the accelerator")?;
            if let Err(e) = check((api.set_preference)(compilation, PREFER_SUSTAINED_SPEED), "preference")
                .and_then(|_| check((api.compile_finish)(compilation), "compile"))
            {
                (api.compile_free)(compilation);
                return Err(e);
            }
            Ok(compilation)
        })();
        match built {
            Ok(compilation) => {
                Ok(Compiled { compilation, rows, columns, batch, _weights: weights, _bias: bias, model })
            }
            Err(error) => {
                (api.model_free)(model);
                Err(error)
            }
        }
    }
}

fn run(acc: &Accelerator, compiled: &Compiled, input: &[u16], output: &mut [u16]) -> Result<()> {
    let api = &acc.api;
    ensure!(
        input.len() == compiled.batch * compiled.columns && output.len() == compiled.batch * compiled.rows,
        "NPU buffer sizes do not match the compiled matrix"
    );
    let mut execution: Handle = std::ptr::null_mut();
    unsafe {
        check((api.execution_create)(compiled.compilation, &mut execution), "execution")?;
        let result = (|| {
            check((api.set_input)(execution, 0, std::ptr::null(), input.as_ptr().cast(), input.len() * 2), "input")?;
            check(
                (api.set_output)(execution, 0, std::ptr::null(), output.as_mut_ptr().cast(), output.len() * 2),
                "output",
            )?;
            check((api.compute)(execution), "compute")
        })();
        (api.execution_free)(execution);
        result?;
    }
    RUNS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    Ok(())
}

fn half_rows(rows: &[&[f32]], columns: usize, batch: usize) -> Vec<u16> {
    let mut out = vec![0u16; batch * columns];
    for (target, row) in out.chunks_mut(columns).zip(rows) {
        for (dst, v) in target.iter_mut().zip(row.iter()) {
            *dst = quant::f32_to_f16_bits(*v);
        }
    }
    out
}

/// Compares one accelerator run against the CPU kernels on a deterministic pseudo-random input.
fn agrees(acc: &Accelerator, compiled: &Compiled, weight: &Tensor<'_>) -> Result<bool> {
    let mut state = 0x9E37_79B9u32;
    let probe: Vec<f32> = (0..compiled.columns)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state as f32 / u32::MAX as f32) * 2.0 - 1.0
        })
        .collect();
    let input = half_rows(&[&probe], compiled.columns, compiled.batch);
    let mut output = vec![0u16; compiled.batch * compiled.rows];
    run(acc, compiled, &input, &mut output)?;
    let mut activation = quant::Activation::new();
    activation.fill(&probe);
    let stride = weight.row_bytes()?;
    let (mut diff, mut base) = (0f64, 0f64);
    #[allow(clippy::needless_range_loop)]
    for r in 0..compiled.rows {
        let cpu = quant::dot_quantized(weight.kind, &weight.bytes[r * stride..(r + 1) * stride], &activation)? as f64;
        let npu = quant::f16_to_f32(output[r]) as f64;
        diff += (cpu - npu) * (cpu - npu);
        base += cpu * cpu;
    }
    Ok(diff <= 1e-3 * base.max(f64::MIN_POSITIVE))
}

/// Runs `out[token][row] = weight[row] · activation[token]` on the accelerator when the NPU path is on,
/// the matrix is (or can be) compiled for it, and there are enough tokens to pay for the round trip.
/// Returns `Ok(false)` when the CPU should do the work instead.
pub fn project_batch(
    out: &mut [f32],
    weight: &Tensor<'_>,
    activations: &[quant::Activation],
    batch: usize,
) -> Result<bool> {
    let tokens = activations.len();
    if tokens < MIN_TOKENS || tokens > batch {
        return Ok(false);
    }
    let Some(acc) = accelerator() else { return Ok(false) };
    let key = (weight.bytes.as_ptr() as usize, batch);
    let mut cache = cache().lock().unwrap_or_else(|e| e.into_inner());
    if !cache.slots.contains_key(&key) {
        let cost = (weight.rows() * weight.row_length() * 2) as u64;
        let slot = if cache.bytes + cost > budget() {
            Slot::Refused
        } else {
            match compile(acc, weight, batch) {
                Ok(compiled) if agrees(acc, &compiled, weight).unwrap_or(false) => {
                    cache.bytes += cost;
                    Slot::Ready(compiled)
                }
                _ => Slot::Refused,
            }
        };
        cache.slots.insert(key, slot);
    }
    let Some(Slot::Ready(compiled)) = cache.slots.get(&key) else { return Ok(false) };
    let rows: Vec<&[f32]> = activations.iter().map(|a| a.values()).collect();
    let input = half_rows(&rows, compiled.columns, compiled.batch);
    let mut output = vec![0u16; compiled.batch * compiled.rows];
    if run(acc, compiled, &input, &mut output).is_err() {
        return Ok(false);
    }
    ensure!(out.len() == tokens * compiled.rows, "NPU projection output has the wrong size");
    for (target, source) in out.chunks_mut(compiled.rows).zip(output.chunks(compiled.rows)) {
        for (dst, v) in target.iter_mut().zip(source) {
            *dst = quant::f16_to_f32(*v);
        }
    }
    Ok(true)
}

/// Fails loudly when asked for explicitly on a system without an accelerator, for `cascade engine npu`.
pub fn describe() -> Result<String> {
    let api = Api::load().context("the NPU path needs the Android Neural Networks API")?;
    let devices = list(&api);
    if devices.is_empty() {
        bail!("NNAPI lists no devices");
    }
    Ok(devices
        .iter()
        .map(|(_, d)| format!("{}{}", d.name, if d.accelerator { " (accelerator)" } else { "" }))
        .collect::<Vec<_>>()
        .join("\n"))
}

#[cfg(test)]
mod tests {
    #[test]
    fn absent_off_android() {
        // Off Android the library is missing, and the path must say so rather than pretend.
        if cfg!(not(target_os = "android")) {
            assert!(super::devices().is_empty());
            assert!(super::describe().is_err());
        }
    }
}
