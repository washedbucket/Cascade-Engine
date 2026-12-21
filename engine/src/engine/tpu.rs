//! Google TPUs (Kaggle and Colab TPU VMs, Cloud TPU) through the PJRT C API, the same plugin interface PyTorch/XLA
//! and JAX use: `libtpu.so` exports `GetPjrtApi`, and everything else goes through the function table it returns.
//!
//! The engine hands batched projections (prefill, drafted-token verification) to the TPU, like the NPU path:
//! each weight matrix is dequantized once to bfloat16 and kept in TPU memory, and one StableHLO program per shape
//! (`batch x columns` activations times `rows x columns` weights, accumulated in f32 on the matrix units) is
//! compiled and shared by every matrix of that shape. Each matrix is checked once against the CPU kernels on a
//! random input and stays on the CPU when they disagree. Single-token decode stays on the CPU: a TPU VM's host
//! has dozens of cores, and one matrix-vector product per weight costs less there than a round trip.
//!
//! Off unless `CASCADE_TPU=1` (or `on`/`auto`). The plugin is found through `CASCADE_PJRT_PLUGIN`, then
//! `TPU_LIBRARY_PATH` (libtpu's own variable), then the `libtpu` Python package. `CASCADE_TPU_BUDGET` caps the
//! bfloat16 weight copies in bytes (default 12 GiB, below the 16 GiB of a v5e or v3 core).
//!
//! The structure layouts follow `xla/pjrt/c/pjrt_c_api.h` (API 0.117); the tests check every size against the
//! header. Plugins accept argument structures from newer headers, so building against the newest is the safe side.

use super::model::Tensor;
use super::quant;
use anyhow::{Context, Result, anyhow, bail, ensure};
use serde::Serialize;
use std::collections::HashMap;
use std::ffi::c_void;
use std::path::PathBuf;
use std::ptr::null_mut;
use std::sync::{Mutex, OnceLock};

/// Batches smaller than this stay on the CPU: the upload and read-back cost more than they save.
pub const MIN_TOKENS: usize = 8;
const DEFAULT_BUDGET: u64 = 12 << 30;

/// Indices into the PJRT_Api function table, counted from its first function (checked against the header).
const ERROR_DESTROY: usize = 0;
const ERROR_MESSAGE: usize = 1;
const PLUGIN_INITIALIZE: usize = 3;
const EVENT_DESTROY: usize = 5;
const EVENT_AWAIT: usize = 8;
const CLIENT_CREATE: usize = 10;
const CLIENT_DESTROY: usize = 11;
const CLIENT_PLATFORM_NAME: usize = 12;
const CLIENT_ADDRESSABLE_DEVICES: usize = 16;
const CLIENT_COMPILE: usize = 20;
const CLIENT_BUFFER_FROM_HOST: usize = 22;
const DEVICE_DESCRIPTION_KIND: usize = 26;
const DEVICE_GET_DESCRIPTION: usize = 29;
const EXECUTABLE_DESTROY: usize = 50;
const EXECUTABLE_EXECUTE: usize = 55;
const BUFFER_DESTROY: usize = 58;
const BUFFER_TO_HOST: usize = 70;
/// Byte offset of the first function: struct_size, extension_start and the 24-byte PJRT_Api_Version come first.
const FIRST_FUNCTION: usize = 40;

const TYPE_F32: i32 = 11;
const TYPE_BF16: i32 = 13;
const IMMUTABLE_ONLY_DURING_CALL: i32 = 0;

/// `CompileOptionsProto { executable_build_options: { device_ordinal: -1, num_replicas: 1, num_partitions: 1 } }`,
/// encoded by hand; JAX's CPU compiler parses and compiles with exactly these bytes.
const COMPILE_OPTIONS: &[u8] =
    &[0x1a, 0x15, 0x08, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01, 0x20, 0x01, 0x28, 0x01];

type Error = c_void;
type Call = unsafe extern "C" fn(*mut c_void) -> *mut Error;

/// The argument structures. Each starts with its own size and an extension pointer, as every PJRT call expects.
#[repr(C)]
struct Handle {
    struct_size: usize,
    extension_start: *mut c_void,
    handle: *mut c_void,
}

impl Handle {
    fn new(handle: *mut c_void) -> Self {
        Self { struct_size: size_of::<Self>(), extension_start: null_mut(), handle }
    }
}

#[repr(C)]
struct Named {
    struct_size: usize,
    extension_start: *mut c_void,
    handle: *mut c_void,
    text: *const u8,
    text_size: usize,
}

impl Named {
    fn new(handle: *mut c_void) -> Self {
        Self {
            struct_size: size_of::<Self>(),
            extension_start: null_mut(),
            handle,
            text: std::ptr::null(),
            text_size: 0,
        }
    }
}

#[repr(C)]
struct Initialize {
    struct_size: usize,
    extension_start: *mut c_void,
}

#[repr(C)]
struct ClientCreate {
    struct_size: usize,
    extension_start: *mut c_void,
    create_options: *const c_void,
    num_options: usize,
    kv_get_callback: *mut c_void,
    kv_get_user_arg: *mut c_void,
    kv_put_callback: *mut c_void,
    kv_put_user_arg: *mut c_void,
    client: *mut c_void,
    kv_try_get_callback: *mut c_void,
    kv_try_get_user_arg: *mut c_void,
}

#[repr(C)]
struct Devices {
    struct_size: usize,
    extension_start: *mut c_void,
    client: *mut c_void,
    devices: *const *mut c_void,
    count: usize,
}

#[repr(C)]
struct GetDescription {
    struct_size: usize,
    extension_start: *mut c_void,
    device: *mut c_void,
    description: *mut c_void,
}

#[repr(C)]
struct Program {
    struct_size: usize,
    extension_start: *mut c_void,
    code: *const u8,
    code_size: usize,
    format: *const u8,
    format_size: usize,
}

#[repr(C)]
struct Compile {
    struct_size: usize,
    extension_start: *mut c_void,
    client: *mut c_void,
    program: *const Program,
    compile_options: *const u8,
    compile_options_size: usize,
    executable: *mut c_void,
}

#[repr(C)]
struct FromHost {
    struct_size: usize,
    extension_start: *mut c_void,
    client: *mut c_void,
    data: *const c_void,
    kind: i32,
    dims: *const i64,
    num_dims: usize,
    byte_strides: *const i64,
    num_byte_strides: usize,
    semantics: i32,
    device: *mut c_void,
    memory: *mut c_void,
    device_layout: *mut c_void,
    done_with_host_buffer: *mut c_void,
    buffer: *mut c_void,
}

/// PJRT_ExecuteOptions: every field after the size is a pointer, count, flag or launch id that stays zero here.
#[repr(C)]
struct ExecuteOptions {
    struct_size: usize,
    rest: [usize; 19],
}

#[repr(C)]
struct Execute {
    struct_size: usize,
    extension_start: *mut c_void,
    executable: *mut c_void,
    options: *mut ExecuteOptions,
    argument_lists: *const *const *mut c_void,
    num_devices: usize,
    num_args: usize,
    output_lists: *const *mut *mut c_void,
    device_complete_events: *mut *mut c_void,
    execute_device: *mut c_void,
}

#[repr(C)]
struct ToHost {
    struct_size: usize,
    extension_start: *mut c_void,
    src: *mut c_void,
    host_layout: *mut c_void,
    dst: *mut c_void,
    dst_size: usize,
    event: *mut c_void,
}

/// The loaded plugin and its function table.
struct Api {
    table: *const u8,
    version: (i32, i32),
    _library: libloading::Library,
}

/// SAFETY: the library is a PJRT plugin; GetPjrtApi takes nothing and returns a pointer to a static table.
unsafe impl Send for Api {}
/// SAFETY: the index is inside the table (checked against its size at load); a null entry means the plugin
/// does not implement that call.
unsafe impl Sync for Api {}

impl Api {
    fn load(path: &std::path::Path) -> Result<Self> {
        unsafe {
            let library = libloading::Library::new(path).with_context(|| format!("opening {}", path.display()))?;
            let get: libloading::Symbol<unsafe extern "C" fn() -> *const u8> = library
                .get(b"GetPjrtApi\0")
                .with_context(|| format!("{} is not a PJRT plugin (no GetPjrtApi)", path.display()))?;
            let table = get();
            ensure!(!table.is_null(), "GetPjrtApi returned nothing");
            let version = (table.add(32).cast::<i32>().read_unaligned(), table.add(36).cast::<i32>().read_unaligned());
            let size = table.cast::<usize>().read_unaligned();
            ensure!(size > FIRST_FUNCTION + BUFFER_TO_HOST * 8, "the plugin's PJRT table is too old ({size} bytes)");
            let api = Self { table, version, _library: library };
            api.call(
                PLUGIN_INITIALIZE,
                &mut Initialize { struct_size: size_of::<Initialize>(), extension_start: null_mut() },
            )
            .context("initializing the PJRT plugin")?;
            Ok(api)
        }
    }

    fn function(&self, index: usize) -> Option<Call> {
        unsafe {
            let pointer = self.table.add(FIRST_FUNCTION + index * 8).cast::<*const c_void>().read_unaligned();
            (!pointer.is_null()).then(|| std::mem::transmute::<*const c_void, Call>(pointer))
        }
    }

    /// Calls one function with its argument structure and turns a returned PJRT_Error into a message.
    fn call<T>(&self, index: usize, args: &mut T) -> Result<()> {
        let function =
            self.function(index).ok_or_else(|| anyhow!("the PJRT plugin does not implement call {index}"))?;
        // SAFETY: `args` is the repr(C) structure this call takes, with its size filled in.
        let error = unsafe { function((args as *mut T).cast()) };
        if error.is_null() {
            return Ok(());
        }
        let mut message = Named::new(error);
        let text = match self.function(ERROR_MESSAGE) {
            Some(read) => unsafe {
                read((&mut message as *mut Named).cast());
                String::from_utf8_lossy(std::slice::from_raw_parts(message.text, message.text_size)).into_owned()
            },
            None => "unknown error".into(),
        };
        if let Some(destroy) = self.function(ERROR_DESTROY) {
            unsafe { destroy((&mut Handle::new(error) as *mut Handle).cast()) };
        }
        Err(anyhow!("PJRT: {text}"))
    }

    fn destroy(&self, index: usize, handle: *mut c_void) {
        if !handle.is_null() {
            let _ = self.call(index, &mut Handle::new(handle));
        }
    }

    /// Waits for an event and frees it.
    fn wait(&self, event: *mut c_void) -> Result<()> {
        if event.is_null() {
            return Ok(());
        }
        let result = self.call(EVENT_AWAIT, &mut Handle::new(event));
        self.destroy(EVENT_DESTROY, event);
        result
    }
}

/// The plugin's path: the engine's own variable, libtpu's variable, then the `libtpu` Python package that JAX and
/// PyTorch/XLA install on TPU VMs.
pub fn plugin_path() -> Option<PathBuf> {
    for variable in ["CASCADE_PJRT_PLUGIN", "TPU_LIBRARY_PATH"] {
        if let Some(path) = std::env::var_os(variable).map(PathBuf::from).filter(|path| path.is_file()) {
            return Some(path);
        }
    }
    let script = "import libtpu, os; print(os.path.join(os.path.dirname(libtpu.__file__), 'libtpu.so'))";
    for python in ["python3", "python"] {
        let Ok(out) = std::process::Command::new(python).args(["-c", script]).output() else { continue };
        let path = PathBuf::from(String::from_utf8_lossy(&out.stdout).trim());
        if out.status.success() && path.is_file() {
            return Some(path);
        }
    }
    ["/usr/local/lib/libtpu.so", "/usr/lib/libtpu.so", "/lib/libtpu.so"]
        .into_iter()
        .map(PathBuf::from)
        .find(|path| path.is_file())
}

/// A PJRT client on the plugin with the first device it can address.
struct Client {
    api: Api,
    client: *mut c_void,
    device: *mut c_void,
    platform: String,
    device_kind: String,
    device_count: usize,
}

unsafe impl Send for Client {}
unsafe impl Sync for Client {}

impl Drop for Client {
    fn drop(&mut self) {
        self.api.destroy(CLIENT_DESTROY, self.client);
    }
}

impl Client {
    fn open(path: &std::path::Path) -> Result<Self> {
        let api = Api::load(path)?;
        let mut create = ClientCreate {
            struct_size: size_of::<ClientCreate>(),
            extension_start: null_mut(),
            create_options: std::ptr::null(),
            num_options: 0,
            kv_get_callback: null_mut(),
            kv_get_user_arg: null_mut(),
            kv_put_callback: null_mut(),
            kv_put_user_arg: null_mut(),
            client: null_mut(),
            kv_try_get_callback: null_mut(),
            kv_try_get_user_arg: null_mut(),
        };
        api.call(CLIENT_CREATE, &mut create)
            .context("creating a PJRT client (is a TPU attached, and free of other processes?)")?;
        let client = create.client;
        let mut name = Named::new(client);
        let platform = match api.call(CLIENT_PLATFORM_NAME, &mut name) {
            Ok(()) => unsafe {
                String::from_utf8_lossy(std::slice::from_raw_parts(name.text, name.text_size)).into_owned()
            },
            Err(_) => "unknown".into(),
        };
        let mut devices = Devices {
            struct_size: size_of::<Devices>(),
            extension_start: null_mut(),
            client,
            devices: std::ptr::null(),
            count: 0,
        };
        let listed = api.call(CLIENT_ADDRESSABLE_DEVICES, &mut devices);
        if listed.is_err() || devices.count == 0 {
            api.destroy(CLIENT_DESTROY, client);
            listed?;
            bail!("the PJRT client has no addressable devices");
        }
        // SAFETY: the plugin returned `count` device pointers owned by the client.
        let device = unsafe { *devices.devices };
        let mut description = GetDescription {
            struct_size: size_of::<GetDescription>(),
            extension_start: null_mut(),
            device,
            description: null_mut(),
        };
        let device_kind = api
            .call(DEVICE_GET_DESCRIPTION, &mut description)
            .and_then(|()| {
                let mut kind = Named::new(description.description);
                api.call(DEVICE_DESCRIPTION_KIND, &mut kind)?;
                Ok(unsafe {
                    String::from_utf8_lossy(std::slice::from_raw_parts(kind.text, kind.text_size)).into_owned()
                })
            })
            .unwrap_or_else(|_| "unknown".into());
        Ok(Self { api, client, device, platform, device_kind, device_count: devices.count })
    }

    fn compile(&self, code: &str) -> Result<*mut c_void> {
        let program = Program {
            struct_size: size_of::<Program>(),
            extension_start: null_mut(),
            code: code.as_ptr(),
            code_size: code.len(),
            format: b"mlir".as_ptr(),
            format_size: 4,
        };
        let mut compile = Compile {
            struct_size: size_of::<Compile>(),
            extension_start: null_mut(),
            client: self.client,
            program: &program,
            compile_options: COMPILE_OPTIONS.as_ptr(),
            compile_options_size: COMPILE_OPTIONS.len(),
            executable: null_mut(),
        };
        self.api.call(CLIENT_COMPILE, &mut compile)?;
        Ok(compile.executable)
    }

    /// Copies a host array to the device; the plugin copies during the call, so `data` may go right after.
    fn upload(&self, data: *const c_void, kind: i32, dims: &[i64]) -> Result<Buffer<'_>> {
        let mut args = FromHost {
            struct_size: size_of::<FromHost>(),
            extension_start: null_mut(),
            client: self.client,
            data,
            kind,
            dims: dims.as_ptr(),
            num_dims: dims.len(),
            byte_strides: std::ptr::null(),
            num_byte_strides: 0,
            semantics: IMMUTABLE_ONLY_DURING_CALL,
            device: self.device,
            memory: null_mut(),
            device_layout: null_mut(),
            done_with_host_buffer: null_mut(),
            buffer: null_mut(),
        };
        self.api.call(CLIENT_BUFFER_FROM_HOST, &mut args)?;
        let buffer = Buffer { client: self, buffer: args.buffer };
        self.api.wait(args.done_with_host_buffer)?;
        Ok(buffer)
    }

    fn execute(&self, executable: *mut c_void, arguments: &[*mut c_void]) -> Result<Buffer<'_>> {
        let mut options = ExecuteOptions { struct_size: size_of::<ExecuteOptions>(), rest: [0; 19] };
        let argument_list = arguments.as_ptr();
        let mut output: *mut c_void = null_mut();
        let mut output_list: *mut *mut c_void = &mut output;
        let mut done: *mut c_void = null_mut();
        let mut args = Execute {
            struct_size: size_of::<Execute>(),
            extension_start: null_mut(),
            executable,
            options: &mut options,
            argument_lists: &argument_list,
            num_devices: 1,
            num_args: arguments.len(),
            output_lists: &mut output_list,
            device_complete_events: &mut done,
            execute_device: null_mut(),
        };
        self.api.call(EXECUTABLE_EXECUTE, &mut args)?;
        let buffer = Buffer { client: self, buffer: output };
        self.api.wait(done)?;
        Ok(buffer)
    }
}

/// A device buffer, freed with its owner.
struct Buffer<'a> {
    client: &'a Client,
    buffer: *mut c_void,
}

impl Buffer<'_> {
    fn read(&self, out: &mut [f32]) -> Result<()> {
        let mut args = ToHost {
            struct_size: size_of::<ToHost>(),
            extension_start: null_mut(),
            src: self.buffer,
            host_layout: null_mut(),
            dst: out.as_mut_ptr().cast(),
            dst_size: std::mem::size_of_val(out),
            event: null_mut(),
        };
        self.client.api.call(BUFFER_TO_HOST, &mut args)?;
        self.client.api.wait(args.event)
    }

    /// Hands the buffer to a cache that frees it when the client goes.
    fn keep(self) -> *mut c_void {
        let buffer = self.buffer;
        std::mem::forget(self);
        buffer
    }
}

impl Drop for Buffer<'_> {
    fn drop(&mut self) {
        self.client.api.destroy(BUFFER_DESTROY, self.buffer);
    }
}

/// The StableHLO program for `out[batch][rows] = x[batch][columns] · w[rows][columns]`, bfloat16 operands and f32
/// accumulation, which is what the TPU matrix units run at full rate.
pub fn matmul_program(rows: usize, columns: usize, batch: usize) -> String {
    let (w, x, xb, y) = (
        format!("tensor<{rows}x{columns}xbf16>"),
        format!("tensor<{batch}x{columns}xf32>"),
        format!("tensor<{batch}x{columns}xbf16>"),
        format!("tensor<{batch}x{rows}xf32>"),
    );
    format!(
        "module @cascade_matmul {{\n  func.func public @main(%w: {w}, %x: {x}) -> {y} {{\n    %xb = stablehlo.convert %x : ({x}) -> {xb}\n    \
         %y = stablehlo.dot_general %xb, %w, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : ({xb}, {w}) -> {y}\n    \
         return %y : {y}\n  }}\n}}\n"
    )
}

fn bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    if value.is_nan() {
        return 0x7FC0;
    }
    // Round to nearest, ties to even, as the hardware's own conversion does.
    ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) as u16
}

enum Slot {
    /// The matrix's bfloat16 copy in TPU memory.
    Ready(*mut c_void),
    /// Did not fit the budget, failed, or disagreed with the CPU: the CPU keeps it.
    Refused,
}

#[derive(Default)]
struct Cache {
    weights: HashMap<usize, Slot>,
    programs: HashMap<(usize, usize, usize), Option<*mut c_void>>,
    bytes: u64,
    runs: u64,
}

unsafe impl Send for Cache {}

struct Tpu {
    client: Client,
    cache: Mutex<Cache>,
}

pub fn requested() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("CASCADE_TPU")
            .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "auto" | "true"))
    })
}

fn budget() -> u64 {
    std::env::var("CASCADE_TPU_BUDGET").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(DEFAULT_BUDGET)
}

fn tpu() -> Option<&'static Tpu> {
    static TPU: OnceLock<Option<Tpu>> = OnceLock::new();
    TPU.get_or_init(|| {
        if !requested() {
            return None;
        }
        match plugin_path()
            .context("no PJRT plugin found (set CASCADE_PJRT_PLUGIN or install libtpu)")
            .and_then(|path| Client::open(&path))
        {
            Ok(client) => {
                eprintln!(
                    "TPU: {} {} ({} devices), batched projections run there",
                    client.platform, client.device_kind, client.device_count
                );
                Some(Tpu { client, cache: Mutex::new(Cache::default()) })
            }
            Err(error) => {
                eprintln!("TPU requested but not used: {error:#}");
                None
            }
        }
    })
    .as_ref()
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct TpuStats {
    pub platform: Option<String>,
    pub device: Option<String>,
    pub devices: usize,
    pub matrices: usize,
    pub refused: usize,
    pub weight_bytes: u64,
    pub runs: u64,
}

pub fn stats() -> TpuStats {
    let Some(tpu) = (if requested() { tpu() } else { None }) else { return TpuStats::default() };
    let cache = tpu.cache.lock().unwrap_or_else(|e| e.into_inner());
    TpuStats {
        platform: Some(tpu.client.platform.clone()),
        device: Some(tpu.client.device_kind.clone()),
        devices: tpu.client.device_count,
        matrices: cache.weights.values().filter(|s| matches!(s, Slot::Ready(_))).count(),
        refused: cache.weights.values().filter(|s| matches!(s, Slot::Refused)).count(),
        weight_bytes: cache.bytes,
        runs: cache.runs,
    }
}

/// Dequantizes a weight matrix to bfloat16 a few hundred rows at a time and copies it to the device.
fn upload_weight(client: &Client, weight: &Tensor<'_>) -> Result<*mut c_void> {
    let (rows, columns) = (weight.rows(), weight.row_length());
    let stride = weight.row_bytes()?;
    let mut host = vec![0u16; rows * columns];
    let mut row = vec![0f32; columns * 256];
    for (index, target) in host.chunks_mut(columns * 256).enumerate() {
        let count = target.len() / columns;
        let first = index * 256;
        quant::dequantize(
            weight.kind,
            &weight.bytes[first * stride..(first + count) * stride],
            &mut row[..count * columns],
        )?;
        for (dst, src) in target.iter_mut().zip(&row) {
            *dst = bf16(*src);
        }
    }
    Ok(client.upload(host.as_ptr().cast(), TYPE_BF16, &[rows as i64, columns as i64])?.keep())
}

fn run(
    client: &Client,
    program: *mut c_void,
    weight: *mut c_void,
    input: &[f32],
    batch: usize,
    columns: usize,
    out: &mut [f32],
) -> Result<()> {
    let activations = client.upload(input.as_ptr().cast(), TYPE_F32, &[batch as i64, columns as i64])?;
    client.execute(program, &[weight, activations.buffer])?.read(out)
}

fn probe(columns: usize) -> Vec<f32> {
    let mut state = 0x9E37_79B9u32;
    (0..columns)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state as f32 / u32::MAX as f32) * 2.0 - 1.0
        })
        .collect()
}

/// Compares one TPU run against the CPU kernels on a deterministic pseudo-random input.
fn agrees(
    client: &Client,
    program: *mut c_void,
    buffer: *mut c_void,
    weight: &Tensor<'_>,
    batch: usize,
) -> Result<bool> {
    let (rows, columns) = (weight.rows(), weight.row_length());
    let values = probe(columns);
    let mut input = vec![0f32; batch * columns];
    input[..columns].copy_from_slice(&values);
    let mut output = vec![0f32; batch * rows];
    run(client, program, buffer, &input, batch, columns, &mut output)?;
    let mut activation = quant::Activation::new();
    activation.fill(&values);
    let stride = weight.row_bytes()?;
    let (mut diff, mut base) = (0f64, 0f64);
    #[allow(clippy::needless_range_loop)]
    for r in 0..rows {
        let cpu = quant::dot_quantized(weight.kind, &weight.bytes[r * stride..(r + 1) * stride], &activation)? as f64;
        let tpu = output[r] as f64;
        diff += (cpu - tpu) * (cpu - tpu);
        base += cpu * cpu;
    }
    // bfloat16 activations carry 8 bits of mantissa; the error budget matches the NPU path's half precision.
    Ok(diff <= 1e-3 * base.max(f64::MIN_POSITIVE))
}

/// Runs `out[token][row] = weight[row] · activation[token]` on the TPU when the TPU path is on, the matrix is (or
/// can be) kept there, and there are enough tokens to pay for the round trip. Returns `Ok(false)` when the CPU
/// should do the work instead.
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
    let Some(tpu) = tpu() else { return Ok(false) };
    let client = &tpu.client;
    let (rows, columns) = (weight.rows(), weight.row_length());
    let mut cache = tpu.cache.lock().unwrap_or_else(|e| e.into_inner());
    let shape = (rows, columns, batch);
    cache.programs.entry(shape).or_insert_with(|| {
        let compiled = client.compile(&matmul_program(rows, columns, batch));
        if let Err(error) = &compiled {
            eprintln!("TPU: compiling {rows}x{columns} for {batch} tokens failed: {error:#}");
        }
        compiled.ok()
    });
    let Some(Some(program)) = cache.programs.get(&shape).copied() else { return Ok(false) };
    let key = weight.bytes.as_ptr() as usize;
    if !cache.weights.contains_key(&key) {
        let cost = (rows * columns * 2) as u64;
        let slot = if cache.bytes + cost > budget() {
            Slot::Refused
        } else {
            match upload_weight(client, weight) {
                Ok(buffer) if agrees(client, program, buffer, weight, batch).unwrap_or(false) => {
                    cache.bytes += cost;
                    Slot::Ready(buffer)
                }
                Ok(buffer) => {
                    client.api.destroy(BUFFER_DESTROY, buffer);
                    Slot::Refused
                }
                Err(_) => Slot::Refused,
            }
        };
        cache.weights.insert(key, slot);
    }
    let Some(Slot::Ready(buffer)) = cache.weights.get(&key) else { return Ok(false) };
    let buffer = *buffer;
    let mut input = vec![0f32; batch * columns];
    for (target, activation) in input.chunks_mut(columns).zip(activations) {
        target.copy_from_slice(activation.values());
    }
    let mut output = vec![0f32; batch * rows];
    if run(client, program, buffer, &input, batch, columns, &mut output).is_err() {
        return Ok(false);
    }
    cache.runs += 1;
    ensure!(out.len() == tokens * rows, "TPU projection output has the wrong size");
    out.copy_from_slice(&output[..tokens * rows]);
    Ok(true)
}

impl Drop for Tpu {
    fn drop(&mut self) {
        let cache = self.cache.get_mut().unwrap_or_else(|e| e.into_inner());
        for slot in cache.weights.values() {
            if let Slot::Ready(buffer) = slot {
                self.client.api.destroy(BUFFER_DESTROY, *buffer);
            }
        }
        for program in cache.programs.values().flatten() {
            self.client.api.destroy(EXECUTABLE_DESTROY, *program);
        }
    }
}

/// Loads the plugin and opens a client, for `cascade engine tpu`; fails with the plugin's own reason.
pub fn describe() -> Result<String> {
    let path = plugin_path()
        .context("no PJRT plugin found: install libtpu (pip install libtpu) or set CASCADE_PJRT_PLUGIN")?;
    let client = Client::open(&path).with_context(|| format!("{} found", path.display()))?;
    let (major, minor) = client.api.version;
    Ok(format!(
        "{} (PJRT API {major}.{minor})\nplatform {}, {} addressable devices, first: {}\nrun with CASCADE_TPU=1 to put batched projections there",
        path.display(),
        client.platform,
        client.device_count,
        client.device_kind
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The sizes `gcc` reports for the same structures in pjrt_c_api.h (API 0.117).
    #[test]
    fn layouts_match_the_header() {
        assert_eq!(size_of::<Handle>(), 24);
        assert_eq!(size_of::<Named>(), 40);
        assert_eq!(size_of::<Initialize>(), 16);
        assert_eq!(size_of::<ClientCreate>(), 88);
        assert_eq!(size_of::<Devices>(), 40);
        assert_eq!(size_of::<GetDescription>(), 32);
        assert_eq!(size_of::<Program>(), 48);
        assert_eq!(size_of::<Compile>(), 56);
        assert_eq!(size_of::<FromHost>(), 120);
        assert_eq!(size_of::<ExecuteOptions>(), 160);
        assert_eq!(size_of::<Execute>(), 80);
        assert_eq!(size_of::<ToHost>(), 56);
    }

    #[test]
    fn bfloat16_rounds_to_nearest_even() {
        assert_eq!(bf16(1.0), 0x3F80);
        assert_eq!(bf16(-2.5), 0xC020);
        // tie, even stays
        assert_eq!(bf16(f32::from_bits(0x3F80_8000)), 0x3F80);
        // tie, odd rounds up
        assert_eq!(bf16(f32::from_bits(0x3F81_8000)), 0x3F82);
        assert_eq!(bf16(f32::from_bits(0x3F80_8001)), 0x3F81);
    }

    #[test]
    fn program_names_its_shapes() {
        let text = matmul_program(32, 64, 8);
        assert!(text.contains("%w: tensor<32x64xbf16>, %x: tensor<8x64xf32>) -> tensor<8x32xf32>"));
        assert!(text.contains("contracting_dims = [1] x [1]"));
    }

    /// With a real plugin (CASCADE_PJRT_PLUGIN=/path/to/libtpu.so), the table loads and a client either opens or
    /// fails with the plugin's own message; without a TPU it is the second.
    #[test]
    fn plugin_loads_when_present() {
        let Some(path) = std::env::var_os("CASCADE_PJRT_PLUGIN").map(PathBuf::from) else { return };
        let api = Api::load(&path).expect("plugin loads and initializes");
        assert_eq!(api.version.0, 0);
        assert!(api.version.1 > 30, "PJRT API {}.{}", api.version.0, api.version.1);
        drop(api);
        match Client::open(&path) {
            Ok(client) => assert!(client.device_count > 0),
            Err(error) => {
                let text = format!("{error:#}");
                eprintln!("{text}");
                assert!(text.contains("PJRT:"), "{text}");
            }
        }
    }
}
