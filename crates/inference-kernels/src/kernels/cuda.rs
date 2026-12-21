//! The Rust side of the CUDA and ROCm kernels: devices, buffers, streams, and safe wrappers around each kernel in
//! `cascade_kernels.cu`, the compressed cache included.

use super::{KernelBackend, KernelBenchmark, KernelKind};
use anyhow::{Result, bail};
use std::ffi::CStr;
use std::os::raw::{c_char, c_int, c_void};
use std::ptr;

unsafe extern "C" {
    fn cascade_cuda_device_count(out: *mut c_int) -> c_int;
    fn cascade_cuda_set_device(device: c_int) -> c_int;
    fn cascade_cuda_device_info(
        device: c_int,
        name: *mut c_char,
        name_len: c_int,
        free_bytes: *mut usize,
        total_bytes: *mut usize,
        major: *mut c_int,
        minor: *mut c_int,
        sm_count: *mut c_int,
        integrated: *mut c_int,
    ) -> c_int;
    fn cascade_cuda_stream_create(out: *mut *mut c_void) -> c_int;
    fn cascade_cuda_stream_destroy(stream: *mut c_void) -> c_int;
    fn cascade_cuda_stream_sync(stream: *mut c_void) -> c_int;
    fn cascade_cuda_malloc(ptr: *mut *mut c_void, bytes: usize) -> c_int;
    fn cascade_cuda_free(ptr: *mut c_void) -> c_int;
    fn cascade_cuda_memcpy_h2d_async(stream: *mut c_void, dst: *mut c_void, src: *const c_void, bytes: usize) -> c_int;
    fn cascade_cuda_memcpy_d2h_async(stream: *mut c_void, dst: *mut c_void, src: *const c_void, bytes: usize) -> c_int;
    fn cascade_cuda_vector_add(stream: *mut c_void, a: *const f32, b: *const f32, out: *mut f32, n: usize) -> c_int;
    fn cascade_cuda_rmsnorm(
        stream: *mut c_void,
        x: *const f32,
        weight: *const f32,
        out: *mut f32,
        rows: c_int,
        cols: c_int,
        eps: f32,
    ) -> c_int;
    fn cascade_cuda_gemm_f32(
        stream: *mut c_void,
        a: *const f32,
        b: *const f32,
        c: *mut f32,
        m: c_int,
        n: c_int,
        k: c_int,
    ) -> c_int;
    fn cascade_cuda_q4_0_gemv(
        stream: *mut c_void,
        q: *const u8,
        scales: *const u16,
        x: *const f32,
        y: *mut f32,
        out_dim: c_int,
        in_dim: c_int,
    ) -> c_int;
    fn cascade_cuda_rms_norm_row(
        stream: *mut c_void,
        x: *const f32,
        weight: *const f32,
        out: *mut f32,
        n: c_int,
        eps: f32,
    ) -> c_int;
    fn cascade_cuda_rope_tables(
        stream: *mut c_void,
        data: *mut f32,
        heads: c_int,
        head_dim: c_int,
        sine: *const f32,
        cosine: *const f32,
        interleaved: c_int,
    ) -> c_int;
    fn cascade_cuda_kv_append(
        stream: *mut c_void,
        keys: *mut c_void,
        values: *mut c_void,
        k: *const f32,
        v: *const f32,
        position: c_int,
        kv_dim: c_int,
    ) -> c_int;
    fn cascade_cuda_attention(
        stream: *mut c_void,
        q: *const f32,
        keys: *const c_void,
        values: *const c_void,
        out: *mut f32,
        scores: *mut f32,
        heads: c_int,
        heads_kv: c_int,
        head_dim: c_int,
        length: c_int,
        capacity: c_int,
    ) -> c_int;
    fn cascade_cuda_add_into(stream: *mut c_void, x: *mut f32, delta: *const f32, n: c_int) -> c_int;
    fn cascade_cuda_host_alloc(ptr: *mut *mut c_void, bytes: usize) -> c_int;
    fn cascade_cuda_host_free(ptr: *mut c_void) -> c_int;
    fn cascade_cuda_silu_mul(stream: *mut c_void, gate: *mut f32, up: *const f32, n: c_int) -> c_int;
    fn cascade_cuda_reuse_activations(on: c_int);
    fn cascade_cuda_quant_gemv(
        stream: *mut c_void,
        kind: c_int,
        weights: *const c_void,
        row_stride: usize,
        x: *const f32,
        y: *mut f32,
        rows: c_int,
        in_dim: c_int,
        row_offset: usize,
        warps: c_int,
    ) -> c_int;
    fn cascade_cuda_quant_gemm(
        stream: *mut c_void,
        kind: c_int,
        weights: *const c_void,
        row_stride: usize,
        x: *const f32,
        y: *mut f32,
        rows: c_int,
        in_dim: c_int,
        tokens: c_int,
        warps: c_int,
    ) -> c_int;
    fn cascade_cuda_rms_norm_rows(
        stream: *mut c_void,
        x: *const f32,
        weight: *const f32,
        out: *mut f32,
        n: c_int,
        tokens: c_int,
        eps: f32,
    ) -> c_int;
    fn cascade_cuda_rope_rows(
        stream: *mut c_void,
        data: *mut f32,
        tokens: c_int,
        heads: c_int,
        head_dim: c_int,
        sine: *const f32,
        cosine: *const f32,
        interleaved: c_int,
    ) -> c_int;
    fn cascade_cuda_kv_append_rows(
        stream: *mut c_void,
        keys: *mut c_void,
        values: *mut c_void,
        k: *const f32,
        v: *const f32,
        position: c_int,
        kv_dim: c_int,
        tokens: c_int,
    ) -> c_int;
    fn cascade_cuda_attention_rows(
        stream: *mut c_void,
        q: *const f32,
        keys: *const c_void,
        values: *const c_void,
        out: *mut f32,
        scores: *mut f32,
        heads: c_int,
        heads_kv: c_int,
        head_dim: c_int,
        first_token: c_int,
        tokens: c_int,
        first_position: c_int,
        capacity: c_int,
    ) -> c_int;
    fn cascade_cuda_kv_append_packed(
        stream: *mut c_void,
        packed: *mut c_void,
        steps: *mut c_void,
        k: *const f32,
        v: *const f32,
        position: c_int,
        kv_dim: c_int,
        tokens: c_int,
        capacity: c_int,
        bits: c_int,
    ) -> c_int;
    fn cascade_cuda_attention_packed(
        stream: *mut c_void,
        q: *const f32,
        packed: *const c_void,
        steps: *mut c_void,
        out: *mut f32,
        scores: *mut f32,
        heads: c_int,
        heads_kv: c_int,
        head_dim: c_int,
        first_token: c_int,
        tokens: c_int,
        first_position: c_int,
        capacity: c_int,
        kv_capacity: c_int,
        bits: c_int,
    ) -> c_int;
    fn cascade_cuda_memset(dst: *mut c_void, value: c_int, bytes: usize) -> c_int;
    fn cascade_cuda_train_gemm(
        stream: *mut c_void,
        mode: c_int,
        half_b: c_int,
        a: *const f32,
        b: *const c_void,
        c: *mut f32,
        m: c_int,
        n: c_int,
        k: c_int,
        lda: c_int,
        ldb: c_int,
    ) -> c_int;
    fn cascade_cuda_bench_vector_add(n: usize, warmup: c_int, reps: c_int, milliseconds: *mut f64) -> c_int;
    fn cascade_cuda_bench_gemm(
        m: c_int,
        n: c_int,
        k: c_int,
        warmup: c_int,
        reps: c_int,
        milliseconds: *mut f64,
    ) -> c_int;
}

#[derive(Debug, Clone)]
pub struct CudaDevice {
    pub index: i32,
    pub name: String,
    pub free_bytes: u64,
    pub total_bytes: u64,
    pub major: i32,
    pub minor: i32,
    pub sm_count: i32,
    pub integrated: bool,
}

struct DeviceBuffer {
    ptr: *mut c_void,
    bytes: usize,
}
unsafe impl Send for DeviceBuffer {}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        unsafe {
            let _ = cascade_cuda_free(self.ptr);
        }
    }
}

pub struct CudaBackend {
    device: Option<CudaDevice>,
    stream: *mut c_void,
    vector_a: Option<DeviceBuffer>,
    vector_b: Option<DeviceBuffer>,
    vector_out: Option<DeviceBuffer>,
    work_a: Option<DeviceBuffer>,
    work_b: Option<DeviceBuffer>,
    work_out: Option<DeviceBuffer>,
}

unsafe impl Send for CudaBackend {}
unsafe impl Sync for CudaBackend {}

impl Default for CudaBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl CudaBackend {
    pub fn new() -> Self {
        let device = first_device().ok();
        let stream = if device.is_some() {
            let mut out = ptr::null_mut();
            let code = unsafe { cascade_cuda_stream_create(&mut out) };
            if code == 0 { out } else { ptr::null_mut() }
        } else {
            ptr::null_mut()
        };
        Self {
            device,
            stream,
            vector_a: None,
            vector_b: None,
            vector_out: None,
            work_a: None,
            work_b: None,
            work_out: None,
        }
    }

    pub fn device(&self) -> Option<&CudaDevice> {
        self.device.as_ref()
    }

    fn ensure_buffer(slot: &mut Option<DeviceBuffer>, bytes: usize) -> Result<*mut c_void> {
        if let Some(existing) = slot.as_ref()
            && existing.bytes >= bytes
        {
            return Ok(existing.ptr);
        }
        *slot = None;
        let mut ptr = ptr::null_mut();
        check(unsafe { cascade_cuda_malloc(&mut ptr, bytes) }, "cudaMalloc")?;
        *slot = Some(DeviceBuffer { ptr, bytes });
        Ok(ptr)
    }

    pub fn vector_add(&mut self, a: &[f32], b: &[f32], out: &mut [f32]) -> Result<()> {
        if a.len() != b.len() || a.len() != out.len() {
            bail!("vector sizes differ");
        }
        if a.is_empty() {
            return Ok(());
        }
        let bytes = a.len() * 4;
        let da = Self::ensure_buffer(&mut self.vector_a, bytes)?;
        let db = Self::ensure_buffer(&mut self.vector_b, bytes)?;
        let dz = Self::ensure_buffer(&mut self.vector_out, bytes)?;
        unsafe {
            check(cascade_cuda_memcpy_h2d_async(self.stream, da, a.as_ptr().cast(), bytes), "cudaMemcpyAsync a")?;
            check(cascade_cuda_memcpy_h2d_async(self.stream, db, b.as_ptr().cast(), bytes), "cudaMemcpyAsync b")?;
            check(cascade_cuda_vector_add(self.stream, da.cast(), db.cast(), dz.cast(), a.len()), "vector kernel")?;
            check(
                cascade_cuda_memcpy_d2h_async(self.stream, out.as_mut_ptr().cast(), dz, bytes),
                "cudaMemcpyAsync out",
            )?;
            check(cascade_cuda_stream_sync(self.stream), "cudaStreamSynchronize")
        }
    }

    pub fn rmsnorm(
        &mut self,
        x: &[f32],
        weight: &[f32],
        out: &mut [f32],
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> Result<()> {
        if rows * cols != x.len() || cols != weight.len() || out.len() != x.len() {
            bail!("rmsnorm shape mismatch");
        }
        let xb = x.len() * 4;
        let wb = weight.len() * 4;
        let dx = Self::ensure_buffer(&mut self.work_a, xb)?;
        let dw = Self::ensure_buffer(&mut self.work_b, wb)?;
        let dz = Self::ensure_buffer(&mut self.work_out, xb)?;
        unsafe {
            check(cascade_cuda_memcpy_h2d_async(self.stream, dx, x.as_ptr().cast(), xb), "cudaMemcpyAsync x")?;
            check(
                cascade_cuda_memcpy_h2d_async(self.stream, dw, weight.as_ptr().cast(), wb),
                "cudaMemcpyAsync weight",
            )?;
            check(
                cascade_cuda_rmsnorm(self.stream, dx.cast(), dw.cast(), dz.cast(), rows as c_int, cols as c_int, eps),
                "rmsnorm kernel",
            )?;
            check(cascade_cuda_memcpy_d2h_async(self.stream, out.as_mut_ptr().cast(), dz, xb), "cudaMemcpyAsync out")?;
            check(cascade_cuda_stream_sync(self.stream), "cudaStreamSynchronize")
        }
    }

    pub fn gemm_f32(&mut self, a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize) -> Result<()> {
        if a.len() != m * k || b.len() != k * n || c.len() != m * n {
            bail!("gemm shape mismatch");
        }
        let ab = a.len() * 4;
        let bb = b.len() * 4;
        let cb = c.len() * 4;
        let da = Self::ensure_buffer(&mut self.work_a, ab)?;
        let db = Self::ensure_buffer(&mut self.work_b, bb)?;
        let dc = Self::ensure_buffer(&mut self.work_out, cb)?;
        unsafe {
            check(cascade_cuda_memcpy_h2d_async(self.stream, da, a.as_ptr().cast(), ab), "cudaMemcpyAsync A")?;
            check(cascade_cuda_memcpy_h2d_async(self.stream, db, b.as_ptr().cast(), bb), "cudaMemcpyAsync B")?;
            check(
                cascade_cuda_gemm_f32(self.stream, da.cast(), db.cast(), dc.cast(), m as c_int, n as c_int, k as c_int),
                "gemm kernel",
            )?;
            check(cascade_cuda_memcpy_d2h_async(self.stream, c.as_mut_ptr().cast(), dc, cb), "cudaMemcpyAsync C")?;
            check(cascade_cuda_stream_sync(self.stream), "cudaStreamSynchronize")
        }
    }

    pub fn q4_0_gemv(
        &mut self,
        q: &[u8],
        scales: &[u16],
        x: &[f32],
        y: &mut [f32],
        out_dim: usize,
        in_dim: usize,
    ) -> Result<()> {
        if !in_dim.is_multiple_of(32)
            || q.len() != out_dim * (in_dim / 32) * 16
            || scales.len() != out_dim * (in_dim / 32)
            || x.len() != in_dim
            || y.len() != out_dim
        {
            bail!("q4_0 shape mismatch");
        }
        let qb = q.len();
        let sb = scales.len() * 2;
        let xb = x.len() * 4;
        let yb = y.len() * 4;
        let dq = Self::ensure_buffer(&mut self.work_a, qb)?;
        let ds = Self::ensure_buffer(&mut self.work_b, sb)?;
        let dx = Self::ensure_buffer(&mut self.work_out, xb)?;
        unsafe {
            check(cascade_cuda_memcpy_h2d_async(self.stream, dq, q.as_ptr().cast(), qb), "cudaMemcpyAsync q")?;
            check(
                cascade_cuda_memcpy_h2d_async(self.stream, ds, scales.as_ptr().cast(), sb),
                "cudaMemcpyAsync scales",
            )?;
            check(cascade_cuda_memcpy_h2d_async(self.stream, dx, x.as_ptr().cast(), xb), "cudaMemcpyAsync x")?;
            let dy = Self::ensure_buffer(&mut self.vector_out, yb)?;
            check(
                cascade_cuda_q4_0_gemv(
                    self.stream,
                    dq.cast(),
                    ds.cast(),
                    dx.cast(),
                    dy.cast(),
                    out_dim as c_int,
                    in_dim as c_int,
                ),
                "q4_0 gemv kernel",
            )?;
            check(cascade_cuda_memcpy_d2h_async(self.stream, y.as_mut_ptr().cast(), dy, yb), "cudaMemcpyAsync y")?;
            check(cascade_cuda_stream_sync(self.stream), "cudaStreamSynchronize")
        }
    }
}

impl Drop for CudaBackend {
    fn drop(&mut self) {
        if !self.stream.is_null() {
            unsafe {
                let _ = cascade_cuda_stream_destroy(self.stream);
            }
        }
    }
}

impl KernelBackend for CudaBackend {
    fn name(&self) -> &'static str {
        "cuda"
    }
    fn available(&self) -> bool {
        self.device.is_some() && !self.stream.is_null()
    }
    fn benchmark(&self, kind: KernelKind) -> Result<KernelBenchmark> {
        if !self.available() {
            bail!("CUDA device unavailable");
        }
        let (ms, ops, bytes) = unsafe {
            let mut ms = 0.0f64;
            match kind {
                KernelKind::VectorAdd => {
                    check(cascade_cuda_bench_vector_add(16 * 1024 * 1024, 20, 100, &mut ms), "vector benchmark")?
                }
                KernelKind::GemmF32 => {
                    check(cascade_cuda_bench_gemm(1024, 1024, 1024, 10, 30, &mut ms), "gemm benchmark")?
                }
                KernelKind::RmsNorm | KernelKind::RoPe => bail!("benchmark harness for {:?} is not enabled yet", kind),
            }
            match kind {
                KernelKind::VectorAdd => (ms, 16 * 1024 * 1024u64, 12 * 16 * 1024 * 1024u64),
                KernelKind::GemmF32 => (ms, 2 * 1024u64 * 1024 * 1024, 3 * 4 * 1024 * 1024u64),
                KernelKind::RmsNorm | KernelKind::RoPe => unreachable!(),
            }
        };
        Ok(KernelBenchmark { kind, milliseconds: ms, operations: ops, bandwidth_bytes: bytes })
    }
}

pub fn first_device() -> Result<CudaDevice> {
    device_at(0)
}

pub fn device_count() -> usize {
    let mut count = 0;
    if unsafe { cascade_cuda_device_count(&mut count) } != 0 { 0 } else { count.max(0) as usize }
}

pub fn device_at(index: usize) -> Result<CudaDevice> {
    unsafe {
        if index >= device_count() {
            bail!("no CUDA device {index}");
        }
        let mut name = vec![0 as c_char; 256];
        let mut free_bytes = 0usize;
        let mut total_bytes = 0usize;
        let mut major = 0;
        let mut minor = 0;
        let mut sm_count = 0;
        let mut integrated = 0;
        check(
            cascade_cuda_device_info(
                index as c_int,
                name.as_mut_ptr(),
                name.len() as c_int,
                &mut free_bytes,
                &mut total_bytes,
                &mut major,
                &mut minor,
                &mut sm_count,
                &mut integrated,
            ),
            "cuda device info",
        )?;
        let name = CStr::from_ptr(name.as_ptr()).to_string_lossy().into_owned();
        Ok(CudaDevice {
            index: index as i32,
            name,
            free_bytes: free_bytes as u64,
            total_bytes: total_bytes as u64,
            major,
            minor,
            sm_count,
            integrated: integrated != 0,
        })
    }
}

fn check(code: c_int, what: &str) -> Result<()> {
    if code == 0 {
        return Ok(());
    }
    anyhow::bail!("{what} failed with CUDA error code {code}")
}

pub struct Buffer {
    ptr: *mut c_void,
    bytes: usize,
}

unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}

impl Buffer {
    pub fn bytes(&self) -> usize {
        self.bytes
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        unsafe {
            let _ = cascade_cuda_free(self.ptr);
        }
    }
}

pub struct HostBuffer {
    ptr: *mut c_void,
    bytes: usize,
}

unsafe impl Send for HostBuffer {}
unsafe impl Sync for HostBuffer {}

impl Drop for HostBuffer {
    fn drop(&mut self) {
        unsafe {
            let _ = cascade_cuda_host_free(self.ptr);
        }
    }
}

impl HostBuffer {
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    pub fn write(&mut self, values: &[f32]) -> Result<usize> {
        let bytes = std::mem::size_of_val(values);
        if bytes > self.bytes {
            bail!("pinned buffer of {} bytes cannot hold {bytes} bytes", self.bytes);
        }
        unsafe { std::ptr::copy_nonoverlapping(values.as_ptr(), self.ptr as *mut f32, values.len()) };
        Ok(bytes)
    }

    pub fn read(&self, values: &mut [f32]) -> Result<usize> {
        let bytes = std::mem::size_of_val(values);
        if bytes > self.bytes {
            bail!("pinned buffer of {} bytes cannot supply {bytes} bytes", self.bytes);
        }
        unsafe { std::ptr::copy_nonoverlapping(self.ptr as *const f32, values.as_mut_ptr(), values.len()) };
        Ok(bytes)
    }
}

/// Positions the compressed cache keeps in half precision: the first ones and a window of the newest. These match
/// `CASCADE_KV_FIRST` and `CASCADE_KV_WINDOW` in `cascade_kernels.cu`.
pub const PACKED_KV_FIRST: usize = 4;
pub const PACKED_KV_WINDOW: usize = 128;

pub struct Context {
    device: CudaDevice,
    stream: *mut c_void,
}

unsafe impl Send for Context {}
unsafe impl Sync for Context {}

impl Drop for Context {
    fn drop(&mut self) {
        if !self.stream.is_null() {
            unsafe {
                let _ = cascade_cuda_stream_destroy(self.stream);
            }
        }
    }
}

impl Context {
    pub fn new() -> Result<Self> {
        Self::on(0)
    }

    /// A context on device `index`, which stays current for this thread until another context binds.
    pub fn on(index: usize) -> Result<Self> {
        let device = device_at(index)?;
        check(unsafe { cascade_cuda_set_device(index as c_int) }, "cudaSetDevice")?;
        let mut stream = ptr::null_mut();
        check(unsafe { cascade_cuda_stream_create(&mut stream) }, "cudaStreamCreate")?;
        if stream.is_null() {
            bail!("CUDA stream creation returned a null stream");
        }
        Ok(Self { device, stream })
    }

    pub fn device(&self) -> &CudaDevice {
        &self.device
    }

    /// Makes this context's device current for the calling thread, as every call on its stream needs.
    pub fn bind(&self) -> Result<()> {
        check(unsafe { cascade_cuda_set_device(self.device.index) }, "cudaSetDevice")
    }

    pub fn free_bytes(&self) -> Result<u64> {
        Ok(device_at(self.device.index as usize)?.free_bytes)
    }

    fn warps_for(&self, rows: usize) -> c_int {
        let units = self.device.sm_count.max(1) as usize;
        if rows >= units * 4 {
            4
        } else if rows >= units * 2 {
            2
        } else {
            1
        }
    }

    pub fn alloc(&self, bytes: usize) -> Result<Buffer> {
        if bytes == 0 {
            bail!("cannot allocate an empty device buffer");
        }
        let mut ptr = ptr::null_mut();
        check(unsafe { cascade_cuda_malloc(&mut ptr, bytes) }, "cudaMalloc")?;
        Ok(Buffer { ptr, bytes })
    }

    pub fn upload(&self, buffer: &Buffer, data: &[u8]) -> Result<()> {
        if data.len() > buffer.bytes {
            bail!("upload of {} bytes exceeds the {} byte device buffer", data.len(), buffer.bytes);
        }
        check(
            unsafe {
                cascade_cuda_memcpy_h2d_async(self.stream, buffer.ptr, data.as_ptr() as *const c_void, data.len())
            },
            "cudaMemcpyAsync host to device",
        )
    }

    pub fn upload_f32(&self, buffer: &Buffer, data: &[f32]) -> Result<()> {
        let bytes = std::mem::size_of_val(data);
        if bytes > buffer.bytes {
            bail!("upload of {bytes} bytes exceeds the {} byte device buffer", buffer.bytes);
        }
        check(
            unsafe { cascade_cuda_memcpy_h2d_async(self.stream, buffer.ptr, data.as_ptr() as *const c_void, bytes) },
            "cudaMemcpyAsync host to device",
        )
    }

    pub fn download_f32(&self, buffer: &Buffer, out: &mut [f32]) -> Result<()> {
        let bytes = std::mem::size_of_val(out);
        if bytes > buffer.bytes {
            bail!("download of {bytes} bytes exceeds the {} byte device buffer", buffer.bytes);
        }
        check(
            unsafe { cascade_cuda_memcpy_d2h_async(self.stream, out.as_mut_ptr() as *mut c_void, buffer.ptr, bytes) },
            "cudaMemcpyAsync device to host",
        )
    }

    /// While set, a product whose input is the one just quantized reads that int8 copy again. Set it only when
    /// nothing has written the input since.
    pub fn reuse_activations(&self, on: bool) {
        unsafe { cascade_cuda_reuse_activations(c_int::from(on)) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemv(
        &self,
        kind: u32,
        weights: &Buffer,
        row_stride: usize,
        x: &Buffer,
        y: &Buffer,
        rows: usize,
        in_dim: usize,
        row_offset: usize,
    ) -> Result<()> {
        if rows == 0 || in_dim == 0 {
            return Ok(());
        }
        if (row_offset + rows).saturating_mul(row_stride) > weights.bytes {
            bail!("gemv rows {row_offset}..{} exceed the {} byte weight buffer", row_offset + rows, weights.bytes);
        }
        check(
            unsafe {
                cascade_cuda_quant_gemv(
                    self.stream,
                    kind as c_int,
                    weights.ptr as *const c_void,
                    row_stride,
                    x.ptr as *const f32,
                    y.ptr as *mut f32,
                    rows as c_int,
                    in_dim as c_int,
                    row_offset,
                    self.warps_for(rows),
                )
            },
            "cascade_cuda_quant_gemv",
        )
    }

    pub fn alloc_host(&self, bytes: usize) -> Result<HostBuffer> {
        if bytes == 0 {
            bail!("cannot allocate an empty pinned buffer");
        }
        let mut ptr = ptr::null_mut();
        check(unsafe { cascade_cuda_host_alloc(&mut ptr, bytes) }, "cudaHostAlloc")?;
        Ok(HostBuffer { ptr, bytes })
    }

    pub fn upload_pinned(&self, buffer: &Buffer, host: &HostBuffer, bytes: usize) -> Result<()> {
        if bytes > buffer.bytes || bytes > host.bytes {
            bail!("pinned upload of {bytes} bytes exceeds a buffer");
        }
        check(
            unsafe { cascade_cuda_memcpy_h2d_async(self.stream, buffer.ptr, host.ptr as *const c_void, bytes) },
            "cudaMemcpyAsync pinned host to device",
        )
    }

    pub fn download_pinned(&self, host: &mut HostBuffer, buffer: &Buffer, bytes: usize) -> Result<()> {
        if bytes > buffer.bytes || bytes > host.bytes {
            bail!("pinned download of {bytes} bytes exceeds a buffer");
        }
        check(
            unsafe { cascade_cuda_memcpy_d2h_async(self.stream, host.ptr, buffer.ptr as *const c_void, bytes) },
            "cudaMemcpyAsync device to pinned host",
        )
    }

    pub fn silu_mul(&self, gate: &Buffer, up: &Buffer, count: usize) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let bytes = count * std::mem::size_of::<f32>();
        if bytes > gate.bytes || bytes > up.bytes {
            bail!("silu-mul of {count} values exceeds the device buffers");
        }
        check(
            unsafe { cascade_cuda_silu_mul(self.stream, gate.ptr as *mut f32, up.ptr as *const f32, count as c_int) },
            "cascade_cuda_silu_mul",
        )
    }

    pub fn rms_norm(&self, x: &Buffer, weight: &Buffer, out: &Buffer, count: usize, epsilon: f32) -> Result<()> {
        let bytes = std::mem::size_of::<f32>() * count;
        if bytes > x.bytes || bytes > weight.bytes || bytes > out.bytes {
            bail!("rms norm of {count} values exceeds a device buffer");
        }
        check(
            unsafe {
                cascade_cuda_rms_norm_row(
                    self.stream,
                    x.ptr as *const f32,
                    weight.ptr as *const f32,
                    out.ptr as *mut f32,
                    count as c_int,
                    epsilon,
                )
            },
            "cascade_cuda_rms_norm_row",
        )
    }

    pub fn rope(
        &self,
        data: &Buffer,
        heads: usize,
        head_dim: usize,
        sine: &Buffer,
        cosine: &Buffer,
        interleaved: bool,
    ) -> Result<()> {
        if heads * head_dim * std::mem::size_of::<f32>() > data.bytes {
            bail!("rope shape exceeds the device buffer");
        }
        check(
            unsafe {
                cascade_cuda_rope_tables(
                    self.stream,
                    data.ptr as *mut f32,
                    heads as c_int,
                    head_dim as c_int,
                    sine.ptr as *const f32,
                    cosine.ptr as *const f32,
                    if interleaved { 1 } else { 0 },
                )
            },
            "cascade_cuda_rope_tables",
        )
    }

    pub fn kv_append(
        &self,
        keys: &Buffer,
        values: &Buffer,
        k: &Buffer,
        v: &Buffer,
        position: usize,
        kv_dim: usize,
    ) -> Result<()> {
        let needed = (position + 1) * kv_dim * std::mem::size_of::<u16>();
        if needed > keys.bytes || needed > values.bytes {
            bail!("kv cache slot {position} exceeds the device buffer");
        }
        check(
            unsafe {
                cascade_cuda_kv_append(
                    self.stream,
                    keys.ptr,
                    values.ptr,
                    k.ptr as *const f32,
                    v.ptr as *const f32,
                    position as c_int,
                    kv_dim as c_int,
                )
            },
            "cascade_cuda_kv_append",
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attention(
        &self,
        q: &Buffer,
        keys: &Buffer,
        values: &Buffer,
        out: &Buffer,
        scores: &Buffer,
        heads: usize,
        heads_kv: usize,
        head_dim: usize,
        length: usize,
        capacity: usize,
    ) -> Result<()> {
        if heads * capacity * std::mem::size_of::<f32>() > scores.bytes {
            bail!("attention score buffer is too small");
        }
        check(
            unsafe {
                cascade_cuda_attention(
                    self.stream,
                    q.ptr as *const f32,
                    keys.ptr as *const c_void,
                    values.ptr as *const c_void,
                    out.ptr as *mut f32,
                    scores.ptr as *mut f32,
                    heads as c_int,
                    heads_kv as c_int,
                    head_dim as c_int,
                    length as c_int,
                    capacity as c_int,
                )
            },
            "cascade_cuda_attention",
        )
    }

    pub fn add_into(&self, x: &Buffer, delta: &Buffer, count: usize) -> Result<()> {
        let bytes = count * std::mem::size_of::<f32>();
        if bytes > x.bytes || bytes > delta.bytes {
            bail!("residual add of {count} values exceeds a device buffer");
        }
        check(
            unsafe { cascade_cuda_add_into(self.stream, x.ptr as *mut f32, delta.ptr as *const f32, count as c_int) },
            "cascade_cuda_add_into",
        )
    }

    pub const MAX_BATCH: usize = 64;

    #[allow(clippy::too_many_arguments)]
    pub fn gemm(
        &self,
        kind: u32,
        weights: &Buffer,
        row_stride: usize,
        x: &Buffer,
        y: &Buffer,
        rows: usize,
        in_dim: usize,
        tokens: usize,
    ) -> Result<()> {
        if rows == 0 || in_dim == 0 || tokens == 0 {
            return Ok(());
        }
        if rows.saturating_mul(row_stride) > weights.bytes {
            bail!("gemm rows exceed the {} byte weight buffer", weights.bytes);
        }
        let float = std::mem::size_of::<f32>();
        if tokens.saturating_mul(in_dim).saturating_mul(float) > x.bytes
            || tokens.saturating_mul(rows).saturating_mul(float) > y.bytes
        {
            bail!("gemm of {tokens} tokens exceeds a device buffer");
        }
        check(
            unsafe {
                cascade_cuda_quant_gemm(
                    self.stream,
                    kind as c_int,
                    weights.ptr as *const c_void,
                    row_stride,
                    x.ptr as *const f32,
                    y.ptr as *mut f32,
                    rows as c_int,
                    in_dim as c_int,
                    tokens as c_int,
                    self.warps_for(rows),
                )
            },
            "cascade_cuda_quant_gemm",
        )
    }

    pub fn rms_norm_rows(
        &self,
        x: &Buffer,
        weight: &Buffer,
        out: &Buffer,
        count: usize,
        tokens: usize,
        epsilon: f32,
    ) -> Result<()> {
        let bytes = std::mem::size_of::<f32>() * count * tokens;
        if bytes > x.bytes || bytes > out.bytes || count * std::mem::size_of::<f32>() > weight.bytes {
            bail!("batched rms norm exceeds a device buffer");
        }
        check(
            unsafe {
                cascade_cuda_rms_norm_rows(
                    self.stream,
                    x.ptr as *const f32,
                    weight.ptr as *const f32,
                    out.ptr as *mut f32,
                    count as c_int,
                    tokens as c_int,
                    epsilon,
                )
            },
            "cascade_cuda_rms_norm_rows",
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rope_rows(
        &self,
        data: &Buffer,
        tokens: usize,
        heads: usize,
        head_dim: usize,
        sine: &Buffer,
        cosine: &Buffer,
        interleaved: bool,
    ) -> Result<()> {
        let float = std::mem::size_of::<f32>();
        if tokens * heads * head_dim * float > data.bytes
            || tokens * (head_dim / 2) * float > sine.bytes.min(cosine.bytes)
        {
            bail!("batched rope exceeds a device buffer");
        }
        check(
            unsafe {
                cascade_cuda_rope_rows(
                    self.stream,
                    data.ptr as *mut f32,
                    tokens as c_int,
                    heads as c_int,
                    head_dim as c_int,
                    sine.ptr as *const f32,
                    cosine.ptr as *const f32,
                    if interleaved { 1 } else { 0 },
                )
            },
            "cascade_cuda_rope_rows",
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn kv_append_rows(
        &self,
        keys: &Buffer,
        values: &Buffer,
        k: &Buffer,
        v: &Buffer,
        position: usize,
        kv_dim: usize,
        tokens: usize,
    ) -> Result<()> {
        let needed = (position + tokens) * kv_dim * std::mem::size_of::<u16>();
        let source = tokens * kv_dim * std::mem::size_of::<f32>();
        if needed > keys.bytes || needed > values.bytes || source > k.bytes || source > v.bytes {
            bail!("batched kv append exceeds a device buffer");
        }
        check(
            unsafe {
                cascade_cuda_kv_append_rows(
                    self.stream,
                    keys.ptr,
                    values.ptr,
                    k.ptr as *const f32,
                    v.ptr as *const f32,
                    position as c_int,
                    kv_dim as c_int,
                    tokens as c_int,
                )
            },
            "cascade_cuda_kv_append_rows",
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attention_rows(
        &self,
        q: &Buffer,
        keys: &Buffer,
        values: &Buffer,
        out: &Buffer,
        scores: &Buffer,
        heads: usize,
        heads_kv: usize,
        head_dim: usize,
        first_token: usize,
        tokens: usize,
        first_position: usize,
        capacity: usize,
    ) -> Result<()> {
        let float = std::mem::size_of::<f32>();
        if tokens * heads * capacity * float > scores.bytes {
            bail!("batched attention score buffer is too small");
        }
        if (first_token + tokens) * heads * head_dim * float > q.bytes.min(out.bytes) {
            bail!("batched attention exceeds a device buffer");
        }
        if first_position + first_token + tokens > capacity {
            bail!("batched attention runs past the context capacity");
        }
        check(
            unsafe {
                cascade_cuda_attention_rows(
                    self.stream,
                    q.ptr as *const f32,
                    keys.ptr as *const c_void,
                    values.ptr as *const c_void,
                    out.ptr as *mut f32,
                    scores.ptr as *mut f32,
                    heads as c_int,
                    heads_kv as c_int,
                    head_dim as c_int,
                    first_token as c_int,
                    tokens as c_int,
                    first_position as c_int,
                    capacity as c_int,
                )
            },
            "cascade_cuda_attention_rows",
        )
    }

    /// Bytes of the two buffers a layer's compressed cache needs: the packed steps, then the group scales with the
    /// window tags and the half-precision window. Layout and kernels are in `cascade_kernels.cu`.
    pub fn packed_kv_bytes(capacity: usize, kv_dim: usize, bits: usize) -> (usize, usize) {
        let groups = kv_dim / 32;
        let packed = 2 * capacity * groups * bits * 4;
        let steps =
            (2 * capacity * groups + PACKED_KV_WINDOW) * 4 + 2 * (PACKED_KV_FIRST + PACKED_KV_WINDOW) * kv_dim * 2;
        (packed, steps)
    }

    /// Fills a buffer with zero bytes. The compressed cache needs this once, so no stale tag names a window slot.
    pub fn zero(&self, buffer: &Buffer) -> Result<()> {
        check(unsafe { cascade_cuda_memset(buffer.ptr, 0, buffer.bytes) }, "cudaMemset")
    }

    /// Packs `tokens` keys and values, starting at `position`, into a compressed cache of 4 or 8 bits.
    #[allow(clippy::too_many_arguments)]
    pub fn kv_append_packed(
        &self,
        packed: &Buffer,
        steps: &Buffer,
        k: &Buffer,
        v: &Buffer,
        position: usize,
        kv_dim: usize,
        tokens: usize,
        capacity: usize,
        bits: usize,
    ) -> Result<()> {
        let (packed_bytes, steps_bytes) = Self::packed_kv_bytes(capacity, kv_dim, bits);
        let source = tokens * kv_dim * std::mem::size_of::<f32>();
        if packed_bytes > packed.bytes || steps_bytes > steps.bytes || source > k.bytes || source > v.bytes {
            bail!("compressed kv append exceeds a device buffer");
        }
        if position + tokens > capacity {
            bail!("kv cache slot {} exceeds the context capacity", position + tokens - 1);
        }
        check(
            unsafe {
                cascade_cuda_kv_append_packed(
                    self.stream,
                    packed.ptr,
                    steps.ptr,
                    k.ptr as *const f32,
                    v.ptr as *const f32,
                    position as c_int,
                    kv_dim as c_int,
                    tokens as c_int,
                    capacity as c_int,
                    bits as c_int,
                )
            },
            "cascade_cuda_kv_append_packed",
        )
    }

    /// Attention over a compressed cache for `tokens` query rows starting at row `first_token`; row `t` sees the
    /// positions up to `first_position + t`. One token is `first_token` 0, `tokens` 1 and its own position.
    /// `capacity` is the score buffer's stride per head and `kv_capacity` the capacity the cache was laid out for.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_packed(
        &self,
        q: &Buffer,
        packed: &Buffer,
        steps: &Buffer,
        out: &Buffer,
        scores: &Buffer,
        heads: usize,
        heads_kv: usize,
        head_dim: usize,
        first_token: usize,
        tokens: usize,
        first_position: usize,
        capacity: usize,
        kv_capacity: usize,
        bits: usize,
    ) -> Result<()> {
        let float = std::mem::size_of::<f32>();
        if tokens * heads * capacity * float > scores.bytes {
            bail!("attention score buffer is too small");
        }
        if (first_token + tokens) * heads * head_dim * float > q.bytes.min(out.bytes) {
            bail!("attention exceeds a device buffer");
        }
        if first_position + first_token + tokens > capacity.min(kv_capacity) {
            bail!("attention runs past the context capacity");
        }
        let (packed_bytes, steps_bytes) = Self::packed_kv_bytes(kv_capacity, heads_kv * head_dim, bits);
        if packed_bytes > packed.bytes || steps_bytes > steps.bytes {
            bail!("the compressed cache is smaller than its layout");
        }
        check(
            unsafe {
                cascade_cuda_attention_packed(
                    self.stream,
                    q.ptr as *const f32,
                    packed.ptr as *const c_void,
                    steps.ptr,
                    out.ptr as *mut f32,
                    scores.ptr as *mut f32,
                    heads as c_int,
                    heads_kv as c_int,
                    head_dim as c_int,
                    first_token as c_int,
                    tokens as c_int,
                    first_position as c_int,
                    capacity as c_int,
                    kv_capacity as c_int,
                    bits as c_int,
                )
            },
            "cascade_cuda_attention_packed",
        )
    }

    pub fn sync(&self) -> Result<()> {
        check(unsafe { cascade_cuda_stream_sync(self.stream) }, "cudaStreamSynchronize")
    }

    #[allow(clippy::too_many_arguments)]
    pub fn train_gemm(
        &self,
        mode: TrainGemm,
        half: bool,
        a: &Buffer,
        b: &Buffer,
        c: &Buffer,
        m: usize,
        n: usize,
        k: usize,
        lda: usize,
        ldb: usize,
    ) -> Result<()> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if m.saturating_mul(n).saturating_mul(4) > c.bytes {
            bail!("training gemm output of {m}x{n} exceeds its device buffer");
        }
        check(
            unsafe {
                cascade_cuda_train_gemm(
                    self.stream,
                    mode as c_int,
                    c_int::from(half),
                    a.ptr as *const f32,
                    b.ptr as *const c_void,
                    c.ptr as *mut f32,
                    m as c_int,
                    n as c_int,
                    k as c_int,
                    lda as c_int,
                    ldb as c_int,
                )
            },
            "cascade_cuda_train_gemm",
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrainGemm {
    Forward = 0,
    InputGrad = 1,
    WeightGrad = 2,
}
