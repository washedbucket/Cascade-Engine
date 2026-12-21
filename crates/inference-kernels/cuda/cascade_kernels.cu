#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#define cudaError_t hipError_t
#define cudaSuccess hipSuccess
#define cudaErrorInvalidValue hipErrorInvalidValue
#define cudaStream_t hipStream_t
#define cudaEvent_t hipEvent_t
#define cudaDeviceProp hipDeviceProp_t
#define cudaGetDeviceCount hipGetDeviceCount
#define cudaSetDevice hipSetDevice
#define cudaGetDevice hipGetDevice
#define cudaGetDeviceProperties hipGetDeviceProperties
#define cudaMemGetInfo hipMemGetInfo
#define cudaStreamCreate hipStreamCreate
#define cudaStreamDestroy hipStreamDestroy
#define cudaStreamSynchronize hipStreamSynchronize
#define cudaMalloc hipMalloc
#define cudaFree hipFree
#define cudaMemcpyAsync hipMemcpyAsync
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaMemset hipMemset
#define cudaGetLastError hipGetLastError
#define cudaDeviceSynchronize hipDeviceSynchronize
#define cudaEventCreate hipEventCreate
#define cudaEventRecord hipEventRecord
#define cudaEventSynchronize hipEventSynchronize
#define cudaEventElapsedTime hipEventElapsedTime
#define cudaEventDestroy hipEventDestroy
#define cudaHostAlloc hipHostMalloc
#define cudaFreeHost hipHostFree
#define cudaHostAllocDefault hipHostMallocDefault
#define cudaMallocAsync hipMallocAsync
#define cudaFreeAsync hipFreeAsync
#define CASCADE_SHFL_DOWN(value, offset) __shfl_down(value, offset, 32)
#define CASCADE_SHFL_XOR(value, mask) __shfl_xor(value, mask, 32)
#else
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#define CASCADE_SHFL_DOWN(value, offset) __shfl_down_sync(0xffffffffu, value, offset, 32)
#define CASCADE_SHFL_XOR(value, mask) __shfl_xor_sync(0xffffffffu, value, mask, 32)
#endif
#include <cstdint>
#include <cmath>
#include <cstdlib>
#include <cstring>

extern "C" int cascade_cuda_device_count(int* out) {
    if (!out) return cudaErrorInvalidValue;
    return cudaGetDeviceCount(out);
}

// Makes `device` current for this thread; every later call and allocation of the thread goes to it.
extern "C" int cascade_cuda_set_device(int device) {
    return cudaSetDevice(device);
}

extern "C" int cascade_cuda_device_info(int device, char* name, int name_len, size_t* free_bytes, size_t* total_bytes, int* major, int* minor, int* sm_count, int* integrated) {
    if (!name || name_len <= 0 || !free_bytes || !total_bytes || !major || !minor || !sm_count || !integrated) return cudaErrorInvalidValue;
    cudaDeviceProp prop{};
    auto rc = cudaGetDeviceProperties(&prop, device);
    if (rc != cudaSuccess) return rc;
    int n = 0;
    while (n + 1 < name_len && prop.name[n] != 0) {
        name[n] = prop.name[n];
        ++n;
    }
    name[n] = 0;
    *major = prop.major;
    *minor = prop.minor;
    *sm_count = prop.multiProcessorCount;
    *integrated = prop.integrated;
    // The memory query answers for the current device, so switch to `device` for it and back.
    int current = 0;
    rc = cudaGetDevice(&current);
    if (rc != cudaSuccess) return rc;
    if (current != device && (rc = cudaSetDevice(device)) != cudaSuccess) return rc;
    rc = cudaMemGetInfo(free_bytes, total_bytes);
    if (current != device) cudaSetDevice(current);
    return rc;
}

extern "C" int cascade_cuda_stream_create(void** out) {
    if (!out) return cudaErrorInvalidValue;
    cudaStream_t stream = nullptr;
    auto rc = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    *out = reinterpret_cast<void*>(stream);
    return rc;
}

extern "C" int cascade_cuda_stream_destroy(void* stream) {
    if (!stream) return cudaSuccess;
    return cudaStreamDestroy(reinterpret_cast<cudaStream_t>(stream));
}

extern "C" int cascade_cuda_stream_sync(void* stream) {
    if (!stream) return cudaDeviceSynchronize();
    return cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(stream));
}

extern "C" int cascade_cuda_malloc(void** ptr, size_t bytes) {
    return cudaMalloc(ptr, bytes);
}

extern "C" int cascade_cuda_free(void* ptr) {
    return cudaFree(ptr);
}

extern "C" int cascade_cuda_memcpy_h2d_async(void* stream, void* dst, const void* src, size_t bytes) {
    return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, reinterpret_cast<cudaStream_t>(stream));
}

extern "C" int cascade_cuda_memcpy_d2h_async(void* stream, void* dst, const void* src, size_t bytes) {
    return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, reinterpret_cast<cudaStream_t>(stream));
}

extern "C" int cascade_cuda_memset(void* dst, int value, size_t bytes) {
    return cudaMemset(dst, value, bytes);
}

__global__ void vector_add_kernel(const float* a, const float* b, float* out, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

extern "C" int cascade_cuda_vector_add(void* stream, const float* a, const float* b, float* out, size_t n) {
    if (!a || !b || !out) return cudaErrorInvalidValue;
    const int block = 256;
    const int grid = static_cast<int>((n + block - 1) / block);
    vector_add_kernel<<<grid, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(a, b, out, n);
    return cudaGetLastError();
}

__global__ void rmsnorm_kernel(const float* in, const float* w, float* out, int rows, int cols, float eps) {
    int row = blockIdx.x;
    if (row >= rows) return;
    __shared__ float partial[256];
    float sum = 0.0f;
    for (int col = threadIdx.x; col < cols; col += blockDim.x) {
        float v = in[row * cols + col];
        sum += v * v;
    }
    partial[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) partial[threadIdx.x] += partial[threadIdx.x + stride];
        __syncthreads();
    }
    float inv = rsqrtf(partial[0] / static_cast<float>(cols) + eps);
    for (int col = threadIdx.x; col < cols; col += blockDim.x) out[row * cols + col] = in[row * cols + col] * inv * w[col];
}

extern "C" int cascade_cuda_rmsnorm(void* stream, const float* x, const float* weight, float* out, int rows, int cols, float eps) {
    if (!x || !weight || !out || rows <= 0 || cols <= 0) return cudaErrorInvalidValue;
    const int block = 256;
    rmsnorm_kernel<<<rows, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(x, weight, out, rows, cols, eps);
    return cudaGetLastError();
}

__global__ void gemm_kernel(const float* A, const float* B, float* C, int M, int N, int K) {
    __shared__ float As[16][16];
    __shared__ float Bs[16][16];
    int row = blockIdx.y * 16 + threadIdx.y;
    int col = blockIdx.x * 16 + threadIdx.x;
    float acc = 0.0f;
    for (int t = 0; t < K; t += 16) {
        int a_col = t + threadIdx.x;
        int b_row = t + threadIdx.y;
        As[threadIdx.y][threadIdx.x] = (row < M && a_col < K) ? A[row * K + a_col] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] = (b_row < K && col < N) ? B[b_row * N + col] : 0.0f;
        __syncthreads();
        for (int j = 0; j < 16; ++j) acc += As[threadIdx.y][j] * Bs[j][threadIdx.x];
        __syncthreads();
    }
    if (row < M && col < N) C[row * N + col] = acc;
}

extern "C" int cascade_cuda_gemm_f32(void* stream, const float* a, const float* b, float* c, int m, int n, int k) {
    if (!a || !b || !c || m <= 0 || n <= 0 || k <= 0) return cudaErrorInvalidValue;
    dim3 block(16, 16);
    dim3 grid((n + 15) / 16, (m + 15) / 16);
    gemm_kernel<<<grid, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(a, b, c, m, n, k);
    return cudaGetLastError();
}

__global__ void q4_0_gemv_kernel(const uint8_t* q, const half* scales, const float* x, float* y, int out_dim, int in_dim) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= out_dim) return;
    int blocks = in_dim / 32;
    float sum = 0.0f;
    for (int block = 0; block < blocks; ++block) {
        const uint8_t* qs = q + (row * blocks + block) * 16;
        float scale = __half2float(scales[row * blocks + block]);
        int base = block * 32;
        for (int j = 0; j < 16; ++j) {
            uint8_t packed = qs[j];
            int q0 = static_cast<int>(packed & 0x0f) - 8;
            int q1 = static_cast<int>(packed >> 4) - 8;
            sum += scale * static_cast<float>(q0) * x[base + j];
            sum += scale * static_cast<float>(q1) * x[base + j + 16];
        }
    }
    y[row] = sum;
}

extern "C" int cascade_cuda_q4_0_gemv(void* stream, const uint8_t* q, const half* scales, const float* x, float* y, int out_dim, int in_dim) {
    if (!q || !scales || !x || !y || out_dim <= 0 || in_dim <= 0 || (in_dim % 32) != 0) return cudaErrorInvalidValue;
    const int block = 128;
    const int grid = (out_dim + block - 1) / block;
    q4_0_gemv_kernel<<<grid, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(q, scales, x, y, out_dim, in_dim);
    return cudaGetLastError();
}

extern "C" int cascade_cuda_device_sync() {
    return cudaDeviceSynchronize();
}

extern "C" int cascade_cuda_get_last_error() {
    return cudaGetLastError();
}

static cudaError_t bench_start(cudaEvent_t* start, cudaEvent_t* end) {
    auto a = cudaEventCreate(start);
    if (a != cudaSuccess) return a;
    auto b = cudaEventCreate(end);
    if (b != cudaSuccess) {
        cudaEventDestroy(*start);
        return b;
    }
    return cudaSuccess;
}

extern "C" int cascade_cuda_bench_vector_add(size_t n, int warmup, int reps, double* milliseconds) {
    if (!milliseconds || n == 0 || warmup < 0 || reps <= 0) return cudaErrorInvalidValue;
    size_t bytes = n * sizeof(float);
    float* a = nullptr;
    float* b = nullptr;
    float* out = nullptr;
    auto rc = cudaMalloc(&a, bytes);
    if (rc != cudaSuccess) return rc;
    rc = cudaMalloc(&b, bytes);
    if (rc != cudaSuccess) { cudaFree(a); return rc; }
    rc = cudaMalloc(&out, bytes);
    if (rc != cudaSuccess) { cudaFree(a); cudaFree(b); return rc; }
    auto kernel = [&]() -> cudaError_t {
        vector_add_kernel<<<(n + 255) / 256, 256>>>(a, b, out, n);
        return cudaGetLastError();
    };
    for (int i = 0; i < warmup; ++i) { rc = kernel(); if (rc != cudaSuccess) break; }
    cudaDeviceSynchronize();
    cudaEvent_t start{}, end{};
    if (rc == cudaSuccess) rc = bench_start(&start, &end);
    if (rc == cudaSuccess) rc = cudaEventRecord(start);
    for (int i = 0; i < reps && rc == cudaSuccess; ++i) rc = kernel();
    if (rc == cudaSuccess) rc = cudaEventRecord(end);
    if (rc == cudaSuccess) rc = cudaEventSynchronize(end);
    if (rc == cudaSuccess) {
        float ms = 0.0f;
        rc = cudaEventElapsedTime(&ms, start, end);
        *milliseconds = static_cast<double>(ms) / static_cast<double>(reps);
    }
    cudaEventDestroy(start);
    cudaEventDestroy(end);
    cudaFree(a);
    cudaFree(b);
    cudaFree(out);
    return rc;
}

extern "C" int cascade_cuda_bench_gemm(int m, int n, int k, int warmup, int reps, double* milliseconds) {
    if (!milliseconds || m <= 0 || n <= 0 || k <= 0 || warmup < 0 || reps <= 0) return cudaErrorInvalidValue;
    size_t ab = static_cast<size_t>(m) * k * sizeof(float);
    size_t bb = static_cast<size_t>(k) * n * sizeof(float);
    size_t cb = static_cast<size_t>(m) * n * sizeof(float);
    float* A = nullptr;
    float* B = nullptr;
    float* C = nullptr;
    auto rc = cudaMalloc(&A, ab);
    if (rc != cudaSuccess) return rc;
    rc = cudaMalloc(&B, bb);
    if (rc != cudaSuccess) { cudaFree(A); return rc; }
    rc = cudaMalloc(&C, cb);
    if (rc != cudaSuccess) { cudaFree(A); cudaFree(B); return rc; }
    auto kernel = [&]() -> cudaError_t {
        gemm_kernel<<<dim3((n + 15) / 16, (m + 15) / 16), dim3(16, 16)>>>(A, B, C, m, n, k);
        return cudaGetLastError();
    };
    for (int i = 0; i < warmup; ++i) { rc = kernel(); if (rc != cudaSuccess) break; }
    cudaDeviceSynchronize();
    cudaEvent_t start{}, end{};
    if (rc == cudaSuccess) rc = bench_start(&start, &end);
    if (rc == cudaSuccess) rc = cudaEventRecord(start);
    for (int i = 0; i < reps && rc == cudaSuccess; ++i) rc = kernel();
    if (rc == cudaSuccess) rc = cudaEventRecord(end);
    if (rc == cudaSuccess) rc = cudaEventSynchronize(end);
    if (rc == cudaSuccess) {
        float ms = 0.0f;
        rc = cudaEventElapsedTime(&ms, start, end);
        *milliseconds = static_cast<double>(ms) / static_cast<double>(reps);
    }
    cudaEventDestroy(start);
    cudaEventDestroy(end);
    cudaFree(A);
    cudaFree(B);
    cudaFree(C);
    return rc;
}

__device__ __forceinline__ float cascade_half_at(const uint8_t* source, int offset) {
    uint16_t bits = static_cast<uint16_t>(source[offset]) | (static_cast<uint16_t>(source[offset + 1]) << 8);
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ void cascade_scale_min_k4(int index, const uint8_t* scales, uint8_t* scale, uint8_t* minimum) {
    if (index < 4) {
        *scale = scales[index] & 63;
        *minimum = scales[index + 4] & 63;
    } else {
        *scale = (scales[index + 4] & 0x0f) | ((scales[index - 4] >> 6) << 4);
        *minimum = (scales[index + 4] >> 4) | ((scales[index] >> 6) << 4);
    }
}

__device__ __forceinline__ float cascade_warp_reduce(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += CASCADE_SHFL_DOWN(value, offset);
    }
    return value;
}

#define CASCADE_MAX_BLOCK_THREADS 256

__global__ void cascade_q4k_gemv(const uint8_t* weights, size_t row_stride, const float* x, float* y, int rows, int blocks_per_row) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * static_cast<int>(blockDim.x >> 5) + warp;
    if (row >= rows) return;
    const uint8_t* base = weights + static_cast<size_t>(row) * row_stride;
    const int pair = lane >> 3;
    const int within = (lane & 7) * 4;
    float accumulator = 0.0f;
    for (int block = 0; block < blocks_per_row; ++block) {
        const uint8_t* source = base + static_cast<size_t>(block) * 144;
        const float delta = cascade_half_at(source, 0);
        const float minimum = cascade_half_at(source, 2);
        const uint8_t* scales = source + 4;
        uint8_t scale_low, min_low, scale_high, min_high;
        cascade_scale_min_k4(pair * 2, scales, &scale_low, &min_low);
        cascade_scale_min_k4(pair * 2 + 1, scales, &scale_high, &min_high);
        const uint32_t packed = *reinterpret_cast<const uint32_t*>(source + 16 + lane * 4);
        const float* values = x + static_cast<size_t>(block) * 256 + pair * 64 + within;
        const float4 first = *reinterpret_cast<const float4*>(values);
        const float4 second = *reinterpret_cast<const float4*>(values + 32);
        const float low_values[4] = { first.x, first.y, first.z, first.w };
        const float high_values[4] = { second.x, second.y, second.z, second.w };
        float low_dot = 0.0f;
        float low_sum = 0.0f;
        float high_dot = 0.0f;
        float high_sum = 0.0f;
#pragma unroll
        for (int index = 0; index < 4; ++index) {
            const uint32_t byte = (packed >> (index * 8)) & 0xffu;
            low_dot += static_cast<float>(byte & 0x0fu) * low_values[index];
            low_sum += low_values[index];
            high_dot += static_cast<float>(byte >> 4) * high_values[index];
            high_sum += high_values[index];
        }
        accumulator += delta * scale_low * low_dot - minimum * min_low * low_sum;
        accumulator += delta * scale_high * high_dot - minimum * min_high * high_sum;
    }
    accumulator = cascade_warp_reduce(accumulator);
    if (lane == 0) y[row] = accumulator;
}

__global__ void cascade_q5k_gemv(const uint8_t* weights, size_t row_stride, const float* x, float* y, int rows, int blocks_per_row) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * static_cast<int>(blockDim.x >> 5) + warp;
    if (row >= rows) return;
    const uint8_t* base = weights + static_cast<size_t>(row) * row_stride;
    float accumulator = 0.0f;
    for (int block = 0; block < blocks_per_row; ++block) {
        const uint8_t* source = base + static_cast<size_t>(block) * 176;
        const float delta = cascade_half_at(source, 0);
        const float minimum = cascade_half_at(source, 2);
        const uint8_t* scales = source + 4;
        const uint8_t high = (source + 16)[lane];
        const uint8_t* quantized = source + 48;
        const float* values = x + static_cast<size_t>(block) * 256;
        for (int pair = 0; pair < 4; ++pair) {
            uint8_t scale_low, min_low, scale_high, min_high;
            cascade_scale_min_k4(pair * 2, scales, &scale_low, &min_low);
            cascade_scale_min_k4(pair * 2 + 1, scales, &scale_high, &min_high);
            const uint8_t byte = quantized[pair * 32 + lane];
            const int low = (byte & 0x0f) | (((high >> (pair * 2)) & 1) << 4);
            const int upper = (byte >> 4) | (((high >> (pair * 2 + 1)) & 1) << 4);
            const float first = values[pair * 64 + lane];
            const float second = values[pair * 64 + 32 + lane];
            accumulator += (delta * scale_low * static_cast<float>(low) - minimum * min_low) * first;
            accumulator += (delta * scale_high * static_cast<float>(upper) - minimum * min_high) * second;
        }
    }
    accumulator = cascade_warp_reduce(accumulator);
    if (lane == 0) y[row] = accumulator;
}

__global__ void cascade_q6k_gemv(const uint8_t* weights, size_t row_stride, const float* x, float* y, int rows, int blocks_per_row) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * static_cast<int>(blockDim.x >> 5) + warp;
    if (row >= rows) return;
    const uint8_t* base = weights + static_cast<size_t>(row) * row_stride;
    const int part = lane >> 4;
    float accumulator = 0.0f;
    for (int block = 0; block < blocks_per_row; ++block) {
        const uint8_t* source = base + static_cast<size_t>(block) * 210;
        const float delta = cascade_half_at(source, 208);
        for (int half_index = 0; half_index < 2; ++half_index) {
            const uint8_t* low_bits = source + half_index * 64;
            const uint8_t* high_bits = source + 128 + half_index * 32;
            const int8_t* scales = reinterpret_cast<const int8_t*>(source + 192 + half_index * 8);
            const float* values = x + static_cast<size_t>(block) * 256 + half_index * 128;
            const uint8_t first = low_bits[lane];
            const uint8_t second = low_bits[lane + 32];
            const uint8_t bits = high_bits[lane];
            const int q1 = static_cast<int>((first & 0x0f) | ((bits & 3) << 4)) - 32;
            const int q2 = static_cast<int>((second & 0x0f) | (((bits >> 2) & 3) << 4)) - 32;
            const int q3 = static_cast<int>((first >> 4) | (((bits >> 4) & 3) << 4)) - 32;
            const int q4 = static_cast<int>((second >> 4) | (((bits >> 6) & 3) << 4)) - 32;
            float partial = static_cast<float>(scales[part]) * static_cast<float>(q1) * values[lane];
            partial += static_cast<float>(scales[2 + part]) * static_cast<float>(q2) * values[32 + lane];
            partial += static_cast<float>(scales[4 + part]) * static_cast<float>(q3) * values[64 + lane];
            partial += static_cast<float>(scales[6 + part]) * static_cast<float>(q4) * values[96 + lane];
            accumulator += delta * partial;
        }
    }
    accumulator = cascade_warp_reduce(accumulator);
    if (lane == 0) y[row] = accumulator;
}

__global__ void cascade_q8_0_gemv(const uint8_t* weights, size_t row_stride, const float* inputs, float* outputs, int rows, int blocks_per_row) {
    const float* x = inputs + static_cast<size_t>(blockIdx.y) * blocks_per_row * 32;
    float* y = outputs + static_cast<size_t>(blockIdx.y) * rows;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * static_cast<int>(blockDim.x >> 5) + warp;
    if (row >= rows) return;
    const uint8_t* base = weights + static_cast<size_t>(row) * row_stride;
    float accumulator = 0.0f;
    for (int block = 0; block < blocks_per_row; ++block) {
        const uint8_t* source = base + static_cast<size_t>(block) * 34;
        const float delta = cascade_half_at(source, 0);
        const int8_t value = static_cast<int8_t>(source[2 + lane]);
        accumulator += delta * static_cast<float>(value) * x[static_cast<size_t>(block) * 32 + lane];
    }
    accumulator = cascade_warp_reduce(accumulator);
    if (lane == 0) y[row] = accumulator;
}

__global__ void cascade_q4_0_gemv_blocks(const uint8_t* weights, size_t row_stride, const float* inputs, float* outputs, int rows, int blocks_per_row) {
    const float* x = inputs + static_cast<size_t>(blockIdx.y) * blocks_per_row * 32;
    float* y = outputs + static_cast<size_t>(blockIdx.y) * rows;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * static_cast<int>(blockDim.x >> 5) + warp;
    if (row >= rows) return;
    const uint8_t* base = weights + static_cast<size_t>(row) * row_stride;
    float accumulator = 0.0f;
    for (int block = 0; block < blocks_per_row; ++block) {
        const uint8_t* source = base + static_cast<size_t>(block) * 18;
        const float delta = cascade_half_at(source, 0);
        if (lane < 16) {
            const uint8_t byte = source[2 + lane];
            const float* values = x + static_cast<size_t>(block) * 32;
            accumulator += delta * (static_cast<float>(byte & 0x0f) - 8.0f) * values[lane];
            accumulator += delta * (static_cast<float>(byte >> 4) - 8.0f) * values[16 + lane];
        }
    }
    accumulator = cascade_warp_reduce(accumulator);
    if (lane == 0) y[row] = accumulator;
}

__global__ void cascade_f16_gemv(const uint8_t* weights, size_t row_stride, const float* x, float* y, int rows, int in_dim) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * static_cast<int>(blockDim.x >> 5) + warp;
    if (row >= rows) return;
    const half* base = reinterpret_cast<const half*>(weights + static_cast<size_t>(row) * row_stride);
    float accumulator = 0.0f;
    for (int index = lane; index < in_dim; index += 32) {
        accumulator += __half2float(base[index]) * x[index];
    }
    accumulator = cascade_warp_reduce(accumulator);
    if (lane == 0) y[row] = accumulator;
}

__global__ void cascade_f32_gemv(const uint8_t* weights, size_t row_stride, const float* x, float* y, int rows, int in_dim) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * static_cast<int>(blockDim.x >> 5) + warp;
    if (row >= rows) return;
    const float* base = reinterpret_cast<const float*>(weights + static_cast<size_t>(row) * row_stride);
    float accumulator = 0.0f;
    for (int index = lane; index < in_dim; index += 32) {
        accumulator += base[index] * x[index];
    }
    accumulator = cascade_warp_reduce(accumulator);
    if (lane == 0) y[row] = accumulator;
}

// ---------------------------------------------------------------- integer gemv for the K-quants
//
// The float gemv kernels above read 1 KB of activations for every 144-byte Q4_K block. As in llama.cpp's mmvq, the
// input is first quantized to 8 bits in groups of 32 with a scale (Q8_1), once per projection, and the K-quant dot
// products then run four bytes at a time with dp4a (sm_61 and later, so Pascal, T4, Ampere, Ada, Hopper, Blackwell),
// reading a quarter of the activation bytes and doing integer math.

__device__ __forceinline__ int cascade_dp4a(int a, int b, int c) {
#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
    // RDNA3 and RDNA4 have the mixed-sign dot instruction only (as llama.cpp uses there).
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#elif defined(__gfx906__) || defined(__gfx908__) || defined(__gfx90a__) || defined(__gfx940__) || defined(__gfx941__) || defined(__gfx942__) || defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#else
    const int8_t* x = reinterpret_cast<const int8_t*>(&a);
    const int8_t* y = reinterpret_cast<const int8_t*>(&b);
    return c + x[0] * y[0] + x[1] * y[1] + x[2] * y[2] + x[3] * y[3];
#endif
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    const int8_t* x = reinterpret_cast<const int8_t*>(&a);
    const int8_t* y = reinterpret_cast<const int8_t*>(&b);
    return c + x[0] * y[0] + x[1] * y[1] + x[2] * y[2] + x[3] * y[3];
#endif
}

// Four bytes from an address that is only 2-byte aligned (Q6_K blocks are 210 bytes).
__device__ __forceinline__ int cascade_load_int_b2(const uint8_t* source) {
    const uint16_t* half_words = reinterpret_cast<const uint16_t*>(source);
    return static_cast<int>(half_words[0] | (static_cast<uint32_t>(half_words[1]) << 16));
}

// One warp per 32 inputs: the int8 values go to `values`, the scale and the scaled sum to `scales`.
__global__ void cascade_quantize_q8_1(const float* x, int8_t* values, float2* scales, int n) {
    const int group = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (group * 32 >= n) return;
    const float value = x[group * 32 + lane];
    float peak = fabsf(value);
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) peak = fmaxf(peak, CASCADE_SHFL_XOR(peak, mask));
    const float scale = peak / 127.0f;
    const int quantized = scale > 0.0f ? __float2int_rn(value / scale) : 0;
    values[group * 32 + lane] = static_cast<int8_t>(quantized);
    int total = quantized;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) total += CASCADE_SHFL_XOR(total, mask);
    if (lane == 0) scales[group] = make_float2(scale, scale * static_cast<float>(total));
}

__device__ __forceinline__ void cascade_gemv_token(const int8_t*& xq, const float2*& xs, float*& y, int rows, int groups) {
    xq += static_cast<size_t>(blockIdx.y) * groups * 32;
    xs += static_cast<size_t>(blockIdx.y) * groups;
    y += static_cast<size_t>(blockIdx.y) * rows;
}

// Q4_K and Q5_K: each lane takes four bytes of the 128 packed bytes, i.e. four values of a low-nibble group and the
// same four of the following high-nibble group.
template <bool Five>
__global__ void cascade_qk4_gemv_dp4a(const uint8_t* weights, size_t row_stride, const int8_t* xq, const float2* xs, float* y, int rows, int blocks_per_row) {
    cascade_gemv_token(xq, xs, y, rows, blocks_per_row * 8);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * static_cast<int>(blockDim.x >> 5) + warp;
    if (row >= rows) return;
    const int block_bytes = Five ? 176 : 144;
    const uint8_t* base = weights + static_cast<size_t>(row) * row_stride;
    const int pair = lane >> 3;
    const int within = (lane & 7) * 4;
    float accumulator = 0.0f;
    for (int block = 0; block < blocks_per_row; ++block) {
        const uint8_t* source = base + static_cast<size_t>(block) * block_bytes;
        const float delta = cascade_half_at(source, 0);
        const float minimum = cascade_half_at(source, 2);
        uint8_t scale_low, min_low, scale_high, min_high;
        cascade_scale_min_k4(pair * 2, source + 4, &scale_low, &min_low);
        cascade_scale_min_k4(pair * 2 + 1, source + 4, &scale_high, &min_high);
        const int packed = *reinterpret_cast<const int*>(source + (Five ? 48 : 16) + pair * 32 + within);
        int low = packed & 0x0f0f0f0f;
        int high = (packed >> 4) & 0x0f0f0f0f;
        if (Five) {
            const int bits = *reinterpret_cast<const int*>(source + 16 + within);
            low |= ((bits >> (pair * 2)) & 0x01010101) << 4;
            high |= ((bits >> (pair * 2 + 1)) & 0x01010101) << 4;
        }
        const int group = block * 8 + pair * 2;
        const int a_low = *reinterpret_cast<const int*>(xq + group * 32 + within);
        const int a_high = *reinterpret_cast<const int*>(xq + (group + 1) * 32 + within);
        const float2 s_low = xs[group];
        const float2 s_high = xs[group + 1];
        const int sum_low = cascade_dp4a(0x01010101, a_low, 0);
        const int sum_high = cascade_dp4a(0x01010101, a_high, 0);
        accumulator += s_low.x * (delta * scale_low * cascade_dp4a(low, a_low, 0) - minimum * min_low * sum_low);
        accumulator += s_high.x * (delta * scale_high * cascade_dp4a(high, a_high, 0) - minimum * min_high * sum_high);
    }
    accumulator = cascade_warp_reduce(accumulator);
    if (lane == 0) y[row] = accumulator;
}

// Q6_K: lane l reads four bytes of one half block's low bits (half l / 16) and the matching high bits; the values
// are 6-bit unsigned with an offset of 32, taken off with a second dp4a against 32s.
__global__ void cascade_q6k_gemv_dp4a(const uint8_t* weights, size_t row_stride, const int8_t* xq, const float2* xs, float* y, int rows, int blocks_per_row) {
    cascade_gemv_token(xq, xs, y, rows, blocks_per_row * 8);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * static_cast<int>(blockDim.x >> 5) + warp;
    if (row >= rows) return;
    const uint8_t* base = weights + static_cast<size_t>(row) * row_stride;
    const int half_index = lane >> 4;
    const int j = (lane & 15) * 4;
    const int part = j >> 5;
    const int e = j & 31;
    const int first = half_index * 128 + part * 32 + e;
    const int second = first + 64;
    float accumulator = 0.0f;
    for (int block = 0; block < blocks_per_row; ++block) {
        const uint8_t* source = base + static_cast<size_t>(block) * 210;
        const float delta = cascade_half_at(source, 208);
        const int8_t* scales = reinterpret_cast<const int8_t*>(source + 192);
        const int low_bits = cascade_load_int_b2(source + half_index * 64 + j);
        const int high_bits = cascade_load_int_b2(source + 128 + half_index * 32 + e);
        const int q_first = (low_bits & 0x0f0f0f0f) | (((high_bits >> (part * 2)) & 0x03030303) << 4);
        const int q_second = ((low_bits >> 4) & 0x0f0f0f0f) | (((high_bits >> (4 + part * 2)) & 0x03030303) << 4);
        const int8_t* values = xq + block * 256;
        const int a_first = *reinterpret_cast<const int*>(values + first);
        const int a_second = *reinterpret_cast<const int*>(values + second);
        const int dot_first = cascade_dp4a(q_first, a_first, 0) - cascade_dp4a(0x20202020, a_first, 0);
        const int dot_second = cascade_dp4a(q_second, a_second, 0) - cascade_dp4a(0x20202020, a_second, 0);
        accumulator += delta * (xs[block * 8 + first / 32].x * scales[first / 16] * dot_first + xs[block * 8 + second / 32].x * scales[second / 16] * dot_second);
    }
    accumulator = cascade_warp_reduce(accumulator);
    if (lane == 0) y[row] = accumulator;
}

// Quantizes x into stream-ordered scratch and runs the integer kernel. Returns cudaErrorInvalidValue (and the caller
// falls back to the float kernels) when the stream-ordered allocator is not available.
// ---- The formats without a hand-tuned kernel: one warp per row, each lane takes groups of 32 values. The decoders
// follow the WGSL kernels in gpu_shaders.rs, which are checked against the CPU on every format.
__device__ __constant__ float cascade_iq4_values[16] = {-127.f, -104.f, -83.f, -65.f, -49.f, -35.f, -22.f, -10.f, 1.f, 13.f, 25.f, 38.f, 53.f, 69.f, 89.f, 113.f};
__device__ __constant__ float cascade_fp4_values[16] = {0.f, 1.f, 2.f, 3.f, 4.f, 6.f, 8.f, 12.f, 0.f, -1.f, -2.f, -3.f, -4.f, -6.f, -8.f, -12.f};

__device__ __forceinline__ uint32_t cascade_u32_at(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) | (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

__device__ __forceinline__ float cascade_e8m0_half(uint32_t e) {
    return e < 2 ? __uint_as_float(0x00200000u << e) : __uint_as_float((e - 1u) << 23);
}

__device__ __forceinline__ float cascade_ue4m3_half(uint32_t v) {
    if (v == 0u || v == 0x7fu) return 0.0f;
    const uint32_t e = (v >> 3) & 15u;
    const float m = static_cast<float>(v & 7u);
    return e == 0u ? m * 0.0009765625f : (1.0f + m * 0.125f) * ldexpf(1.0f, static_cast<int>(e) - 8);
}

__device__ __forceinline__ float cascade_e4m3(uint32_t v) {
    const uint32_t e = (v >> 3) & 15u;
    const float m = static_cast<float>(v & 7u);
    const float magnitude = e == 0u ? m * 0.001953125f : (1.0f + m * 0.125f) * ldexpf(1.0f, static_cast<int>(e) - 7);
    return (v & 0x80u) ? -magnitude : magnitude;
}

__device__ __forceinline__ float cascade_q3_scale(const uint8_t* o, int k) {
    const uint32_t a0 = cascade_u32_at(o), a1 = cascade_u32_at(o + 4), tmp = cascade_u32_at(o + 8);
    uint32_t w;
    switch (k / 4) {
        case 0: w = (a0 & 0x0f0f0f0fu) | ((tmp & 0x03030303u) << 4); break;
        case 1: w = (a1 & 0x0f0f0f0fu) | (((tmp >> 2) & 0x03030303u) << 4); break;
        case 2: w = ((a0 >> 4) & 0x0f0f0f0fu) | (((tmp >> 4) & 0x03030303u) << 4); break;
        default: w = ((a1 >> 4) & 0x0f0f0f0fu) | (((tmp >> 6) & 0x03030303u) << 4); break;
    }
    return static_cast<float>((w >> ((k % 4) * 8)) & 0xffu) - 32.0f;
}

__device__ __forceinline__ float cascade_tq1_trit(uint32_t v, int n) {
    const uint32_t powers[6] = {1u, 3u, 9u, 27u, 81u, 243u};
    const uint32_t q = (v * powers[n]) & 0xffu;
    return static_cast<float>((q * 3u) >> 8) - 1.0f;
}

// Dot product of group g (32 values) of a row with x[0..32].
template <int KIND>
__device__ __forceinline__ float cascade_group_dot(const uint8_t* row, int g, const float* x) {
    float s = 0.0f;
    if (KIND == 3) {  // Q4_1
        const uint8_t* b = row + g * 20;
        float t = 0.0f;
        for (int i = 0; i < 16; ++i) { const uint32_t v = b[4 + i]; s += static_cast<float>(v & 15u) * x[i] + static_cast<float>(v >> 4) * x[16 + i]; t += x[i] + x[16 + i]; }
        return cascade_half_at(b, 0) * s + cascade_half_at(b, 2) * t;
    } else if (KIND == 6 || KIND == 7) {  // Q5_0, Q5_1
        const bool one = KIND == 7;
        const uint8_t* b = row + g * (one ? 24 : 22);
        const uint32_t qh = cascade_u32_at(b + (one ? 4 : 2));
        const uint8_t* qs = b + (one ? 8 : 6);
        const float offset = one ? 0.0f : -16.0f;
        float t = 0.0f;
        for (int i = 0; i < 16; ++i) {
            const uint32_t v = qs[i];
            const uint32_t lo = (v & 15u) | (((qh >> i) & 1u) << 4), hi = (v >> 4) | (((qh >> (i + 16)) & 1u) << 4);
            s += (static_cast<float>(lo) + offset) * x[i] + (static_cast<float>(hi) + offset) * x[16 + i];
            t += x[i] + x[16 + i];
        }
        return cascade_half_at(b, 0) * s + (one ? cascade_half_at(b, 2) * t : 0.0f);
    } else if (KIND == 10) {  // Q2_K
        const uint8_t* b = row + (g / 8) * 84;
        const int j = g % 8, part = j / 4, shift = (j % 4) * 2;
        const float d = cascade_half_at(b, 80), dmin = cascade_half_at(b, 82);
        for (int h = 0; h < 2; ++h) {
            const uint32_t sc = b[part * 8 + (j % 4) * 2 + h];
            float q = 0.0f, t = 0.0f;
            for (int i = 0; i < 16; ++i) { const float v = x[h * 16 + i]; q += static_cast<float>((b[16 + part * 32 + h * 16 + i] >> shift) & 3) * v; t += v; }
            s += d * static_cast<float>(sc & 15u) * q - dmin * static_cast<float>(sc >> 4) * t;
        }
        return s;
    } else if (KIND == 11) {  // Q3_K
        const uint8_t* b = row + (g / 8) * 110;
        const int j = g % 8, part = j / 4, shift = (j % 4) * 2;
        const uint32_t mask = 1u << (part * 4 + j % 4);
        const float d = cascade_half_at(b, 108);
        for (int h = 0; h < 2; ++h) {
            float q = 0.0f;
            for (int i = 0; i < 16; ++i) {
                const int at = h * 16 + i;
                int v = (b[32 + part * 32 + at] >> shift) & 3;
                if ((b[at] & mask) == 0u) v -= 4;
                q += static_cast<float>(v) * x[at];
            }
            s += d * cascade_q3_scale(b + 96, part * 8 + (j % 4) * 2 + h) * q;
        }
        return s;
    } else if (KIND == 20) {  // IQ4_NL
        const uint8_t* b = row + g * 18;
        for (int i = 0; i < 16; ++i) { const uint32_t v = b[2 + i]; s += cascade_iq4_values[v & 15u] * x[i] + cascade_iq4_values[v >> 4] * x[16 + i]; }
        return cascade_half_at(b, 0) * s;
    } else if (KIND == 23) {  // IQ4_XS
        const uint8_t* b = row + (g / 8) * 136;
        const int ib = g % 8;
        const uint32_t high = b[2] | (static_cast<uint32_t>(b[3]) << 8);
        const uint32_t ls = ((b[4 + ib / 2] >> (4 * (ib % 2))) & 15u) | (((high >> (2 * ib)) & 3u) << 4);
        const uint8_t* q = b + 8 + 16 * ib;
        for (int i = 0; i < 16; ++i) { const uint32_t v = q[i]; s += cascade_iq4_values[v & 15u] * x[i] + cascade_iq4_values[v >> 4] * x[16 + i]; }
        return cascade_half_at(b, 0) * (static_cast<float>(ls) - 32.0f) * s;
    } else if (KIND == 30) {  // BF16
        const uint8_t* b = row + g * 64;
        for (int i = 0; i < 32; ++i) s += __uint_as_float((static_cast<uint32_t>(b[2 * i]) | (static_cast<uint32_t>(b[2 * i + 1]) << 8)) << 16) * x[i];
        return s;
    } else if (KIND == 34) {  // TQ1_0
        const uint8_t* b = row + (g / 8) * 54;
        const int j = g % 8;
        for (int i = 0; i < 32; ++i) {
            float t;
            if (j < 5) {
                t = cascade_tq1_trit(b[i], j);
            } else {
                const int v = 160 + (j - 5) * 32 + i;
                t = v < 240 ? cascade_tq1_trit(b[32 + (v - 160) % 16], (v - 160) / 16) : cascade_tq1_trit(b[48 + (v - 240) % 4], (v - 240) / 4);
            }
            s += t * x[i];
        }
        return cascade_half_at(b, 52) * s;
    } else if (KIND == 35) {  // TQ2_0
        const uint8_t* b = row + (g / 8) * 66;
        const int j = g % 8, shift = (j % 4) * 2;
        const uint8_t* base = b + (j / 4) * 32;
        for (int i = 0; i < 32; ++i) s += (static_cast<float>((base[i] >> shift) & 3) - 1.0f) * x[i];
        return cascade_half_at(b, 64) * s;
    } else if (KIND == 39) {  // MXFP4
        const uint8_t* b = row + g * 17;
        for (int i = 0; i < 16; ++i) { const uint32_t v = b[1 + i]; s += cascade_fp4_values[v & 15u] * x[i] + cascade_fp4_values[v >> 4] * x[16 + i]; }
        return cascade_e8m0_half(b[0]) * s;
    } else if (KIND == 40) {  // NVFP4
        const uint8_t* b = row + (g / 2) * 36;
        for (int k = 0; k < 2; ++k) {
            const int sub = (g % 2) * 2 + k;
            float t = 0.0f;
            for (int j = 0; j < 8; ++j) { const uint32_t v = b[4 + sub * 8 + j]; t += cascade_fp4_values[v & 15u] * x[k * 16 + j] + cascade_fp4_values[v >> 4] * x[k * 16 + 8 + j]; }
            s += cascade_ue4m3_half(b[sub]) * t;
        }
        return s;
    } else if (KIND == 41) {  // Q1_0
        const uint8_t* b = row + (g / 4) * 18;
        const int base = (g % 4) * 32;
        for (int i = 0; i < 32; ++i) { const int k = base + i; s += ((b[2 + k / 8] >> (k % 8)) & 1) ? x[i] : -x[i]; }
        return cascade_half_at(b, 0) * s;
    } else if (KIND == 42) {  // Q2_0
        const uint8_t* b = row + (g / 2) * 18;
        const int base = (g % 2) * 32;
        for (int i = 0; i < 32; ++i) { const int k = base + i; s += (static_cast<float>((b[2 + k / 4] >> ((k % 4) * 2)) & 3) - 1.0f) * x[i]; }
        return cascade_half_at(b, 0) * s;
    } else {  // 43: FP8 E4M3
        const uint8_t* b = row + g * 32;
        for (int i = 0; i < 32; ++i) s += cascade_e4m3(b[i]) * x[i];
        return s;
    }
}

template <int KIND>
__global__ void cascade_group_gemv(const uint8_t* weights, size_t row_stride, const float* inputs, float* outputs, int rows, int groups) {
    const float* x = inputs + static_cast<size_t>(blockIdx.y) * groups * 32;
    float* y = outputs + static_cast<size_t>(blockIdx.y) * rows;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * static_cast<int>(blockDim.x >> 5) + warp;
    if (row >= rows) return;
    const uint8_t* base = weights + static_cast<size_t>(row) * row_stride;
    float accumulator = 0.0f;
    for (int g = lane; g < groups; g += 32) accumulator += cascade_group_dot<KIND>(base, g, x + static_cast<size_t>(g) * 32);
    accumulator = cascade_warp_reduce(accumulator);
    if (lane == 0) y[row] = accumulator;
}

// Values per block of each format here; rows must be whole blocks.
static int cascade_group_block(int kind) {
    switch (kind) {
        case 3: case 6: case 7: case 20: case 30: case 39: case 43: return 32;
        case 40: case 42: return 64;
        case 41: return 128;
        case 10: case 11: case 23: case 34: case 35: return 256;
        default: return 0;
    }
}

static cudaError_t cascade_group_launch(cudaStream_t handle, int kind, const uint8_t* base, size_t row_stride, const float* x, float* y, int rows, int in_dim, int grid, int threads) {
    const int block = cascade_group_block(kind);
    if (block == 0 || (in_dim % block) != 0) return cudaErrorInvalidValue;
    const int groups = in_dim / 32;
    switch (kind) {
#define CASCADE_GROUP_CASE(K) case K: cascade_group_gemv<K><<<grid, threads, 0, handle>>>(base, row_stride, x, y, rows, groups); break;
        CASCADE_GROUP_CASE(3) CASCADE_GROUP_CASE(6) CASCADE_GROUP_CASE(7) CASCADE_GROUP_CASE(10) CASCADE_GROUP_CASE(11)
        CASCADE_GROUP_CASE(20) CASCADE_GROUP_CASE(23) CASCADE_GROUP_CASE(30) CASCADE_GROUP_CASE(34) CASCADE_GROUP_CASE(35)
        CASCADE_GROUP_CASE(39) CASCADE_GROUP_CASE(40) CASCADE_GROUP_CASE(41) CASCADE_GROUP_CASE(42) CASCADE_GROUP_CASE(43)
#undef CASCADE_GROUP_CASE
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

__device__ __forceinline__ uint32_t cascade_load_bytes4(const uint8_t* at) {
    const size_t address = reinterpret_cast<size_t>(at);
    const uint32_t* words = reinterpret_cast<const uint32_t*>(address & ~static_cast<size_t>(3));
    const uint32_t shift = static_cast<uint32_t>(address & 3) * 8;
    return shift == 0 ? words[0] : (words[0] >> shift) | (words[1] << (32 - shift));
}

__global__ void cascade_q5_0_gemv_dp4a(const uint8_t* weights, size_t row_stride, const int8_t* xq, const float2* xs, float* y, int rows, int blocks_per_row) {
    cascade_gemv_token(xq, xs, y, rows, blocks_per_row);
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * static_cast<int>(blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= rows) return;
    const uint8_t* base = weights + static_cast<size_t>(row) * row_stride;
    const int quad = lane & 7;
    const int shift = quad < 4 ? 0 : 4;
    float accumulator = 0.0f;
    for (int block = lane >> 3; block < blocks_per_row; block += 4) {
        const uint8_t* source = base + static_cast<size_t>(block) * 22;
        const uint32_t high = cascade_load_bytes4(source + 2);
        const uint32_t packed = cascade_load_bytes4(source + 6 + (quad & 3) * 4);
        const uint32_t nibble = high >> (quad * 4);
        const uint32_t fifth = (nibble & 1u) | ((nibble & 2u) << 7) | ((nibble & 4u) << 14) | ((nibble & 8u) << 21);
        const int values = static_cast<int>(((packed >> shift) & 0x0f0f0f0fu) | (fifth << 4));
        const int activation = *reinterpret_cast<const int*>(xq + block * 32 + quad * 4);
        const int dot = cascade_dp4a(values, activation, 0) - 16 * cascade_dp4a(0x01010101, activation, 0);
        accumulator += cascade_half_at(source, 0) * xs[block].x * static_cast<float>(dot);
    }
    accumulator = cascade_warp_reduce(accumulator);
    if (lane == 0) y[row] = accumulator;
}

// Q8_0: lane l of each group of eight takes bytes 4l..4l+3 of a block, and every group of eight has its own blocks.
__global__ void cascade_q8_0_gemv_dp4a(const uint8_t* weights, size_t row_stride, const int8_t* xq, const float2* xs, float* y, int rows, int blocks_per_row) {
    cascade_gemv_token(xq, xs, y, rows, blocks_per_row);
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * static_cast<int>(blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= rows) return;
    const uint8_t* base = weights + static_cast<size_t>(row) * row_stride;
    const int quad = lane & 7;
    float accumulator = 0.0f;
    for (int block = lane >> 3; block < blocks_per_row; block += 4) {
        const uint8_t* source = base + static_cast<size_t>(block) * 34;
        const int values = static_cast<int>(cascade_load_bytes4(source + 2 + quad * 4));
        const int activation = *reinterpret_cast<const int*>(xq + block * 32 + quad * 4);
        accumulator += cascade_half_at(source, 0) * xs[block].x * static_cast<float>(cascade_dp4a(values, activation, 0));
    }
    accumulator = cascade_warp_reduce(accumulator);
    if (lane == 0) y[row] = accumulator;
}

// The int8 copy of the activations stays with its stream: allocating per product cost more than some products, and
// query, key and value (like gate and up) read the same input, so the caller may ask to keep the copy just made.
struct cascade_scratch {
    cudaStream_t stream;
    int device;
    void* data;
    size_t bytes;
    const float* source;
    size_t values;
};
static thread_local cascade_scratch cascade_scratches[4];
static thread_local int cascade_scratch_next = 0;
static thread_local bool cascade_reuse = false;

extern "C" void cascade_cuda_reuse_activations(int on) { cascade_reuse = on != 0; }

static cascade_scratch* cascade_scratch_for(cudaStream_t stream, size_t bytes) {
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) return nullptr;
    cascade_scratch* slot = nullptr;
    for (cascade_scratch& s : cascade_scratches) {
        if (s.data && s.stream == stream && s.device == device) slot = &s;
    }
    if (slot && slot->bytes >= bytes) return slot;
    if (!slot) {
        slot = &cascade_scratches[cascade_scratch_next];
        cascade_scratch_next = (cascade_scratch_next + 1) % 4;
    }
    // cudaFree waits for the work that may still read the old buffer.
    if (slot->data) (void)cudaFree(slot->data);
    *slot = cascade_scratch{stream, device, nullptr, 0, nullptr, 0};
    const size_t wanted = bytes < (1u << 20) ? (1u << 20) : bytes;
    if (cudaMalloc(&slot->data, wanted) != cudaSuccess) {
        (void)cudaGetLastError();
        slot->data = nullptr;
        return nullptr;
    }
    slot->bytes = wanted;
    return slot;
}

static cudaError_t cascade_kquant_gemv_dp4a(cudaStream_t handle, int kind, const uint8_t* base, size_t row_stride, const float* x, float* y, int rows, int in_dim, int warps, int grid, int threads, int tokens = 1) {
    const int groups = in_dim / 32;
    const size_t values_in = static_cast<size_t>(in_dim) * tokens;
    const dim3 tiles(grid, tokens);
    const size_t value_bytes = (values_in + 15) & ~static_cast<size_t>(15);
    cascade_scratch* scratch = cascade_scratch_for(handle, value_bytes + static_cast<size_t>(groups) * tokens * sizeof(float2));
    if (!scratch) return cudaErrorInvalidValue;
    int8_t* values = reinterpret_cast<int8_t*>(scratch->data);
    float2* scales = reinterpret_cast<float2*>(reinterpret_cast<uint8_t*>(scratch->data) + value_bytes);
    if (!cascade_reuse || scratch->source != x || scratch->values != values_in) {
        cascade_quantize_q8_1<<<(groups * tokens + 7) / 8, 256, 0, handle>>>(x, values, scales, static_cast<int>(values_in));
        scratch->source = x;
        scratch->values = values_in;
    }
    switch (kind) {
        case 6: cascade_q5_0_gemv_dp4a<<<tiles, threads, 0, handle>>>(base, row_stride, values, scales, y, rows, groups); break;
        case 12: cascade_qk4_gemv_dp4a<false><<<tiles, threads, 0, handle>>>(base, row_stride, values, scales, y, rows, in_dim / 256); break;
        case 13: cascade_qk4_gemv_dp4a<true><<<tiles, threads, 0, handle>>>(base, row_stride, values, scales, y, rows, in_dim / 256); break;
        case 8: cascade_q8_0_gemv_dp4a<<<tiles, threads, 0, handle>>>(base, row_stride, values, scales, y, rows, groups); break;
        default: cascade_q6k_gemv_dp4a<<<tiles, threads, 0, handle>>>(base, row_stride, values, scales, y, rows, in_dim / 256); break;
    }
    (void)warps;
    return cudaGetLastError();
}

static bool cascade_float_gemv_requested() {
    static const int requested = [] {
        const char* value = std::getenv("CASCADE_CUDA_FLOAT_GEMV");
        return value && value[0] && value[0] != '0' ? 1 : 0;
    }();
    return requested != 0;
}

extern "C" int cascade_cuda_quant_gemv(
    void* stream,
    int kind,
    const void* weights,
    size_t row_stride,
    const float* x,
    float* y,
    int rows,
    int in_dim,
    size_t row_offset,
    int warps) {
    if (!weights || !x || !y || rows <= 0 || in_dim <= 0) return cudaErrorInvalidValue;
    if (warps < 1) warps = 1;
    if (warps * 32 > CASCADE_MAX_BLOCK_THREADS) warps = CASCADE_MAX_BLOCK_THREADS / 32;
    const uint8_t* base = reinterpret_cast<const uint8_t*>(weights) + row_offset * row_stride;
    const int threads = warps * 32;
    const int grid = (rows + warps - 1) / warps;
    cudaStream_t handle = reinterpret_cast<cudaStream_t>(stream);
    // A kept int8 copy is only good for the product that asked right after the one that made it.
    if (!cascade_reuse) {
        for (cascade_scratch& kept : cascade_scratches) kept.source = nullptr;
    }
    if ((((kind == 12 || kind == 13 || kind == 14) && (in_dim % 256) == 0) || ((kind == 6 || kind == 8) && (in_dim % 32) == 0)) && !cascade_float_gemv_requested()) {
        const cudaError_t rc = cascade_kquant_gemv_dp4a(handle, kind, base, row_stride, x, y, rows, in_dim, warps, grid, threads);
        if (rc != cudaErrorInvalidValue) return rc;
    }
    switch (kind) {
        case 0:
            cascade_f32_gemv<<<grid, threads, 0, handle>>>(base, row_stride, x, y, rows, in_dim);
            break;
        case 1:
            cascade_f16_gemv<<<grid, threads, 0, handle>>>(base, row_stride, x, y, rows, in_dim);
            break;
        case 2:
            if ((in_dim % 32) != 0) return cudaErrorInvalidValue;
            cascade_q4_0_gemv_blocks<<<grid, threads, 0, handle>>>(base, row_stride, x, y, rows, in_dim / 32);
            break;
        case 8:
            if ((in_dim % 32) != 0) return cudaErrorInvalidValue;
            cascade_q8_0_gemv<<<grid, threads, 0, handle>>>(base, row_stride, x, y, rows, in_dim / 32);
            break;
        case 12:
            if ((in_dim % 256) != 0) return cudaErrorInvalidValue;
            cascade_q4k_gemv<<<grid, threads, 0, handle>>>(base, row_stride, x, y, rows, in_dim / 256);
            break;
        case 13:
            if ((in_dim % 256) != 0) return cudaErrorInvalidValue;
            cascade_q5k_gemv<<<grid, threads, 0, handle>>>(base, row_stride, x, y, rows, in_dim / 256);
            break;
        case 14:
            if ((in_dim % 256) != 0) return cudaErrorInvalidValue;
            cascade_q6k_gemv<<<grid, threads, 0, handle>>>(base, row_stride, x, y, rows, in_dim / 256);
            break;
        default:
            return cascade_group_launch(handle, kind, base, row_stride, x, y, rows, in_dim, grid, threads);
    }
    return cudaGetLastError();
}

__global__ void cascade_silu_mul_kernel(float* gate, const float* up, int n) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= n) return;
    const float value = gate[index];
    gate[index] = (value / (1.0f + __expf(-value))) * up[index];
}

extern "C" int cascade_cuda_silu_mul(void* stream, float* gate, const float* up, int n) {
    if (!gate || !up || n <= 0) return cudaErrorInvalidValue;
    const int block = 256;
    const int grid = (n + block - 1) / block;
    cascade_silu_mul_kernel<<<grid, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(gate, up, n);
    return cudaGetLastError();
}

extern "C" int cascade_cuda_host_alloc(void** ptr, size_t bytes) {
    if (!ptr || bytes == 0) return cudaErrorInvalidValue;
    return cudaHostAlloc(ptr, bytes, cudaHostAllocDefault);
}

extern "C" int cascade_cuda_host_free(void* ptr) {
    if (!ptr) return cudaSuccess;
    return cudaFreeHost(ptr);
}

__global__ void cascade_rms_norm_kernel(const float* x, const float* weight, float* out, int n, float eps) {
    __shared__ float shared[256];
    float partial = 0.0f;
    for (int index = threadIdx.x; index < n; index += blockDim.x) {
        const float value = x[index];
        partial += value * value;
    }
    shared[threadIdx.x] = partial;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) shared[threadIdx.x] += shared[threadIdx.x + stride];
        __syncthreads();
    }
    const float scale = rsqrtf(shared[0] / static_cast<float>(n) + eps);
    for (int index = threadIdx.x; index < n; index += blockDim.x) {
        out[index] = x[index] * scale * weight[index];
    }
}

extern "C" int cascade_cuda_rms_norm_row(void* stream, const float* x, const float* weight, float* out, int n, float eps) {
    if (!x || !weight || !out || n <= 0) return cudaErrorInvalidValue;
    cascade_rms_norm_kernel<<<1, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(x, weight, out, n, eps);
    return cudaGetLastError();
}

__global__ void cascade_rope_kernel(float* data, int heads, int head_dim, const float* sine, const float* cosine, int interleaved) {
    const int half = head_dim >> 1;
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= heads * half) return;
    const int head = index / half;
    const int position = index % half;
    const float s = sine[position];
    const float c = cosine[position];
    float* base = data + head * head_dim;
    const int first = interleaved ? position * 2 : position;
    const int second = interleaved ? position * 2 + 1 : position + half;
    const float left = base[first];
    const float right = base[second];
    base[first] = left * c - right * s;
    base[second] = left * s + right * c;
}

extern "C" int cascade_cuda_rope_tables(void* stream, float* data, int heads, int head_dim, const float* sine, const float* cosine, int interleaved) {
    if (!data || !sine || !cosine || heads <= 0 || head_dim <= 0 || (head_dim & 1) != 0) return cudaErrorInvalidValue;
    const int total = heads * (head_dim >> 1);
    const int block = 128;
    const int grid = (total + block - 1) / block;
    cascade_rope_kernel<<<grid, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(data, heads, head_dim, sine, cosine, interleaved);
    return cudaGetLastError();
}

__global__ void cascade_kv_append_kernel(half* keys, half* values, const float* k, const float* v, int position, int kv_dim) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= kv_dim) return;
    const size_t slot = static_cast<size_t>(position) * kv_dim + index;
    keys[slot] = __float2half(k[index]);
    values[slot] = __float2half(v[index]);
}

extern "C" int cascade_cuda_kv_append(void* stream, void* keys, void* values, const float* k, const float* v, int position, int kv_dim) {
    if (!keys || !values || !k || !v || position < 0 || kv_dim <= 0) return cudaErrorInvalidValue;
    const int block = 128;
    const int grid = (kv_dim + block - 1) / block;
    cascade_kv_append_kernel<<<grid, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<half*>(keys), reinterpret_cast<half*>(values), k, v, position, kv_dim);
    return cudaGetLastError();
}

__device__ __forceinline__ float cascade_half_dot(const float* query, const half* key, int head_dim) {
    float sum = 0.0f;
    if (head_dim % 8 != 0 || reinterpret_cast<size_t>(key) % 16 != 0 || reinterpret_cast<size_t>(query) % 16 != 0) {
        for (int index = 0; index < head_dim; ++index) sum += query[index] * __half2float(key[index]);
        return sum;
    }
    for (int index = 0; index < head_dim; index += 8) {
        const uint4 packed = *reinterpret_cast<const uint4*>(key + index);
        const half2* pairs = reinterpret_cast<const half2*>(&packed);
        const float4 low = *reinterpret_cast<const float4*>(query + index);
        const float4 high = *reinterpret_cast<const float4*>(query + index + 4);
        const float2 a = __half22float2(pairs[0]), b = __half22float2(pairs[1]);
        const float2 c = __half22float2(pairs[2]), d = __half22float2(pairs[3]);
        sum += low.x * a.x + low.y * a.y + low.z * b.x + low.w * b.y;
        sum += high.x * c.x + high.y * c.y + high.z * d.x + high.w * d.y;
    }
    return sum;
}

__device__ __forceinline__ void cascade_attention_mix(
    const half* values,
    const float* score,
    float* out,
    float* shared,
    int length,
    int head_dim,
    int kv_dim,
    float inverse) {
    const int chunks = head_dim / 8;
    if (head_dim % 8 != 0 || chunks > static_cast<int>(blockDim.x) || reinterpret_cast<size_t>(values) % 16 != 0 || kv_dim % 8 != 0) {
        for (int index = threadIdx.x; index < head_dim; index += blockDim.x) {
            float sum = 0.0f;
            for (int position = 0; position < length; ++position) {
                sum += score[position] * __half2float(values[static_cast<size_t>(position) * kv_dim + index]);
            }
            out[index] = sum * inverse;
        }
        return;
    }
    const int lanes = blockDim.x / chunks;
    const bool used = static_cast<int>(threadIdx.x) < lanes * chunks;
    const int chunk = threadIdx.x % chunks;
    const int lane = threadIdx.x / chunks;
    float total[8] = {};
    if (used) {
        for (int position = lane; position < length; position += lanes) {
            const uint4 packed =
                *reinterpret_cast<const uint4*>(values + static_cast<size_t>(position) * kv_dim + chunk * 8);
            const half2* pairs = reinterpret_cast<const half2*>(&packed);
            const float weight = score[position];
            for (int pair = 0; pair < 4; ++pair) {
                const float2 two = __half22float2(pairs[pair]);
                total[pair * 2] += weight * two.x;
                total[pair * 2 + 1] += weight * two.y;
            }
        }
    }
    for (int item = 0; item < 8; ++item) {
        shared[threadIdx.x] = total[item];
        __syncthreads();
        for (int stride = 1; stride < lanes; stride <<= 1) {
            if (used && lane % (stride * 2) == 0 && lane + stride < lanes) {
                shared[threadIdx.x] += shared[threadIdx.x + stride * chunks];
            }
            __syncthreads();
        }
        if (used && lane == 0) out[chunk * 8 + item] = shared[threadIdx.x] * inverse;
        __syncthreads();
    }
}

__global__ void cascade_attention_kernel(
    const float* q,
    const half* keys,
    const half* values,
    float* out,
    float* scores,
    int length,
    int group,
    int head_dim,
    int kv_dim,
    int capacity) {
    __shared__ float shared[128];
    const int head = blockIdx.x;
    const int kv_head = head / group;
    const float* query = q + head * head_dim;
    float* score = scores + static_cast<size_t>(head) * capacity;
    const float scale = rsqrtf(static_cast<float>(head_dim));

    float local_peak = -INFINITY;
    for (int position = threadIdx.x; position < length; position += blockDim.x) {
        const half* key = keys + static_cast<size_t>(position) * kv_dim + kv_head * head_dim;
        const float sum = cascade_half_dot(query, key, head_dim) * scale;
        score[position] = sum;
        local_peak = fmaxf(local_peak, sum);
    }
    shared[threadIdx.x] = local_peak;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) shared[threadIdx.x] = fmaxf(shared[threadIdx.x], shared[threadIdx.x + stride]);
        __syncthreads();
    }
    const float peak = shared[0];
    __syncthreads();

    float local_total = 0.0f;
    for (int position = threadIdx.x; position < length; position += blockDim.x) {
        const float value = __expf(score[position] - peak);
        score[position] = value;
        local_total += value;
    }
    shared[threadIdx.x] = local_total;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) shared[threadIdx.x] += shared[threadIdx.x + stride];
        __syncthreads();
    }
    const float inverse = shared[0] > 0.0f ? 1.0f / shared[0] : 0.0f;
    __syncthreads();

    cascade_attention_mix(values + kv_head * head_dim, score, out + static_cast<size_t>(head * head_dim), shared, length, head_dim, kv_dim, inverse);
}

extern "C" int cascade_cuda_attention(
    void* stream,
    const float* q,
    const void* keys,
    const void* values,
    float* out,
    float* scores,
    int heads,
    int heads_kv,
    int head_dim,
    int length,
    int capacity) {
    if (!q || !keys || !values || !out || !scores) return cudaErrorInvalidValue;
    if (heads <= 0 || heads_kv <= 0 || head_dim <= 0 || length <= 0 || heads % heads_kv != 0) return cudaErrorInvalidValue;
    cascade_attention_kernel<<<heads, 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        q,
        reinterpret_cast<const half*>(keys),
        reinterpret_cast<const half*>(values),
        out,
        scores,
        length,
        heads / heads_kv,
        head_dim,
        heads_kv * head_dim,
        capacity);
    return cudaGetLastError();
}

__global__ void cascade_add_kernel(float* x, const float* delta, int n) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= n) return;
    x[index] += delta[index];
}

extern "C" int cascade_cuda_add_into(void* stream, float* x, const float* delta, int n) {
    if (!x || !delta || n <= 0) return cudaErrorInvalidValue;
    const int block = 256;
    const int grid = (n + block - 1) / block;
    cascade_add_kernel<<<grid, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(x, delta, n);
    return cudaGetLastError();
}

#define CASCADE_MAX_BATCH 64

__global__ void cascade_q4k_gemm(const uint8_t* weights, size_t row_stride, const float* x, float* y, int rows, int blocks_per_row, int in_dim, int tokens) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * static_cast<int>(blockDim.x >> 5) + warp;
    if (row >= rows) return;
    const uint8_t* base = weights + static_cast<size_t>(row) * row_stride;
    const int pair = lane >> 3;
    const int within = (lane & 7) * 4;
    float accumulators[CASCADE_MAX_BATCH];
    for (int token = 0; token < tokens; ++token) accumulators[token] = 0.0f;
    for (int block = 0; block < blocks_per_row; ++block) {
        const uint8_t* source = base + static_cast<size_t>(block) * 144;
        const float delta = cascade_half_at(source, 0);
        const float minimum = cascade_half_at(source, 2);
        uint8_t scale_low, min_low, scale_high, min_high;
        cascade_scale_min_k4(pair * 2, source + 4, &scale_low, &min_low);
        cascade_scale_min_k4(pair * 2 + 1, source + 4, &scale_high, &min_high);
        const float low_scale = delta * static_cast<float>(scale_low);
        const float low_offset = minimum * static_cast<float>(min_low);
        const float high_scale = delta * static_cast<float>(scale_high);
        const float high_offset = minimum * static_cast<float>(min_high);
        const uint32_t packed = *reinterpret_cast<const uint32_t*>(source + 16 + lane * 4);
        float low_weights[4];
        float high_weights[4];
#pragma unroll
        for (int index = 0; index < 4; ++index) {
            const uint32_t byte = (packed >> (index * 8)) & 0xffu;
            low_weights[index] = static_cast<float>(byte & 0x0fu) * low_scale - low_offset;
            high_weights[index] = static_cast<float>(byte >> 4) * high_scale - high_offset;
        }
        const size_t offset = static_cast<size_t>(block) * 256 + pair * 64 + within;
        for (int token = 0; token < tokens; ++token) {
            const float* values = x + static_cast<size_t>(token) * in_dim + offset;
            const float4 first = *reinterpret_cast<const float4*>(values);
            const float4 second = *reinterpret_cast<const float4*>(values + 32);
            accumulators[token] += low_weights[0] * first.x + low_weights[1] * first.y + low_weights[2] * first.z + low_weights[3] * first.w
                + high_weights[0] * second.x + high_weights[1] * second.y + high_weights[2] * second.z + high_weights[3] * second.w;
        }
    }
    for (int token = 0; token < tokens; ++token) {
        const float total = cascade_warp_reduce(accumulators[token]);
        if (lane == 0) y[static_cast<size_t>(token) * rows + row] = total;
    }
}

__global__ void cascade_q6k_gemm(const uint8_t* weights, size_t row_stride, const float* x, float* y, int rows, int blocks_per_row, int in_dim, int tokens) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * static_cast<int>(blockDim.x >> 5) + warp;
    if (row >= rows) return;
    const uint8_t* base = weights + static_cast<size_t>(row) * row_stride;
    const int part = lane >> 4;
    float accumulators[CASCADE_MAX_BATCH];
    for (int token = 0; token < tokens; ++token) accumulators[token] = 0.0f;
    for (int block = 0; block < blocks_per_row; ++block) {
        const uint8_t* source = base + static_cast<size_t>(block) * 210;
        const float delta = cascade_half_at(source, 208);
        for (int half_index = 0; half_index < 2; ++half_index) {
            const uint8_t* low_bits = source + half_index * 64;
            const uint8_t* high_bits = source + 128 + half_index * 32;
            const int8_t* scales = reinterpret_cast<const int8_t*>(source + 192 + half_index * 8);
            const uint8_t first = low_bits[lane];
            const uint8_t second = low_bits[lane + 32];
            const uint8_t bits = high_bits[lane];
            const float w1 = delta * static_cast<float>(scales[part]) * static_cast<float>(static_cast<int>((first & 0x0f) | ((bits & 3) << 4)) - 32);
            const float w2 = delta * static_cast<float>(scales[2 + part]) * static_cast<float>(static_cast<int>((second & 0x0f) | (((bits >> 2) & 3) << 4)) - 32);
            const float w3 = delta * static_cast<float>(scales[4 + part]) * static_cast<float>(static_cast<int>((first >> 4) | (((bits >> 4) & 3) << 4)) - 32);
            const float w4 = delta * static_cast<float>(scales[6 + part]) * static_cast<float>(static_cast<int>((second >> 4) | (((bits >> 6) & 3) << 4)) - 32);
            const size_t offset = static_cast<size_t>(block) * 256 + half_index * 128 + lane;
            for (int token = 0; token < tokens; ++token) {
                const float* values = x + static_cast<size_t>(token) * in_dim + offset;
                accumulators[token] += w1 * values[0] + w2 * values[32] + w3 * values[64] + w4 * values[96];
            }
        }
    }
    for (int token = 0; token < tokens; ++token) {
        const float total = cascade_warp_reduce(accumulators[token]);
        if (lane == 0) y[static_cast<size_t>(token) * rows + row] = total;
    }
}

#if !defined(__HIPCC__) && !defined(__HIP_PLATFORM_AMD__)
// Tensor-core prompt batches (Volta and newer): a block takes 64 weight rows and 64 tokens, dequantizes half a
// K-quant superblock of each row to fp16 in shared memory, converts the matching activations, and multiplies the
// tiles with WMMA 16x16x16 into fp32 accumulators. Each weight block is decoded once per 64 tokens and the products
// run on the tensor cores instead of the CUDA cores.
#define CASCADE_MMA_ROWS 64
#define CASCADE_MMA_TOKENS 64
#define CASCADE_MMA_DEPTH 128
#define CASCADE_MMA_STRIDE (CASCADE_MMA_DEPTH + 8)
#define CASCADE_MMA_MIN_TOKENS 16

// One 32-value group of a Q4_K block: scale and minimum from the packed 6-bit table, one nibble per value.
__device__ __forceinline__ void cascade_q4k_group(const uint8_t* block, int group, half* out) {
    uint8_t scale, minimum;
    cascade_scale_min_k4(group, block + 4, &scale, &minimum);
    const float d = cascade_half_at(block, 0) * static_cast<float>(scale);
    const float m = cascade_half_at(block, 2) * static_cast<float>(minimum);
    const uint8_t* bytes = block + 16 + (group >> 1) * 32;
    const int shift = (group & 1) * 4;
#pragma unroll
    for (int l = 0; l < 32; ++l) out[l] = __float2half(static_cast<float>((bytes[l] >> shift) & 0x0f) * d - m);
}

// One 32-value group of a Q6_K block, the same bits `cascade_q6k_gemm` reads: four low bits, two high bits, minus 32.
__device__ __forceinline__ void cascade_q6k_group(const uint8_t* block, int group, half* out) {
    const int half_index = group >> 2;
    const int quarter = group & 3;
    const uint8_t* low = block + half_index * 64 + (quarter & 1) * 32;
    const uint8_t* high = block + 128 + half_index * 32;
    const int8_t* scales = reinterpret_cast<const int8_t*>(block + 192 + half_index * 8);
    const float d = cascade_half_at(block, 208);
    const int nibble_shift = (quarter >> 1) * 4;
    const int high_shift = quarter * 2;
#pragma unroll
    for (int l = 0; l < 32; ++l) {
        const int q = static_cast<int>(((low[l] >> nibble_shift) & 0x0f) | (((high[l] >> high_shift) & 3) << 4)) - 32;
        out[l] = __float2half(d * static_cast<float>(scales[quarter * 2 + (l >> 4)]) * static_cast<float>(q));
    }
}

template <int KIND>
__device__ __forceinline__ void cascade_small_group(const uint8_t* block, half* out) {
    const float d = cascade_half_at(block, 0);
    uint32_t high = 0;
    if (KIND == 6) {
        high = static_cast<uint32_t>(block[2]) | (static_cast<uint32_t>(block[3]) << 8) | (static_cast<uint32_t>(block[4]) << 16) | (static_cast<uint32_t>(block[5]) << 24);
    }
#pragma unroll
    for (int l = 0; l < 32; ++l) {
        int q;
        if (KIND == 8) {
            q = static_cast<int>(reinterpret_cast<const int8_t*>(block + 2)[l]);
        } else {
            const uint8_t byte = block[(KIND == 6 ? 6 : 2) + (l & 15)];
            q = (l < 16) ? (byte & 0x0f) : (byte >> 4);
            q = (KIND == 6) ? (q | static_cast<int>(((high >> l) & 1u) << 4)) - 16 : q - 8;
        }
        out[l] = __float2half(d * static_cast<float>(q));
    }
}

template <int KIND>
__global__ void __launch_bounds__(256) cascade_quant_gemm_mma(const uint8_t* weights, size_t row_stride, const float* x, float* y, int rows, int blocks_per_row, int in_dim, int tokens) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    __shared__ __align__(32) half tile_w[CASCADE_MMA_ROWS][CASCADE_MMA_STRIDE];
    __shared__ __align__(32) half tile_x[CASCADE_MMA_TOKENS][CASCADE_MMA_STRIDE];
    __shared__ __align__(32) float tile_out[8][16 * 16];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = blockIdx.x * CASCADE_MMA_ROWS;
    const int token0 = blockIdx.y * CASCADE_MMA_TOKENS;
    // Eight warps over a 4x4 grid of 16x16 output tiles: one row tile and two token tiles each.
    const int row_tile = warp >> 1;
    const int token_tile = (warp & 1) * 2;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2];
    wmma::fill_fragment(acc[0], 0.0f);
    wmma::fill_fragment(acc[1], 0.0f);
    // Filling: thread t decodes 32 values of row t/4 (four groups make the 128-value depth).
    const int fill_row = threadIdx.x >> 2;
    const int fill_group = threadIdx.x & 3;
    const int block_bytes = KIND == 12 ? 144 : (KIND == 14 ? 210 : (KIND == 2 ? 18 : (KIND == 6 ? 22 : 34)));
    for (int step = 0; step < in_dim / CASCADE_MMA_DEPTH; ++step) {
        const int block = (KIND == 12 || KIND == 14) ? (step >> 1) : (step * 4 + fill_group);
        const int group = (step & 1) * 4 + fill_group;
        half* wdst = &tile_w[fill_row][fill_group * 32];
        if (row0 + fill_row < rows) {
            const uint8_t* source = weights + static_cast<size_t>(row0 + fill_row) * row_stride + static_cast<size_t>(block) * block_bytes;
            if (KIND == 12) {
                cascade_q4k_group(source, group, wdst);
            } else if (KIND == 14) {
                cascade_q6k_group(source, group, wdst);
            } else {
                cascade_small_group<KIND>(source, wdst);
            }
        } else {
#pragma unroll
            for (int l = 0; l < 32; ++l) wdst[l] = __float2half(0.0f);
        }
        const int k0 = step * CASCADE_MMA_DEPTH;
        for (int index = threadIdx.x; index < CASCADE_MMA_TOKENS * (CASCADE_MMA_DEPTH / 4); index += blockDim.x) {
            const int token = index / (CASCADE_MMA_DEPTH / 4);
            const int column = (index % (CASCADE_MMA_DEPTH / 4)) * 4;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (token0 + token < tokens) v = *reinterpret_cast<const float4*>(x + static_cast<size_t>(token0 + token) * in_dim + k0 + column);
            half* xdst = &tile_x[token][column];
            xdst[0] = __float2half(v.x);
            xdst[1] = __float2half(v.y);
            xdst[2] = __float2half(v.z);
            xdst[3] = __float2half(v.w);
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < CASCADE_MMA_DEPTH; k += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
            wmma::load_matrix_sync(a, &tile_w[row_tile * 16][k], CASCADE_MMA_STRIDE);
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                // Tokens are stored token-major, which is the activation matrix (depth by tokens) in column order.
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b;
                wmma::load_matrix_sync(b, &tile_x[(token_tile + t) * 16][k], CASCADE_MMA_STRIDE);
                wmma::mma_sync(acc[t], a, b, acc[t]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        wmma::store_matrix_sync(tile_out[warp], acc[t], 16, wmma::mem_row_major);
        __syncwarp();
        // Consecutive lanes take consecutive rows, which are adjacent in `y` (token-major).
        for (int index = lane; index < 256; index += 32) {
            const int r = index & 15;
            const int c = index >> 4;
            const int row = row0 + row_tile * 16 + r;
            const int token = token0 + (token_tile + t) * 16 + c;
            if (row < rows && token < tokens) y[static_cast<size_t>(token) * rows + row] = tile_out[warp][r * 16 + c];
        }
        __syncwarp();
    }
#endif
}

// Whether the tensor-core path may run: a Volta or newer device, and `CASCADE_CUDA_MMA` not set to `off`.
static int cascade_mma_ready() {
    static int ready = -1;
    if (ready < 0) {
        const char* setting = std::getenv("CASCADE_CUDA_MMA");
        int device = 0;
        int major = 0;
        const bool allowed = !setting || std::strcmp(setting, "off") != 0;
        ready = allowed && cudaGetDevice(&device) == cudaSuccess && cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess && major >= 7 ? 1 : 0;
    }
    return ready;
}
#endif

extern "C" int cascade_cuda_quant_gemm(
    void* stream,
    int kind,
    const void* weights,
    size_t row_stride,
    const float* x,
    float* y,
    int rows,
    int in_dim,
    int tokens,
    int warps) {
    if (!weights || !x || !y || rows <= 0 || in_dim <= 0 || tokens <= 0) return cudaErrorInvalidValue;
    if (warps < 1) warps = 1;
    if (warps * 32 > CASCADE_MAX_BLOCK_THREADS) warps = CASCADE_MAX_BLOCK_THREADS / 32;
    const uint8_t* base = reinterpret_cast<const uint8_t*>(weights);
    const int threads = warps * 32;
    const int grid = (rows + warps - 1) / warps;
    cudaStream_t handle = reinterpret_cast<cudaStream_t>(stream);
#if !defined(__HIPCC__) && !defined(__HIP_PLATFORM_AMD__)
    if (tokens >= CASCADE_MMA_MIN_TOKENS && (in_dim % 256) == 0 && (kind == 12 || kind == 14) && cascade_mma_ready()) {
        const dim3 tiles((rows + CASCADE_MMA_ROWS - 1) / CASCADE_MMA_ROWS, (tokens + CASCADE_MMA_TOKENS - 1) / CASCADE_MMA_TOKENS);
        if (kind == 12) {
            cascade_quant_gemm_mma<12><<<tiles, 256, 0, handle>>>(base, row_stride, x, y, rows, in_dim / 256, in_dim, tokens);
        } else {
            cascade_quant_gemm_mma<14><<<tiles, 256, 0, handle>>>(base, row_stride, x, y, rows, in_dim / 256, in_dim, tokens);
        }
        return cudaGetLastError();
    }
    if (tokens >= CASCADE_MMA_MIN_TOKENS && (in_dim % CASCADE_MMA_DEPTH) == 0 && (kind == 2 || kind == 6 || kind == 8) && cascade_mma_ready()) {
        const dim3 tiles((rows + CASCADE_MMA_ROWS - 1) / CASCADE_MMA_ROWS, (tokens + CASCADE_MMA_TOKENS - 1) / CASCADE_MMA_TOKENS);
        const int blocks = in_dim / 32;
        if (kind == 2) {
            cascade_quant_gemm_mma<2><<<tiles, 256, 0, handle>>>(base, row_stride, x, y, rows, blocks, in_dim, tokens);
        } else if (kind == 6) {
            cascade_quant_gemm_mma<6><<<tiles, 256, 0, handle>>>(base, row_stride, x, y, rows, blocks, in_dim, tokens);
        } else {
            cascade_quant_gemm_mma<8><<<tiles, 256, 0, handle>>>(base, row_stride, x, y, rows, blocks, in_dim, tokens);
        }
        return cudaGetLastError();
    }
#endif
    if ((((kind == 12 || kind == 14) && (in_dim % 256) == 0) || ((kind == 6 || kind == 8) && (in_dim % 32) == 0)) && !cascade_float_gemv_requested()) {
        const cudaError_t rc = cascade_kquant_gemv_dp4a(handle, kind, base, row_stride, x, y, rows, in_dim, warps, grid, threads, tokens);
        if (rc != cudaErrorInvalidValue) return rc;
    }
    if (tokens <= CASCADE_MAX_BATCH && (in_dim % 256) == 0 && (kind == 12 || kind == 14)) {
        if (kind == 12) {
            cascade_q4k_gemm<<<grid, threads, 0, handle>>>(base, row_stride, x, y, rows, in_dim / 256, in_dim, tokens);
        } else {
            cascade_q6k_gemm<<<grid, threads, 0, handle>>>(base, row_stride, x, y, rows, in_dim / 256, in_dim, tokens);
        }
        return cudaGetLastError();
    }
    const dim3 batch(grid, tokens);
    const int groups = in_dim / 32;
    if (kind == 2 && (in_dim % 32) == 0) {
        cascade_q4_0_gemv_blocks<<<batch, threads, 0, handle>>>(base, row_stride, x, y, rows, groups);
        return cudaGetLastError();
    }
    if (kind == 8 && (in_dim % 32) == 0) {
        cascade_q8_0_gemv<<<batch, threads, 0, handle>>>(base, row_stride, x, y, rows, groups);
        return cudaGetLastError();
    }
    const int block = cascade_group_block(kind);
    if (block != 0 && (in_dim % block) == 0 && kind != 10 && kind != 11) {
        switch (kind) {
#define CASCADE_BATCH_CASE(K) case K: cascade_group_gemv<K><<<batch, threads, 0, handle>>>(base, row_stride, x, y, rows, groups); return cudaGetLastError();
            CASCADE_BATCH_CASE(3) CASCADE_BATCH_CASE(6) CASCADE_BATCH_CASE(7)
            CASCADE_BATCH_CASE(20) CASCADE_BATCH_CASE(23) CASCADE_BATCH_CASE(30) CASCADE_BATCH_CASE(34) CASCADE_BATCH_CASE(35)
            CASCADE_BATCH_CASE(39) CASCADE_BATCH_CASE(40) CASCADE_BATCH_CASE(41) CASCADE_BATCH_CASE(42) CASCADE_BATCH_CASE(43)
#undef CASCADE_BATCH_CASE
            default: break;
        }
    }
    for (int token = 0; token < tokens; ++token) {
        const int rc = cascade_cuda_quant_gemv(stream, kind, weights, row_stride, x + static_cast<size_t>(token) * in_dim, y + static_cast<size_t>(token) * rows, rows, in_dim, 0, warps);
        if (rc != cudaSuccess) return rc;
    }
    return cudaSuccess;
}

__global__ void cascade_rms_norm_rows_kernel(const float* x, const float* weight, float* out, int n, float eps) {
    __shared__ float shared[256];
    const size_t base = static_cast<size_t>(blockIdx.x) * n;
    float partial = 0.0f;
    for (int index = threadIdx.x; index < n; index += blockDim.x) {
        const float value = x[base + index];
        partial += value * value;
    }
    shared[threadIdx.x] = partial;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) shared[threadIdx.x] += shared[threadIdx.x + stride];
        __syncthreads();
    }
    const float scale = rsqrtf(shared[0] / static_cast<float>(n) + eps);
    for (int index = threadIdx.x; index < n; index += blockDim.x) {
        out[base + index] = x[base + index] * scale * weight[index];
    }
}

extern "C" int cascade_cuda_rms_norm_rows(void* stream, const float* x, const float* weight, float* out, int n, int tokens, float eps) {
    if (!x || !weight || !out || n <= 0 || tokens <= 0) return cudaErrorInvalidValue;
    cascade_rms_norm_rows_kernel<<<tokens, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(x, weight, out, n, eps);
    return cudaGetLastError();
}

__global__ void cascade_rope_rows_kernel(float* data, int tokens, int heads, int head_dim, const float* sine, const float* cosine, int interleaved) {
    const int half = head_dim >> 1;
    const int per_token = heads * half;
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= tokens * per_token) return;
    const int token = index / per_token;
    const int rest = index % per_token;
    const int head = rest / half;
    const int position = rest % half;
    const float s = sine[token * half + position];
    const float c = cosine[token * half + position];
    float* base = data + static_cast<size_t>(token) * heads * head_dim + head * head_dim;
    const int first = interleaved ? position * 2 : position;
    const int second = interleaved ? position * 2 + 1 : position + half;
    const float left = base[first];
    const float right = base[second];
    base[first] = left * c - right * s;
    base[second] = left * s + right * c;
}

extern "C" int cascade_cuda_rope_rows(void* stream, float* data, int tokens, int heads, int head_dim, const float* sine, const float* cosine, int interleaved) {
    if (!data || !sine || !cosine || tokens <= 0 || heads <= 0 || head_dim <= 0 || (head_dim & 1) != 0) return cudaErrorInvalidValue;
    const int total = tokens * heads * (head_dim >> 1);
    const int block = 128;
    const int grid = (total + block - 1) / block;
    cascade_rope_rows_kernel<<<grid, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(data, tokens, heads, head_dim, sine, cosine, interleaved);
    return cudaGetLastError();
}

__global__ void cascade_kv_append_rows_kernel(half* keys, half* values, const float* k, const float* v, int position, int kv_dim, int total) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= total) return;
    const size_t slot = static_cast<size_t>(position) * kv_dim + index;
    keys[slot] = __float2half(k[index]);
    values[slot] = __float2half(v[index]);
}

extern "C" int cascade_cuda_kv_append_rows(void* stream, void* keys, void* values, const float* k, const float* v, int position, int kv_dim, int tokens) {
    if (!keys || !values || !k || !v || position < 0 || kv_dim <= 0 || tokens <= 0) return cudaErrorInvalidValue;
    const int total = kv_dim * tokens;
    const int block = 256;
    const int grid = (total + block - 1) / block;
    cascade_kv_append_rows_kernel<<<grid, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<half*>(keys), reinterpret_cast<half*>(values), k, v, position, kv_dim, total);
    return cudaGetLastError();
}

__global__ void cascade_attention_rows_kernel(
    const float* q,
    const half* keys,
    const half* values,
    float* out,
    float* scores,
    int heads,
    int first_token,
    int first_position,
    int group,
    int head_dim,
    int kv_dim,
    int capacity) {
    __shared__ float shared[128];
    const int local = blockIdx.x / heads;
    const int head = blockIdx.x % heads;
    const int token = first_token + local;
    const int length = first_position + token + 1;
    const int kv_head = head / group;
    const size_t slot = static_cast<size_t>(token) * heads + head;
    const float* query = q + slot * head_dim;
    float* score = scores + static_cast<size_t>(blockIdx.x) * capacity;
    const float scale = rsqrtf(static_cast<float>(head_dim));

    float local_peak = -INFINITY;
    for (int position = threadIdx.x; position < length; position += blockDim.x) {
        const half* key = keys + static_cast<size_t>(position) * kv_dim + kv_head * head_dim;
        const float sum = cascade_half_dot(query, key, head_dim) * scale;
        score[position] = sum;
        local_peak = fmaxf(local_peak, sum);
    }
    shared[threadIdx.x] = local_peak;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) shared[threadIdx.x] = fmaxf(shared[threadIdx.x], shared[threadIdx.x + stride]);
        __syncthreads();
    }
    const float peak = shared[0];
    __syncthreads();

    float local_total = 0.0f;
    for (int position = threadIdx.x; position < length; position += blockDim.x) {
        const float value = __expf(score[position] - peak);
        score[position] = value;
        local_total += value;
    }
    shared[threadIdx.x] = local_total;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) shared[threadIdx.x] += shared[threadIdx.x + stride];
        __syncthreads();
    }
    const float inverse = shared[0] > 0.0f ? 1.0f / shared[0] : 0.0f;
    __syncthreads();

    cascade_attention_mix(values + kv_head * head_dim, score, out + static_cast<size_t>(slot * head_dim), shared, length, head_dim, kv_dim, inverse);
}

extern "C" int cascade_cuda_attention_rows(
    void* stream,
    const float* q,
    const void* keys,
    const void* values,
    float* out,
    float* scores,
    int heads,
    int heads_kv,
    int head_dim,
    int first_token,
    int tokens,
    int first_position,
    int capacity) {
    if (!q || !keys || !values || !out || !scores) return cudaErrorInvalidValue;
    if (heads <= 0 || heads_kv <= 0 || head_dim <= 0 || tokens <= 0 || first_token < 0 || first_position < 0 || heads % heads_kv != 0) return cudaErrorInvalidValue;
    if (first_position + first_token + tokens > capacity) return cudaErrorInvalidValue;
    cascade_attention_rows_kernel<<<tokens * heads, 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        q,
        reinterpret_cast<const half*>(keys),
        reinterpret_cast<const half*>(values),
        out,
        scores,
        heads,
        first_token,
        first_position,
        heads / heads_kv,
        head_dim,
        heads_kv * head_dim,
        capacity);
    return cudaGetLastError();
}

// Compressed key/value cache. Each layer has two buffers: `packed` holds the 4- or 8-bit steps of every row, and
// `steps` holds each group's step size and minimum (as two halves), then one tag per window slot, then a
// half-precision window with the first CASCADE_KV_FIRST positions and the newest CASCADE_KV_WINDOW. A row is cut into
// groups of 32 values, each turned by an orthonormal Walsh-Hadamard transform so a few large channels do not set the
// step size. A window slot is read only when its tag names the position being read, so a cache cut back to an earlier
// length never reads a row written after the cut. The layout matches the wgpu backend's.
#define CASCADE_KV_FIRST 4
#define CASCADE_KV_WINDOW 128
#define CASCADE_KV_NO_SLOT 0xffffffffu

__device__ __forceinline__ float cascade_hadamard(int i, int j) {
    return (__popc(i & j) & 1) ? -0.17677669529663687f : 0.17677669529663687f;
}

__device__ __forceinline__ uint32_t* cascade_kv_tags(uint32_t* steps, int capacity, int kv_dim) {
    return steps + 2 * static_cast<size_t>(capacity) * (kv_dim / 32);
}

__device__ __forceinline__ half* cascade_kv_window(uint32_t* steps, int capacity, int kv_dim) {
    return reinterpret_cast<half*>(cascade_kv_tags(steps, capacity, kv_dim) + CASCADE_KV_WINDOW);
}

/// One thread packs one group of 32 values of one token's key (which 0) or value (which 1).
__global__ void cascade_kv_append_packed_kernel(uint32_t* packed, uint32_t* steps, const float* k, const float* v, int position, int kv_dim, int tokens, int capacity, int bits) {
    const int groups = kv_dim / 32;
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= tokens * 2 * groups) return;
    const int token = index / (2 * groups);
    const int which = (index / groups) % 2;
    const int group = index % groups;
    const int pos = position + token;
    const float* source = (which == 0 ? k : v) + static_cast<size_t>(token) * kv_dim + group * 32;
    float values[32];
    for (int i = 0; i < 32; ++i) values[i] = source[i];

    const int slot = pos < CASCADE_KV_FIRST ? pos : CASCADE_KV_FIRST + pos % CASCADE_KV_WINDOW;
    half* window = cascade_kv_window(steps, capacity, kv_dim) + (static_cast<size_t>(which) * (CASCADE_KV_FIRST + CASCADE_KV_WINDOW) + slot) * kv_dim + group * 32;
    // One append longer than the window would have two positions write one slot at once: only the newest keeps it.
    if (pos < CASCADE_KV_FIRST || token + CASCADE_KV_WINDOW >= tokens) {
        for (int i = 0; i < 32; ++i) window[i] = __float2half(values[i]);
        if (pos >= CASCADE_KV_FIRST && which == 0 && group == 0) cascade_kv_tags(steps, capacity, kv_dim)[pos % CASCADE_KV_WINDOW] = static_cast<uint32_t>(pos) + 1u;
    }
    for (int span = 1; span < 32; span <<= 1) {
        for (int start = 0; start < 32; start += span * 2) {
            for (int i = start; i < start + span; ++i) {
                const float a = values[i];
                const float b = values[i + span];
                values[i] = a + b;
                values[i + span] = a - b;
            }
        }
    }
    float low = INFINITY;
    float high = -INFINITY;
    for (int i = 0; i < 32; ++i) {
        values[i] *= 0.17677669529663687f;
        low = fminf(low, values[i]);
        high = fmaxf(high, values[i]);
    }
    const float levels = bits == 8 ? 255.0f : 15.0f;
    const half low_half = __float2half(low);
    const half step_half = __float2half((high - low) / levels);
    const float rounded_low = __half2float(low_half);
    const float step = __half2float(step_half);
    const float inverse = step > 0.0f ? 1.0f / step : 0.0f;
    const size_t row = (static_cast<size_t>(which) * capacity + pos) * groups + group;
    steps[row] = static_cast<uint32_t>(__half_as_ushort(step_half)) | (static_cast<uint32_t>(__half_as_ushort(low_half)) << 16);
    const int per_word = 32 / bits;
    for (int word = 0; word < bits; ++word) {
        uint32_t packed_word = 0;
        for (int n = 0; n < per_word; ++n) {
            const float level = fminf(fmaxf(roundf((values[word * per_word + n] - rounded_low) * inverse), 0.0f), levels);
            packed_word |= static_cast<uint32_t>(level) << (n * bits);
        }
        packed[row * bits + word] = packed_word;
    }
}

extern "C" int cascade_cuda_kv_append_packed(void* stream, void* packed, void* steps, const float* k, const float* v, int position, int kv_dim, int tokens, int capacity, int bits) {
    if (!packed || !steps || !k || !v || position < 0 || kv_dim <= 0 || kv_dim % 32 != 0 || tokens <= 0 || (bits != 4 && bits != 8)) return cudaErrorInvalidValue;
    if (position + tokens > capacity) return cudaErrorInvalidValue;
    const int total = tokens * 2 * (kv_dim / 32);
    const int block = 64;
    const int grid = (total + block - 1) / block;
    cascade_kv_append_packed_kernel<<<grid, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<uint32_t*>(packed), reinterpret_cast<uint32_t*>(steps), k, v, position, kv_dim, tokens, capacity, bits);
    return cudaGetLastError();
}

/// The half-precision window slot holding `pos`, or CASCADE_KV_NO_SLOT when the packed row must be read.
__device__ __forceinline__ uint32_t cascade_kv_slot(const uint32_t* tags, int pos, int length) {
    if (pos < CASCADE_KV_FIRST) return static_cast<uint32_t>(pos);
    const int slot = pos % CASCADE_KV_WINDOW;
    if (pos + CASCADE_KV_WINDOW >= length && tags[slot] == static_cast<uint32_t>(pos) + 1u) return static_cast<uint32_t>(CASCADE_KV_FIRST + slot);
    return CASCADE_KV_NO_SLOT;
}

__device__ __forceinline__ float cascade_kv_level(const uint32_t* packed, size_t row, int j, int bits) {
    const int per_word = 32 / bits;
    const uint32_t word = packed[row * bits + j / per_word];
    return static_cast<float>((word >> ((j % per_word) * bits)) & ((1u << bits) - 1u));
}

__device__ __forceinline__ float2 cascade_kv_step(const uint32_t* steps, size_t row) {
    const uint32_t both = steps[row];
    return make_float2(__half2float(__ushort_as_half(static_cast<unsigned short>(both & 0xffffu))), __half2float(__ushort_as_half(static_cast<unsigned short>(both >> 16))));
}

/// Attention for one head of one token over the compressed cache (one block of 128 threads). A packed key group is
/// scored against the turned query, since turning both sides keeps their dot product; packed values are summed turned
/// and turned back once at the end. Head sizes are multiples of 32, at most 256.
__global__ void cascade_attention_packed_kernel(
    const float* q,
    const uint32_t* packed,
    uint32_t* steps,
    float* out,
    float* scores,
    int heads,
    int first_token,
    int first_position,
    int group,
    int head_dim,
    int kv_dim,
    int capacity,
    int kv_capacity,
    int bits) {
    __shared__ float shared[128];
    __shared__ float turned[256];
    __shared__ float summed[256];
    const int local = blockIdx.x / heads;
    const int head = blockIdx.x % heads;
    const int token = first_token + local;
    const int length = first_position + token + 1;
    const int kv_head = head / group;
    const int groups = kv_dim / 32;
    const int first_group = kv_head * head_dim / 32;
    const size_t slot = static_cast<size_t>(token) * heads + head;
    const float* query = q + slot * head_dim;
    float* score = scores + static_cast<size_t>(blockIdx.x) * capacity;
    const float scale = rsqrtf(static_cast<float>(head_dim));
    const uint32_t* tags = cascade_kv_tags(steps, kv_capacity, kv_dim);
    const half* window = cascade_kv_window(steps, kv_capacity, kv_dim);
    const size_t window_rows = CASCADE_KV_FIRST + CASCADE_KV_WINDOW;

    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        const int base = i - i % 32;
        float sum = 0.0f;
        for (int j = 0; j < 32; ++j) sum += cascade_hadamard(i % 32, j) * query[base + j];
        turned[i] = sum;
    }
    __syncthreads();

    float local_peak = -INFINITY;
    for (int position = threadIdx.x; position < length; position += blockDim.x) {
        const uint32_t at = cascade_kv_slot(tags, position, length);
        float sum = 0.0f;
        if (at != CASCADE_KV_NO_SLOT) {
            const half* key = window + static_cast<size_t>(at) * kv_dim + kv_head * head_dim;
            for (int index = 0; index < head_dim; ++index) sum += query[index] * __half2float(key[index]);
        } else {
            for (int g = 0; g < head_dim / 32; ++g) {
                const size_t row = static_cast<size_t>(position) * groups + first_group + g;
                const float2 step = cascade_kv_step(steps, row);
                float dot = 0.0f;
                float total = 0.0f;
                for (int j = 0; j < 32; ++j) {
                    const float t = turned[g * 32 + j];
                    dot += t * cascade_kv_level(packed, row, j, bits);
                    total += t;
                }
                sum += dot * step.x + total * step.y;
            }
        }
        sum *= scale;
        score[position] = sum;
        local_peak = fmaxf(local_peak, sum);
    }
    shared[threadIdx.x] = local_peak;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) shared[threadIdx.x] = fmaxf(shared[threadIdx.x], shared[threadIdx.x + stride]);
        __syncthreads();
    }
    const float peak = shared[0];
    __syncthreads();

    float local_total = 0.0f;
    for (int position = threadIdx.x; position < length; position += blockDim.x) {
        const float value = __expf(score[position] - peak);
        score[position] = value;
        local_total += value;
    }
    shared[threadIdx.x] = local_total;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) shared[threadIdx.x] += shared[threadIdx.x + stride];
        __syncthreads();
    }
    const float inverse = shared[0] > 0.0f ? 1.0f / shared[0] : 0.0f;
    __syncthreads();

    for (int index = threadIdx.x; index < head_dim; index += blockDim.x) {
        float plain = 0.0f;
        float turned_sum = 0.0f;
        const int g = index / 32;
        for (int position = 0; position < length; ++position) {
            const float weight = score[position];
            const uint32_t at = cascade_kv_slot(tags, position, length);
            if (at != CASCADE_KV_NO_SLOT) {
                plain += weight * __half2float(window[(window_rows + at) * kv_dim + kv_head * head_dim + index]);
            } else {
                const size_t row = (static_cast<size_t>(kv_capacity) + position) * groups + first_group + g;
                const float2 step = cascade_kv_step(steps, row);
                turned_sum += weight * (step.y + cascade_kv_level(packed, row, index % 32, bits) * step.x);
            }
        }
        out[slot * head_dim + index] = plain * inverse;
        summed[index] = turned_sum * inverse;
    }
    __syncthreads();
    for (int index = threadIdx.x; index < head_dim; index += blockDim.x) {
        const int base = index - index % 32;
        float sum = 0.0f;
        for (int j = 0; j < 32; ++j) sum += cascade_hadamard(index % 32, j) * summed[base + j];
        out[slot * head_dim + index] += sum;
    }
}

extern "C" int cascade_cuda_attention_packed(
    void* stream,
    const float* q,
    const void* packed,
    void* steps,
    float* out,
    float* scores,
    int heads,
    int heads_kv,
    int head_dim,
    int first_token,
    int tokens,
    int first_position,
    int capacity,
    int kv_capacity,
    int bits) {
    if (!q || !packed || !steps || !out || !scores) return cudaErrorInvalidValue;
    if (heads <= 0 || heads_kv <= 0 || head_dim <= 0 || head_dim % 32 != 0 || head_dim > 256 || tokens <= 0 || first_token < 0 || first_position < 0 || heads % heads_kv != 0) return cudaErrorInvalidValue;
    if ((bits != 4 && bits != 8) || first_position + first_token + tokens > capacity || first_position + first_token + tokens > kv_capacity) return cudaErrorInvalidValue;
    cascade_attention_packed_kernel<<<tokens * heads, 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        q,
        reinterpret_cast<const uint32_t*>(packed),
        reinterpret_cast<uint32_t*>(steps),
        out,
        scores,
        heads,
        first_token,
        first_position,
        heads / heads_kv,
        head_dim,
        heads_kv * head_dim,
        capacity,
        kv_capacity,
        bits);
    return cudaGetLastError();
}

template <typename T> __device__ __forceinline__ float cascade_load_float(const T* p, size_t i);
template <> __device__ __forceinline__ float cascade_load_float<float>(const float* p, size_t i) { return p[i]; }
template <> __device__ __forceinline__ float cascade_load_float<half>(const half* p, size_t i) { return __half2float(p[i]); }

template <typename TB, bool AT, bool BT>
__global__ void cascade_train_gemm_kernel(const float* A, const TB* B, float* C, int M, int N, int K, int lda, int ldb) {
    __shared__ float As[16][64];
    __shared__ float Bs[16][64];
    const int tid = threadIdx.x;
    const int tx = tid & 15;
    const int ty = tid >> 4;
    const int row0 = blockIdx.y * 64;
    const int col0 = blockIdx.x * 64;
    float acc[4][4];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
    for (int k0 = 0; k0 < K; k0 += 16) {
        for (int i = tid; i < 1024; i += 256) {
            int m, k;
            if (AT) { k = i >> 6; m = i & 63; } else { m = i >> 4; k = i & 15; }
            const int gm = row0 + m;
            const int gk = k0 + k;
            float v = 0.0f;
            if (gm < M && gk < K) v = AT ? A[static_cast<size_t>(gk) * lda + gm] : A[static_cast<size_t>(gm) * lda + gk];
            As[k][m] = v;
        }
        for (int i = tid; i < 1024; i += 256) {
            int n, k;
            if (BT) { n = i >> 4; k = i & 15; } else { k = i >> 6; n = i & 63; }
            const int gn = col0 + n;
            const int gk = k0 + k;
            float v = 0.0f;
            if (gn < N && gk < K) v = BT ? cascade_load_float<TB>(B, static_cast<size_t>(gn) * ldb + gk) : cascade_load_float<TB>(B, static_cast<size_t>(gk) * ldb + gn);
            Bs[k][n] = v;
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            float a[4], b[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = As[k][ty * 4 + i];
            #pragma unroll
            for (int j = 0; j < 4; ++j) b[j] = Bs[k][tx * 4 + j];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }
    for (int i = 0; i < 4; ++i) {
        const int r = row0 + ty * 4 + i;
        if (r >= M) continue;
        for (int j = 0; j < 4; ++j) {
            const int c = col0 + tx * 4 + j;
            if (c < N) C[static_cast<size_t>(r) * N + c] = acc[i][j];
        }
    }
}

extern "C" int cascade_cuda_train_gemm(void* stream, int mode, int half_b, const float* a, const void* b, float* c, int m, int n, int k, int lda, int ldb) {
    if (!a || !b || !c || m <= 0 || n <= 0 || k <= 0) return cudaErrorInvalidValue;
    dim3 grid((n + 63) / 64, (m + 63) / 64);
    cudaStream_t handle = reinterpret_cast<cudaStream_t>(stream);
    const float* bf = reinterpret_cast<const float*>(b);
    const half* bh = reinterpret_cast<const half*>(b);
    switch (mode * 2 + (half_b ? 1 : 0)) {
        case 0: cascade_train_gemm_kernel<float, false, true><<<grid, 256, 0, handle>>>(a, bf, c, m, n, k, lda, ldb); break;
        case 1: cascade_train_gemm_kernel<half, false, true><<<grid, 256, 0, handle>>>(a, bh, c, m, n, k, lda, ldb); break;
        case 2: cascade_train_gemm_kernel<float, false, false><<<grid, 256, 0, handle>>>(a, bf, c, m, n, k, lda, ldb); break;
        case 3: cascade_train_gemm_kernel<half, false, false><<<grid, 256, 0, handle>>>(a, bh, c, m, n, k, lda, ldb); break;
        case 4: cascade_train_gemm_kernel<float, true, false><<<grid, 256, 0, handle>>>(a, bf, c, m, n, k, lda, ldb); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
