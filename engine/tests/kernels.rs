//! Tests of kernel backends: the processor backend is always there, and a CUDA device query carries no secret data.

#[cfg(feature = "cuda")]
#[test]
fn cuda_device_query_has_no_secret_data() {
    if let Ok(device) = inference_engine::kernels::cuda::first_device() {
        assert!(!device.name.contains("OPENAI_API_KEY"));
        assert!(device.total_bytes >= device.free_bytes);
    }
}

#[test]
fn cpu_backend_is_available_without_gpu() {
    use inference_engine::kernels::KernelBackend;
    let backend = inference_engine::kernels::cpu::CpuBackend;
    assert!(backend.available());
    assert_eq!(backend.name(), "cpu-reference");
}
