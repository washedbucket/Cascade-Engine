//! Compiles the GPU kernels in `cuda/cascade_kernels.cu` with nvcc (feature `cuda`) or hipcc (feature `rocm`) and links
//! them; without either feature it does nothing.

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

const WANTED_NVIDIA: [&str; 10] = ["75", "80", "86", "87", "89", "90", "100", "110", "120", "121"];

const WANTED_AMD: [&str; 8] = ["gfx906", "gfx908", "gfx90a", "gfx942", "gfx1030", "gfx1100", "gfx1101", "gfx1102"];

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let cuda = env::var_os("CARGO_FEATURE_CUDA").is_some();
    let rocm = env::var_os("CARGO_FEATURE_ROCM").is_some();
    if !cuda && !rocm {
        return;
    }
    assert!(!(cuda && rocm), "enable either the cuda feature or the rocm feature, not both");
    println!("cargo:rerun-if-changed=cuda/cascade_kernels.cu");
    println!("cargo:rerun-if-env-changed=CASCADE_CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=CASCADE_AMD_ARCH");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=ROCM_PATH");
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR is set by cargo"));
    let msvc = env::var("CARGO_CFG_TARGET_ENV").is_ok_and(|x| x == "msvc");
    let object = out_dir.join(if msvc { "cascade_kernels.obj" } else { "cascade_kernels.o" });
    let library = out_dir.join(if msvc { "cascade_cuda.lib" } else { "libcascade_cuda.a" });
    let source = Path::new("cuda").join("cascade_kernels.cu");

    if cuda {
        let mut nvcc = Command::new("nvcc");
        nvcc.args(["-O3", "-std=c++17", "--use_fast_math"]);
        match env::var("CASCADE_CUDA_ARCH") {
            Ok(arch) => {
                nvcc.arg("-arch").arg(arch);
            }
            Err(_) => {
                let available = nvidia_architectures();
                let selected: Vec<&str> =
                    WANTED_NVIDIA.iter().copied().filter(|x| available.iter().any(|y| y == x)).collect();
                assert!(!selected.is_empty(), "nvcc reported no architecture Cascade can target");
                for target in &selected {
                    nvcc.arg(format!("-gencode=arch=compute_{target},code=sm_{target}"));
                }
                let newest = selected.last().expect("at least one architecture");
                nvcc.arg(format!("-gencode=arch=compute_{newest},code=compute_{newest}"));
                println!("cargo:warning=Cascade GPU kernels built for sm_{}", selected.join(", sm_"));
            }
        }
        run(nvcc.arg("-c").arg(&source).arg("-o").arg(&object), "nvcc");
    } else {
        let mut hipcc = Command::new(hip_compiler());
        hipcc.args(["-O3", "-std=c++17", "-x", "hip", "-ffast-math"]);
        match env::var("CASCADE_AMD_ARCH") {
            Ok(arch) => {
                hipcc.arg(format!("--offload-arch={arch}"));
            }
            Err(_) => {
                for target in WANTED_AMD {
                    hipcc.arg(format!("--offload-arch={target}"));
                }
                println!("cargo:warning=Cascade GPU kernels built for {}", WANTED_AMD.join(", "));
            }
        }
        run(hipcc.arg("-c").arg(&source).arg("-o").arg(&object), "hipcc");
    }

    if msvc {
        let mut out_flag = std::ffi::OsString::from("/OUT:");
        out_flag.push(library.as_os_str());
        run(Command::new("lib.exe").arg("/NOLOGO").arg(out_flag).arg(&object), "lib.exe");
    } else {
        run(Command::new("ar").arg("crs").arg(&library).arg(&object), "ar");
    }
    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=cascade_cuda");

    if cuda {
        if let Some(cuda_path) = env::var_os("CUDA_PATH").map(PathBuf::from).or_else(nvcc_root) {
            let lib_dir = if msvc { cuda_path.join("lib").join("x64") } else { cuda_path.join("lib64") };
            println!("cargo:rustc-link-search=native={}", lib_dir.display());
        }
        println!("cargo:rustc-link-lib=dylib=cudart");
    } else {
        if let Some(rocm) = env::var_os("ROCM_PATH").map(PathBuf::from) {
            println!("cargo:rustc-link-search=native={}", rocm.join("lib").display());
        }
        println!("cargo:rustc-link-lib=dylib=amdhip64");
    }
    if !msvc {
        println!("cargo:rustc-link-lib=dylib=stdc++");
    }
}

fn hip_compiler() -> String {
    env::var("CASCADE_HIP_COMPILER").unwrap_or_else(|_| "hipcc".to_string())
}

/// The CUDA folder, taken from where `nvcc` sits on `PATH`, for linking `cudart` when `CUDA_PATH` is not set (the usual case on Linux).
fn nvcc_root() -> Option<PathBuf> {
    let path = env::var_os("PATH")?;
    let nvcc = env::split_paths(&path)
        .map(|dir| dir.join(if cfg!(windows) { "nvcc.exe" } else { "nvcc" }))
        .find(|file| file.is_file())?;
    let real = if cfg!(windows) { nvcc } else { nvcc.canonicalize().ok()? };
    Some(real.parent()?.parent()?.to_path_buf())
}

fn nvidia_architectures() -> Vec<String> {
    let Ok(output) = Command::new("nvcc").arg("--list-gpu-arch").output() else {
        return WANTED_NVIDIA.iter().map(|x| (*x).to_string()).collect();
    };
    if !output.status.success() {
        return WANTED_NVIDIA.iter().map(|x| (*x).to_string()).collect();
    }
    String::from_utf8_lossy(&output.stdout)
        .lines()
        .filter_map(|line| line.trim().strip_prefix("compute_").map(str::to_string))
        .collect()
}

fn run(command: &mut Command, what: &str) {
    let status = command.status().unwrap_or_else(|e| panic!("{what} is required for this feature: {e}"));
    assert!(status.success(), "{what} failed with {status}");
}
