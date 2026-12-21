//! The machine-dependent edge of the engine, after NetBSD's MI/MD split: everything else is portable Rust, and the
//! hand-written SIMD kernels are optional extras chosen here at run time. `CASCADE_CPU=generic` turns them all off,
//! like booting NetBSD's GENERIC kernel, so the path an uncommon processor (RISC-V, POWER, s390x, LoongArch, MIPS,
//! SPARC, 32-bit ARM) takes can be run and tested on any machine. `attach_report` prints what was found and what was
//! chosen in the style of NetBSD's autoconf messages in dmesg.

use serde::Serialize;
use std::sync::OnceLock;

/// Whether the portable kernels were asked for in place of the machine's SIMD ones.
pub fn generic() -> bool {
    static GENERIC: OnceLock<bool> = OnceLock::new();
    *GENERIC
        .get_or_init(|| std::env::var("CASCADE_CPU").is_ok_and(|value| value.trim().eq_ignore_ascii_case("generic")))
}

/// One attached device, as a line of the report and as data.
#[derive(Debug, Clone, Serialize)]
pub struct Attachment {
    pub device: String,
    pub parent: String,
    pub description: String,
}

impl Attachment {
    fn new(device: &str, parent: &str, description: impl Into<String>) -> Self {
        Self { device: device.to_string(), parent: parent.to_string(), description: description.into() }
    }

    pub fn line(&self) -> String {
        format!("{} at {}: {}", self.device, self.parent, self.description)
    }
}

/// The processor's instruction-set extensions the engine's kernels look for.
pub fn cpu_features() -> Vec<&'static str> {
    #[allow(unused_mut)]
    let mut out = Vec::new();
    #[cfg(target_arch = "x86_64")]
    for (name, present) in [
        ("sse4.2", std::arch::is_x86_feature_detected!("sse4.2")),
        ("avx2", std::arch::is_x86_feature_detected!("avx2")),
        ("fma", std::arch::is_x86_feature_detected!("fma")),
        ("f16c", std::arch::is_x86_feature_detected!("f16c")),
        ("avx512f", std::arch::is_x86_feature_detected!("avx512f")),
        ("avx512bw", std::arch::is_x86_feature_detected!("avx512bw")),
        ("avx512vnni", std::arch::is_x86_feature_detected!("avx512vnni")),
    ] {
        if present {
            out.push(name);
        }
    }
    #[cfg(target_arch = "aarch64")]
    for (name, present) in [
        ("neon", std::arch::is_aarch64_feature_detected!("neon")),
        ("dotprod", std::arch::is_aarch64_feature_detected!("dotprod")),
        ("fp16", std::arch::is_aarch64_feature_detected!("fp16")),
        ("i8mm", std::arch::is_aarch64_feature_detected!("i8mm")),
        ("sve", std::arch::is_aarch64_feature_detected!("sve")),
    ] {
        if present {
            out.push(name);
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    out.push("simd128");
    out
}

/// The kernel family the matrix products run on.
pub fn kernels() -> &'static str {
    if generic() {
        return "generic (portable Rust, forced by CASCADE_CPU=generic)";
    }
    #[cfg(target_arch = "x86_64")]
    {
        if super::quant::vnni512_available() {
            return "x86_64 AVX-512 VNNI";
        }
        if super::quant::avx2_available() {
            return "x86_64 AVX2+FMA";
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if super::quant::dotprod_available() {
            return "aarch64 NEON dot product";
        }
        return "aarch64 NEON";
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    return "wasm32 SIMD128";
    #[allow(unreachable_code)]
    "generic (portable Rust)"
}

fn byte_order() -> &'static str {
    if cfg!(target_endian = "big") { "big-endian" } else { "little-endian" }
}

/// Probes the processor and every GPU the build can drive, and says which one each part of the engine attaches to.
pub fn attach_report() -> Vec<Attachment> {
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let mut out = vec![Attachment::new(
        "cpu0",
        "mainbus0",
        format!(
            "{} {}-bit {}, {} {}, {threads} threads",
            std::env::consts::ARCH,
            usize::BITS,
            byte_order(),
            std::env::consts::OS,
            std::env::consts::FAMILY
        ),
    )];
    let features = cpu_features();
    out.push(Attachment::new(
        "cpu0",
        "mainbus0",
        format!(
            "features {}",
            if features.is_empty() { "none the engine uses".to_string() } else { features.join(" ") }
        ),
    ));
    out.push(Attachment::new("matmul0", "cpu0", kernels()));
    #[cfg(feature = "gpu")]
    out.extend(
        super::gpu::adapters()
            .into_iter()
            .enumerate()
            .map(|(index, adapter)| Attachment::new(&format!("gpu{index}"), &adapter.backend, adapter.describe())),
    );
    #[cfg(not(feature = "gpu"))]
    out.push(Attachment::new("gpu*", "wgpu", "not configured (build with the gpu feature)"));
    out
}

#[cfg(test)]
mod tests {
    #[test]
    fn report_names_the_processor() {
        let report = super::attach_report();
        assert_eq!(report[0].device, "cpu0");
        assert!(report[0].line().contains(std::env::consts::ARCH));
        assert!(report.iter().any(|a| a.device == "matmul0"));
    }
}
