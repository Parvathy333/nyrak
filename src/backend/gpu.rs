//! Opt-in GPU discovery & hybrid layer-offload planner (`--features vulkan`, zero external crates).
//!
//! Default builds stay 100% pure-Rust CPU-only. When compiled with `--features vulkan`, Nyrak
//! probes for the system Vulkan loader (`vulkan-1.dll` / `libvulkan.so.1` / `libvulkan.dylib`),
//! plans how many layers fit inside a given VRAM budget, and falls back gracefully to `CpuBackend`
//! when no GPU, driver, or compiled SPIR-V compute shaders are available.

/// Summary of an optional GPU backend probe.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuDeviceInfo {
    pub backend: &'static str,
    pub driver_present: bool,
    pub compute_ready: bool,
    pub note: &'static str,
}

/// Hybrid CPU + GPU layer split recommendation (`--gpu-layers N`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OffloadPlan {
    pub gpu_layers: usize,
    pub cpu_layers: usize,
    pub reason: &'static str,
}

impl OffloadPlan {
    /// Computes how many transformer layers fit inside `vram_budget_bytes`.
    ///
    /// Always falls back to `gpu_layers = 0` (100% CPU) when `compute_ready` is `false`.
    pub fn compute(
        total_layers: usize,
        bytes_per_layer: usize,
        vram_budget_bytes: usize,
        requested_layers: Option<usize>,
        gpu: &GpuDeviceInfo,
    ) -> Self {
        if !gpu.compute_ready || total_layers == 0 || bytes_per_layer == 0 {
            return Self {
                gpu_layers: 0,
                cpu_layers: total_layers,
                reason: "auto-fallback to CPU backend (no compiled GPU compute kernels active)",
            };
        }
        let max_fit = vram_budget_bytes / bytes_per_layer;
        let gpu_layers = requested_layers.unwrap_or(max_fit).min(max_fit).min(total_layers);
        Self {
            gpu_layers,
            cpu_layers: total_layers - gpu_layers,
            reason: "hybrid VRAM layer split",
        }
    }
}

/// Probes whether the host OS exposes a Vulkan loader library (never fails or panics).
pub fn detect_gpu() -> GpuDeviceInfo {
    #[cfg(not(feature = "vulkan"))]
    {
        GpuDeviceInfo {
            backend: "cpu-only",
            driver_present: false,
            compute_ready: false,
            note: "compiled without --features vulkan (default pure-Rust CPU build)",
        }
    }

    #[cfg(feature = "vulkan")]
    {
        let driver_present = probe_vulkan_loader();
        let note = if driver_present {
            "Vulkan loader found; SPIR-V compute kernels not yet bundled — falling back to CPU"
        } else {
            "Vulkan loader not found on this machine — falling back to CPU"
        };
        GpuDeviceInfo {
            backend: "vulkan-scaffold",
            driver_present,
            compute_ready: false,
            note,
        }
    }
}

#[cfg(feature = "vulkan")]
fn probe_vulkan_loader() -> bool {
    #[cfg(target_os = "windows")]
    {
        let sys = std::env::var_os("SystemRoot")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| std::path::PathBuf::from(r"C:\Windows"));
        sys.join("System32").join("vulkan-1.dll").exists()
    }
    #[cfg(target_os = "linux")]
    {
        [
            "/usr/lib/x86_64-linux-gnu/libvulkan.so.1",
            "/usr/lib64/libvulkan.so.1",
            "/usr/lib/libvulkan.so.1",
        ]
        .iter()
        .any(|p| std::path::Path::new(p).exists())
    }
    #[cfg(target_os = "macos")]
    {
        ["/usr/local/lib/libvulkan.dylib", "/opt/homebrew/lib/libvulkan.dylib"]
            .iter()
            .any(|p| std::path::Path::new(p).exists())
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "macos")))]
    {
        false
    }
}
