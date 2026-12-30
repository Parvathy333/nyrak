use crate::doctor::{escape_json, HostInfo};

/// Hardware profile selector supporting live auto-detection and high-end simulation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostProfile {
    Live,
    Edge4,
    Laptop8,
    Desktop32,
    Workstation128,
}

impl HostProfile {
    pub fn from_key(key: &str) -> Self {
        match key.trim().to_ascii_lowercase().as_str() {
            "edge" | "edge4" | "4gb" => Self::Edge4,
            "laptop" | "laptop8" | "8gb" => Self::Laptop8,
            "desktop" | "desktop32" | "32gb" => Self::Desktop32,
            "workstation" | "workstation128" | "128gb" => Self::Workstation128,
            _ => Self::Live,
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            Self::Live => "live",
            Self::Edge4 => "edge4",
            Self::Laptop8 => "laptop8",
            Self::Desktop32 => "desktop32",
            Self::Workstation128 => "workstation128",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Live => "This Machine (Live)",
            Self::Edge4 => "Edge · 4 GB · 2T (Simulated)",
            Self::Laptop8 => "Laptop · 8 GB · 4T (Simulated)",
            Self::Desktop32 => "Desktop · 32 GB · 12T (Simulated)",
            Self::Workstation128 => "Workstation · 128 GB · 32T (Simulated)",
        }
    }

    pub fn is_simulated(self) -> bool {
        self != Self::Live
    }

    /// Resolves real OS hardware info or a deterministic simulated machine profile.
    pub fn host_info(self) -> HostInfo {
        let gib = 1024u64 * 1024 * 1024;
        match self {
            Self::Live => HostInfo::detect(),
            Self::Edge4 => HostInfo {
                logical_threads: 2,
                total_ram_bytes: Some(4 * gib),
                avail_ram_bytes: Some(2 * gib),
            },
            Self::Laptop8 => HostInfo {
                logical_threads: 4,
                total_ram_bytes: Some(8 * gib),
                avail_ram_bytes: Some(5 * gib),
            },
            Self::Desktop32 => HostInfo {
                logical_threads: 12,
                total_ram_bytes: Some(32 * gib),
                avail_ram_bytes: Some(24 * gib),
            },
            Self::Workstation128 => HostInfo {
                logical_threads: 32,
                total_ram_bytes: Some(128 * gib),
                avail_ram_bytes: Some(104 * gib),
            },
        }
    }
}

/// Adaptive runtime recommendations computed dynamically from any host's CPU and RAM.
#[derive(Debug, Clone)]
pub struct AdaptationPlan {
    pub profile: HostProfile,
    pub host: HostInfo,
    pub simd: &'static str,
    pub tier: &'static str,
    pub recommended_threads: usize,
    pub recommended_quant: &'static str,
    pub max_recommended_params: &'static str,
    pub recommended_context: usize,
    pub rationale: String,
}

impl AdaptationPlan {
    pub fn compute(profile: HostProfile, simd: &'static str) -> Self {
        let host = profile.host_info();
        let total_gib = host
            .total_ram_bytes
            .map(|b| b as f64 / (1024.0 * 1024.0 * 1024.0))
            .unwrap_or(8.0);
        let threads = host.logical_threads.max(1);

        let (tier, rec_threads, rec_quant, max_params, rec_ctx, rationale) = if total_gib < 6.0 {
            (
                "EDGE",
                threads.min(2),
                "Q4_0 / Q4_K",
                "<= 350M (Q4)",
                512,
                "Memory-constrained device: favors compact 4-bit weights, short context, and minimal thread contention.".to_string(),
            )
        } else if total_gib < 16.0 {
            (
                "LAPTOP",
                threads.min(4),
                "Q4_0 / Q8_0 / Q4_K",
                "<= 1.5B (Q4) · <= 500M (Q8)",
                2048,
                "Balanced laptop profile: keeps quantized weights compressed in RAM and caps threads to avoid hybrid P/E-core overhead.".to_string(),
            )
        } else if total_gib < 64.0 {
            (
                "DESKTOP",
                (threads / 2).clamp(4, 12),
                "Q8_0 / Q4_K",
                "<= 14B (Q4) · <= 7B (Q8)",
                4096,
                "High-headroom desktop: runs full 7B–14B quantized models cleanly with multi-threaded SpinPool dispatch.".to_string(),
            )
        } else {
            (
                "WORKSTATION",
                (threads / 2).clamp(8, 16),
                "Q8_0 / F16 / FP32",
                "<= 70B (Q4) · <= 32B (Q8)",
                8192,
                "Workstation-class host: ample RAM and cores for large models, longer KV caches, and higher-precision inference.".to_string(),
            )
        };

        Self {
            profile,
            host,
            simd,
            tier,
            recommended_threads: rec_threads,
            recommended_quant: rec_quant,
            max_recommended_params: max_params,
            recommended_context: rec_ctx,
            rationale,
        }
    }

    pub fn to_json(&self) -> String {
        let total = self
            .host
            .total_ram_bytes
            .map(|v| v.to_string())
            .unwrap_or_else(|| "null".to_string());
        let avail = self
            .host
            .avail_ram_bytes
            .map(|v| v.to_string())
            .unwrap_or_else(|| "null".to_string());
        format!(
            "{{\"profile\":\"{}\",\"profile_label\":\"{}\",\"simulated\":{},\"tier\":\"{}\",\"simd\":\"{}\",\"logical_threads\":{},\"total_ram_bytes\":{total},\"avail_ram_bytes\":{avail},\"recommended_threads\":{},\"recommended_quant\":\"{}\",\"max_recommended_params\":\"{}\",\"recommended_context\":{},\"rationale\":\"{}\"}}",
            self.profile.key(),
            escape_json(self.profile.label()),
            self.profile.is_simulated(),
            self.tier,
            escape_json(self.simd),
            self.host.logical_threads,
            self.recommended_threads,
            escape_json(self.recommended_quant),
            escape_json(self.max_recommended_params),
            self.recommended_context,
            escape_json(&self.rationale)
        )
    }
}
