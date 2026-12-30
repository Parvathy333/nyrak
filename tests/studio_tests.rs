use nyrak::server::{parse_flat_json, resolve_model_path};
use nyrak::{AdaptationPlan, HostProfile};
use std::path::Path;

#[test]
fn adaptation_plan_scales_across_hardware_profiles() {
    let edge = AdaptationPlan::compute(HostProfile::Edge4, "scalar");
    let laptop = AdaptationPlan::compute(HostProfile::Laptop8, "avx2+fma");
    let desktop = AdaptationPlan::compute(HostProfile::Desktop32, "avx2+fma");
    let ws = AdaptationPlan::compute(HostProfile::Workstation128, "avx2+fma");

    assert_eq!(edge.tier, "EDGE");
    assert_eq!(laptop.tier, "LAPTOP");
    assert_eq!(desktop.tier, "DESKTOP");
    assert_eq!(ws.tier, "WORKSTATION");
    assert!(edge.recommended_context < laptop.recommended_context);
    assert!(laptop.recommended_context < desktop.recommended_context);
    assert!(desktop.recommended_context < ws.recommended_context);
    assert!(ws.to_json().contains("\"simulated\":true"));
}

#[test]
fn server_path_guard_blocks_traversal_and_non_gguf() {
    let models_dir = Path::new("models");
    assert!(resolve_model_path(models_dir, "../Cargo.toml").is_err());
    assert!(resolve_model_path(models_dir, "..\\Cargo.toml").is_err());
    assert!(resolve_model_path(models_dir, "C:\\Windows\\win.ini").is_err());
    assert!(resolve_model_path(models_dir, "notes.txt").is_err());
    assert!(resolve_model_path(models_dir, "").is_err());
}

#[test]
fn server_flat_json_parser_handles_strings_and_numbers() {
    let raw = r#"{"model":"stories15M-q4_0.gguf","prompt":"Hello\n\"world\"","max_tokens":64,"temperature":0.7}"#;
    let map = parse_flat_json(raw);
    assert_eq!(map.get("model").map(|s| s.as_str()), Some("stories15M-q4_0.gguf"));
    assert_eq!(map.get("prompt").map(|s| s.as_str()), Some("Hello\n\"world\""));
    assert_eq!(map.get("max_tokens").map(|s| s.as_str()), Some("64"));
    assert_eq!(map.get("temperature").map(|s| s.as_str()), Some("0.7"));
}
