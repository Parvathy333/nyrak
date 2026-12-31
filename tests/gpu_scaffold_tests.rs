use nyrak::backend::gpu::{detect_gpu, OffloadPlan};

#[test]
fn gpu_probe_and_offload_plan_safely_fall_back_to_cpu() {
    let info = detect_gpu();
    assert!(!info.compute_ready, "scaffold must safely report compute_ready=false");
    let plan = OffloadPlan::compute(32, 100 * 1024 * 1024, 4 * 1024 * 1024 * 1024, Some(16), &info);
    assert_eq!(plan.gpu_layers, 0);
    assert_eq!(plan.cpu_layers, 32);
}
