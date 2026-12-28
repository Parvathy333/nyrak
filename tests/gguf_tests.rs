use nyrak::{GgmlType, GgufFile, GgufValue};

fn push_string(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn build_sample_gguf() -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes()); // version 3
    buf.extend_from_slice(&1u64.to_le_bytes()); // 1 tensor
    buf.extend_from_slice(&2u64.to_le_bytes()); // 2 metadata KVs

    // KV 1: general.architecture = "llama"
    push_string(&mut buf, "general.architecture");
    buf.extend_from_slice(&8u32.to_le_bytes()); // string type
    push_string(&mut buf, "llama");

    // KV 2: llama.block_count = 4
    push_string(&mut buf, "llama.block_count");
    buf.extend_from_slice(&4u32.to_le_bytes()); // u32 type
    buf.extend_from_slice(&4u32.to_le_bytes());

    // Tensor 1: "blk.0.attn_norm.weight", shape [4], F32, offset 0
    push_string(&mut buf, "blk.0.attn_norm.weight");
    buf.extend_from_slice(&1u32.to_le_bytes()); // 1D
    buf.extend_from_slice(&4u64.to_le_bytes()); // len 4
    buf.extend_from_slice(&0u32.to_le_bytes()); // F32
    buf.extend_from_slice(&0u64.to_le_bytes()); // offset 0

    // Align to 32 bytes
    while buf.len() % 32 != 0 {
        buf.push(0);
    }

    // Payload: [1.0, 2.5, -3.0, 4.25]
    for v in [1.0f32, 2.5, -3.0, 4.25] {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    buf
}

#[test]
fn parses_valid_gguf_v3_and_reads_f32_tensor() {
    let bytes = build_sample_gguf();
    let gguf = GgufFile::from_bytes(bytes).expect("valid gguf");

    assert_eq!(gguf.version, 3);
    assert_eq!(gguf.alignment, 32);
    assert_eq!(gguf.architecture(), Some("llama"));
    assert_eq!(
        gguf.metadata.get("llama.block_count"),
        Some(&GgufValue::U32(4))
    );
    assert_eq!(gguf.tensors.len(), 1);
    assert_eq!(gguf.tensors[0].dtype, GgmlType::F32);

    let vals = gguf.read_tensor_f32("blk.0.attn_norm.weight").unwrap();
    assert_eq!(vals, vec![1.0, 2.5, -3.0, 4.25]);
}

#[test]
fn rejects_bad_magic_and_truncated_payload() {
    let mut bad_magic = build_sample_gguf();
    bad_magic[0] = b'X';
    assert!(GgufFile::from_bytes(bad_magic).is_err());

    let mut truncated = build_sample_gguf();
    truncated.truncate(truncated.len() - 4);
    assert!(GgufFile::from_bytes(truncated).is_err());
}

#[test]
fn rejects_unsupported_version() {
    let mut bad_ver = build_sample_gguf();
    bad_ver[4..8].copy_from_slice(&1u32.to_le_bytes());
    assert!(GgufFile::from_bytes(bad_ver).is_err());
}
