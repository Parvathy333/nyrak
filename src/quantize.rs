//! Pure-Rust GGUF v3 quantizer (`F32` / `F16` / `Q8_0` / `Q4_0` -> `Q8_0` or `Q4_0`).
//!
//! Preserves all metadata KVs (architecture, tokenizer, chat template, RoPE) verbatim, keeps 1D
//! norm/bias tensors in `F32`, and quantizes compatible 2D weight matrices (`cols % 32 == 0`) into
//! exact GGML `Q8_0` (34 B/block) or `Q4_0` (18 B/block) format.

use crate::error::{NyrakError, Result};
use crate::gguf::{GgmlType, GgufFile, GgufValue, GGUF_DEFAULT_ALIGNMENT, GGUF_MAGIC};
use crate::kv_cache::f32_to_f16;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

/// Target quantization format for `nyrak quantize`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantTarget {
    Q8_0,
    Q4_0,
}

impl QuantTarget {
    pub fn parse(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "q8_0" | "q8" | "int8" => Some(Self::Q8_0),
            "q4_0" | "q4" | "int4" => Some(Self::Q4_0),
            _ => None,
        }
    }

    fn ggml_type_id(self) -> u32 {
        match self {
            Self::Q8_0 => 8,
            Self::Q4_0 => 2,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Q8_0 => "Q8_0",
            Self::Q4_0 => "Q4_0",
        }
    }
}

/// Summary statistics returned by `quantize_gguf`.
#[derive(Debug, Clone)]
pub struct QuantizeReport {
    pub input_bytes: u64,
    pub output_bytes: u64,
    pub quantized_tensors: usize,
    pub kept_f32_tensors: usize,
    pub target: QuantTarget,
}

/// Encodes an FP32 slice (length divisible by 32) into exact GGML `Q8_0` bytes (34 B/block).
pub fn encode_q8_0_ggml(data: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity((data.len() / 32) * 34);
    for chunk in data.chunks_exact(32) {
        let mut max_abs = 0.0f32;
        for &v in chunk {
            let a = v.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        if max_abs == 0.0 {
            out.extend_from_slice(&[0u8; 34]);
            continue;
        }
        let d = max_abs / 127.0;
        let inv = 1.0 / d;
        out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        for &v in chunk {
            let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
            out.push(q as u8);
        }
    }
    out
}

/// Encodes an FP32 slice (length divisible by 32) into exact GGML `Q4_0` bytes (18 B/block).
pub fn encode_q4_0_ggml(data: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity((data.len() / 32) * 18);
    for chunk in data.chunks_exact(32) {
        let mut max_abs = 0.0f32;
        for &v in chunk {
            let a = v.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        if max_abs == 0.0 {
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&[0x88u8; 16]);
            continue;
        }
        let d = max_abs / 7.0;
        let inv = 1.0 / d;
        out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        for i in 0..16 {
            let lo = ((chunk[i] * inv).round().clamp(-8.0, 7.0) as i8 + 8) as u8 & 0x0F;
            let hi = ((chunk[i + 16] * inv).round().clamp(-8.0, 7.0) as i8 + 8) as u8 & 0x0F;
            out.push(lo | (hi << 4));
        }
    }
    out
}

fn should_quantize(name: &str, dims: &[u64]) -> bool {
    if dims.len() < 2 {
        return false;
    }
    let cols = dims[0];
    if cols == 0 || cols % 32 != 0 {
        return false;
    }
    let lower = name.to_ascii_lowercase();
    if lower.contains("norm") || lower.ends_with(".bias") {
        return false;
    }
    true
}

/// Quantizes a GGUF v2/v3 file to `Q8_0` or `Q4_0` and writes a valid aligned GGUF v3 file.
pub fn quantize_gguf<P: AsRef<Path>, Q: AsRef<Path>>(
    input_path: P,
    output_path: Q,
    target: QuantTarget,
) -> Result<QuantizeReport> {
    let in_path = input_path.as_ref();
    let out_path = output_path.as_ref();
    if let Ok(in_canon) = std::fs::canonicalize(in_path) {
        if let Ok(out_canon) = std::fs::canonicalize(out_path) {
            if in_canon == out_canon {
                return Err(NyrakError::InvalidData {
                    context: "quantize_gguf",
                    message: "output path must be different from input path (refusing to overwrite source in place)".to_string(),
                });
            }
        }
    }

    let gguf = GgufFile::load(in_path)?;
    let input_bytes = gguf.file_size.unwrap_or(0);

    let mut quantized_tensors = 0usize;
    let mut kept_f32_tensors = 0usize;
    let mut payloads: Vec<(String, Vec<u64>, u32, Vec<u8>)> = Vec::with_capacity(gguf.tensors.len());

    for t in &gguf.tensors {
        let f32_vals = gguf.read_tensor_as_f32(&t.name)?;
        if should_quantize(&t.name, &t.dims) {
            let encoded = match target {
                QuantTarget::Q8_0 => encode_q8_0_ggml(&f32_vals),
                QuantTarget::Q4_0 => encode_q4_0_ggml(&f32_vals),
            };
            payloads.push((t.name.clone(), t.dims.clone(), target.ggml_type_id(), encoded));
            quantized_tensors += 1;
        } else {
            let mut raw = Vec::with_capacity(f32_vals.len() * 4);
            for v in f32_vals {
                raw.extend_from_slice(&v.to_le_bytes());
            }
            payloads.push((t.name.clone(), t.dims.clone(), dtype_id(GgmlType::F32), raw));
            kept_f32_tensors += 1;
        }
    }

    let alignment = GGUF_DEFAULT_ALIGNMENT;
    let tmp_path = out_path.with_extension(format!("nyrak-tmp-{}", std::process::id()));
    let file = BufWriter::new(File::create(&tmp_path)?);
    let mut written = 0usize;
    let mut emit_to = |w: &mut BufWriter<File>, bytes: &[u8]| -> Result<()> {
        w.write_all(bytes)?;
        written += bytes.len();
        Ok(())
    };
    let mut w = file;

    let mut hdr = Vec::new();
    let mut emit_hdr = |bytes: &[u8]| -> Result<()> {
        hdr.extend_from_slice(bytes);
        Ok(())
    };

    emit_hdr(&GGUF_MAGIC)?;
    emit_hdr(&3u32.to_le_bytes())?; // GGUF v3
    emit_hdr(&(payloads.len() as u64).to_le_bytes())?;
    emit_hdr(&(gguf.metadata.len() as u64).to_le_bytes())?;

    // Sort keys deterministically for reproducible outputs.
    let mut keys: Vec<&String> = gguf.metadata.keys().collect();
    keys.sort();
    for k in keys {
        write_gguf_string(&mut emit_hdr, k)?;
        write_gguf_value(&mut emit_hdr, &gguf.metadata[k])?;
    }

    let mut rel_offset = 0u64;
    for (name, dims, tid, bytes) in &payloads {
        write_gguf_string(&mut emit_hdr, name)?;
        emit_hdr(&(dims.len() as u32).to_le_bytes())?;
        for &d in dims {
            emit_hdr(&d.to_le_bytes())?;
        }
        emit_hdr(&tid.to_le_bytes())?;
        emit_hdr(&rel_offset.to_le_bytes())?;
        let padded = align_up_u64(bytes.len() as u64, alignment as u64);
        rel_offset = rel_offset
            .checked_add(padded)
            .ok_or_else(|| NyrakError::InvalidData {
                context: "quantize_gguf",
                message: "output tensor offset overflow".to_string(),
            })?;
    }

    // Pad header to 32-byte alignment.
    let pad = (alignment - (hdr.len() % alignment)) % alignment;
    hdr.resize(hdr.len() + pad, 0);
    if let Err(err) = emit_to(&mut w, &hdr) {
        drop(w);
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }

    // Emit aligned tensor payloads.
    let zeros = vec![0u8; alignment];
    for (_, _, _, bytes) in &payloads {
        if let Err(err) = emit_to(&mut w, bytes) {
            drop(w);
            let _ = std::fs::remove_file(&tmp_path);
            return Err(err);
        }
        let tpad = (alignment - (bytes.len() % alignment)) % alignment;
        if tpad > 0 {
            if let Err(err) = emit_to(&mut w, &zeros[..tpad]) {
                drop(w);
                let _ = std::fs::remove_file(&tmp_path);
                return Err(err);
            }
        }
    }
    if let Err(err) = w.flush() {
        drop(w);
        let _ = std::fs::remove_file(&tmp_path);
        return Err(NyrakError::Io(err));
    }
    drop(w);
    drop(gguf);
    #[cfg(target_os = "windows")]
    if out_path.exists() {
        let _ = std::fs::remove_file(out_path);
    }
    if let Err(err) = std::fs::rename(&tmp_path, out_path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(NyrakError::Io(err));
    }

    Ok(QuantizeReport {
        input_bytes,
        output_bytes: written as u64,
        quantized_tensors,
        kept_f32_tensors,
        target,
    })
}

fn dtype_id(t: GgmlType) -> u32 {
    match t {
        GgmlType::F32 => 0,
        GgmlType::F16 => 1,
        GgmlType::Q4_0 => 2,
        GgmlType::Q8_0 => 8,
        _ => 0,
    }
}

fn align_up_u64(x: u64, align: u64) -> u64 {
    let rem = x % align;
    if rem == 0 { x } else { x + (align - rem) }
}

fn write_gguf_string<F: FnMut(&[u8]) -> Result<()>>(emit: &mut F, s: &str) -> Result<()> {
    emit(&(s.len() as u64).to_le_bytes())?;
    emit(s.as_bytes())
}

fn value_type_id(v: &GgufValue) -> u32 {
    match v {
        GgufValue::U8(_) => 0,
        GgufValue::I8(_) => 1,
        GgufValue::U16(_) => 2,
        GgufValue::I16(_) => 3,
        GgufValue::U32(_) => 4,
        GgufValue::I32(_) => 5,
        GgufValue::F32(_) => 6,
        GgufValue::Bool(_) => 7,
        GgufValue::String(_) => 8,
        GgufValue::Array(_) => 9,
        GgufValue::U64(_) => 10,
        GgufValue::I64(_) => 11,
        GgufValue::F64(_) => 12,
    }
}

fn write_gguf_value_payload<F: FnMut(&[u8]) -> Result<()>>(
    emit: &mut F,
    v: &GgufValue,
) -> Result<()> {
    match v {
        GgufValue::U8(x) => emit(&[*x]),
        GgufValue::I8(x) => emit(&[*x as u8]),
        GgufValue::U16(x) => emit(&x.to_le_bytes()),
        GgufValue::I16(x) => emit(&x.to_le_bytes()),
        GgufValue::U32(x) => emit(&x.to_le_bytes()),
        GgufValue::I32(x) => emit(&x.to_le_bytes()),
        GgufValue::F32(x) => emit(&x.to_le_bytes()),
        GgufValue::Bool(x) => emit(&[if *x { 1 } else { 0 }]),
        GgufValue::String(s) => write_gguf_string(emit, s),
        GgufValue::Array(items) => {
            let elem_tid = items.first().map(value_type_id).unwrap_or(0);
            emit(&elem_tid.to_le_bytes())?;
            emit(&(items.len() as u64).to_le_bytes())?;
            for item in items {
                write_gguf_value_payload(emit, item)?;
            }
            Ok(())
        }
        GgufValue::U64(x) => emit(&x.to_le_bytes()),
        GgufValue::I64(x) => emit(&x.to_le_bytes()),
        GgufValue::F64(x) => emit(&x.to_le_bytes()),
    }
}

fn write_gguf_value<F: FnMut(&[u8]) -> Result<()>>(emit: &mut F, v: &GgufValue) -> Result<()> {
    emit(&value_type_id(v).to_le_bytes())?;
    write_gguf_value_payload(emit, v)
}
