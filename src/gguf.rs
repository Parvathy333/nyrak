use crate::error::{NyrakError, Result};
use crate::mmap::MmapBytes;
use crate::quant::{
    Q4KBlock, Q4KMatrix, Q4_0Block, Q4_0Matrix, Q6KBlock, Q6KMatrix, Q8_0Block, Q8_0Matrix,
    Q4_0_BLOCK_SIZE, Q8_0_BLOCK_SIZE,
};
use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;

/// GGUF magic bytes: ASCII `"GGUF"`.
pub const GGUF_MAGIC: [u8; 4] = *b"GGUF";

/// Default tensor data alignment in bytes per the GGUF specification.
pub const GGUF_DEFAULT_ALIGNMENT: usize = 32;

/// Subset of GGML tensor element types defined by the GGUF format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgmlType {
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Q8K,
    Iq2Xxs,
    Iq2Xs,
    Iq3Xxs,
    Iq1S,
    Iq4Nl,
    Iq3S,
    Iq2S,
    Iq4Xs,
    I8,
    I16,
    I32,
    I64,
    F64,
    Bf16,
    Unknown(u32),
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            9 => Self::Q8_1,
            10 => Self::Q2K,
            11 => Self::Q3K,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            15 => Self::Q8K,
            16 => Self::Iq2Xxs,
            17 => Self::Iq2Xs,
            18 => Self::Iq3Xxs,
            19 => Self::Iq1S,
            20 => Self::Iq4Nl,
            21 => Self::Iq2S,
            22 => Self::Iq3S,
            23 => Self::Iq4Xs,
            24 => Self::I8,
            25 => Self::I16,
            26 => Self::I32,
            27 => Self::I64,
            28 => Self::F64,
            30 => Self::Bf16,
            other => Self::Unknown(other),
        }
    }

    /// Returns `(block_elements, block_bytes)` when known.
    pub fn block_layout(self) -> Option<(usize, usize)> {
        match self {
            Self::F32 | Self::I32 => Some((1, 4)),
            Self::F16 | Self::I16 | Self::Bf16 => Some((1, 2)),
            Self::I8 => Some((1, 1)),
            Self::F64 | Self::I64 => Some((1, 8)),
            Self::Q4_0 | Self::Iq4Nl => Some((32, 18)),
            Self::Q4_1 => Some((32, 20)),
            Self::Q5_0 => Some((32, 22)),
            Self::Q5_1 => Some((32, 24)),
            Self::Q8_0 => Some((32, 34)),
            Self::Q8_1 => Some((32, 36)),
            Self::Iq1S => Some((256, 50)),
            Self::Iq2Xxs => Some((256, 66)),
            Self::Iq2Xs => Some((256, 74)),
            Self::Iq2S => Some((256, 82)),
            Self::Q2K => Some((256, 84)),
            Self::Iq3Xxs => Some((256, 98)),
            Self::Q3K | Self::Iq3S => Some((256, 110)),
            Self::Iq4Xs => Some((256, 136)),
            Self::Q4K => Some((256, 144)),
            Self::Q5K => Some((256, 176)),
            Self::Q6K => Some((256, 210)),
            Self::Q8K => Some((256, 292)),
            _ => None,
        }
    }
}

/// Typed metadata value stored in a GGUF header.
#[derive(Debug, Clone, PartialEq)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<GgufValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl GgufValue {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U8(v) => Some(v as u64),
            Self::U16(v) => Some(v as u64),
            Self::U32(v) => Some(v as u64),
            Self::U64(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            Self::F64(v) => Some(v as f32),
            _ => None,
        }
    }
}

/// Metadata describing one tensor inside a GGUF file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufTensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub dtype: GgmlType,
    /// Offset relative to the start of the tensor data section.
    pub offset: u64,
}

impl GgufTensorInfo {
    /// Total element count across all dimensions with overflow protection.
    pub fn numel(&self) -> Result<usize> {
        let mut total = 1u64;
        for &d in &self.dims {
            total = total.checked_mul(d).ok_or_else(|| NyrakError::InvalidData {
                context: "GgufTensorInfo::numel",
                message: format!("element count overflow for tensor '{}'", self.name),
            })?;
        }
        usize::try_from(total).map_err(|_| NyrakError::InvalidData {
            context: "GgufTensorInfo::numel",
            message: format!("tensor '{}' exceeds platform usize", self.name),
        })
    }

    /// Exact byte size of the tensor payload if its GGML block layout is known.
    pub fn byte_size(&self) -> Result<Option<usize>> {
        let Some((block_elems, block_bytes)) = self.dtype.block_layout() else {
            return Ok(None);
        };
        let n = self.numel()?;
        if n % block_elems != 0 {
            return Err(NyrakError::InvalidData {
                context: "GgufTensorInfo::byte_size",
                message: format!(
                    "tensor '{}' numel ({n}) is not divisible by block size ({block_elems})",
                    self.name
                ),
            });
        }
        let bytes = (n / block_elems)
            .checked_mul(block_bytes)
            .ok_or_else(|| NyrakError::InvalidData {
                context: "GgufTensorInfo::byte_size",
                message: format!("byte size overflow for tensor '{}'", self.name),
            })?;
        Ok(Some(bytes))
    }
}

/// Backing store for parsed GGUF bytes (zero-copy `mmap`, owned `Vec<u8>`, or header-only).
#[derive(Debug, Clone)]
enum GgufBacking {
    HeaderOnly,
    Owned(Vec<u8>),
    Mapped(MmapBytes),
}

impl GgufBacking {
    #[inline]
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::HeaderOnly => &[],
            Self::Owned(v) => v.as_slice(),
            Self::Mapped(m) => m.as_slice(),
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.as_slice().is_empty()
    }

    #[inline]
    fn is_mapped(&self) -> bool {
        matches!(self, Self::Mapped(_))
    }
}

/// Parsed GGUF file header, metadata, and raw backing bytes.
#[derive(Debug, Clone)]
pub struct GgufFile {
    pub version: u32,
    pub alignment: usize,
    pub metadata: HashMap<String, GgufValue>,
    pub tensors: Vec<GgufTensorInfo>,
    pub data_offset: usize,
    /// Total file size in bytes (used for exact fallback tensor sizing on unknown quants).
    pub file_size: Option<u64>,
    backing: GgufBacking,
}

impl GgufFile {
    /// Loads and parses a GGUF v2/v3 file from disk using zero-copy memory mapping when available.
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self> {
        let mut file = File::open(path)?;
        if let Ok(Some(mapped)) = MmapBytes::try_map(&file) {
            return Self::from_backing(GgufBacking::Mapped(mapped));
        }
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)?;
        Self::from_backing(GgufBacking::Owned(bytes))
    }

    /// Returns `true` when tensor payloads are backed by a zero-copy OS memory mapping.
    #[inline]
    pub fn is_mapped(&self) -> bool {
        self.backing.is_mapped()
    }

    /// Returns the total number of backing bytes accessible in memory (0 for header-only).
    #[inline]
    pub fn backing_len(&self) -> usize {
        self.backing.as_slice().len()
    }

    /// Reads ONLY the GGUF header, metadata, and tensor table without loading tensor payloads.
    ///
    /// Streams directly from disk via `BufReader` so even models with >16 MiB tokenizer headers
    /// work cleanly without loading multi-GB tensor payloads into RAM.
    pub fn load_header<P: AsRef<Path>>(path: P) -> Result<Self> {
        let file = File::open(path)?;
        let file_size = file.metadata().ok().map(|m| m.len());
        let mut reader = std::io::BufReader::new(file);
        let mut magic = [0u8; 4];
        reader.read_exact(&mut magic)?;
        if magic != GGUF_MAGIC {
            return Err(NyrakError::InvalidData {
                context: "GgufFile::load_header",
                message: format!("invalid magic bytes: {magic:?}"),
            });
        }
        let version = stream_read_u32(&mut reader)?;
        if version != 2 && version != 3 {
            return Err(NyrakError::Unsupported(
                "only GGUF format versions 2 and 3 are supported",
            ));
        }
        let tensor_count = usize::try_from(stream_read_u64(&mut reader)?).map_err(|_| {
            NyrakError::InvalidData {
                context: "GgufFile::load_header",
                message: "tensor_count exceeds usize".to_string(),
            }
        })?;
        let kv_count = usize::try_from(stream_read_u64(&mut reader)?).map_err(|_| {
            NyrakError::InvalidData {
                context: "GgufFile::load_header",
                message: "kv_count exceeds usize".to_string(),
            }
        })?;
        if tensor_count > 1_000_000 || kv_count > 1_000_000 {
            return Err(NyrakError::InvalidData {
                context: "GgufFile::load_header",
                message: "header entry count exceeds safety limit".to_string(),
            });
        }

        let mut metadata = HashMap::with_capacity(kv_count.min(4096));
        for _ in 0..kv_count {
            let key = stream_read_string(&mut reader)?;
            let val_type = stream_read_u32(&mut reader)?;
            let val = stream_read_value(&mut reader, val_type)?;
            metadata.insert(key, val);
        }

        let mut tensors = Vec::with_capacity(tensor_count.min(4096));
        for _ in 0..tensor_count {
            let name = stream_read_string(&mut reader)?;
            let n_dims = usize::try_from(stream_read_u32(&mut reader)?).map_err(|_| {
                NyrakError::InvalidData {
                    context: "GgufFile::load_header",
                    message: "n_dims exceeds usize".to_string(),
                }
            })?;
            if n_dims > 16 {
                return Err(NyrakError::InvalidData {
                    context: "GgufFile::load_header",
                    message: format!("tensor '{name}' n_dims ({n_dims}) exceeds safety limit"),
                });
            }
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(stream_read_u64(&mut reader)?);
            }
            let dtype = GgmlType::from_u32(stream_read_u32(&mut reader)?);
            let offset = stream_read_u64(&mut reader)?;
            tensors.push(GgufTensorInfo {
                name,
                dims,
                dtype,
                offset,
            });
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .filter(|&a| a > 0 && a.is_power_of_two())
            .unwrap_or(GGUF_DEFAULT_ALIGNMENT);
        let pos = std::io::Seek::stream_position(&mut reader)? as usize;
        let data_offset = align_up(pos, alignment)?;

        Ok(Self {
            version,
            alignment,
            metadata,
            tensors,
            data_offset,
            file_size,
            backing: GgufBacking::HeaderOnly,
        })
    }

    /// Parses a GGUF v2/v3 payload from an in-memory byte buffer.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self> {
        Self::from_backing(GgufBacking::Owned(bytes))
    }

    fn from_backing(backing: GgufBacking) -> Result<Self> {
        let bytes = backing.as_slice();
        let mut cur = Cursor::new(bytes);

        let magic = cur.read_bytes(4)?;
        if magic != GGUF_MAGIC {
            return Err(NyrakError::InvalidData {
                context: "GgufFile::from_bytes",
                message: format!("invalid magic bytes: {magic:?}"),
            });
        }

        let version = cur.read_u32()?;
        if version != 2 && version != 3 {
            return Err(NyrakError::Unsupported(
                "only GGUF format versions 2 and 3 are supported",
            ));
        }

        let tensor_count = cur.read_u64()? as usize;
        let kv_count = cur.read_u64()? as usize;

        let mut metadata = HashMap::with_capacity(kv_count);
        for _ in 0..kv_count {
            let key = cur.read_string()?;
            let val_type = cur.read_u32()?;
            let val = read_value(&mut cur, val_type)?;
            metadata.insert(key, val);
        }

        let mut tensors = Vec::with_capacity(tensor_count);
        for _ in 0..tensor_count {
            let name = cur.read_string()?;
            let n_dims = cur.read_u32()? as usize;
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(cur.read_u64()?);
            }
            let dtype = GgmlType::from_u32(cur.read_u32()?);
            let offset = cur.read_u64()?;
            tensors.push(GgufTensorInfo {
                name,
                dims,
                dtype,
                offset,
            });
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .filter(|&a| a > 0 && a.is_power_of_two())
            .unwrap_or(GGUF_DEFAULT_ALIGNMENT);

        let data_offset = align_up(cur.pos, alignment)?;
        if data_offset > bytes.len() {
            return Err(NyrakError::InvalidData {
                context: "GgufFile::from_bytes",
                message: format!(
                    "aligned data offset ({data_offset}) exceeds file size ({})",
                    bytes.len()
                ),
            });
        }

        // Validate every known-size tensor stays strictly within file bounds.
        for t in &tensors {
            if let Some(size) = t.byte_size()? {
                let rel = usize::try_from(t.offset).map_err(|_| NyrakError::InvalidData {
                    context: "GgufFile::from_bytes",
                    message: format!("tensor '{}' offset exceeds usize", t.name),
                })?;
                let start = data_offset.checked_add(rel).ok_or_else(|| NyrakError::InvalidData {
                    context: "GgufFile::from_bytes",
                    message: format!("tensor '{}' start offset overflow", t.name),
                })?;
                let end = start.checked_add(size).ok_or_else(|| NyrakError::InvalidData {
                    context: "GgufFile::from_bytes",
                    message: format!("tensor '{}' end offset overflow", t.name),
                })?;
                if end > bytes.len() {
                    return Err(NyrakError::InvalidData {
                        context: "GgufFile::from_bytes",
                        message: format!(
                            "tensor '{}' range [{start}..{end}] exceeds file size ({})",
                            t.name,
                            bytes.len()
                        ),
                    });
                }
            }
        }

        let file_size = Some(bytes.len() as u64);
        Ok(Self {
            version,
            alignment,
            metadata,
            tensors,
            data_offset,
            file_size,
            backing,
        })
    }

    /// Looks up tensor info by exact name.
    pub fn tensor_info(&self, name: &str) -> Option<&GgufTensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }

    /// Returns the raw byte slice for a tensor (when its block layout is known).
    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8]> {
        let bytes = self.backing.as_slice();
        if self.backing.is_empty() {
            return Err(NyrakError::InvalidData {
                context: "GgufFile::tensor_bytes",
                message: "GGUF was loaded with header-only mode (no tensor payload in memory)"
                    .to_string(),
            });
        }
        let info = self
            .tensor_info(name)
            .ok_or_else(|| NyrakError::InvalidData {
                context: "GgufFile::tensor_bytes",
                message: format!("tensor '{name}' not found"),
            })?;
        let size = info.byte_size()?.ok_or(NyrakError::Unsupported(
            "tensor byte size is unknown for this GGML type",
        ))?;
        let rel = usize::try_from(info.offset).map_err(|_| NyrakError::InvalidData {
            context: "GgufFile::tensor_bytes",
            message: format!("tensor '{name}' offset exceeds usize"),
        })?;
        let start = self
            .data_offset
            .checked_add(rel)
            .ok_or_else(|| NyrakError::InvalidData {
                context: "GgufFile::tensor_bytes",
                message: format!("tensor '{name}' start offset overflow"),
            })?;
        let end = start
            .checked_add(size)
            .ok_or_else(|| NyrakError::InvalidData {
                context: "GgufFile::tensor_bytes",
                message: format!("tensor '{name}' end offset overflow"),
            })?;
        if end > bytes.len() {
            return Err(NyrakError::InvalidData {
                context: "GgufFile::tensor_bytes",
                message: format!(
                    "tensor '{name}' range [{start}..{end}] exceeds loaded bytes ({})",
                    bytes.len()
                ),
            });
        }
        Ok(&bytes[start..end])
    }

    /// Reads an `F32` tensor into an owned `Vec<f32>`.
    pub fn read_tensor_f32(&self, name: &str) -> Result<Vec<f32>> {
        let info = self
            .tensor_info(name)
            .ok_or_else(|| NyrakError::InvalidData {
                context: "GgufFile::read_tensor_f32",
                message: format!("tensor '{name}' not found"),
            })?;
        if info.dtype != GgmlType::F32 {
            return Err(NyrakError::Unsupported("tensor is not F32"));
        }
        let raw = self.tensor_bytes(name)?;
        let mut out = Vec::with_capacity(raw.len() / 4);
        for chunk in raw.chunks_exact(4) {
            out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(out)
    }

    /// Reads an `F32`, `F16`, or GGML `Q8_0` tensor and converts it to `Vec<f32>`.
    pub fn read_tensor_as_f32(&self, name: &str) -> Result<Vec<f32>> {
        let info = self
            .tensor_info(name)
            .ok_or_else(|| NyrakError::InvalidData {
                context: "GgufFile::read_tensor_as_f32",
                message: format!("tensor '{name}' not found"),
            })?;
        let raw = self.tensor_bytes(name)?;
        match info.dtype {
            GgmlType::F32 => self.read_tensor_f32(name),
            GgmlType::F16 => {
                let mut out = Vec::with_capacity(raw.len() / 2);
                for chunk in raw.chunks_exact(2) {
                    out.push(f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])));
                }
                Ok(out)
            }
            GgmlType::Q8_0 => {
                let numel = info.numel()?;
                let mut out = Vec::with_capacity(numel);
                // GGML Q8_0 block: 2-byte f16 scale + 32 i8 values = 34 bytes
                for block in raw.chunks_exact(34) {
                    let scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
                    for &q in &block[2..34] {
                        out.push((q as i8) as f32 * scale);
                    }
                }
                Ok(out)
            }
            GgmlType::Q4_0 => {
                let numel = info.numel()?;
                let mut out = Vec::with_capacity(numel);
                // GGML Q4_0 block: 2-byte f16 scale + 16 packed bytes = 18 bytes
                for block in raw.chunks_exact(18) {
                    let scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
                    let mut tmp = [0.0f32; Q4_0_BLOCK_SIZE];
                    for i in 0..16 {
                        let b = block[2 + i];
                        tmp[i] = (((b & 0x0F) as i32) - 8) as f32 * scale;
                        tmp[i + 16] = (((b >> 4) as i32) - 8) as f32 * scale;
                    }
                    out.extend_from_slice(&tmp);
                }
                Ok(out)
            }
            GgmlType::Q5_0 => {
                let numel = info.numel()?;
                let mut out = Vec::with_capacity(numel);
                // GGML Q5_0 block: 2-byte f16 scale + 4-byte qh + 16 packed bytes = 22 bytes
                for block in raw.chunks_exact(22) {
                    let scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
                    let qh = u32::from_le_bytes([block[2], block[3], block[4], block[5]]);
                    let mut tmp = [0.0f32; 32];
                    for i in 0..16 {
                        let b = block[6 + i];
                        let h0 = ((qh >> i) & 1) << 4;
                        let h1 = ((qh >> (i + 16)) & 1) << 4;
                        let x0 = ((b & 0x0F) as u32 | h0) as i32 - 16;
                        let x1 = ((b >> 4) as u32 | h1) as i32 - 16;
                        tmp[i] = x0 as f32 * scale;
                        tmp[i + 16] = x1 as f32 * scale;
                    }
                    out.extend_from_slice(&tmp);
                }
                Ok(out)
            }
            GgmlType::Q5_1 => {
                let numel = info.numel()?;
                let mut out = Vec::with_capacity(numel);
                // GGML Q5_1 block: f16 d + f16 m + u32 qh + 16 qs = 24 bytes
                for block in raw.chunks_exact(24) {
                    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
                    let m = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
                    let qh = u32::from_le_bytes([block[4], block[5], block[6], block[7]]);
                    let mut tmp = [0.0f32; 32];
                    for i in 0..16 {
                        let b = block[8 + i];
                        let h0 = ((qh >> i) & 1) << 4;
                        let h1 = ((qh >> (i + 16)) & 1) << 4;
                        let x0 = (b & 0x0F) as u32 | h0;
                        let x1 = (b >> 4) as u32 | h1;
                        tmp[i] = x0 as f32 * d + m;
                        tmp[i + 16] = x1 as f32 * d + m;
                    }
                    out.extend_from_slice(&tmp);
                }
                Ok(out)
            }
            GgmlType::Q4K => {
                let numel = info.numel()?;
                let mut out = Vec::with_capacity(numel);
                // GGML Q4_K super-block (256 elems, 144 bytes): f16 d + f16 dmin + 12 scales + 128 qs
                for block in raw.chunks_exact(144) {
                    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
                    let dmin = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
                    let sc = &block[4..16];
                    let qs = &block[16..144];
                    let mut is = 0usize;
                    for j in 0..4 {
                        let (sc1, m1) = get_scale_min_k4(is, sc);
                        let (sc2, m2) = get_scale_min_k4(is + 1, sc);
                        let d1 = d * sc1 as f32;
                        let min1 = dmin * m1 as f32;
                        let d2 = d * sc2 as f32;
                        let min2 = dmin * m2 as f32;
                        let qslice = &qs[j * 32..(j + 1) * 32];
                        for &b in qslice {
                            out.push(d1 * (b & 0x0F) as f32 - min1);
                        }
                        for &b in qslice {
                            out.push(d2 * (b >> 4) as f32 - min2);
                        }
                        is += 2;
                    }
                }
                Ok(out)
            }
            GgmlType::Q6K => {
                let numel = info.numel()?;
                let mut out = Vec::with_capacity(numel);
                // GGML Q6_K super-block (256 elems, 210 bytes): 128 ql + 64 qh + 16 i8 scales + f16 d
                for block in raw.chunks_exact(210) {
                    let ql = &block[0..128];
                    let qh = &block[128..192];
                    let scales = &block[192..208];
                    let d = f16_to_f32(u16::from_le_bytes([block[208], block[209]]));
                    let mut chunk = [0.0f32; 256];
                    for n in (0..256).step_by(128) {
                        let ql_s = &ql[n / 2..n / 2 + 64];
                        let qh_s = &qh[n / 4..n / 4 + 32];
                        let sc_s = &scales[n / 16..n / 16 + 8];
                        for l in 0..32 {
                            let is = l / 16;
                            let q1 = (((ql_s[l] & 0x0F) as i32) | (((qh_s[l] >> 0) & 3) as i32) << 4) - 32;
                            let q2 = (((ql_s[l + 32] & 0x0F) as i32) | (((qh_s[l] >> 2) & 3) as i32) << 4) - 32;
                            let q3 = (((ql_s[l] >> 4) as i32) | (((qh_s[l] >> 4) & 3) as i32) << 4) - 32;
                            let q4 = (((ql_s[l + 32] >> 4) as i32) | (((qh_s[l] >> 6) & 3) as i32) << 4) - 32;
                            chunk[n + l] = d * (sc_s[is] as i8 as f32) * q1 as f32;
                            chunk[n + l + 32] = d * (sc_s[is + 2] as i8 as f32) * q2 as f32;
                            chunk[n + l + 64] = d * (sc_s[is + 4] as i8 as f32) * q3 as f32;
                            chunk[n + l + 96] = d * (sc_s[is + 6] as i8 as f32) * q4 as f32;
                        }
                    }
                    out.extend_from_slice(&chunk);
                }
                Ok(out)
            }
            GgmlType::Bf16 => {
                let mut out = Vec::with_capacity(raw.len() / 2);
                for chunk in raw.chunks_exact(2) {
                    let bits = (u16::from_le_bytes([chunk[0], chunk[1]]) as u32) << 16;
                    out.push(f32::from_bits(bits));
                }
                Ok(out)
            }
            GgmlType::Q4_1 => {
                let mut out = vec![0.0f32; info.numel()?];
                for (b, chunk) in raw.chunks_exact(20).enumerate() {
                    let dst = <&mut [f32; 32]>::try_from(&mut out[b * 32..(b + 1) * 32]).unwrap();
                    crate::quants_ext::dequant_block_q4_1(chunk, dst);
                }
                Ok(out)
            }
            GgmlType::Q2K => {
                let mut out = vec![0.0f32; info.numel()?];
                for (b, chunk) in raw.chunks_exact(84).enumerate() {
                    let dst = <&mut [f32; 256]>::try_from(&mut out[b * 256..(b + 1) * 256]).unwrap();
                    crate::quants_ext::dequant_block_q2_k(chunk, dst);
                }
                Ok(out)
            }
            GgmlType::Q3K => {
                let mut out = vec![0.0f32; info.numel()?];
                for (b, chunk) in raw.chunks_exact(110).enumerate() {
                    let dst = <&mut [f32; 256]>::try_from(&mut out[b * 256..(b + 1) * 256]).unwrap();
                    crate::quants_ext::dequant_block_q3_k(chunk, dst);
                }
                Ok(out)
            }
            GgmlType::Q5K => {
                let mut out = vec![0.0f32; info.numel()?];
                for (b, chunk) in raw.chunks_exact(176).enumerate() {
                    let dst = <&mut [f32; 256]>::try_from(&mut out[b * 256..(b + 1) * 256]).unwrap();
                    crate::quants_ext::dequant_block_q5_k(chunk, dst);
                }
                Ok(out)
            }
            GgmlType::Iq4Xs => {
                let mut out = vec![0.0f32; info.numel()?];
                for (b, chunk) in raw.chunks_exact(136).enumerate() {
                    let dst = <&mut [f32; 256]>::try_from(&mut out[b * 256..(b + 1) * 256]).unwrap();
                    crate::quants_ext::dequant_block_iq4_xs(chunk, dst);
                }
                Ok(out)
            }
            _ => Err(NyrakError::Unsupported(
                "read_tensor_as_f32 supports F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, and IQ4_XS",
            )),
        }
    }

    /// Reads a 2D extended GGML tensor (`Q4_1`, `Q2_K`, `Q3_K`, `Q5_K`, `IQ4_XS`) directly packed in RAM
    /// — **zero-copy over OS `mmap`** when loaded from disk!
    pub fn read_tensor_ext_matrix(&self, name: &str) -> Result<crate::quants_ext::ExtQuantMatrix> {
        let info = self
            .tensor_info(name)
            .ok_or_else(|| NyrakError::InvalidData {
                context: "GgufFile::read_tensor_ext_matrix",
                message: format!("tensor '{name}' not found"),
            })?;
        if info.dims.len() != 2 {
            return Err(NyrakError::ShapeMismatch {
                context: "GgufFile::read_tensor_ext_matrix",
                expected: "2D tensor [cols, rows]".to_string(),
                got: format!("dims {:?}", info.dims),
            });
        }
        let cols = info.dims[0] as usize;
        let rows = info.dims[1] as usize;
        if let GgufBacking::Mapped(mmap) = &self.backing {
            let size = info.byte_size()?.ok_or(NyrakError::Unsupported(
                "tensor byte size is unknown for this GGML type",
            ))?;
            let rel = usize::try_from(info.offset).map_err(|_| NyrakError::InvalidData {
                context: "GgufFile::read_tensor_ext_matrix",
                message: format!("tensor '{name}' offset exceeds usize"),
            })?;
            let start = self
                .data_offset
                .checked_add(rel)
                .ok_or_else(|| NyrakError::InvalidData {
                    context: "GgufFile::read_tensor_ext_matrix",
                    message: format!("tensor '{name}' start offset overflow"),
                })?;
            return crate::quants_ext::ExtQuantMatrix::from_mmap_slice(
                info.dtype,
                mmap.clone(),
                start,
                size,
                rows,
                cols,
            );
        }
        let raw = self.tensor_bytes(name)?;
        crate::quants_ext::ExtQuantMatrix::from_raw_bytes(info.dtype, raw, rows, cols)
    }

    /// Reads a 2D GGML `Q8_0` tensor directly into a compact `Q8_0Matrix` without FP32 expansion.
    pub fn read_tensor_q8_0_matrix(&self, name: &str) -> Result<Q8_0Matrix> {
        let info = self
            .tensor_info(name)
            .ok_or_else(|| NyrakError::InvalidData {
                context: "GgufFile::read_tensor_q8_0_matrix",
                message: format!("tensor '{name}' not found"),
            })?;
        if info.dtype != GgmlType::Q8_0 {
            return Err(NyrakError::Unsupported("tensor is not Q8_0"));
        }
        if info.dims.len() != 2 {
            return Err(NyrakError::ShapeMismatch {
                context: "GgufFile::read_tensor_q8_0_matrix",
                expected: "2D tensor [cols, rows]".to_string(),
                got: format!("dims {:?}", info.dims),
            });
        }
        // GGML stores shape in reverse order: dims[0] = inner cols, dims[1] = outer rows.
        let cols = info.dims[0] as usize;
        let rows = info.dims[1] as usize;
        let raw = self.tensor_bytes(name)?;
        let mut blocks = Vec::with_capacity(raw.len() / 34);
        for chunk in raw.chunks_exact(34) {
            let scale = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
            let mut q = [0i8; Q8_0_BLOCK_SIZE];
            for (i, &b) in chunk[2..34].iter().enumerate() {
                q[i] = b as i8;
            }
            blocks.push(Q8_0Block { scale, q });
        }
        Q8_0Matrix::from_blocks(rows, cols, blocks)
    }

    /// Reads a 2D GGML `Q4_0` tensor directly into a compact `Q4_0Matrix` without FP32 expansion.
    pub fn read_tensor_q4_0_matrix(&self, name: &str) -> Result<Q4_0Matrix> {
        let info = self
            .tensor_info(name)
            .ok_or_else(|| NyrakError::InvalidData {
                context: "GgufFile::read_tensor_q4_0_matrix",
                message: format!("tensor '{name}' not found"),
            })?;
        if info.dtype != GgmlType::Q4_0 {
            return Err(NyrakError::Unsupported("tensor is not Q4_0"));
        }
        if info.dims.len() != 2 {
            return Err(NyrakError::ShapeMismatch {
                context: "GgufFile::read_tensor_q4_0_matrix",
                expected: "2D tensor [cols, rows]".to_string(),
                got: format!("dims {:?}", info.dims),
            });
        }
        let cols = info.dims[0] as usize;
        let rows = info.dims[1] as usize;
        let raw = self.tensor_bytes(name)?;
        let mut blocks = Vec::with_capacity(raw.len() / 18);
        for chunk in raw.chunks_exact(18) {
            let scale = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
            let mut qs = [0u8; Q4_0_BLOCK_SIZE / 2];
            qs.copy_from_slice(&chunk[2..18]);
            blocks.push(Q4_0Block { scale, qs });
        }
        Q4_0Matrix::from_blocks(rows, cols, blocks)
    }

    /// Reads a 2D GGML `Q4_K` tensor directly into compact `Q4KMatrix` super-blocks (zero FP32 expansion).
    pub fn read_tensor_q4_k_matrix(&self, name: &str) -> Result<Q4KMatrix> {
        let info = self
            .tensor_info(name)
            .ok_or_else(|| NyrakError::InvalidData {
                context: "GgufFile::read_tensor_q4_k_matrix",
                message: format!("tensor '{name}' not found"),
            })?;
        if info.dtype != GgmlType::Q4K {
            return Err(NyrakError::Unsupported("tensor is not Q4_K"));
        }
        if info.dims.len() != 2 {
            return Err(NyrakError::ShapeMismatch {
                context: "GgufFile::read_tensor_q4_k_matrix",
                expected: "2D tensor [cols, rows]".to_string(),
                got: format!("dims {:?}", info.dims),
            });
        }
        let cols = info.dims[0] as usize;
        let rows = info.dims[1] as usize;
        let raw = self.tensor_bytes(name)?;
        let mut blocks = Vec::with_capacity(raw.len() / 144);
        for chunk in raw.chunks_exact(144) {
            let d = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
            let dmin = f16_to_f32(u16::from_le_bytes([chunk[2], chunk[3]]));
            let mut scales = [0u8; 12];
            scales.copy_from_slice(&chunk[4..16]);
            let mut qs = [0u8; 128];
            qs.copy_from_slice(&chunk[16..144]);
            blocks.push(Q4KBlock { d, dmin, scales, qs });
        }
        Q4KMatrix::from_blocks(rows, cols, blocks)
    }

    /// Reads a 2D GGML `Q6_K` tensor directly into compact `Q6KMatrix` super-blocks (zero FP32 expansion).
    pub fn read_tensor_q6_k_matrix(&self, name: &str) -> Result<Q6KMatrix> {
        let info = self
            .tensor_info(name)
            .ok_or_else(|| NyrakError::InvalidData {
                context: "GgufFile::read_tensor_q6_k_matrix",
                message: format!("tensor '{name}' not found"),
            })?;
        if info.dtype != GgmlType::Q6K {
            return Err(NyrakError::Unsupported("tensor is not Q6_K"));
        }
        if info.dims.len() != 2 {
            return Err(NyrakError::ShapeMismatch {
                context: "GgufFile::read_tensor_q6_k_matrix",
                expected: "2D tensor [cols, rows]".to_string(),
                got: format!("dims {:?}", info.dims),
            });
        }
        let cols = info.dims[0] as usize;
        let rows = info.dims[1] as usize;
        let raw = self.tensor_bytes(name)?;
        let mut blocks = Vec::with_capacity(raw.len() / 210);
        for chunk in raw.chunks_exact(210) {
            let mut ql = [0u8; 128];
            ql.copy_from_slice(&chunk[0..128]);
            let mut qh = [0u8; 64];
            qh.copy_from_slice(&chunk[128..192]);
            let mut scales = [0i8; 16];
            for (i, &b) in chunk[192..208].iter().enumerate() {
                scales[i] = b as i8;
            }
            let d = f16_to_f32(u16::from_le_bytes([chunk[208], chunk[209]]));
            blocks.push(Q6KBlock { ql, qh, scales, d });
        }
        Q6KMatrix::from_blocks(rows, cols, blocks)
    }

    /// Reads a 2D or 3D GGML tensor `[cols, rows, (experts)]` and returns `num_slices`
    /// row-major slices of shape `[rows, cols]`, keeping `Q8_0`, `Q4_0`, `Q4_K`, and `Q6_K`
    /// compressed in RAM.
    pub fn read_tensor_quantized_slices(
        &self,
        name: &str,
        num_slices: usize,
        rows: usize,
        cols: usize,
    ) -> Result<Vec<crate::llama::WeightMatrix>> {
        let info = self
            .tensor_info(name)
            .ok_or_else(|| NyrakError::InvalidData {
                context: "GgufFile::read_tensor_quantized_slices",
                message: format!("tensor '{name}' not found"),
            })?;
        let expected_numel = num_slices
            .checked_mul(rows)
            .and_then(|v| v.checked_mul(cols))
            .ok_or_else(|| NyrakError::InvalidData {
                context: "GgufFile::read_tensor_quantized_slices",
                message: format!("shape overflow for '{name}' [{num_slices}, {rows}, {cols}]"),
            })?;
        if info.numel()? != expected_numel {
            return Err(NyrakError::ShapeMismatch {
                context: "GgufFile::read_tensor_quantized_slices",
                expected: format!("{expected_numel} elements for '{name}' [{num_slices}, {rows}, {cols}]"),
                got: format!("{} elements (dims {:?})", info.numel()?, info.dims),
            });
        }
        let raw = self.tensor_bytes(name)?;
        let slice_elems = rows.checked_mul(cols).ok_or_else(|| NyrakError::InvalidData {
            context: "GgufFile::read_tensor_quantized_slices",
            message: "slice element overflow".to_string(),
        })?;
        let mut out = Vec::with_capacity(num_slices);

        match info.dtype {
            GgmlType::Q8_0 if cols % Q8_0_BLOCK_SIZE == 0 => {
                let bpr_slice = slice_elems / Q8_0_BLOCK_SIZE;
                let slice_bytes = bpr_slice * 34;
                for s in 0..num_slices {
                    let chunk_slice = &raw[s * slice_bytes..(s + 1) * slice_bytes];
                    let mut blocks = Vec::with_capacity(bpr_slice);
                    for chunk in chunk_slice.chunks_exact(34) {
                        let scale = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
                        let mut q = [0i8; Q8_0_BLOCK_SIZE];
                        for (i, &b) in chunk[2..34].iter().enumerate() {
                            q[i] = b as i8;
                        }
                        blocks.push(Q8_0Block { scale, q });
                    }
                    out.push(crate::llama::WeightMatrix::Q8_0(Q8_0Matrix::from_blocks(
                        rows, cols, blocks,
                    )?));
                }
            }
            GgmlType::Q4_0 if cols % Q4_0_BLOCK_SIZE == 0 => {
                let bpr_slice = slice_elems / Q4_0_BLOCK_SIZE;
                let slice_bytes = bpr_slice * 18;
                for s in 0..num_slices {
                    let chunk_slice = &raw[s * slice_bytes..(s + 1) * slice_bytes];
                    let mut blocks = Vec::with_capacity(bpr_slice);
                    for chunk in chunk_slice.chunks_exact(18) {
                        let scale = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
                        let mut qs = [0u8; Q4_0_BLOCK_SIZE / 2];
                        qs.copy_from_slice(&chunk[2..18]);
                        blocks.push(Q4_0Block { scale, qs });
                    }
                    out.push(crate::llama::WeightMatrix::Q4_0(Q4_0Matrix::from_blocks(
                        rows, cols, blocks,
                    )?));
                }
            }
            GgmlType::Q4K if cols % 256 == 0 => {
                let bpr_slice = slice_elems / 256;
                let slice_bytes = bpr_slice * 144;
                for s in 0..num_slices {
                    let chunk_slice = &raw[s * slice_bytes..(s + 1) * slice_bytes];
                    let mut blocks = Vec::with_capacity(bpr_slice);
                    for chunk in chunk_slice.chunks_exact(144) {
                        let d = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
                        let dmin = f16_to_f32(u16::from_le_bytes([chunk[2], chunk[3]]));
                        let mut scales = [0u8; 12];
                        scales.copy_from_slice(&chunk[4..16]);
                        let mut qs = [0u8; 128];
                        qs.copy_from_slice(&chunk[16..144]);
                        blocks.push(Q4KBlock { d, dmin, scales, qs });
                    }
                    out.push(crate::llama::WeightMatrix::Q4K(Q4KMatrix::from_blocks(
                        rows, cols, blocks,
                    )?));
                }
            }
            GgmlType::Q6K if cols % 256 == 0 => {
                let bpr_slice = slice_elems / 256;
                let slice_bytes = bpr_slice * 210;
                for s in 0..num_slices {
                    let chunk_slice = &raw[s * slice_bytes..(s + 1) * slice_bytes];
                    let mut blocks = Vec::with_capacity(bpr_slice);
                    for chunk in chunk_slice.chunks_exact(210) {
                        let mut ql = [0u8; 128];
                        ql.copy_from_slice(&chunk[0..128]);
                        let mut qh = [0u8; 64];
                        qh.copy_from_slice(&chunk[128..192]);
                        let mut scales = [0i8; 16];
                        for (i, &b) in chunk[192..208].iter().enumerate() {
                            scales[i] = b as i8;
                        }
                        let d = f16_to_f32(u16::from_le_bytes([chunk[208], chunk[209]]));
                        blocks.push(Q6KBlock { ql, qh, scales, d });
                    }
                    out.push(crate::llama::WeightMatrix::Q6K(Q6KMatrix::from_blocks(
                        rows, cols, blocks,
                    )?));
                }
            }
            _ => {
                let all = self.read_tensor_as_f32(name)?;
                for s in 0..num_slices {
                    let slice = all[s * slice_elems..(s + 1) * slice_elems].to_vec();
                    out.push(crate::llama::WeightMatrix::from_f32(slice, rows, cols));
                }
            }
        }
        Ok(out)
    }

    /// Reads a row-range `[row_start..row_start + num_rows]` from a 2D tensor, preserving
    /// compact quantized storage when aligned cleanly.
    pub fn read_tensor_row_slice(
        &self,
        name: &str,
        total_rows: usize,
        cols: usize,
        row_start: usize,
        num_rows: usize,
    ) -> Result<crate::llama::WeightMatrix> {
        let info = self
            .tensor_info(name)
            .ok_or_else(|| NyrakError::InvalidData {
                context: "GgufFile::read_tensor_row_slice",
                message: format!("tensor '{name}' not found"),
            })?;
        let expected_numel = total_rows.checked_mul(cols).ok_or_else(|| NyrakError::InvalidData {
            context: "GgufFile::read_tensor_row_slice",
            message: format!("shape overflow for '{name}' [{total_rows}, {cols}]"),
        })?;
        if info.numel()? != expected_numel {
            return Err(NyrakError::ShapeMismatch {
                context: "GgufFile::read_tensor_row_slice",
                expected: format!("{expected_numel} elements for '{name}' [{total_rows}, {cols}]"),
                got: format!("{} elements (dims {:?})", info.numel()?, info.dims),
            });
        }
        if row_start.checked_add(num_rows).map(|e| e > total_rows).unwrap_or(true) {
            return Err(NyrakError::OutOfBounds {
                context: "GgufFile::read_tensor_row_slice",
                index: row_start.saturating_add(num_rows),
                len: total_rows,
            });
        }
        let raw = self.tensor_bytes(name)?;
        match info.dtype {
            GgmlType::Q8_0 if cols % Q8_0_BLOCK_SIZE == 0 => {
                let row_bytes = (cols / Q8_0_BLOCK_SIZE) * 34;
                let sub = &raw[row_start * row_bytes..(row_start + num_rows) * row_bytes];
                let mut blocks = Vec::with_capacity(sub.len() / 34);
                for chunk in sub.chunks_exact(34) {
                    let scale = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
                    let mut q = [0i8; Q8_0_BLOCK_SIZE];
                    for (i, &b) in chunk[2..34].iter().enumerate() {
                        q[i] = b as i8;
                    }
                    blocks.push(Q8_0Block { scale, q });
                }
                Ok(crate::llama::WeightMatrix::Q8_0(Q8_0Matrix::from_blocks(
                    num_rows, cols, blocks,
                )?))
            }
            GgmlType::Q4_0 if cols % Q4_0_BLOCK_SIZE == 0 => {
                let row_bytes = (cols / Q4_0_BLOCK_SIZE) * 18;
                let sub = &raw[row_start * row_bytes..(row_start + num_rows) * row_bytes];
                let mut blocks = Vec::with_capacity(sub.len() / 18);
                for chunk in sub.chunks_exact(18) {
                    let scale = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
                    let mut qs = [0u8; Q4_0_BLOCK_SIZE / 2];
                    qs.copy_from_slice(&chunk[2..18]);
                    blocks.push(Q4_0Block { scale, qs });
                }
                Ok(crate::llama::WeightMatrix::Q4_0(Q4_0Matrix::from_blocks(
                    num_rows, cols, blocks,
                )?))
            }
            GgmlType::Q4K if cols % 256 == 0 => {
                let row_bytes = (cols / 256) * 144;
                let sub = &raw[row_start * row_bytes..(row_start + num_rows) * row_bytes];
                let mut blocks = Vec::with_capacity(sub.len() / 144);
                for chunk in sub.chunks_exact(144) {
                    let d = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
                    let dmin = f16_to_f32(u16::from_le_bytes([chunk[2], chunk[3]]));
                    let mut scales = [0u8; 12];
                    scales.copy_from_slice(&chunk[4..16]);
                    let mut qs = [0u8; 128];
                    qs.copy_from_slice(&chunk[16..144]);
                    blocks.push(Q4KBlock { d, dmin, scales, qs });
                }
                Ok(crate::llama::WeightMatrix::Q4K(Q4KMatrix::from_blocks(
                    num_rows, cols, blocks,
                )?))
            }
            GgmlType::Q6K if cols % 256 == 0 => {
                let row_bytes = (cols / 256) * 210;
                let sub = &raw[row_start * row_bytes..(row_start + num_rows) * row_bytes];
                let mut blocks = Vec::with_capacity(sub.len() / 210);
                for chunk in sub.chunks_exact(210) {
                    let mut ql = [0u8; 128];
                    ql.copy_from_slice(&chunk[0..128]);
                    let mut qh = [0u8; 64];
                    qh.copy_from_slice(&chunk[128..192]);
                    let mut scales = [0i8; 16];
                    for (i, &b) in chunk[192..208].iter().enumerate() {
                        scales[i] = b as i8;
                    }
                    let d = f16_to_f32(u16::from_le_bytes([chunk[208], chunk[209]]));
                    blocks.push(Q6KBlock { ql, qh, scales, d });
                }
                Ok(crate::llama::WeightMatrix::Q6K(Q6KMatrix::from_blocks(
                    num_rows, cols, blocks,
                )?))
            }
            _ => {
                let all = self.read_tensor_as_f32(name)?;
                let start = row_start * cols;
                let end = (row_start + num_rows) * cols;
                Ok(crate::llama::WeightMatrix::from_f32(
                    all[start..end].to_vec(),
                    num_rows,
                    cols,
                ))
            }
        }
    }

    /// Convenience helper for `general.architecture`.
    pub fn architecture(&self) -> Option<&str> {
        self.metadata.get("general.architecture")?.as_str()
    }
}

/// Decodes 6-bit packed scale and min indices inside a GGML `Q4_K` super-block.
#[inline]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// Converts an IEEE 754 binary16 value into `f32`.
fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal half-float
        let mut m = mant;
        let mut e = -14i32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let f_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f_exp | (m << 13));
    }
    if exp == 31 {
        let f_exp = 0xFFu32 << 23;
        return f32::from_bits(sign | f_exp | (mant << 13));
    }

    let f_exp = (exp + 112) << 23;
    f32::from_bits(sign | f_exp | (mant << 13))
}

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).ok_or_else(|| NyrakError::InvalidData {
            context: "gguf::Cursor",
            message: "read offset overflow".to_string(),
        })?;
        if end > self.bytes.len() {
            return Err(NyrakError::InvalidData {
                context: "gguf::Cursor",
                message: format!(
                    "unexpected EOF at {} (need {n} bytes, len {})",
                    self.pos,
                    self.bytes.len()
                ),
            });
        }
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_u16(&mut self) -> Result<u16> {
        let b = self.read_bytes(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> Result<u32> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> Result<u64> {
        let b = self.read_bytes(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_string(&mut self) -> Result<String> {
        let len = usize::try_from(self.read_u64()?).map_err(|_| NyrakError::InvalidData {
            context: "gguf::read_string",
            message: "string length exceeds usize".to_string(),
        })?;
        let raw = self.read_bytes(len)?;
        std::str::from_utf8(raw)
            .map(|s| s.to_owned())
            .map_err(|err| NyrakError::InvalidData {
                context: "gguf::read_string",
                message: format!("invalid UTF-8: {err}"),
            })
    }
}

fn read_value(cur: &mut Cursor<'_>, type_id: u32) -> Result<GgufValue> {
    match type_id {
        0 => Ok(GgufValue::U8(cur.read_u8()?)),
        1 => Ok(GgufValue::I8(cur.read_u8()? as i8)),
        2 => Ok(GgufValue::U16(cur.read_u16()?)),
        3 => Ok(GgufValue::I16(cur.read_u16()? as i16)),
        4 => Ok(GgufValue::U32(cur.read_u32()?)),
        5 => Ok(GgufValue::I32(cur.read_u32()? as i32)),
        6 => Ok(GgufValue::F32(f32::from_bits(cur.read_u32()?))),
        7 => Ok(GgufValue::Bool(cur.read_u8()? != 0)),
        8 => Ok(GgufValue::String(cur.read_string()?)),
        9 => {
            let elem_type = cur.read_u32()?;
            let len = usize::try_from(cur.read_u64()?).map_err(|_| NyrakError::InvalidData {
                context: "gguf::read_value",
                message: "array length exceeds usize".to_string(),
            })?;
            let mut items = Vec::with_capacity(len.min(cur.bytes.len().saturating_sub(cur.pos)));
            for _ in 0..len {
                items.push(read_value(cur, elem_type)?);
            }
            Ok(GgufValue::Array(items))
        }
        10 => Ok(GgufValue::U64(cur.read_u64()?)),
        11 => Ok(GgufValue::I64(cur.read_u64()? as i64)),
        12 => Ok(GgufValue::F64(f64::from_bits(cur.read_u64()?))),
        other => Err(NyrakError::InvalidData {
            context: "gguf::read_value",
            message: format!("unknown GGUF metadata type id {other}"),
        }),
    }
}

fn stream_read_u8<R: Read>(r: &mut R) -> Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}

fn stream_read_u16<R: Read>(r: &mut R) -> Result<u16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
}

fn stream_read_u32<R: Read>(r: &mut R) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn stream_read_u64<R: Read>(r: &mut R) -> Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn stream_read_string<R: Read>(r: &mut R) -> Result<String> {
    let len = usize::try_from(stream_read_u64(r)?).map_err(|_| NyrakError::InvalidData {
        context: "gguf::stream_read_string",
        message: "string length exceeds usize".to_string(),
    })?;
    if len > 64 * 1024 * 1024 {
        return Err(NyrakError::InvalidData {
            context: "gguf::stream_read_string",
            message: format!("string length ({len}) exceeds safety limit"),
        });
    }
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    String::from_utf8(buf).map_err(|err| NyrakError::InvalidData {
        context: "gguf::stream_read_string",
        message: format!("invalid UTF-8: {err}"),
    })
}

fn stream_read_value<R: Read>(r: &mut R, type_id: u32) -> Result<GgufValue> {
    match type_id {
        0 => Ok(GgufValue::U8(stream_read_u8(r)?)),
        1 => Ok(GgufValue::I8(stream_read_u8(r)? as i8)),
        2 => Ok(GgufValue::U16(stream_read_u16(r)?)),
        3 => Ok(GgufValue::I16(stream_read_u16(r)? as i16)),
        4 => Ok(GgufValue::U32(stream_read_u32(r)?)),
        5 => Ok(GgufValue::I32(stream_read_u32(r)? as i32)),
        6 => Ok(GgufValue::F32(f32::from_bits(stream_read_u32(r)?))),
        7 => Ok(GgufValue::Bool(stream_read_u8(r)? != 0)),
        8 => Ok(GgufValue::String(stream_read_string(r)?)),
        9 => {
            let elem_type = stream_read_u32(r)?;
            let len = usize::try_from(stream_read_u64(r)?).map_err(|_| NyrakError::InvalidData {
                context: "gguf::stream_read_value",
                message: "array length exceeds usize".to_string(),
            })?;
            if len > 10_000_000 {
                return Err(NyrakError::InvalidData {
                    context: "gguf::stream_read_value",
                    message: format!("array length ({len}) exceeds safety limit"),
                });
            }
            let mut items = Vec::with_capacity(len.min(4096));
            for _ in 0..len {
                items.push(stream_read_value(r, elem_type)?);
            }
            Ok(GgufValue::Array(items))
        }
        10 => Ok(GgufValue::U64(stream_read_u64(r)?)),
        11 => Ok(GgufValue::I64(stream_read_u64(r)? as i64)),
        12 => Ok(GgufValue::F64(f64::from_bits(stream_read_u64(r)?))),
        other => Err(NyrakError::InvalidData {
            context: "gguf::stream_read_value",
            message: format!("unknown GGUF metadata type id {other}"),
        }),
    }
}

fn align_up(offset: usize, alignment: usize) -> Result<usize> {
    let rem = offset % alignment;
    if rem == 0 {
        Ok(offset)
    } else {
        offset
            .checked_add(alignment - rem)
            .ok_or_else(|| NyrakError::InvalidData {
                context: "gguf::align_up",
                message: "alignment offset overflow".to_string(),
            })
    }
}
