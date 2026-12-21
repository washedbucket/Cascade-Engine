//! Reading GGUF files: the header, metadata values, tensor descriptions and the tensor types with their block sizes.

use anyhow::{Context, Result, bail, ensure};
use std::collections::BTreeMap;
use std::path::Path;

pub const MAGIC: u32 = 0x4655_4747;
pub const DEFAULT_ALIGNMENT: u64 = 32;
const MAX_TENSORS: u64 = 1 << 21;
const MAX_METADATA_ENTRIES: u64 = 1 << 20;
const MAX_STRING_BYTES: u64 = 64 << 20;
const MAX_ARRAY_LEN: u64 = 1 << 28;
const MAX_DIMENSIONS: u32 = 4;
const MAX_PARSE_ALLOCATION: u64 = 512 << 20;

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
    Iq1M,
    Bf16,
    Tq1_0,
    Tq2_0,
    Mxfp4,
    Q1_0,
    Q2_0,
    /// NVIDIA's FP4: blocks of 64 E2M1 values with an unsigned E4M3 scale per 16.
    Nvfp4,
    /// FP8 E4M3 weights, one byte each (a per-tensor `.scale` usually comes with them).
    F8E4m3,
    /// 32-bit integers (DeepSeek V4's hash-routing table); read raw, never multiplied.
    I32,
    /// LittleBit binary low-rank factors (`littlebit.rs`); Cascade's own type, its size comes from its header.
    LittleBit,
}

impl GgmlType {
    pub fn from_id(id: u32) -> Result<Self> {
        Ok(match id {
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
            21 => Self::Iq3S,
            22 => Self::Iq2S,
            23 => Self::Iq4Xs,
            29 => Self::Iq1M,
            30 => Self::Bf16,
            34 => Self::Tq1_0,
            35 => Self::Tq2_0,
            39 => Self::Mxfp4,
            41 => Self::Q1_0,
            42 => Self::Q2_0,
            40 => Self::Nvfp4,
            43 => Self::F8E4m3,
            26 => Self::I32,
            250 => Self::LittleBit,
            other => bail!("unsupported ggml tensor type id {other}"),
        })
    }

    pub fn id(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q4_0 => 2,
            Self::Q4_1 => 3,
            Self::Q5_0 => 6,
            Self::Q5_1 => 7,
            Self::Q8_0 => 8,
            Self::Q8_1 => 9,
            Self::Q2K => 10,
            Self::Q3K => 11,
            Self::Q4K => 12,
            Self::Q5K => 13,
            Self::Q6K => 14,
            Self::Q8K => 15,
            Self::Iq2Xxs => 16,
            Self::Iq2Xs => 17,
            Self::Iq3Xxs => 18,
            Self::Iq1S => 19,
            Self::Iq4Nl => 20,
            Self::Iq3S => 21,
            Self::Iq2S => 22,
            Self::Iq4Xs => 23,
            Self::Iq1M => 29,
            Self::Bf16 => 30,
            Self::Tq1_0 => 34,
            Self::Tq2_0 => 35,
            Self::Mxfp4 => 39,
            Self::Q1_0 => 41,
            Self::Q2_0 => 42,
            Self::Nvfp4 => 40,
            Self::F8E4m3 => 43,
            Self::I32 => 26,
            Self::LittleBit => 250,
        }
    }

    pub fn block_elements(self) -> u64 {
        match self {
            Self::F32 | Self::I32 | Self::LittleBit => 1,
            Self::F16 => 1,
            Self::Q4_0 => 32,
            Self::Q4_1 => 32,
            Self::Q5_0 => 32,
            Self::Q5_1 => 32,
            Self::Q8_0 => 32,
            Self::Q8_1 => 32,
            Self::Q2K => 256,
            Self::Q3K => 256,
            Self::Q4K => 256,
            Self::Q5K => 256,
            Self::Q6K => 256,
            Self::Q8K => 256,
            Self::Iq2Xxs => 256,
            Self::Iq2Xs => 256,
            Self::Iq3Xxs => 256,
            Self::Iq1S => 256,
            Self::Iq4Nl => 32,
            Self::Iq3S => 256,
            Self::Iq2S => 256,
            Self::Iq4Xs => 256,
            Self::Iq1M => 256,
            Self::Bf16 => 1,
            Self::Tq1_0 => 256,
            Self::Tq2_0 => 256,
            Self::Mxfp4 => 32,
            Self::Q1_0 => 128,
            Self::Q2_0 => 64,
            Self::Nvfp4 => 64,
            // One value per block in ggml; handled here in runs of 32 (same bytes) so the loops stay vectorized.
            Self::F8E4m3 => 32,
        }
    }

    pub fn block_bytes(self) -> u64 {
        match self {
            Self::F32 | Self::I32 => 4,
            // Not stored in blocks: a whole-tensor header gives the size, and rows have no stride of their own.
            Self::LittleBit => 0,
            Self::F16 => 2,
            Self::Q4_0 => 18,
            Self::Q4_1 => 20,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Q8_0 => 34,
            Self::Q8_1 => 36,
            Self::Q2K => 84,
            Self::Q3K => 110,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
            Self::Q8K => 292,
            Self::Iq2Xxs => 66,
            Self::Iq2Xs => 74,
            Self::Iq3Xxs => 98,
            Self::Iq1S => 50,
            Self::Iq4Nl => 18,
            Self::Iq3S => 110,
            Self::Iq2S => 82,
            Self::Iq4Xs => 136,
            Self::Iq1M => 56,
            Self::Bf16 => 2,
            Self::Tq1_0 => 54,
            Self::Tq2_0 => 66,
            Self::Mxfp4 => 17,
            Self::Q1_0 => 18,
            Self::Q2_0 => 18,
            Self::Nvfp4 => 36,
            Self::F8E4m3 => 32,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Q4_0 => "Q4_0",
            Self::Q4_1 => "Q4_1",
            Self::Q5_0 => "Q5_0",
            Self::Q5_1 => "Q5_1",
            Self::Q8_0 => "Q8_0",
            Self::Q8_1 => "Q8_1",
            Self::Q2K => "Q2_K",
            Self::Q3K => "Q3_K",
            Self::Q4K => "Q4_K",
            Self::Q5K => "Q5_K",
            Self::Q6K => "Q6_K",
            Self::Q8K => "Q8_K",
            Self::Iq2Xxs => "IQ2_XXS",
            Self::Iq2Xs => "IQ2_XS",
            Self::Iq3Xxs => "IQ3_XXS",
            Self::Iq1S => "IQ1_S",
            Self::Iq4Nl => "IQ4_NL",
            Self::Iq3S => "IQ3_S",
            Self::Iq2S => "IQ2_S",
            Self::Iq4Xs => "IQ4_XS",
            Self::Iq1M => "IQ1_M",
            Self::Bf16 => "BF16",
            Self::Tq1_0 => "TQ1_0",
            Self::Tq2_0 => "TQ2_0",
            Self::Mxfp4 => "MXFP4",
            Self::Q1_0 => "Q1_0",
            Self::Q2_0 => "Q2_0",
            Self::Nvfp4 => "NVFP4",
            Self::F8E4m3 => "F8_E4M3",
            Self::I32 => "I32",
            Self::LittleBit => "LITTLEBIT",
        }
    }

    pub fn bytes_for(self, elements: u64) -> Result<u64> {
        let block = self.block_elements();
        ensure!(
            elements.is_multiple_of(block),
            "tensor element count {elements} is not a multiple of the {} block size {block}",
            self.name()
        );
        elements
            .checked_div(block)
            .and_then(|blocks| blocks.checked_mul(self.block_bytes()))
            .context("tensor size overflow")
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<Value>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U8(x) => Some(x as u64),
            Self::U16(x) => Some(x as u64),
            Self::U32(x) => Some(x as u64),
            Self::U64(x) => Some(x),
            Self::I8(x) if x >= 0 => Some(x as u64),
            Self::I16(x) if x >= 0 => Some(x as u64),
            Self::I32(x) if x >= 0 => Some(x as u64),
            Self::I64(x) if x >= 0 => Some(x as u64),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(x) => Some(x),
            Self::F64(x) => Some(x as f32),
            _ => self.as_u64().map(|x| x as f32),
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(x) => Some(x.as_str()),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(x) => Some(x),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Self::Array(x) => Some(x.as_slice()),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dimensions: Vec<u64>,
    pub kind: GgmlType,
    pub offset: u64,
    pub bytes: u64,
}

impl TensorInfo {
    pub fn elements(&self) -> u64 {
        self.dimensions.iter().fold(1u64, |total, dimension| total.saturating_mul(*dimension))
    }
}

#[derive(Debug, Clone)]
pub struct Gguf {
    pub version: u32,
    pub alignment: u64,
    pub metadata: BTreeMap<String, Value>,
    pub tensors: Vec<TensorInfo>,
    pub data_offset: u64,
    pub file_bytes: u64,
}

struct Reader<'a> {
    data: &'a [u8],
    position: usize,
    allocated: u64,
}

impl<'a> Reader<'a> {
    fn charge(&mut self, bytes: u64) -> Result<()> {
        self.allocated = self.allocated.checked_add(bytes).context("gguf allocation accounting overflow")?;
        ensure!(
            self.allocated <= MAX_PARSE_ALLOCATION,
            "gguf metadata would need more than {MAX_PARSE_ALLOCATION} bytes of memory to load"
        );
        Ok(())
    }

    fn take(&mut self, count: usize) -> Result<&'a [u8]> {
        let end = self.position.checked_add(count).context("gguf read overflow")?;
        let slice = self.data.get(self.position..end).context("gguf file is truncated")?;
        self.position = end;
        Ok(slice)
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into()?))
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into()?))
    }

    fn string(&mut self) -> Result<String> {
        let len = self.u64()?;
        ensure!(len <= MAX_STRING_BYTES, "gguf string of {len} bytes exceeds the {MAX_STRING_BYTES} byte limit");
        let bytes = self.take(len as usize)?;
        self.charge(len.saturating_add(std::mem::size_of::<String>() as u64))?;
        String::from_utf8(bytes.to_vec()).context("gguf string is not valid UTF-8")
    }

    fn value(&mut self, type_id: u32, depth: u32) -> Result<Value> {
        self.charge(std::mem::size_of::<Value>() as u64)?;
        Ok(match type_id {
            0 => Value::U8(self.u8()?),
            1 => Value::I8(self.u8()? as i8),
            2 => Value::U16(self.u16()?),
            3 => Value::I16(self.u16()? as i16),
            4 => Value::U32(self.u32()?),
            5 => Value::I32(self.u32()? as i32),
            6 => Value::F32(f32::from_bits(self.u32()?)),
            7 => Value::Bool(self.u8()? != 0),
            8 => Value::String(self.string()?),
            9 => {
                ensure!(depth == 0, "nested gguf arrays are not supported");
                let element_type = self.u32()?;
                let len = self.u64()?;
                ensure!(len <= MAX_ARRAY_LEN, "gguf array of {len} entries exceeds the limit");
                if element_type == 9 {
                    bail!("nested gguf arrays are not supported");
                }
                let mut items = Vec::with_capacity((len as usize).min(4096));
                for _ in 0..len {
                    items.push(self.value(element_type, depth + 1)?);
                }
                Value::Array(items)
            }
            10 => Value::U64(self.u64()?),
            11 => Value::I64(self.u64()? as i64),
            12 => Value::F64(f64::from_bits(self.u64()?)),
            other => bail!("unsupported gguf metadata type {other}"),
        })
    }
}

fn align_up(value: u64, alignment: u64) -> Result<u64> {
    let rest = value % alignment;
    if rest == 0 {
        return Ok(value);
    }
    value.checked_add(alignment - rest).context("gguf alignment overflow")
}

impl Gguf {
    pub fn parse(data: &[u8]) -> Result<Self> {
        let mut reader = Reader { data, position: 0, allocated: 0 };
        ensure!(reader.u32()? == MAGIC, "file is not in GGUF format");
        let version = reader.u32()?;
        ensure!((2..=3).contains(&version), "unsupported GGUF version {version}");
        let tensor_count = reader.u64()?;
        let metadata_count = reader.u64()?;
        ensure!(tensor_count <= MAX_TENSORS, "gguf declares {tensor_count} tensors");
        ensure!(metadata_count <= MAX_METADATA_ENTRIES, "gguf declares {metadata_count} metadata entries");
        let mut metadata = BTreeMap::new();
        for _ in 0..metadata_count {
            let key = reader.string()?;
            let type_id = reader.u32()?;
            let value = reader.value(type_id, 0).with_context(|| format!("invalid gguf metadata value for {key}"))?;
            ensure!(!metadata.contains_key(&key), "gguf metadata key {key} appears more than once");
            metadata.insert(key, value);
        }
        let alignment = match metadata.get("general.alignment").and_then(Value::as_u64) {
            Some(value) => {
                ensure!(value >= 8 && value.is_power_of_two() && value <= 1 << 20, "invalid gguf alignment {value}");
                value
            }
            None => DEFAULT_ALIGNMENT,
        };
        let mut tensors = Vec::with_capacity((tensor_count as usize).min(4096));
        let mut names = std::collections::BTreeSet::new();
        for _ in 0..tensor_count {
            let name = reader.string()?;
            reader.charge(std::mem::size_of::<TensorInfo>() as u64 + u64::from(MAX_DIMENSIONS) * 8)?;
            ensure!(names.insert(name.clone()), "gguf tensor {name} appears more than once");
            let dimension_count = reader.u32()?;
            ensure!(dimension_count <= MAX_DIMENSIONS, "tensor {name} declares {dimension_count} dimensions");
            let mut dimensions = Vec::with_capacity(dimension_count as usize);
            let mut elements: u64 = 1;
            for _ in 0..dimension_count {
                let dimension = reader.u64()?;
                ensure!(dimension > 0, "tensor {name} has a zero dimension");
                elements =
                    elements.checked_mul(dimension).with_context(|| format!("tensor {name} element count overflow"))?;
                dimensions.push(dimension);
            }
            let kind = GgmlType::from_id(reader.u32()?).with_context(|| format!("tensor {name}"))?;
            let offset = reader.u64()?;
            ensure!(offset % alignment == 0, "tensor {name} is not aligned to {alignment} bytes");
            let bytes = kind.bytes_for(elements).with_context(|| format!("tensor {name}"))?;
            tensors.push(TensorInfo { name, dimensions, kind, offset, bytes });
        }
        let data_offset = if tensors.is_empty() {
            (reader.position as u64).min(data.len() as u64)
        } else {
            align_up(reader.position as u64, alignment)?
        };
        let file_bytes = data.len() as u64;
        ensure!(data_offset <= file_bytes, "gguf tensor data starts past the end of the file");
        for tensor in tensors.iter_mut().filter(|t| t.kind == GgmlType::LittleBit) {
            let start = data_offset
                .checked_add(tensor.offset)
                .filter(|s| *s <= file_bytes)
                .with_context(|| format!("tensor {} starts past the end of the file", tensor.name))?;
            tensor.bytes = crate::engine::littlebit::size_at(&data[start as usize..])
                .with_context(|| format!("tensor {}", tensor.name))?;
        }
        for tensor in &tensors {
            let end = data_offset
                .checked_add(tensor.offset)
                .and_then(|start| start.checked_add(tensor.bytes))
                .with_context(|| format!("tensor {} offset overflow", tensor.name))?;
            ensure!(
                end <= file_bytes,
                "tensor {} extends {} bytes past the end of the file",
                tensor.name,
                end - file_bytes
            );
        }
        Ok(Self { version, alignment, metadata, tensors, data_offset, file_bytes })
    }

    pub fn open(path: &Path) -> Result<(crate::engine::loader::MappedModel, Self)> {
        let mapped = crate::engine::loader::map_read_only(path)?;
        let parsed = Self::parse(mapped.as_slice())?;
        Ok((mapped, parsed))
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.metadata.get(key)
    }

    pub fn architecture(&self) -> Option<&str> {
        self.get("general.architecture").and_then(Value::as_str)
    }

    pub fn name(&self) -> Option<&str> {
        self.get("general.name").and_then(Value::as_str)
    }

    pub fn arch_key(&self, suffix: &str) -> Option<&Value> {
        let architecture = self.architecture()?;
        self.get(&format!("{architecture}.{suffix}"))
    }

    fn arch_u64(&self, suffix: &str) -> Option<u64> {
        self.arch_key(suffix).and_then(Value::as_u64)
    }

    pub fn context_length(&self) -> Option<u64> {
        self.arch_u64("context_length")
    }
    pub fn embedding_length(&self) -> Option<u64> {
        self.arch_u64("embedding_length")
    }
    pub fn block_count(&self) -> Option<u64> {
        self.arch_u64("block_count")
    }
    pub fn feed_forward_length(&self) -> Option<u64> {
        self.arch_u64("feed_forward_length")
    }
    pub fn head_count(&self) -> Option<u64> {
        self.arch_u64("attention.head_count")
    }
    pub fn head_count_kv(&self) -> Option<u64> {
        self.arch_u64("attention.head_count_kv").or_else(|| self.head_count())
    }
    pub fn expert_count(&self) -> Option<u64> {
        self.arch_u64("expert_count")
    }
    pub fn expert_used_count(&self) -> Option<u64> {
        self.arch_u64("expert_used_count")
    }
    pub fn rope_freq_base(&self) -> Option<f32> {
        self.arch_key("rope.freq_base").and_then(Value::as_f32)
    }
    pub fn rms_norm_epsilon(&self) -> Option<f32> {
        self.arch_key("attention.layer_norm_rms_epsilon").and_then(Value::as_f32)
    }

    pub fn key_length(&self) -> Option<u64> {
        self.arch_u64("attention.key_length").or_else(|| {
            let embedding = self.embedding_length()?;
            let heads = self.head_count()?;
            embedding.checked_div(heads)
        })
    }

    pub fn value_length(&self) -> Option<u64> {
        self.arch_u64("attention.value_length").or_else(|| self.key_length())
    }

    pub fn vocab_size(&self) -> Option<u64> {
        self.arch_u64("vocab_size")
            .or_else(|| self.get("tokenizer.ggml.tokens").and_then(Value::as_array).map(|x| x.len() as u64))
    }

    pub fn parameters(&self) -> u64 {
        self.tensors.iter().fold(0u64, |total, tensor| total.saturating_add(tensor.elements()))
    }

    pub fn tensor_bytes(&self) -> u64 {
        self.tensors.iter().fold(0u64, |total, tensor| total.saturating_add(tensor.bytes))
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|x| x.name == name)
    }

    pub fn quantization(&self) -> Option<&'static str> {
        let mut counts: BTreeMap<&'static str, u64> = BTreeMap::new();
        for tensor in &self.tensors {
            let entry = counts.entry(tensor.kind.name()).or_default();
            *entry = entry.saturating_add(tensor.elements());
        }
        counts.into_iter().max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(a.0))).map(|(name, _)| name)
    }

    pub fn kv_bytes_per_token(&self) -> Option<u64> {
        let blocks = self.block_count()?;
        let heads = self.head_count_kv()?;
        let key = self.key_length()?;
        let value = self.value_length()?;
        blocks.checked_mul(heads)?.checked_mul(key.checked_add(value)?)?.checked_mul(2)
    }
}
