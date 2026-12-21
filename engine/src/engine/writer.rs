//! Writing GGUF files, with tensors given as bytes or produced lazily when written.

use super::gguf::{DEFAULT_ALIGNMENT, GgmlType, MAGIC, Value};
use anyhow::{Result, ensure};
use std::io::Write;
use std::path::Path;

pub type Produce<'a> = Box<dyn Fn() -> Result<Vec<u8>> + 'a>;

pub enum Source<'a> {
    Owned(Vec<u8>),
    Borrowed(&'a [u8]),
    Lazy(u64, Produce<'a>),
}

impl Source<'_> {
    fn size(&self) -> u64 {
        match self {
            Source::Owned(b) => b.len() as u64,
            Source::Borrowed(b) => b.len() as u64,
            Source::Lazy(size, _) => *size,
        }
    }
}

pub struct Pending<'a> {
    pub name: String,
    pub dimensions: Vec<u64>,
    pub kind: GgmlType,
    pub source: Source<'a>,
}

#[derive(Default)]
pub struct Writer<'a> {
    metadata: Vec<(String, Value)>,
    tensors: Vec<Pending<'a>>,
}

fn type_of(value: &Value) -> u32 {
    match value {
        Value::U8(_) => 0,
        Value::I8(_) => 1,
        Value::U16(_) => 2,
        Value::I16(_) => 3,
        Value::U32(_) => 4,
        Value::I32(_) => 5,
        Value::F32(_) => 6,
        Value::Bool(_) => 7,
        Value::String(_) => 8,
        Value::Array(_) => 9,
        Value::U64(_) => 10,
        Value::I64(_) => 11,
        Value::F64(_) => 12,
    }
}

fn put_string(out: &mut Vec<u8>, text: &str) {
    out.extend_from_slice(&(text.len() as u64).to_le_bytes());
    out.extend_from_slice(text.as_bytes());
}

fn put_value(out: &mut Vec<u8>, value: &Value) {
    match value {
        Value::U8(x) => out.push(*x),
        Value::I8(x) => out.push(*x as u8),
        Value::U16(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::I16(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::U32(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::I32(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::F32(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::Bool(x) => out.push(u8::from(*x)),
        Value::String(x) => put_string(out, x),
        Value::Array(items) => {
            let element = items.first().map(type_of).unwrap_or(4);
            out.extend_from_slice(&element.to_le_bytes());
            out.extend_from_slice(&(items.len() as u64).to_le_bytes());
            for item in items {
                put_value(out, item);
            }
        }
        Value::U64(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::I64(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::F64(x) => out.extend_from_slice(&x.to_le_bytes()),
    }
}

impl<'a> Writer<'a> {
    pub fn set(&mut self, key: &str, value: Value) {
        self.metadata.retain(|(k, _)| k != key);
        self.metadata.push((key.to_string(), value));
    }

    pub fn add_f32(&mut self, name: &str, dimensions: &[u64], values: &[f32]) -> Result<()> {
        ensure!(
            dimensions.iter().product::<u64>() as usize == values.len(),
            "tensor {name} has {} values for shape {dimensions:?}",
            values.len()
        );
        let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.tensors.push(Pending {
            name: name.to_string(),
            dimensions: dimensions.to_vec(),
            kind: GgmlType::F32,
            source: Source::Owned(bytes),
        });
        Ok(())
    }

    pub fn add(&mut self, pending: Pending<'a>) {
        self.tensors.push(pending);
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        let mut head = Vec::new();
        head.extend_from_slice(&MAGIC.to_le_bytes());
        head.extend_from_slice(&3u32.to_le_bytes());
        head.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        head.extend_from_slice(&(self.metadata.len() as u64).to_le_bytes());
        for (key, value) in &self.metadata {
            put_string(&mut head, key);
            head.extend_from_slice(&type_of(value).to_le_bytes());
            put_value(&mut head, value);
        }
        let align = |n: u64| n.div_ceil(DEFAULT_ALIGNMENT) * DEFAULT_ALIGNMENT;
        let mut offset = 0u64;
        for tensor in &self.tensors {
            put_string(&mut head, &tensor.name);
            head.extend_from_slice(&(tensor.dimensions.len() as u32).to_le_bytes());
            for d in &tensor.dimensions {
                head.extend_from_slice(&d.to_le_bytes());
            }
            head.extend_from_slice(&tensor.kind.id().to_le_bytes());
            head.extend_from_slice(&offset.to_le_bytes());
            offset = align(offset + tensor.source.size());
        }
        let padded = align(head.len() as u64) as usize;
        head.resize(padded, 0);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let tmp = path.with_extension("gguf.partial");
        {
            let mut file = std::io::BufWriter::new(std::fs::File::create(&tmp)?);
            file.write_all(&head)?;
            let mut written = 0u64;
            for tensor in &self.tensors {
                let size = tensor.source.size();
                match &tensor.source {
                    Source::Owned(bytes) => file.write_all(bytes)?,
                    Source::Borrowed(bytes) => file.write_all(bytes)?,
                    Source::Lazy(_, produce) => {
                        let bytes = produce()?;
                        ensure!(
                            bytes.len() as u64 == size,
                            "tensor {} produced {} bytes instead of {size}",
                            tensor.name,
                            bytes.len()
                        );
                        file.write_all(&bytes)?;
                    }
                }
                written += size;
                let next = align(written);
                file.write_all(&vec![0u8; (next - written) as usize])?;
                written = next;
            }
            file.flush()?;
            file.get_ref().sync_all()?;
        }
        std::fs::rename(&tmp, path)?;
        Ok(())
    }
}
