//! Reading PyTorch checkpoints (ZIP with a pickle) without running any pickled code: only tensor references are
//! understood.

use anyhow::{Context, Result, bail, ensure};
use std::collections::HashMap;
use std::io::Read;
use std::path::Path;

const MAX_PICKLE: u64 = 64 << 20;
const MAX_STACK: usize = 1 << 20;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    F32,
    F16,
    Bf16,
    F64,
    I64,
    I32,
    I8,
    U8,
    Bool,
}

impl Kind {
    fn from_storage(name: &str) -> Option<Self> {
        Some(match name {
            "FloatStorage" => Self::F32,
            "HalfStorage" => Self::F16,
            "BFloat16Storage" => Self::Bf16,
            "DoubleStorage" => Self::F64,
            "LongStorage" => Self::I64,
            "IntStorage" => Self::I32,
            "CharStorage" => Self::I8,
            "ByteStorage" => Self::U8,
            "BoolStorage" => Self::Bool,
            _ => return None,
        })
    }

    pub fn size(self) -> usize {
        match self {
            Self::F64 | Self::I64 => 8,
            Self::F32 | Self::I32 => 4,
            Self::F16 | Self::Bf16 => 2,
            Self::I8 | Self::U8 | Self::Bool => 1,
        }
    }
}

#[derive(Debug, Clone)]
enum Value {
    None,
    Bool,
    Int(i64),
    Float,
    Str(String),
    Tuple(Vec<Value>),
    List(Vec<Value>),
    Dict(Vec<(Value, Value)>),
    Global(String, String),
    Storage(String, Kind),
    Tensor(TensorRef),
    Mark,
    Opaque,
}

#[derive(Debug, Clone)]
pub struct TensorRef {
    pub storage: String,
    pub kind: Kind,
    pub offset: usize,
    pub shape: Vec<usize>,
    pub stride: Vec<usize>,
}

fn ints(value: &Value) -> Result<Vec<usize>> {
    match value {
        Value::Tuple(items) | Value::List(items) => items
            .iter()
            .map(|v| match v {
                Value::Int(n) if *n >= 0 => Ok(*n as usize),
                _ => bail!("a tensor size is not a whole number"),
            })
            .collect(),
        _ => bail!("a tensor size is not a tuple"),
    }
}

fn reduce(callable: Value, args: Value) -> Result<Value> {
    let Value::Global(module, name) = callable else { return Ok(Value::Opaque) };
    let items = match args {
        Value::Tuple(items) => items,
        _ => return Ok(Value::Opaque),
    };
    match (module.as_str(), name.as_str()) {
        ("collections", "OrderedDict") => Ok(Value::Dict(Vec::new())),
        ("torch._utils", "_rebuild_tensor_v2") | ("torch._utils", "_rebuild_tensor") => {
            ensure!(items.len() >= 4, "a tensor record is incomplete");
            let Value::Storage(storage, kind) = &items[0] else { bail!("a tensor does not point at a storage") };
            let offset = match items[1] {
                Value::Int(n) if n >= 0 => n as usize,
                _ => bail!("a tensor has a bad offset"),
            };
            Ok(Value::Tensor(TensorRef {
                storage: storage.clone(),
                kind: *kind,
                offset,
                shape: ints(&items[2])?,
                stride: ints(&items[3])?,
            }))
        }
        ("torch._utils", "_rebuild_parameter") | ("torch._utils", "_rebuild_parameter_with_state") => {
            Ok(items.into_iter().next().unwrap_or(Value::Opaque))
        }
        _ => Ok(Value::Opaque),
    }
}

fn line(data: &[u8], at: &mut usize) -> Result<String> {
    let end = data[*at..].iter().position(|b| *b == b'\n').context("the pickle ends inside a line")?;
    let text = String::from_utf8_lossy(&data[*at..*at + end]).into_owned();
    *at += end + 1;
    Ok(text)
}

fn take<'a>(data: &'a [u8], at: &mut usize, n: usize) -> Result<&'a [u8]> {
    let slice = data.get(*at..*at + n).context("the pickle is truncated")?;
    *at += n;
    Ok(slice)
}

fn pop(stack: &mut Vec<Value>) -> Result<Value> {
    stack.pop().context("the pickle stack is empty")
}

fn pop_mark(stack: &mut Vec<Value>) -> Result<Vec<Value>> {
    let at = stack.iter().rposition(|v| matches!(v, Value::Mark)).context("the pickle has no mark")?;
    let items = stack.split_off(at + 1);
    stack.pop();
    Ok(items)
}

/// How many values all memo copies together may hold. Every memo store and fetch copies a value, so a few
/// hundred bytes of pickle that fetch a big list again and again could otherwise build an enormous tree.
const MAX_COPIED: usize = 1 << 24;

/// Charges the size of `value` against `budget`, stopping as soon as it runs out so a huge tree is never walked
/// in full.
fn charge(value: &Value, budget: &mut usize) -> Result<()> {
    *budget = budget.checked_sub(1).context("the pickle copies too many values")?;
    match value {
        Value::Tuple(items) | Value::List(items) => items.iter().try_for_each(|v| charge(v, budget)),
        Value::Dict(pairs) => pairs.iter().try_for_each(|(k, v)| charge(k, budget).and_then(|_| charge(v, budget))),
        _ => Ok(()),
    }
}

fn remembered(stack: &[Value], budget: &mut usize) -> Result<Value> {
    let value = stack.last().context("nothing to remember")?;
    charge(value, budget)?;
    Ok(value.clone())
}

fn recalled(memo: &HashMap<u64, Value>, key: u64, budget: &mut usize) -> Result<Value> {
    let value = memo.get(&key).context("the pickle refers to a missing value")?;
    charge(value, budget)?;
    Ok(value.clone())
}

fn unpickle(data: &[u8]) -> Result<Value> {
    unpickle_at(data, &mut 0)
}

fn unpickle_at(data: &[u8], cursor: &mut usize) -> Result<Value> {
    let mut stack: Vec<Value> = Vec::new();
    let mut memo: HashMap<u64, Value> = HashMap::new();
    let mut copied = MAX_COPIED;
    let mut at = *cursor;
    loop {
        ensure!(stack.len() < MAX_STACK && memo.len() < MAX_STACK, "the pickle is too large");
        let op = *data.get(at).context("the pickle ended without STOP")?;
        at += 1;
        match op {
            0x80 => at += 1,
            0x95 => at += 8,
            b'.' => {
                *cursor = at;
                return pop(&mut stack);
            }
            b'(' => stack.push(Value::Mark),
            b'N' => stack.push(Value::None),
            0x88 => stack.push(Value::Bool),
            0x89 => stack.push(Value::Bool),
            b'}' => stack.push(Value::Dict(Vec::new())),
            b']' => stack.push(Value::List(Vec::new())),
            b')' => stack.push(Value::Tuple(Vec::new())),
            b'J' => stack.push(Value::Int(i32::from_le_bytes(take(data, &mut at, 4)?.try_into()?) as i64)),
            b'K' => stack.push(Value::Int(take(data, &mut at, 1)?[0] as i64)),
            b'M' => stack.push(Value::Int(u16::from_le_bytes(take(data, &mut at, 2)?.try_into()?) as i64)),
            0x8a => {
                let n = take(data, &mut at, 1)?[0] as usize;
                let bytes = take(data, &mut at, n)?;
                if n > 8 {
                    stack.push(Value::None);
                    continue;
                }
                let mut buf = [0u8; 8];
                buf[..n].copy_from_slice(bytes);
                if n > 0 && bytes[n - 1] & 0x80 != 0 {
                    buf[n..].fill(0xff);
                }
                stack.push(Value::Int(i64::from_le_bytes(buf)));
            }
            b'G' => {
                take(data, &mut at, 8)?;
                stack.push(Value::Float);
            }
            b'X' => {
                let n = u32::from_le_bytes(take(data, &mut at, 4)?.try_into()?) as usize;
                stack.push(Value::Str(String::from_utf8_lossy(take(data, &mut at, n)?).into_owned()));
            }
            0x8c => {
                let n = take(data, &mut at, 1)?[0] as usize;
                stack.push(Value::Str(String::from_utf8_lossy(take(data, &mut at, n)?).into_owned()));
            }
            b'U' => {
                let n = take(data, &mut at, 1)?[0] as usize;
                stack.push(Value::Str(String::from_utf8_lossy(take(data, &mut at, n)?).into_owned()));
            }
            b'T' => {
                let n = u32::from_le_bytes(take(data, &mut at, 4)?.try_into()?) as usize;
                stack.push(Value::Str(String::from_utf8_lossy(take(data, &mut at, n)?).into_owned()));
            }
            b'c' => {
                let module = line(data, &mut at)?;
                let name = line(data, &mut at)?;
                stack.push(Value::Global(module, name));
            }
            0x93 => {
                let name = pop(&mut stack)?;
                let module = pop(&mut stack)?;
                match (module, name) {
                    (Value::Str(m), Value::Str(n)) => stack.push(Value::Global(m, n)),
                    _ => bail!("a pickled global has no name"),
                }
            }
            b'q' => {
                let key = take(data, &mut at, 1)?[0] as u64;
                memo.insert(key, remembered(&stack, &mut copied)?);
            }
            b'r' => {
                let key = u32::from_le_bytes(take(data, &mut at, 4)?.try_into()?) as u64;
                memo.insert(key, remembered(&stack, &mut copied)?);
            }
            0x94 => {
                let key = memo.len() as u64;
                memo.insert(key, remembered(&stack, &mut copied)?);
            }
            b'h' => {
                let key = take(data, &mut at, 1)?[0] as u64;
                stack.push(recalled(&memo, key, &mut copied)?);
            }
            b'j' => {
                let key = u32::from_le_bytes(take(data, &mut at, 4)?.try_into()?) as u64;
                stack.push(recalled(&memo, key, &mut copied)?);
            }
            b't' => {
                let items = pop_mark(&mut stack)?;
                stack.push(Value::Tuple(items));
            }
            0x85 => {
                let a = pop(&mut stack)?;
                stack.push(Value::Tuple(vec![a]));
            }
            0x86 => {
                let b = pop(&mut stack)?;
                let a = pop(&mut stack)?;
                stack.push(Value::Tuple(vec![a, b]));
            }
            0x87 => {
                let c = pop(&mut stack)?;
                let b = pop(&mut stack)?;
                let a = pop(&mut stack)?;
                stack.push(Value::Tuple(vec![a, b, c]));
            }
            b'a' => {
                let item = pop(&mut stack)?;
                if let Some(Value::List(list)) = stack.last_mut() {
                    list.push(item);
                }
            }
            b'e' => {
                let items = pop_mark(&mut stack)?;
                if let Some(Value::List(list)) = stack.last_mut() {
                    list.extend(items);
                }
            }
            b's' => {
                let value = pop(&mut stack)?;
                let key = pop(&mut stack)?;
                if let Some(Value::Dict(dict)) = stack.last_mut() {
                    dict.push((key, value));
                }
            }
            b'u' => {
                let items = pop_mark(&mut stack)?;
                if let Some(Value::Dict(dict)) = stack.last_mut() {
                    let mut iter = items.into_iter();
                    while let (Some(k), Some(v)) = (iter.next(), iter.next()) {
                        dict.push((k, v));
                    }
                }
            }
            b'R' => {
                let args = pop(&mut stack)?;
                let callable = pop(&mut stack)?;
                stack.push(reduce(callable, args)?);
            }
            b'b' => {
                pop(&mut stack)?;
            }
            b'Q' => {
                let pid = pop(&mut stack)?;
                let Value::Tuple(items) = pid else { bail!("a storage reference is not a tuple") };
                ensure!(items.len() >= 3, "a storage reference is incomplete");
                let kind = match &items[1] {
                    Value::Global(_, name) => {
                        Kind::from_storage(name).with_context(|| format!("storage type {name} is not supported"))?
                    }
                    _ => bail!("a storage reference has no type"),
                };
                let Value::Str(key) = &items[2] else { bail!("a storage reference has no key") };
                ensure!(
                    !key.is_empty() && key.len() <= 32 && key.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_'),
                    "a storage key is not safe"
                );
                stack.push(Value::Storage(key.clone(), kind));
            }
            b'P' => bail!("text persistent ids are not supported"),
            b'I' => {
                let text = line(data, &mut at)?;
                stack.push(match text.as_str() {
                    "00" | "01" => Value::Bool,
                    t => Value::Int(t.trim().parse().context("a pickled integer is not a number")?),
                });
            }
            b'0' => {
                pop(&mut stack)?;
            }
            b'2' => {
                let top = stack.last().cloned().context("nothing to copy")?;
                stack.push(top);
            }
            other => bail!("this checkpoint uses pickle instruction 0x{other:02x}, which Cascade does not read"),
        }
    }
}

const LEGACY_MAGIC: [u8; 14] = [0x80, 0x02, 0x8a, 0x0a, 0x6c, 0xfc, 0x9c, 0x46, 0xf9, 0x20, 0x6a, 0xa8, 0x50, 0x19];

pub struct Checkpoint {
    storages: HashMap<String, Vec<u8>>,
    pub tensors: HashMap<String, TensorRef>,
}

fn tensors_of(root: Value) -> Result<HashMap<String, TensorRef>> {
    let Value::Dict(dict) = root else { bail!("the checkpoint is not a dictionary of tensors") };
    let mut tensors = HashMap::new();
    for (key, value) in dict {
        if let (Value::Str(name), Value::Tensor(tensor)) = (key, value) {
            tensors.insert(name, tensor);
        }
    }
    ensure!(!tensors.is_empty(), "the checkpoint holds no tensors");
    Ok(tensors)
}

impl Checkpoint {
    fn legacy(data: Vec<u8>) -> Result<Self> {
        let mut at = 0usize;
        for _ in 0..3 {
            unpickle_at(&data, &mut at)?;
        }
        let tensors = tensors_of(unpickle_at(&data, &mut at)?)?;
        let Value::List(keys) = unpickle_at(&data, &mut at)? else { bail!("the checkpoint has no storage list") };
        let kinds: HashMap<&str, Kind> = tensors.values().map(|t| (t.storage.as_str(), t.kind)).collect();
        let mut storages = HashMap::new();
        for key in keys {
            let Value::Str(key) = key else { bail!("a storage key is not text") };
            let count = u64::from_le_bytes(take(&data, &mut at, 8)?.try_into()?) as usize;
            let size = kinds.get(key.as_str()).map(|k| k.size()).context("a storage has no known type")?;
            let bytes = take(&data, &mut at, count.checked_mul(size).context("a storage is too large")?)?;
            storages.insert(key, bytes.to_vec());
        }
        Ok(Self { storages, tensors })
    }

    pub fn open(path: &Path, limit: u64) -> Result<Self> {
        let mut file = std::fs::File::open(path).with_context(|| format!("{} could not be opened", path.display()))?;
        ensure!(file.metadata()?.len() <= limit, "{} is larger than expected", path.display());
        let mut head = [0u8; 14];
        if file.read_exact(&mut head).is_ok() && head == LEGACY_MAGIC {
            let mut data = Vec::new();
            std::io::Seek::rewind(&mut file)?;
            file.take(limit).read_to_end(&mut data)?;
            return Self::legacy(data);
        }
        std::io::Seek::rewind(&mut file)?;
        let mut archive = extras::zip::Archive::from_reader(file)
            .context("the checkpoint is neither a PyTorch zip file nor a legacy PyTorch file")?;
        let pickle_name = archive
            .entries
            .iter()
            .map(|e| e.name.as_str())
            .find(|n| n.ends_with("/data.pkl") || *n == "data.pkl")
            .context("the checkpoint has no data.pkl")?
            .to_string();
        let prefix = pickle_name.trim_end_matches("data.pkl").to_string();
        let pickle =
            archive.read_named(&pickle_name, MAX_PICKLE).context("the checkpoint index is too large or damaged")?;
        let tensors = tensors_of(unpickle(&pickle)?)?;
        let mut storages = HashMap::new();
        let mut wanted: Vec<String> = tensors.values().map(|t| t.storage.clone()).collect();
        wanted.sort();
        wanted.dedup();
        for key in wanted {
            let bytes = archive
                .read_named(&format!("{prefix}data/{key}"), limit)
                .with_context(|| format!("storage {key} is missing, larger than the file or damaged"))?;
            storages.insert(key, bytes);
        }
        Ok(Self { storages, tensors })
    }

    pub fn f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let t = self.tensors.get(name).with_context(|| format!("the checkpoint has no {name}"))?;
        // Shapes, strides and offsets come from the file, so every product is checked: a wrapped count would give
        // fewer values than the shape claims and a later index by that shape would read past them.
        ensure!(
            t.stride.len() == t.shape.len(),
            "{name} has {} strides for {} dimensions",
            t.stride.len(),
            t.shape.len()
        );
        let count = t
            .shape
            .iter()
            .try_fold(1usize, |acc, d| acc.checked_mul(*d))
            .with_context(|| format!("{name} has an impossible shape"))?;
        let mut expected = 1usize;
        for (dim, stride) in t.shape.iter().zip(&t.stride).rev() {
            ensure!(*dim <= 1 || *stride == expected, "{name} is not stored contiguously");
            expected = expected.checked_mul(*dim).with_context(|| format!("{name} has an impossible shape"))?;
        }
        let bytes = self.storages.get(&t.storage).context("a storage is missing")?;
        let size = t.kind.size();
        let range =
            t.offset.checked_mul(size).and_then(|start| Some(start..start.checked_add(count.checked_mul(size)?)?));
        let data = range.and_then(|r| bytes.get(r)).with_context(|| format!("{name} points outside its storage"))?;
        let values = match t.kind {
            Kind::F32 => data.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect(),
            Kind::F16 => data
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| crate::engine::quant::f16_to_f32(u16::from_le_bytes(*b)))
                .collect(),
            Kind::Bf16 => data
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| crate::engine::quant::bf16_to_f32(u16::from_le_bytes(*b)))
                .collect(),
            Kind::F64 => data.as_chunks::<8>().0.iter().map(|b| f64::from_le_bytes(*b) as f32).collect(),
            other => bail!("{name} holds {other:?} values, not floats"),
        };
        Ok((t.shape.clone(), values))
    }

    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }
}
