//! The prefix cache: chained block keys scoped by model and mode, and the longest cached prefix of a prompt.

use extras::sha2::{Digest, Sha256};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PrefixKey([u8; 16]);

impl PrefixKey {
    pub fn new(tokens: &[u32], model_id: &str, mode: &str) -> Self {
        Self::chained(None, tokens, model_id, mode)
    }

    pub fn chained(parent: Option<PrefixKey>, tokens: &[u32], model_id: &str, mode: &str) -> Self {
        let mut hash = Sha256::new();
        hash.update((model_id.len() as u64).to_le_bytes());
        hash.update(model_id.as_bytes());
        hash.update((mode.len() as u64).to_le_bytes());
        hash.update(mode.as_bytes());
        match parent {
            Some(PrefixKey(bytes)) => {
                hash.update([1u8]);
                hash.update(bytes);
            }
            None => hash.update([0u8]),
        }
        hash.update((tokens.len() as u64).to_le_bytes());
        for token in tokens {
            hash.update(token.to_le_bytes());
        }
        let digest = hash.finalize();
        let mut key = [0u8; 16];
        key.copy_from_slice(&digest[..16]);
        Self(key)
    }
}

pub fn block_keys(tokens: &[u32], model_id: &str, mode: &str, block_tokens: usize) -> Vec<PrefixKey> {
    let size = block_tokens.max(1);
    let mut parent = None;
    tokens
        .chunks_exact(size)
        .map(|block| {
            let key = PrefixKey::chained(parent, block, model_id, mode);
            parent = Some(key);
            key
        })
        .collect()
}

#[derive(Debug, Clone)]
pub struct PrefixValue {
    pub token_count: usize,
    pub bytes: u64,
    pub created: Instant,
    pub last_used: Instant,
    pub stamp: u64,
}

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
struct LruItem {
    stamp: u64,
    key: PrefixKey,
}

impl Ord for LruItem {
    fn cmp(&self, other: &Self) -> Ordering {
        other.stamp.cmp(&self.stamp)
    }
}
impl PartialOrd for LruItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Debug, Clone)]
pub struct PrefixCache {
    max_entries: usize,
    ttl: Option<Duration>,
    clock: u64,
    map: HashMap<PrefixKey, PrefixValue>,
    order: BinaryHeap<LruItem>,
}

impl PrefixCache {
    pub fn new(max_entries: usize, ttl: Option<Duration>) -> Self {
        Self { max_entries: max_entries.max(1), ttl, clock: 0, map: HashMap::new(), order: BinaryHeap::new() }
    }

    pub fn get(&mut self, key: PrefixKey) -> Option<&PrefixValue> {
        let now = Instant::now();
        let ttl = self.ttl;
        let value = self.map.get_mut(&key)?;
        if ttl.is_some_and(|ttl| now.duration_since(value.last_used) > ttl) {
            self.map.remove(&key);
            return None;
        }
        self.clock = self.clock.wrapping_add(1);
        value.last_used = now;
        value.stamp = self.clock;
        self.order.push(LruItem { stamp: self.clock, key });
        self.compact_heap_if_needed();
        self.map.get(&key)
    }

    pub fn insert(&mut self, key: PrefixKey, token_count: usize, bytes: u64) {
        self.clock = self.clock.wrapping_add(1);
        let now = Instant::now();
        let stamp = self.clock;
        self.map.insert(key, PrefixValue { token_count, bytes, created: now, last_used: now, stamp });
        self.order.push(LruItem { stamp, key });
        self.compact_heap_if_needed();
        while self.map.len() > self.max_entries {
            let Some(item) = self.order.pop() else { break };
            let remove = self.map.get(&item.key).is_some_and(|v| v.stamp == item.stamp);
            if remove {
                self.map.remove(&item.key);
            }
        }
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    fn compact_heap_if_needed(&mut self) {
        let limit = self.map.len().saturating_mul(4).saturating_add(64);
        if self.order.len() <= limit {
            return;
        }
        self.order = self.map.iter().map(|(key, value)| LruItem { stamp: value.stamp, key: *key }).collect();
    }

    pub fn longest_cached_prefix(&mut self, tokens: &[u32], model_id: &str, mode: &str, block_tokens: usize) -> usize {
        let size = block_tokens.max(1);
        let mut parent = None;
        let mut matched = 0usize;
        for block in tokens.chunks_exact(size) {
            let key = PrefixKey::chained(parent, block, model_id, mode);
            if self.get(key).is_none() {
                break;
            }
            matched += size;
            parent = Some(key);
        }
        matched
    }
}
