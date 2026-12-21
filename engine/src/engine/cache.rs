//! A byte-bounded LRU cache with pinned entries, used for model weights and prefix caches.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

#[derive(Debug, Clone, Copy)]
struct Entry {
    bytes: u64,
    pinned: bool,
    stamp: u64,
}

#[derive(Debug, Clone)]
struct LruItem<K> {
    stamp: u64,
    key: K,
}

impl<K> PartialEq for LruItem<K> {
    fn eq(&self, other: &Self) -> bool {
        self.stamp == other.stamp
    }
}

impl<K> Eq for LruItem<K> {}

impl<K> PartialOrd for LruItem<K> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl<K> Ord for LruItem<K> {
    fn cmp(&self, other: &Self) -> Ordering {
        other.stamp.cmp(&self.stamp)
    }
}

#[derive(Debug, Clone)]
pub struct ByteLru<K> {
    capacity: u64,
    used: u64,
    clock: u64,
    map: HashMap<K, Entry>,
    order: BinaryHeap<LruItem<K>>,
}

impl<K> ByteLru<K>
where
    K: Clone + Eq + std::hash::Hash,
{
    pub fn new(capacity: u64) -> Self {
        Self { capacity, used: 0, clock: 0, map: HashMap::new(), order: BinaryHeap::new() }
    }

    pub fn insert(&mut self, key: K, bytes: u64, pinned: bool) -> Vec<K> {
        if let Some(old) = self.map.remove(&key) {
            self.used = self.used.saturating_sub(old.bytes);
        }
        self.clock = self.clock.wrapping_add(1);
        let stamp = self.clock;
        self.map.insert(key.clone(), Entry { bytes, pinned, stamp });
        self.order.push(LruItem { stamp, key });
        self.used = self.used.saturating_add(bytes);
        self.compact_heap_if_needed();
        self.evict_until_fit()
    }

    pub fn touch(&mut self, key: &K) {
        if let Some(entry) = self.map.get_mut(key) {
            self.clock = self.clock.wrapping_add(1);
            entry.stamp = self.clock;
            self.order.push(LruItem { stamp: self.clock, key: key.clone() });
            self.compact_heap_if_needed();
        }
    }

    pub fn set_pinned(&mut self, key: &K, pinned: bool) -> Vec<K> {
        match self.map.get_mut(key) {
            Some(entry) => entry.pinned = pinned,
            None => return Vec::new(),
        }
        if pinned { Vec::new() } else { self.evict_until_fit() }
    }

    pub fn remove(&mut self, key: &K) -> Option<u64> {
        let entry = self.map.remove(key)?;
        self.used = self.used.saturating_sub(entry.bytes);
        Some(entry.bytes)
    }

    pub fn contains(&self, key: &K) -> bool {
        self.map.contains_key(key)
    }
    pub fn used(&self) -> u64 {
        self.used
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
        self.order = self.map.iter().map(|(key, entry)| LruItem { stamp: entry.stamp, key: key.clone() }).collect();
    }

    fn evict_until_fit(&mut self) -> Vec<K> {
        let mut evicted = Vec::new();
        let mut pinned = Vec::new();
        while self.used > self.capacity {
            let Some(item) = self.order.pop() else { break };
            let Some(entry) = self.map.get(&item.key).copied() else { continue };
            if entry.stamp != item.stamp {
                continue;
            }
            if entry.pinned {
                pinned.push(item);
                continue;
            }
            self.map.remove(&item.key);
            self.used = self.used.saturating_sub(entry.bytes);
            evicted.push(item.key);
        }
        self.order.extend(pinned);
        evicted
    }
}
