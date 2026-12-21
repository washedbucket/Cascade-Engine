//! A small queue of layers to read ahead.

use std::collections::{HashSet, VecDeque};
use std::hash::Hash;

#[derive(Debug, Clone)]
pub struct PrefetchQueue<K> {
    capacity: usize,
    items: VecDeque<K>,
    seen: HashSet<K>,
}

impl<K: Clone + Eq + Hash> PrefetchQueue<K> {
    pub fn new(capacity: usize) -> Self {
        Self { capacity: capacity.max(1), items: VecDeque::new(), seen: HashSet::new() }
    }

    pub fn push(&mut self, key: K) {
        if self.seen.contains(&key) {
            return;
        }
        if self.items.len() >= self.capacity
            && let Some(old) = self.items.pop_front()
        {
            self.seen.remove(&old);
        }
        self.seen.insert(key.clone());
        self.items.push_back(key);
    }

    pub fn pop(&mut self) -> Option<K> {
        let item = self.items.pop_front()?;
        self.seen.remove(&item);
        Some(item)
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }
}
