//! A fixed-size ring buffer.

use std::collections::VecDeque;

#[derive(Debug, Clone)]
pub struct KvRing<T> {
    capacity: usize,
    data: VecDeque<T>,
}

impl<T> KvRing<T> {
    pub fn new(capacity: usize) -> Self {
        Self { capacity: capacity.max(1), data: VecDeque::with_capacity(capacity.max(1)) }
    }
    pub fn push(&mut self, value: T) {
        if self.data.len() == self.capacity {
            let _ = self.data.pop_front();
        }
        self.data.push_back(value);
    }
    pub fn len(&self) -> usize {
        self.data.len()
    }
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }
    pub fn is_full(&self) -> bool {
        self.data.len() == self.capacity
    }
    pub fn iter(&self) -> impl Iterator<Item = &T> {
        self.data.iter()
    }
}
