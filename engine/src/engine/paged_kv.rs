//! A paged attention cache pool: fixed-size blocks reserved and released per sequence.

use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BlockId(pub u32);

#[derive(Debug, Clone, Copy)]
pub struct KvBlock {
    pub id: BlockId,
    pub tokens: u16,
}

#[derive(Debug, Clone)]
pub struct PagedKvPool {
    block_tokens: u16,
    blocks: Vec<KvBlock>,
    free: Vec<BlockId>,
    sequences: HashMap<u64, Vec<BlockId>>,
}

impl PagedKvPool {
    pub fn new(block_count: usize, block_tokens: usize) -> Self {
        let count = block_count.max(1);
        let token_capacity = block_tokens.clamp(1, u16::MAX as usize) as u16;
        let blocks = (0..count).map(|i| KvBlock { id: BlockId(i as u32), tokens: 0 }).collect();
        let free = (0..count).rev().map(|i| BlockId(i as u32)).collect();
        Self { block_tokens: token_capacity, blocks, free, sequences: HashMap::new() }
    }

    pub fn block_tokens(&self) -> usize {
        self.block_tokens as usize
    }
    pub fn free_blocks(&self) -> usize {
        self.free.len()
    }
    pub fn sequence_blocks(&self, sequence: u64) -> usize {
        self.sequences.get(&sequence).map_or(0, Vec::len)
    }

    pub fn reserve(&mut self, sequence: u64, tokens: usize) -> Option<Vec<BlockId>> {
        let needed = tokens.div_ceil(self.block_tokens as usize);
        if needed == 0 {
            return Some(Vec::new());
        }
        if self.free.len() < needed {
            return None;
        }
        let mut added = Vec::with_capacity(needed);
        for _ in 0..needed {
            let id = self.free.pop()?;
            self.blocks[id.0 as usize].tokens = 0;
            added.push(id);
        }
        self.sequences.entry(sequence).or_default().extend(added.iter().copied());
        Some(added)
    }

    pub fn release(&mut self, sequence: u64) -> usize {
        let Some(ids) = self.sequences.remove(&sequence) else {
            return 0;
        };
        let count = ids.len();
        for id in ids {
            self.blocks[id.0 as usize].tokens = 0;
            self.free.push(id);
        }
        count
    }

    pub fn append_tokens(&mut self, sequence: u64, tokens: usize) -> Option<usize> {
        if tokens == 0 {
            return Some(0);
        }
        let block = self.block_tokens as usize;
        let tail = self.sequences.get(&sequence).and_then(|ids| ids.last().copied());
        let space = tail.map_or(0, |id| block - self.blocks[id.0 as usize].tokens as usize);
        let additional = tokens.saturating_sub(space).div_ceil(block);
        if self.free.len() < additional {
            return None;
        }
        let ids = self.sequences.entry(sequence).or_default();
        let mut remaining = tokens;
        if let Some(id) = tail {
            let fill = remaining.min(space);
            self.blocks[id.0 as usize].tokens += fill as u16;
            remaining -= fill;
        }
        while remaining > 0 {
            let id = self.free.pop()?;
            let fill = remaining.min(block);
            self.blocks[id.0 as usize].tokens = fill as u16;
            ids.push(id);
            remaining -= fill;
        }
        Some(tokens)
    }
}
