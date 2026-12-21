//! Scheduling requests: prefill and decode phases within a token budget per step.

use super::Priority;
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    Decode,
    Prefill,
}

#[derive(Debug, Clone)]
pub struct RequestBudget {
    pub max_tokens: usize,
    pub reserved: usize,
}

#[derive(Debug, Clone)]
pub struct SchedRequest {
    pub id: u64,
    pub priority: Priority,
    pub phase: Phase,
    pub arrival: Instant,
    pub remaining_tokens: usize,
    pub prompt_remaining: usize,
}

#[derive(Debug, Clone)]
struct Item(SchedRequest);

impl PartialEq for Item {
    fn eq(&self, other: &Self) -> bool {
        self.0.id == other.0.id
    }
}
impl Eq for Item {}
impl PartialOrd for Item {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Item {
    fn cmp(&self, other: &Self) -> Ordering {
        let phase_a = match self.0.phase {
            Phase::Decode => 1_u8,
            Phase::Prefill => 0_u8,
        };
        let phase_b = match other.0.phase {
            Phase::Decode => 1_u8,
            Phase::Prefill => 0_u8,
        };
        other
            .0
            .priority
            .cmp(&self.0.priority)
            .then_with(|| phase_a.cmp(&phase_b))
            .then_with(|| other.0.arrival.cmp(&self.0.arrival))
            .then_with(|| other.0.id.cmp(&self.0.id))
    }
}

#[derive(Debug, Clone)]
pub struct UnifiedScheduler {
    pub max_batched_tokens: usize,
    pub chunk_size: usize,
    pub watermark: f32,
    pub max_sequences: usize,
    queue: BinaryHeap<Item>,
    deferred: Vec<Item>,
    next_id: u64,
}

impl UnifiedScheduler {
    pub fn new(max_batched_tokens: usize, chunk_size: usize, max_sequences: usize, watermark: f32) -> Self {
        Self {
            max_batched_tokens: max_batched_tokens.max(1),
            chunk_size: chunk_size.max(1),
            max_sequences: max_sequences.max(1),
            watermark: watermark.clamp(0.0, 0.95),
            queue: BinaryHeap::new(),
            deferred: Vec::new(),
            next_id: 0,
        }
    }

    pub fn submit(&mut self, priority: Priority, phase: Phase, prompt_tokens: usize, max_new_tokens: usize) -> u64 {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1);
        if prompt_tokens == 0 && max_new_tokens == 0 {
            return id;
        }
        let effective_phase = if prompt_tokens == 0 { Phase::Decode } else { phase };
        self.queue.push(Item(SchedRequest {
            id,
            priority,
            phase: effective_phase,
            arrival: Instant::now(),
            remaining_tokens: max_new_tokens,
            prompt_remaining: prompt_tokens,
        }));
        id
    }

    pub fn schedule(&mut self) -> Vec<(u64, Phase, usize)> {
        let mut out = Vec::with_capacity(self.max_sequences.min(self.queue.len()));
        self.schedule_into(&mut out);
        out
    }

    pub fn schedule_into(&mut self, out: &mut Vec<(u64, Phase, usize)>) {
        out.clear();
        if out.capacity() < self.max_sequences {
            out.reserve(self.max_sequences - out.capacity());
        }
        self.deferred.clear();
        if self.deferred.capacity() < self.max_sequences {
            self.deferred.reserve(self.max_sequences - self.deferred.capacity());
        }
        let mut token_budget = self.max_batched_tokens;
        while token_budget > 0 && out.len() < self.max_sequences {
            let Some(Item(mut req)) = self.queue.pop() else { break };
            let allowance = match req.phase {
                Phase::Decode => 1.min(token_budget),
                Phase::Prefill => req.prompt_remaining.min(self.chunk_size).min(token_budget),
            };
            if allowance == 0 {
                continue;
            }
            let phase = req.phase;
            let id = req.id;
            match phase {
                Phase::Decode => req.remaining_tokens = req.remaining_tokens.saturating_sub(allowance),
                Phase::Prefill => {
                    req.prompt_remaining = req.prompt_remaining.saturating_sub(allowance);
                    if req.prompt_remaining == 0 && req.remaining_tokens > 0 {
                        req.phase = Phase::Decode;
                    }
                }
            }
            token_budget -= allowance;
            if req.remaining_tokens > 0 || req.prompt_remaining > 0 {
                self.deferred.push(Item(req));
            }
            out.push((id, phase, allowance));
        }
        for item in self.deferred.drain(..) {
            self.queue.push(item);
        }
    }

    pub fn queue_len(&self) -> usize {
        self.queue.len()
    }

    pub fn admission_tokens(&self, kv_capacity: usize, active_tokens: usize) -> usize {
        let reserved = ((kv_capacity as f32) * self.watermark).ceil() as usize;
        kv_capacity.saturating_sub(active_tokens.saturating_add(reserved))
    }
}
