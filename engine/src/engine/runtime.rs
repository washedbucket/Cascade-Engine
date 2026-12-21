//! A priority queue of engine tasks that ages starved tasks ahead of new interactive work.

use super::Priority;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashSet, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub const STARVATION_LIMIT: Duration = Duration::from_secs(30);

#[derive(Debug, Clone)]
pub struct RuntimeTask {
    pub id: u64,
    pub priority: Priority,
    pub submitted: Instant,
}

#[derive(Debug, Clone, Copy)]
struct QueueItem {
    id: u64,
    priority: Priority,
    submitted: Instant,
}

impl PartialEq for QueueItem {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}

impl Eq for QueueItem {}

impl PartialOrd for QueueItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for QueueItem {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .priority
            .cmp(&self.priority)
            .then_with(|| other.submitted.cmp(&self.submitted))
            .then_with(|| other.id.cmp(&self.id))
    }
}

#[derive(Debug, Default)]
pub struct RuntimeQueue {
    next: u64,
    tasks: BinaryHeap<QueueItem>,
    arrivals: VecDeque<QueueItem>,
    queued_ids: HashSet<u64>,
}

impl RuntimeQueue {
    pub fn submit(&mut self, priority: Priority) -> RuntimeTask {
        let task = RuntimeTask { id: self.next, priority, submitted: Instant::now() };
        self.next = self.next.wrapping_add(1);
        let item = QueueItem { id: task.id, priority: task.priority, submitted: task.submitted };
        self.queued_ids.insert(task.id);
        self.tasks.push(item);
        self.arrivals.push_back(item);
        task
    }

    pub fn pop(&mut self) -> Option<RuntimeTask> {
        self.pop_at(Instant::now())
    }

    pub fn pop_at(&mut self, now: Instant) -> Option<RuntimeTask> {
        while let Some(front) = self.arrivals.front().copied() {
            if !self.queued_ids.contains(&front.id) {
                self.arrivals.pop_front();
                continue;
            }
            if now.saturating_duration_since(front.submitted) >= STARVATION_LIMIT {
                self.arrivals.pop_front();
                self.queued_ids.remove(&front.id);
                return Some(RuntimeTask { id: front.id, priority: front.priority, submitted: front.submitted });
            }
            break;
        }
        while let Some(item) = self.tasks.pop() {
            if !self.queued_ids.remove(&item.id) {
                continue;
            }
            return Some(RuntimeTask { id: item.id, priority: item.priority, submitted: item.submitted });
        }
        None
    }

    pub fn cancel(&mut self, id: u64) -> bool {
        if !self.queued_ids.remove(&id) {
            return false;
        }
        let limit = self.queued_ids.len().saturating_mul(2).saturating_add(64);
        if self.tasks.len() > limit {
            let live = &self.queued_ids;
            self.tasks.retain(|x| live.contains(&x.id));
            self.arrivals.retain(|x| live.contains(&x.id));
        }
        true
    }

    pub fn len(&self) -> usize {
        self.queued_ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.queued_ids.is_empty()
    }

    pub fn effective_priority(task: &RuntimeTask, now: Instant) -> Priority {
        let age = now.saturating_duration_since(task.submitted);
        if age >= STARVATION_LIMIT {
            Priority::Interactive
        } else if age >= Duration::from_secs(10) {
            match task.priority {
                Priority::Maintenance | Priority::Background => Priority::Decode,
                Priority::Decode => Priority::Prefill,
                x => x,
            }
        } else {
            task.priority
        }
    }
}

pub type SharedQueue = Arc<Mutex<RuntimeQueue>>;
