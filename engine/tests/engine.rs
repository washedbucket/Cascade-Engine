//! Tests of engine plumbing: the byte cache, prefix keys and the runtime queue.

use inference_engine::engine::Priority;
use inference_engine::engine::cache::ByteLru;
use inference_engine::engine::prefix::{PrefixCache, PrefixKey, block_keys};
use inference_engine::engine::runtime::{RuntimeQueue, STARVATION_LIMIT};
use std::time::Instant;

#[test]
fn unpinned_entry_stays_evictable_after_surviving_pressure_while_pinned() {
    let mut cache = ByteLru::new(10);
    cache.insert("old", 8, true);
    assert_eq!(cache.insert("cold", 8, false), vec!["cold"]);
    assert!(cache.set_pinned(&"old", false).is_empty());
    let evicted = cache.insert("new", 8, false);
    assert_eq!(evicted, vec!["old"]);
    assert!(cache.contains(&"new"));
    assert_eq!(cache.used(), 8);
}

#[test]
fn unpinning_over_capacity_evicts_immediately() {
    let mut cache = ByteLru::new(10);
    cache.insert("a", 8, true);
    cache.insert("b", 8, true);
    assert_eq!(cache.used(), 16);
    assert_eq!(cache.set_pinned(&"a", false), vec!["a"]);
    assert_eq!(cache.used(), 8);
}

#[test]
fn byte_lru_heap_stays_bounded_under_repeated_touches() {
    let mut cache = ByteLru::new(1 << 20);
    for i in 0..32 {
        cache.insert(i, 1, false);
    }
    for round in 0..10_000 {
        cache.touch(&(round % 32));
    }
    assert_eq!(cache.len(), 32);
    assert_eq!(cache.remove(&3), Some(1));
    assert_eq!(cache.used(), 31);
}

#[test]
fn prefix_blocks_are_chained_so_shared_suffix_blocks_do_not_match_different_prefixes() {
    let mut cache = PrefixCache::new(16, None);
    for key in block_keys(&[9, 9, 7, 7], "m", "chat", 2) {
        cache.insert(key, 2, 1);
    }
    cache.insert(PrefixKey::new(&[1, 1], "m", "chat"), 2, 1);
    assert_eq!(cache.longest_cached_prefix(&[1, 1, 7, 7], "m", "chat", 2), 2);
    assert_eq!(cache.longest_cached_prefix(&[9, 9, 7, 7, 5], "m", "chat", 2), 4);
}

#[test]
fn prefix_keys_are_scoped_by_model_and_mode_without_concatenation_ambiguity() {
    assert_ne!(PrefixKey::new(&[1], "ab", "c"), PrefixKey::new(&[1], "a", "bc"));
    assert_ne!(PrefixKey::new(&[1], "m", "chat"), PrefixKey::new(&[1], "m", "code"));
    assert_eq!(block_keys(&[1, 2, 3], "m", "chat", 2).len(), 1);
}

#[test]
fn runtime_queue_ages_starved_tasks_ahead_of_new_interactive_work() {
    let mut q = RuntimeQueue::default();
    let background = q.submit(Priority::Background);
    let interactive = q.submit(Priority::Interactive);
    let later = Instant::now() + STARVATION_LIMIT;
    assert_eq!(q.pop_at(later).map(|t| t.id), Some(background.id));
    assert_eq!(q.pop_at(later).map(|t| t.id), Some(interactive.id));
    assert!(q.pop_at(later).is_none());
}

#[test]
fn runtime_queue_cancel_updates_length_and_skips_task() {
    let mut q = RuntimeQueue::default();
    let a = q.submit(Priority::Decode);
    let b = q.submit(Priority::Decode);
    assert!(q.cancel(a.id));
    assert!(!q.cancel(a.id));
    assert_eq!(q.len(), 1);
    assert_eq!(q.pop().map(|t| t.id), Some(b.id));
    assert!(q.is_empty());
    for _ in 0..500 {
        let t = q.submit(Priority::Tool);
        q.cancel(t.id);
    }
    assert!(q.is_empty());
    assert!(q.pop().is_none());
}
