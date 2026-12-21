//! The compute thread pool: its size, chunking work across threads, and keeping nested work inside the same pool.

use serde::Serialize;
use std::cell::Cell;
use std::sync::OnceLock;

const TASKS_PER_THREAD: usize = 6;
const MINIMUM_CHUNK: usize = 8;
const MAXIMUM_CHUNK: usize = 64;

thread_local! {
    static INSIDE: Cell<bool> = const { Cell::new(false) };
}

#[derive(Debug, Clone, Serialize)]
pub struct PoolReport {
    pub threads: usize,
    pub logical_threads: usize,
    pub dedicated: bool,
    pub tasks_per_thread: usize,
    pub fixed_chunk: Option<usize>,
    pub priority: &'static str,
    pub source: String,
}

fn configured_threads() -> (usize, String) {
    let logical = std::thread::available_parallelism().map_or(1, |value| value.get());
    if let Some(text) = super::autotune::knob("CASCADE_THREADS")
        && let Ok(value) = text.trim().parse::<usize>()
        && value > 0
    {
        return (value.min(1024), "CASCADE_THREADS".to_string());
    }
    if let Some(value) = super::resources::threads() {
        return (value, "engine settings".to_string());
    }
    // Phones, tablets and hybrid laptops: efficiency cores would hold every row split back to their pace.
    if let Some(value) = crate::hardware::soc::compute_threads() {
        return (value, "performance cores".to_string());
    }
    (logical, "available parallelism".to_string())
}

fn fixed_chunk() -> Option<usize> {
    static CHUNK: OnceLock<Option<usize>> = OnceLock::new();
    *CHUNK.get_or_init(|| {
        super::autotune::knob("CASCADE_ROW_CHUNK")
            .and_then(|text| text.trim().parse::<usize>().ok())
            .filter(|value| *value > 0)
    })
}

fn dedicated() -> bool {
    static DEDICATED: OnceLock<bool> = OnceLock::new();
    *DEDICATED.get_or_init(|| std::env::var("CASCADE_POOL").map(|value| value.trim() != "global").unwrap_or(true))
}

fn boost_requested() -> bool {
    static BOOST: OnceLock<bool> = OnceLock::new();
    *BOOST.get_or_init(|| {
        if let Some(boost) = super::resources::boost() {
            return boost;
        }
        std::env::var("CASCADE_THREAD_PRIORITY")
            .map(|value| {
                let value = value.trim().to_ascii_lowercase();
                !matches!(value.as_str(), "off" | "0" | "normal" | "false")
            })
            .unwrap_or(true)
    })
}

#[cfg(target_os = "windows")]
fn raise_priority() -> bool {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThread() -> isize;
        fn SetThreadPriority(thread: isize, priority: i32) -> i32;
    }
    unsafe { SetThreadPriority(GetCurrentThread(), 1) != 0 }
}

#[cfg(not(target_os = "windows"))]
fn raise_priority() -> bool {
    false
}

fn priority_label() -> &'static str {
    static LABEL: OnceLock<&'static str> = OnceLock::new();
    LABEL.get_or_init(|| {
        if !boost_requested() {
            return "normal";
        }
        if cfg!(target_os = "windows") { "above normal" } else { "normal" }
    })
}

fn pool() -> Option<&'static rayon::ThreadPool> {
    static POOL: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
    POOL.get_or_init(|| {
        if !dedicated() {
            return None;
        }
        let (threads, source) = configured_threads();
        let pin = source == "performance cores";
        let boost = boost_requested();
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|index| format!("cascade-compute-{index}"))
            .start_handler(move |_| {
                INSIDE.with(|flag| flag.set(true));
                if pin {
                    crate::hardware::soc::pin_current_thread();
                }
                if boost {
                    let _ = raise_priority();
                }
            })
            .build()
            .ok()
    })
    .as_ref()
}

pub fn threads() -> usize {
    pool().map(|pool| pool.current_num_threads()).unwrap_or_else(|| configured_threads().0)
}

pub fn report() -> PoolReport {
    let (_, source) = configured_threads();
    PoolReport {
        threads: threads(),
        logical_threads: std::thread::available_parallelism().map_or(1, |value| value.get()),
        dedicated: pool().is_some(),
        tasks_per_thread: TASKS_PER_THREAD,
        fixed_chunk: fixed_chunk(),
        priority: priority_label(),
        source,
    }
}

pub fn inside() -> bool {
    INSIDE.with(|flag| flag.get())
}

pub fn install<R: Send, F: FnOnce() -> R + Send>(work: F) -> R {
    if inside() {
        return work();
    }
    match pool() {
        Some(pool) => pool.install(work),
        None => work(),
    }
}

pub fn chunk_for(rows: usize) -> usize {
    if let Some(chunk) = fixed_chunk() {
        return chunk;
    }
    if rows == 0 {
        return MINIMUM_CHUNK;
    }
    let targets = threads().saturating_mul(TASKS_PER_THREAD).max(1);
    rows.div_ceil(targets).clamp(MINIMUM_CHUNK, MAXIMUM_CHUNK)
}

// ---------------------------------------------------------------- spinning workers for short parallel steps
//
// Decoding one token runs about a hundred short parallel steps (each projection of each layer). Rayon parks idle
// workers, and waking them costs tens of microseconds per step on virtual machines, which ate a third of the decode
// time. These workers instead spin on a counter for a short while after each step, so the next step starts at
// once; after `SPIN` of idleness they park and cost nothing. The caller takes tasks too, and a step started from
// inside a step (or while another thread holds the workers) runs on the caller alone.
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const SPIN: Duration = Duration::from_millis(3);

thread_local! {
    static IN_STEP: Cell<bool> = const { Cell::new(false) };
}

type Job = *const (dyn Fn(usize) + Sync);

struct Shared {
    ticket: AtomicU64,
    job: std::cell::UnsafeCell<Option<Job>>,
    tasks: AtomicUsize,
    done: AtomicUsize,
    sleeping: Vec<AtomicBool>,
    failed: AtomicBool,
}

const CLOSED: u64 = u32::MAX as u64;

/// The job pointer is written only between steps and read only by a thread that holds an unfinished task of the step.
unsafe impl Sync for Shared {}
unsafe impl Send for Shared {}

struct Spinners {
    shared: Arc<Shared>,
    handles: Vec<std::thread::Thread>,
    busy: Mutex<()>,
}

fn take_tasks(shared: &Shared) {
    loop {
        let ticket = shared.ticket.load(Ordering::Acquire);
        let task = ticket & CLOSED;
        if task == CLOSED || task as usize >= shared.tasks.load(Ordering::Acquire) {
            break;
        }
        if shared.ticket.compare_exchange_weak(ticket, ticket + 1, Ordering::AcqRel, Ordering::Acquire).is_err() {
            continue;
        }
        if let Some(job) = unsafe { *shared.job.get() } {
            // A panicking task must still count as done, or the caller would wait forever.
            if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe { (*job)(task as usize) })).is_err() {
                shared.failed.store(true, Ordering::Release);
            }
        }
        shared.done.fetch_add(1, Ordering::AcqRel);
    }
}

fn spinners() -> Option<&'static Spinners> {
    static SPINNERS: OnceLock<Option<Spinners>> = OnceLock::new();
    SPINNERS
        .get_or_init(|| {
            if std::env::var_os("CASCADE_NO_SPIN").is_some() {
                return None;
            }
            let workers = threads().saturating_sub(1);
            if workers == 0 {
                return None;
            }
            let shared = Arc::new(Shared {
                ticket: AtomicU64::new(CLOSED),
                job: std::cell::UnsafeCell::new(None),
                tasks: AtomicUsize::new(0),
                done: AtomicUsize::new(0),
                sleeping: (0..workers).map(|_| AtomicBool::new(false)).collect(),
                failed: AtomicBool::new(false),
            });
            let pin = configured_threads().1 == "performance cores";
            let mut handles = Vec::with_capacity(workers);
            for index in 0..workers {
                let shared = shared.clone();
                let spawned = std::thread::Builder::new().name(format!("cascade-step-{index}")).spawn(move || {
                    IN_STEP.with(|flag| flag.set(true));
                    INSIDE.with(|flag| flag.set(true));
                    if pin {
                        crate::hardware::soc::pin_current_thread();
                    }
                    let mut seen = 0u64;
                    loop {
                        let mut idle_since = Instant::now();
                        let mut spins = 0u32;
                        loop {
                            let ticket = shared.ticket.load(Ordering::Acquire);
                            let generation = ticket >> 32;
                            if generation != seen && ticket & CLOSED != CLOSED {
                                seen = generation;
                                break;
                            }
                            spins = spins.wrapping_add(1);
                            if spins.is_multiple_of(1024) && idle_since.elapsed() > SPIN {
                                shared.sleeping[index].store(true, Ordering::SeqCst);
                                if shared.ticket.load(Ordering::SeqCst) >> 32 == seen {
                                    std::thread::park_timeout(Duration::from_millis(250));
                                }
                                shared.sleeping[index].store(false, Ordering::SeqCst);
                                idle_since = Instant::now();
                            }
                            std::hint::spin_loop();
                        }
                        take_tasks(&shared);
                    }
                });
                match spawned {
                    Ok(handle) => handles.push(handle.thread().clone()),
                    Err(_) => return None,
                }
            }
            Some(Spinners { shared, handles, busy: Mutex::new(()) })
        })
        .as_ref()
}

/// Runs `job(0)`, ..., `job(tasks - 1)` across the compute threads and returns when all are done. For short steps
/// that repeat many times a second (projections while decoding); long work can use `install` and rayon.
pub fn for_each_task(tasks: usize, job: &(dyn Fn(usize) + Sync)) {
    if tasks <= 1 || IN_STEP.with(|flag| flag.get()) {
        (0..tasks).for_each(job);
        return;
    }
    let Some(spinners) = spinners() else {
        install(|| {
            use rayon::prelude::*;
            (0..tasks).into_par_iter().for_each(job);
        });
        return;
    };
    let Ok(_guard) = spinners.busy.try_lock() else {
        (0..tasks).for_each(job);
        return;
    };
    let shared = &spinners.shared;
    // Erase the lifetime: a worker calls the job only for a claimed task, and this function waits for all of those.
    let erased: Job = unsafe { std::mem::transmute::<&(dyn Fn(usize) + Sync), &'static (dyn Fn(usize) + Sync)>(job) };
    let step = (shared.ticket.load(Ordering::Acquire) >> 32).wrapping_add(1) & CLOSED;
    shared.ticket.store(step << 32 | CLOSED, Ordering::SeqCst);
    unsafe { *shared.job.get() = Some(erased) };
    shared.tasks.store(tasks, Ordering::Release);
    shared.done.store(0, Ordering::Release);
    shared.ticket.store(step << 32, Ordering::SeqCst);
    for (index, thread) in spinners.handles.iter().enumerate() {
        if shared.sleeping[index].load(Ordering::SeqCst) {
            thread.unpark();
        }
    }
    IN_STEP.with(|flag| flag.set(true));
    take_tasks(shared);
    IN_STEP.with(|flag| flag.set(false));
    let mut spins = 0u32;
    while shared.done.load(Ordering::Acquire) < tasks {
        spins = spins.wrapping_add(1);
        if spins.is_multiple_of(4096) {
            std::thread::yield_now();
        } else {
            std::hint::spin_loop();
        }
    }
    assert!(!shared.failed.swap(false, Ordering::AcqRel), "a compute task panicked");
}

#[cfg(test)]
mod step_tests {
    use super::*;

    #[test]
    fn every_task_of_every_step_runs_once() {
        for round in 0..20_000usize {
            let tasks = 2 + round % 40;
            let hits: Vec<AtomicUsize> = (0..tasks).map(|_| AtomicUsize::new(0)).collect();
            for_each_task(tasks, &|task| {
                hits[task].fetch_add(1, Ordering::Relaxed);
            });
            assert!(hits.iter().all(|hit| hit.load(Ordering::Relaxed) == 1), "round {round}");
        }
    }
}
