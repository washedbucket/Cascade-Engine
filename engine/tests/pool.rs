//! Tests of the compute pool: thread counts, chunk sizes, and nested work staying in the pool.

use inference_engine::engine::pool;

#[test]
fn the_compute_pool_reports_a_positive_thread_count() {
    let report = pool::report();
    assert!(report.threads >= 1);
    assert!(report.logical_threads >= 1);
    assert_eq!(report.threads, pool::threads());
}

#[test]
fn chunk_sizes_stay_inside_the_adaptive_window() {
    for rows in [0usize, 1, 7, 32, 512, 2048, 8192, 128256] {
        let chunk = pool::chunk_for(rows);
        assert!(chunk >= 8, "chunk {chunk} for {rows} rows is below the floor");
        assert!(chunk <= 64, "chunk {chunk} for {rows} rows is above the ceiling");
    }
}

#[test]
fn wide_projections_produce_at_least_one_task_per_thread() {
    let rows = 8192usize;
    let tasks = rows.div_ceil(pool::chunk_for(rows));
    assert!(tasks >= pool::threads(), "{tasks} tasks cannot fill {} threads", pool::threads());
}

#[test]
fn installed_work_runs_inside_the_compute_pool() {
    let inside = pool::install(pool::inside);
    assert_eq!(inside, pool::report().dedicated);
}

#[test]
fn nested_installs_do_not_hand_work_to_another_pool() {
    let same = pool::install(|| {
        let outer = rayon::current_thread_index();
        let inner = pool::install(rayon::current_thread_index);
        outer == inner
    });
    assert!(same, "a nested install moved the work to a different thread");
}
