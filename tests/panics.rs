// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! Panics inside parallel closures propagate to the caller and leave the
//! pool usable.

use std::panic::{self, AssertUnwindSafe};

use looma::ThreadPool;

fn panic_message(payload: &(dyn std::any::Any + Send)) -> &str {
    payload
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("")
}

#[test]
fn panic_in_for_each_propagates_and_pool_recovers() {
    let pool = ThreadPool::builder().num_threads(4).build().unwrap();
    for _ in 0..if cfg!(miri) { 2 } else { 20 } {
        let result = panic::catch_unwind(AssertUnwindSafe(|| {
            pool.for_each_index(0..10_000, |i| assert!(i != 7_777, "boom at 7777"));
        }));
        let payload = result.expect_err("panic should propagate");
        assert!(panic_message(&*payload).contains("boom"));
        assert_eq!(pool.map_reduce(0..100, || 0, |i| i, |a, b| a + b), 4950);
    }
}

#[test]
fn panic_in_join_propagates() {
    let pool = ThreadPool::builder().num_threads(2).build().unwrap();
    let result = panic::catch_unwind(AssertUnwindSafe(|| {
        pool.join(|| 1, || -> i32 { panic!("right side") })
    }));
    assert!(panic_message(&*result.unwrap_err()).contains("right side"));
    assert_eq!(pool.join(|| 1, || 2), (1, 2));
}

#[test]
fn panic_in_reduce_propagates() {
    let pool = ThreadPool::builder().num_threads(4).build().unwrap();
    let result = panic::catch_unwind(AssertUnwindSafe(|| {
        pool.map_reduce(0..1000, || 0, |i| i, |_, _| -> usize { panic!("reduce") })
    }));
    assert!(result.is_err());
    assert_eq!(pool.map_reduce(0..10, || 0, |i| i, |a, b| a + b), 45);
}

/// Runs `f`, which must panic with a message containing `expected`.
fn expect_panic(expected: &str, f: impl FnOnce()) {
    let payload = panic::catch_unwind(AssertUnwindSafe(f)).expect_err("panic should propagate");
    assert!(
        panic_message(&*payload).contains(expected),
        "unexpected panic message {:?}",
        panic_message(&*payload)
    );
}

#[test]
fn panics_in_every_operation_propagate_and_pool_recovers() {
    use looma::prelude::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    let pool = ThreadPool::builder().num_threads(4).build().unwrap();
    let n: usize = if cfg!(miri) { 300 } else { 20_000 };
    let check = || assert_eq!(pool.map_reduce(0..100, || 0, |i| i, |a, b| a + b), 4950);
    pool.install(|| {
        expect_panic("collect", || {
            let _: Vec<usize> = (0..n)
                .into_par_iter()
                .map(|i| if i == n / 2 { panic!("collect") } else { i })
                .collect();
        });
        check();
        expect_panic("filtered collect", || {
            let _: Vec<usize> = (0..n)
                .into_par_iter()
                .filter(|&i| {
                    assert!(i != n / 3, "filtered collect");
                    true
                })
                .collect();
        });
        check();
        expect_panic("deterministic", || {
            pool.map_reduce_deterministic(
                0..n,
                64,
                || 0,
                |i| {
                    assert!(i != n - 1, "deterministic");
                    i
                },
                |a, b| a + b,
            );
        });
        check();
        expect_panic("broadcast", || {
            pool.broadcast(|ctx| assert!(ctx.index() != 2, "broadcast"));
        });
        check();
        let mut tasks: Vec<Box<dyn FnMut() + Send>> = (0..16)
            .map(|i| -> Box<dyn FnMut() + Send> { Box::new(move || assert!(i != 9, "run_all")) })
            .collect();
        expect_panic("run_all", || pool.run_all(&mut tasks));
        check();
        let token = looma::CancelToken::new();
        expect_panic("with_cancel", || {
            (0..n)
                .into_par_iter()
                .with_cancel(&token)
                .for_each(|i| assert!(i != 1, "with_cancel"));
        });
        check();
        expect_panic("try_reduce", || {
            let _ = (0..n).into_par_iter().map(Ok::<usize, ()>).try_reduce(
                || 0,
                |a, b| {
                    assert!(a + b <= n, "try_reduce");
                    Ok(a + b)
                },
            );
        });
        check();
        expect_panic("map_init", || {
            (0..n)
                .into_par_iter()
                .for_each_init(|| -> usize { panic!("map_init") }, |_, _| {});
        });
        check();
        // A panic in a nested join under a thread budget.
        let ran = AtomicUsize::new(0);
        expect_panic("nested", || {
            looma::with_max_threads(2, || {
                pool.for_each_index(0..8, |i| {
                    let (_, ()) = pool.join(
                        || ran.fetch_add(1, Ordering::Relaxed),
                        || assert!(i != 5, "nested"),
                    );
                });
            });
        });
        check();
    });
}
