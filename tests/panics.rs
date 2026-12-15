// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! Panics inside parallel closures propagate to the caller and leave the
//! pool usable.

use std::panic::{self, AssertUnwindSafe};

use spindle::ThreadPool;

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
