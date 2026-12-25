// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! The environment variable `LOOMA_NUM_THREADS`. Variables are set for a
//! child process, because changing them in a running one is not safe.
#![cfg(not(miri))]

use std::env;
use std::process::Command;
use std::thread;

use looma::ThreadPool;

/// Set for the child process only.
const CHILD: &str = "LOOMA_TEST_CHILD";

/// Runs only in a child process: prints the thread counts of the global pool
/// and of a pool that asked for 3.
#[test]
fn child() {
    if env::var_os(CHILD).is_some() {
        let own = ThreadPool::builder().num_threads(3).build().unwrap();
        println!(
            "counts={},{};",
            looma::current_num_threads(),
            own.num_threads()
        );
    }
}

/// Thread count of the global pool when the variable is `value`.
fn global_threads(value: &str) -> usize {
    let output = Command::new(env::current_exe().unwrap())
        .args(["--exact", "child", "--nocapture"])
        .env(CHILD, "1")
        .env("LOOMA_NUM_THREADS", value)
        .output()
        .unwrap();
    let text = String::from_utf8(output.stdout).unwrap();
    let counts = text.split("counts=").nth(1).unwrap();
    let (global, own) = counts.split(';').next().unwrap().split_once(',').unwrap();
    assert_eq!(own, "3", "a number set in the program wins");
    global.parse().unwrap()
}

#[test]
fn the_variable_sets_the_default_thread_count() {
    assert_eq!(global_threads("2"), 2);
    assert_eq!(global_threads(" 5 "), 5);
}

#[test]
fn values_that_are_no_positive_number_are_ignored() {
    let default = thread::available_parallelism().map_or(1, usize::from);
    for value in ["", "0", "-1", "many", "99999999999999999999999"] {
        assert_eq!(global_threads(value), default, "{value:?}");
    }
}
