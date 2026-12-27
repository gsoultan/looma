#!/usr/bin/env python3
# Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
# SPDX-License-Identifier: MIT
"""Fails if looma became clearly slower than it was at an earlier commit.

Builds the benchmark `vs_rayon` at the baseline (by default the latest
release) and in the working tree, and runs both on this machine, taking
turns. A benchmark counts as slower if both its best and its median round are
more than the threshold behind those of the baseline. Benchmarks that look
slower are run again, together with the baseline, before they are reported: a
busy neighbour on a shared machine seldom slows the same side down every time.

Both sides are built with loops aligned to cache lines. Otherwise an unrelated
change can move a benchmark's inner loop across the end of a line, which alone
made `join/flat` 30% slower on an AMD EPYC 7763.

    scripts/bench-regression.py                   # against the latest tag
    scripts/bench-regression.py --baseline main   # against a branch
"""

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Added to the caller's RUSTFLAGS for both sides; see above.
ALIGN_LOOPS = "-C llvm-args=-align-loops=64"

# Time of each round per benchmark id, in nanoseconds.
Times = dict[str, list[float]]


def run(*command: str, cwd: Path = ROOT, **options) -> str:
    """Runs a command and returns what it printed."""
    return subprocess.run(
        command, cwd=cwd, check=True, text=True, stdout=subprocess.PIPE, **options
    ).stdout


def build(checkout: Path, target: Path) -> Path:
    """Builds the benchmark in `checkout` and returns its executable."""
    flags = f"{os.environ.get('RUSTFLAGS', '')} {ALIGN_LOOPS}".strip()
    messages = run(
        *("cargo", "bench", "--bench", "vs_rayon", "--no-run"),
        *("--message-format=json", "--target-dir", str(target)),
        cwd=checkout,
        env={**os.environ, "RUSTFLAGS": flags},
    )
    for line in messages.splitlines():
        message = json.loads(line)
        if message.get("executable") and message["target"]["name"] == "vs_rayon":
            return Path(message["executable"])
    sys.exit(f"no benchmark executable was built in {checkout}")


def measure(executable: Path, pattern: str, seconds: float, times: Times) -> None:
    """Runs the benchmarks that match `pattern` once, adding to `times`."""
    with tempfile.TemporaryDirectory() as home:
        run(
            *(str(executable), "--bench", "--noplot", "--sample-size", "10"),
            *("--warm-up-time", str(seconds / 4)),
            *("--measurement-time", str(seconds), pattern),
            env={**os.environ, "CRITERION_HOME": home},
            stderr=subprocess.DEVNULL,
        )
        for result in Path(home).rglob("new/estimates.json"):
            name = json.loads((result.parent / "benchmark.json").read_text())["full_id"]
            time = json.loads(result.read_text())["median"]["point_estimate"]
            times.setdefault(name, []).append(time)


def changes(old: Times, new: Times) -> dict[str, float]:
    """How much slower each benchmark became, in percent, worst first. Of the
    best and the median round, the one that speaks for the new side counts."""
    ratios = {
        name: min(typical(new[name]) / typical(old[name]) for typical in (min, statistics.median))
        for name in old.keys() & new.keys()
    }
    worst_first = sorted(ratios.items(), key=lambda item: -item[1])
    return {name: (ratio - 1) * 100 for name, ratio in worst_first}


def report(old: Times, new: Times, threshold: float) -> str:
    """A Markdown table with every benchmark."""
    lines = ["| Benchmark | before | now | change |", "|---|---:|---:|---:|"]
    for name, change in changes(old, new).items():
        before, now = (statistics.median(times[name]) / 1000 for times in (old, new))
        mark = " **slower**" if change > threshold else ""
        lines.append(f"| {name} | {before:,.4g} µs | {now:,.4g} µs | {change:+.0f}%{mark} |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--baseline", help="commit to compare with (default: latest tag)")
    parser.add_argument("--threshold", type=float, default=25, help="percent (default: 25)")
    parser.add_argument("--rounds", type=int, default=3, help="runs of each side (default: 3)")
    parser.add_argument("--seconds", type=float, default=1, help="per benchmark and run")
    parser.add_argument("--filter", default="looma", help="regex of benchmarks to run")
    options = parser.parse_args()

    baseline = options.baseline or run("git", "describe", "--tags", "--abbrev=0").strip()
    print(f"Comparing with {baseline}", flush=True)
    target = ROOT / "target" / "bench-regression"
    with tempfile.TemporaryDirectory() as directory:
        checkout = Path(directory) / "baseline"
        run("git", "worktree", "add", "--detach", str(checkout), baseline)
        try:
            before = build(checkout, target / "baseline")
        finally:
            run("git", "worktree", "remove", "--force", str(checkout))
    now = build(ROOT, target / "now")

    old: Times = {}
    new: Times = {}

    def rounds(count: int, pattern: str) -> None:
        for index in range(count):
            sides = [(before, old), (now, new)]
            # Neither side always gets the warmer machine.
            for executable, times in sides if index % 2 == 0 else reversed(sides):
                measure(executable, pattern, options.seconds, times)

    def slower() -> list[str]:
        return [name for name, change in changes(old, new).items() if change > options.threshold]

    rounds(options.rounds, options.filter)
    if not old.keys() & new.keys():
        sys.exit("no benchmark ran on both sides")
    if suspects := slower():
        print("Running again: " + ", ".join(suspects), flush=True)
        rounds(2 * options.rounds, "^(" + "|".join(map(re.escape, suspects)) + ")$")
    failed = slower()

    table = report(old, new, options.threshold)
    print(table)
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a", encoding="utf-8") as file:
            file.write(f"## Benchmarks against {baseline}\n\n{table}\n")
    if failed:
        sys.exit(f"{len(failed)} benchmarks are over {options.threshold:g}% slower: {failed}")


if __name__ == "__main__":
    main()
