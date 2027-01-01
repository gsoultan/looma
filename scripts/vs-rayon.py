#!/usr/bin/env python3
# Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
# SPDX-License-Identifier: MIT
"""Lists looma's time against rayon's for every benchmark of `vs_rayon`.

Reads the results that `cargo bench --bench vs_rayon` left in
`target/criterion` and prints a Markdown table, the cases that rayon wins
first. In GitHub Actions the table also goes to the summary of the run, with
a warning if rayon wins any. It never fails: bench-regression.py is what
guards against slowdowns.

    cargo bench --bench vs_rayon && scripts/vs-rayon.py
"""

import json
import os
import re
import sys
from pathlib import Path

CRITERION = Path(__file__).resolve().parent.parent / "target" / "criterion"

# Differences up to this many percent are noise on a shared machine.
NOISE = 10

# The part of a benchmark's name that says whose it is, such as `looma` in
# `par_iter/sum/looma/1000` or `rayon_scope` in `batch_64_tasks/rayon_scope`.
LIBRARY = re.compile(r"(?<![^/])(looma|rayon)(_\w+)?(?![^/])")


def micros(nanos: float) -> str:
    return f"{nanos / 1000:,.4g} µs"


def main() -> None:
    times: dict[str, float] = {}
    for result in CRITERION.rglob("new/estimates.json"):
        name = json.loads((result.parent / "benchmark.json").read_text())["full_id"]
        times[name] = json.loads(result.read_text())["median"]["point_estimate"]

    # Where there are several ways to write it with rayon, the fastest counts.
    rayon: dict[str, float] = {}
    for name, time in times.items():
        if (found := LIBRARY.search(name)) and found[1] == "rayon":
            workload = LIBRARY.sub("*", name)
            rayon[workload] = min(time, rayon.get(workload, time))
    rows = [
        (time / rayon[workload], name, time, rayon[workload])
        for name, time in times.items()
        if (found := LIBRARY.search(name)) and found[1] == "looma"
        if (workload := LIBRARY.sub("*", name)) in rayon
    ]
    if not rows:
        sys.exit(f"no results to compare in {CRITERION}")
    rows.sort(reverse=True)

    lines = ["| Benchmark | rayon | looma | looma's time / rayon's |", "|---|---:|---:|---:|"]
    behind = [name for ratio, name, *_ in rows if ratio > 1 + NOISE / 100]
    for ratio, name, ours, theirs in rows:
        mark = " **rayon wins**" if name in behind else ""
        lines.append(f"| {name} | {micros(theirs)} | {micros(ours)} | {ratio:.2f}{mark} |")
    table = "\n".join(lines)
    print(table)
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a", encoding="utf-8") as file:
            file.write(f"## looma against rayon\n\n{table}\n")
    if behind and os.environ.get("GITHUB_ACTIONS"):
        print(f"::warning::rayon is over {NOISE}% faster in: {', '.join(behind)}")


if __name__ == "__main__":
    main()
