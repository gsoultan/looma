#!/usr/bin/env bash
# Measures what NUMA support is worth on this machine (Linux, several nodes).
#
#   scripts/numa-bench.sh [output file]
#
# Builds looma twice from this checkout: as it is ("numa"), and with the
# topology hidden ("flat"), which pins workers one per physical core but not node by node, steals in
# plain ring order and counts rounds in one place, as before NUMA support.
# Runs them alternately, plus once per repeat without pinning ("unpinned").
#
# THREADS="32 64" picks thread counts (default: the cores of one node, all
# cores, all CPUs), REPEATS=5 the number of runs, LOOMA_NUMA_MIB the array
# size. Run it on an otherwise idle machine.
set -euo pipefail

cd "$(dirname "$0")/.."
out=${1:-numa-results.md}
repeats=${REPEATS:-5}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

nodes=$(find /sys/devices/system/node -maxdepth 1 -name 'node[0-9]*' 2>/dev/null | wc -l)
if [ "$nodes" -lt 2 ] && [ -z "${ALLOW_ONE_NODE:-}" ]; then
    echo "This machine shows $nodes NUMA node(s), so there is nothing to measure." >&2
    echo "Set ALLOW_ONE_NODE=1 to run anyway." >&2
    exit 1
fi
[ "$nodes" -ge 1 ] || nodes=1

cpus=$(nproc)
cores=$(lscpu -p=CORE,SOCKET | grep -v '^#' | sort -u | wc -l)
threads=${THREADS:-$(printf '%s\n' $((cores / nodes)) "$cores" "$cpus" | sort -nu | xargs)}

mkdir "$work/flat"
cp -r Cargo.toml Cargo.lock src examples benches tests "$work/flat/"
flat=$work/flat/src/pool/numa.rs
sed -i 's/&& !cfg!(miri) {/\&\& false {/' "$flat"
if cmp -s "$flat" src/pool/numa.rs; then
    echo "Could not hide the topology in src/pool/numa.rs; update this script." >&2
    exit 1
fi

cargo build --release --features affinity --example numa --target-dir "$work/target-numa"
cargo build --release --features affinity --example numa --target-dir "$work/target-flat" \
    --manifest-path "$work/flat/Cargo.toml"
cargo test --release --features affinity --test numa --target-dir "$work/target-numa" \
    -- --nocapture 2>&1 | tee "$work/placement"

run() { # label, pin, build, file
    # shellcheck disable=SC2086 # one argument per thread count
    LOOMA_NUMA_LABEL=$1 LOOMA_NUMA_PIN=$2 \
        "$work/target-$3/release/examples/numa" $threads >"$4"
}

for ((i = 1; i <= repeats; i++)); do
    echo "run $i of $repeats" >&2
    # Swap the order every time, so that drift does not favour one build.
    if ((i % 2)); then order="numa flat"; else order="flat numa"; fi
    for build in $order; do
        run "$build" 1 "$build" "$work/run-$i-$build"
    done
    run unpinned 0 numa "$work/run-$i-unpinned"
done

{
    echo "# NUMA results"
    echo
    echo "Commit $(git rev-parse --short HEAD 2>/dev/null || echo unknown), $(rustc --version)," \
        "$repeats runs, threads: $threads, load now: $(cut -d' ' -f1-3 /proc/loadavg)"
    echo
    echo '```'
    lscpu
    grep -H . /sys/devices/system/node/node*/{cpulist,distance} 2>/dev/null || true
    grep '^worker\|^nodes' "$work/placement" || true
    echo '```'
    echo
    echo "Medians of $repeats runs in µs, with the lowest and highest run." \
        '"numa gain" is flat / numa: above 1 means NUMA support is faster.'
    echo
    echo "| threads | workload | numa | flat | unpinned | numa gain |"
    echo "|---:|---|---:|---:|---:|---:|"
    cat "$work"/run-* | awk -F' *[|] *' '
        $3 ~ /^[0-9]+$/ {
            key = $3 " | " $4
            if (!(key in seen)) { seen[key] = 1; keys[++count] = key }
            id = key SUBSEP $2
            value[id, ++runs[id]] = $5 + 0
        }
        function stats(id,    n, i, j, t, v) {
            n = runs[id]
            for (i = 1; i <= n; i++) v[i] = value[id, i]
            for (i = 2; i <= n; i++)
                for (j = i; j > 1 && v[j - 1] > v[j]; j--) { t = v[j]; v[j] = v[j - 1]; v[j - 1] = t }
            middle = n % 2 ? v[(n + 1) / 2] : (v[n / 2] + v[n / 2 + 1]) / 2
            return sprintf("%.2f (%.2f–%.2f)", middle, v[1], v[n])
        }
        END {
            for (k = 1; k <= count; k++) {
                key = keys[k]
                a = stats(key SUBSEP "numa"); fast = middle
                b = stats(key SUBSEP "flat"); slow = middle
                c = stats(key SUBSEP "unpinned")
                printf "| %s | %s | %s | %s | %s |\n", key, a, b, c, \
                    (fast > 0 ? sprintf("%.2fx", slow / fast) : "–")
            }
        }'
} >"$out"
echo "Wrote $out" >&2
