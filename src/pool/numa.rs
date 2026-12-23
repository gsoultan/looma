// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! CPU topology for the `affinity` feature: which NUMA node each CPU is on,
//! and which CPUs are hardware threads of the same physical core.
//!
//! Only Linux (and Android) report it, in
//! `/sys/devices/system/node/node<N>/cpulist`. Elsewhere, and when that
//! directory is missing or unreadable, every CPU counts as node 0, which
//! leaves the pool's behaviour exactly as without NUMA support. Reading it
//! happens once, when a pinned pool is built.

use std::collections::HashMap;
use std::path::Path;

/// The NUMA node of each CPU, indexed by CPU id.
#[derive(Debug, Default)]
pub(super) struct Topology {
    node_of_cpu: Vec<u32>,
    nodes: usize,
}

impl Topology {
    /// The topology of this machine; a single node if unknown.
    pub(super) fn detect() -> Self {
        if cfg!(any(target_os = "linux", target_os = "android")) && !cfg!(miri) {
            Self::read(Path::new("/sys/devices/system/node")).unwrap_or_default()
        } else {
            Self::default()
        }
    }

    /// Reads `<root>/node<N>/cpulist` for every node directory under
    /// `root`. Returns `None` if there are none or one cannot be parsed.
    pub(super) fn read(root: &Path) -> Option<Self> {
        let mut topology = Self::default();
        for entry in std::fs::read_dir(root).ok()? {
            let entry = entry.ok()?;
            let name = entry.file_name();
            let Some(node) = name
                .to_str()
                .and_then(|name| name.strip_prefix("node"))
                .and_then(|id| id.parse::<u32>().ok())
            else {
                continue;
            };
            let list = std::fs::read_to_string(entry.path().join("cpulist")).ok()?;
            topology.add_node(node, &parse_cpu_list(list.trim())?);
        }
        (topology.nodes > 0).then_some(topology)
    }

    /// A made-up topology with the given CPUs on each node.
    #[cfg(test)]
    pub(super) fn from_nodes(nodes: &[&[usize]]) -> Self {
        let mut topology = Self::default();
        for (node, cpus) in (0..).zip(nodes) {
            topology.add_node(node, cpus);
        }
        topology
    }

    fn add_node(&mut self, node: u32, cpus: &[usize]) {
        for &cpu in cpus {
            if self.node_of_cpu.len() <= cpu {
                self.node_of_cpu.resize(cpu + 1, 0);
            }
            self.node_of_cpu[cpu] = node;
        }
        self.nodes += 1;
    }

    /// Number of nodes that were found (0 if unknown).
    pub(super) fn nodes(&self) -> usize {
        self.nodes
    }

    /// The node of `cpu`; 0 if unknown.
    pub(super) fn node_of(&self, cpu: usize) -> u32 {
        self.node_of_cpu.get(cpu).copied().unwrap_or(0)
    }

    /// `cpus` stably sorted by node, so that workers pinned in this order
    /// fill one node before moving to the next.
    pub(super) fn order_by_node(&self, cpus: &mut [usize]) {
        if self.nodes > 1 {
            cpus.sort_by_key(|&cpu| self.node_of(cpu));
        }
    }
}

/// Reorders `cpus` so that the first `n` of them cover as many physical
/// cores as possible, for any `n`: one hardware thread of every core, then
/// the second thread of every core, and so on, otherwise keeping the order.
///
/// Leaves `cpus` as it is where the system does not report siblings.
pub(super) fn separate_cores_first(cpus: &mut [usize]) {
    if cfg!(all(
        any(target_os = "linux", target_os = "android"),
        not(miri)
    )) {
        order_by_thread(cpus, |cpu| {
            let path = format!("/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list");
            parse_cpu_list(std::fs::read_to_string(path).ok()?.trim())
        });
    }
}

/// [`separate_cores_first`] with the CPUs of `cpu`'s physical core given by
/// `siblings`; a CPU it knows nothing about counts as a core of its own.
fn order_by_thread(cpus: &mut [usize], siblings: impl Fn(usize) -> Option<Vec<usize>>) {
    let mut used: HashMap<usize, usize> = HashMap::new();
    // Ranked among the CPUs in the list only: if just the second thread of
    // a core may be used, it is that core's first.
    let mut ranked: Vec<(usize, usize)> = cpus
        .iter()
        .map(|&cpu| {
            let core = siblings(cpu).and_then(|cpus| cpus.into_iter().min());
            let threads = used.entry(core.unwrap_or(cpu)).or_default();
            *threads += 1;
            (*threads, cpu)
        })
        .collect();
    ranked.sort_by_key(|&(thread, _)| thread);
    for (slot, (_, cpu)) in cpus.iter_mut().zip(ranked) {
        *slot = cpu;
    }
}

/// Parses the kernel's CPU list format, such as `0-3,8,10-11`. The empty
/// list (a node without CPUs) is valid.
fn parse_cpu_list(text: &str) -> Option<Vec<usize>> {
    let mut cpus = Vec::new();
    if text.is_empty() {
        return Some(cpus);
    }
    for part in text.split(',') {
        let (low, high) = part.split_once('-').unwrap_or((part, part));
        let (low, high): (usize, usize) = (low.parse().ok()?, high.parse().ok()?);
        // Same bound as the affinity masks.
        if low > high || high >= 1024 {
            return None;
        }
        cpus.extend(low..=high);
    }
    Some(cpus)
}

#[cfg(test)]
mod tests {
    use super::{Topology, order_by_thread, parse_cpu_list, separate_cores_first};

    #[test]
    fn parses_cpu_lists() {
        assert_eq!(
            parse_cpu_list("0-3,8,10-11"),
            Some(vec![0, 1, 2, 3, 8, 10, 11])
        );
        assert_eq!(parse_cpu_list("5"), Some(vec![5]));
        assert_eq!(parse_cpu_list(""), Some(vec![]));
        assert_eq!(parse_cpu_list("3-1"), None);
        assert_eq!(parse_cpu_list("a"), None);
        assert_eq!(parse_cpu_list("0-5000"), None);
    }

    fn fake_sysfs(nodes: &[&str]) -> std::path::PathBuf {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let root = std::env::temp_dir().join(format!(
            "looma-numa-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        for (node, cpus) in nodes.iter().enumerate() {
            let dir = root.join(format!("node{node}"));
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("cpulist"), format!("{cpus}\n")).unwrap();
        }
        // Files the kernel also puts there, which must be skipped.
        std::fs::write(root.join("online"), "0-1\n").unwrap();
        std::fs::create_dir_all(root.join("power")).unwrap();
        root
    }

    #[test]
    #[cfg_attr(miri, ignore = "touches the file system")]
    fn reads_interleaved_nodes_and_orders_by_node() {
        // Two sockets numbered the way many dual-socket servers are.
        let root = fake_sysfs(&["0-1,4-5", "2-3,6-7"]);
        let topology = Topology::read(&root).unwrap();
        std::fs::remove_dir_all(&root).unwrap();
        assert_eq!(topology.nodes(), 2);
        assert_eq!(topology.node_of(5), 0);
        assert_eq!(topology.node_of(6), 1);
        assert_eq!(topology.node_of(99), 0);
        let mut cpus: Vec<usize> = (0..8).collect();
        topology.order_by_node(&mut cpus);
        assert_eq!(cpus, vec![0, 1, 4, 5, 2, 3, 6, 7]);
    }

    #[test]
    #[cfg_attr(miri, ignore = "touches the file system")]
    fn memory_only_nodes_and_missing_roots() {
        let root = fake_sysfs(&["0-3", ""]);
        let topology = Topology::read(&root).unwrap();
        std::fs::remove_dir_all(&root).unwrap();
        assert_eq!(topology.nodes(), 2);
        assert_eq!(topology.node_of(3), 0);
        assert!(Topology::read(&root).is_none());
    }

    #[test]
    fn one_thread_per_core_comes_first() {
        // Siblings numbered `n` and `n + 4`, as on many servers.
        let mut cpus: Vec<usize> = (0..8).collect();
        order_by_thread(&mut cpus, |cpu| Some(vec![cpu % 4, cpu % 4 + 4]));
        assert_eq!(cpus, vec![0, 1, 2, 3, 4, 5, 6, 7]);

        // Siblings numbered next to each other.
        let pairs = |cpu: usize| Some(vec![cpu & !1, cpu | 1]);
        order_by_thread(&mut cpus, pairs);
        assert_eq!(cpus, vec![0, 2, 4, 6, 1, 3, 5, 7]);

        // CPU 2 is not allowed, so its sibling 3 stands for that core.
        let mut cpus = vec![0, 1, 3];
        order_by_thread(&mut cpus, pairs);
        assert_eq!(cpus, vec![0, 3, 1]);

        // Unknown siblings: nothing changes.
        let mut cpus = vec![0, 1, 2, 3];
        order_by_thread(&mut cpus, |_| None);
        assert_eq!(cpus, vec![0, 1, 2, 3]);
    }

    #[test]
    fn detect_does_not_fail() {
        let topology = Topology::detect();
        let mut cpus = vec![3, 2, 1, 0];
        topology.order_by_node(&mut cpus);
        separate_cores_first(&mut cpus);
        cpus.sort_unstable();
        assert_eq!(cpus, vec![0, 1, 2, 3]);
    }
}
