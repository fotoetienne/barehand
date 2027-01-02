//! Which processes are alive. `kill` with signal 0 does not tell: it also finds one that is dead,
//! but that nobody has waited for yet, which can last in a container.

use std::process::Command;

/// The ids and the process groups of all processes that are not zombies.
fn alive() -> Vec<(i32, i32)> {
    let out = Command::new("ps")
        .args(["-A", "-o", "pid=,pgid=,stat="])
        .output()
        .unwrap();
    assert!(out.status.success(), "{out:?}");
    let text = String::from_utf8(out.stdout).unwrap();
    let parse = |line: &str| {
        let mut words = line.split_whitespace();
        let mut number = || words.next().unwrap().parse().unwrap();
        let ids = (number(), number());
        (!words.next().unwrap().starts_with('Z')).then_some(ids)
    };
    text.lines().filter_map(parse).collect()
}

/// How many of the processes `pids` are alive.
#[allow(dead_code, reason = "not every user needs it")]
pub fn count_alive(pids: &[i32]) -> usize {
    alive().iter().filter(|(pid, _)| pids.contains(pid)).count()
}

/// Whether a process in one of `groups` is alive.
#[allow(dead_code, reason = "not every user needs it")]
pub fn any_in_groups(groups: &[i32]) -> bool {
    alive().iter().any(|(_, group)| groups.contains(group))
}
