//! Pure Anthropic prompt-cache breakpoint selection.
//!
//! Anthropic allows at most 4 `cache_control` markers per request. One goes on the top-level
//! request when fewer than 4 already exist in `system` and `tools`; the remainder is the
//! budget for explicit message breakpoints chosen here.

use crate::types::{CacheTtl, TranscriptIdx, WireIdx};

/// Total `cache_control` markers Anthropic accepts per request.
const MAX_MARKERS: usize = 4;

/// Walk `i` down to the nearest cacheable wire index, or `None` if there is none.
fn nearest_cacheable(cacheable: &[bool], mut i: usize) -> Option<usize> {
    loop {
        if cacheable.get(i) == Some(&true) {
            return Some(i);
        }
        i = i.checked_sub(1)?;
    }
}

/// Walk transcript index `t` down to the nearest one that survives into the wire messages.
fn nearest_surviving_wire(transcript_to_wire: &[Option<usize>], t: usize) -> Option<usize> {
    let mut t = t.min(transcript_to_wire.len().checked_sub(1)?);
    loop {
        if let Some(Some(w)) = transcript_to_wire.get(t) {
            return Some(*w);
        }
        t = t.checked_sub(1)?;
    }
}

/// Choose up to 3 explicit message breakpoints, ascending, all strictly below `wire_len - 1`.
///
/// `existing_count` is the number of `cache_control` markers already in `system` and `tools`.
/// `cacheable[i]` says whether wire message `i` may carry a marker. `anchors` are previous-turn
/// anchors in transcript coordinates (already pruned), and `transcript_to_wire[t]` is the wire
/// index of transcript item `t`, or `None` if it was dropped.
pub fn select_cache_breakpoints(
    wire_len: usize,
    cacheable: &[bool],
    existing_count: usize,
    sticky_eligible: bool,
    stride: usize,
    anchors: &[usize],
    transcript_to_wire: &[Option<usize>],
) -> Vec<WireIdx> {
    let (selected, len) = select_into(
        wire_len,
        cacheable,
        existing_count,
        sticky_eligible,
        stride,
        anchors,
        transcript_to_wire,
    );
    let mut out = Vec::with_capacity(len);
    for &i in selected.iter().take(len) {
        out.push(WireIdx(i));
    }
    out
}

/// Allocation-free core of [`select_cache_breakpoints`]: up to 3 ascending indices and their count.
fn select_into(
    wire_len: usize,
    cacheable: &[bool],
    existing_count: usize,
    sticky_eligible: bool,
    stride: usize,
    anchors: &[usize],
    transcript_to_wire: &[Option<usize>],
) -> ([usize; 3], usize) {
    // One marker is kept for the top level. With `MAX_MARKERS` or more already there, no
    // top-level marker is added, and the budget is 0 either way.
    let budget = MAX_MARKERS.saturating_sub(existing_count.saturating_add(1));
    if wire_len < 2 || budget == 0 {
        return ([0; 3], 0);
    }
    let last_allowed = wire_len - 2;

    let sticky = sticky_eligible.then_some(0usize);

    let stride = stride.max(1);
    let milestone =
        (wire_len > stride.saturating_add(1)).then(|| last_allowed - last_allowed % stride);

    let mut largest: Option<usize> = None;
    for &a in anchors {
        largest = Some(largest.map_or(a, |l| l.max(a)));
    }
    let prev_anchor = largest
        .and_then(|a| nearest_surviving_wire(transcript_to_wire, a.saturating_sub(1)))
        .map(|w| w.min(last_allowed));

    // At most 3 candidates, so a fixed array and insertion sort keep the solver's job small.
    let mut selected = [0usize; 3];
    let mut len = 0usize;
    for candidate in [sticky, milestone, prev_anchor] {
        let Some(candidate) = candidate else {
            continue;
        };
        let Some(i) = nearest_cacheable(cacheable, candidate) else {
            continue;
        };
        let mut already = false;
        for &s in selected.iter().take(len) {
            already |= s == i;
        }
        if !already
            && len < budget
            && let Some(slot) = selected.get_mut(len)
        {
            *slot = i;
            len += 1;
        }
    }
    insertion_sort(&mut selected, len);
    (selected, len)
}

fn insertion_sort(a: &mut [usize], len: usize) {
    for i in 1..len {
        let mut j = i;
        while j > 0 {
            let (Some(&prev), Some(&cur)) = (a.get(j - 1), a.get(j)) else {
                break;
            };
            if prev <= cur {
                break;
            }
            a.swap(j - 1, j);
            j -= 1;
        }
    }
}

/// Drop anchors past `first_changed_idx` and leave the rest sorted and unique.
pub fn prune_cache_anchors(anchors: &mut Vec<usize>, first_changed_idx: TranscriptIdx) {
    anchors.retain(|&a| a <= first_changed_idx.0);
    let len = anchors.len();
    insertion_sort(anchors, len);
    anchors.dedup();
}

/// True iff every 1-hour index is strictly below every 5-minute index.
pub fn validate_ttl_order(slots: &[(WireIdx, CacheTtl)]) -> bool {
    let max_one_hour = slots
        .iter()
        .filter(|(_, ttl)| *ttl == CacheTtl::OneHour)
        .map(|(i, _)| i.0)
        .max();
    let min_five_min = slots
        .iter()
        .filter(|(_, ttl)| *ttl == CacheTtl::FiveMin)
        .map(|(i, _)| i.0)
        .min();
    match (max_one_hour, min_five_min) {
        (Some(h), Some(m)) => h < m,
        _ => true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all(n: usize) -> Vec<bool> {
        vec![true; n]
    }

    fn idx(v: &[WireIdx]) -> Vec<usize> {
        v.iter().map(|w| w.0).collect()
    }

    fn sel(wire_len: usize, existing: usize, sticky: bool, stride: usize) -> Vec<usize> {
        idx(&select_cache_breakpoints(
            wire_len,
            &all(wire_len),
            existing,
            sticky,
            stride,
            &[],
            &[],
        ))
    }

    #[test]
    fn short_wire_selects_nothing() {
        for n in 0..2 {
            assert!(sel(n, 0, true, 20).is_empty());
        }
        // wire_len == 2: only index 0 is allowed.
        assert_eq!(sel(2, 0, true, 20), vec![0]);
        assert!(sel(2, 0, false, 20).is_empty());
    }

    #[test]
    fn stride_milestones_pin() {
        for n in 22..=41 {
            assert_eq!(sel(n, 0, false, 20), vec![20], "wire_len {n}");
        }
        for n in 42..=61 {
            assert_eq!(sel(n, 0, false, 20), vec![40], "wire_len {n}");
        }
        // No milestone until wire_len > stride + 1.
        assert!(sel(21, 0, false, 20).is_empty());
        // Stride 0 behaves as 1.
        assert_eq!(sel(5, 0, false, 0), vec![3]);
    }

    #[test]
    fn existing_count_budget() {
        let expected_budget = [3, 2, 1, 0, 0, 0, 0, 0, 0];
        for (existing, want) in expected_budget.into_iter().enumerate() {
            let anchors = [10usize];
            let map: Vec<Option<usize>> = (0..30).map(Some).collect();
            let got = select_cache_breakpoints(30, &all(30), existing, true, 5, &anchors, &map);
            assert_eq!(got.len(), want, "existing {existing}");
            assert!(got.windows(2).all(|w| w[0] < w[1]));
        }
    }

    #[test]
    fn all_three_candidates_sorted() {
        let map: Vec<Option<usize>> = (0..50).map(Some).collect();
        let got = select_cache_breakpoints(50, &all(50), 0, true, 20, &[11], &map);
        assert_eq!(idx(&got), vec![0, 10, 40]);
    }

    #[test]
    fn budget_keeps_candidate_priority_then_sorts() {
        let map: Vec<Option<usize>> = (0..50).map(Some).collect();
        let got = select_cache_breakpoints(50, &all(50), 1, true, 20, &[11], &map);
        // Budget 2: sticky and milestone win over prev_anchor.
        assert_eq!(idx(&got), vec![0, 40]);
    }

    #[test]
    fn uncacheable_walks_down_or_drops() {
        let mut mask = all(30);
        mask[20] = false;
        mask[19] = false;
        let got = select_cache_breakpoints(30, &mask, 0, false, 10, &[], &[]);
        assert_eq!(idx(&got), vec![18]);
        let none = select_cache_breakpoints(30, &[false; 30], 0, true, 10, &[3], &[Some(2); 4]);
        assert!(none.is_empty());
        // Walking below zero drops the candidate.
        let mut head_only = vec![false; 30];
        head_only[5] = true;
        let got = select_cache_breakpoints(30, &head_only, 0, false, 10, &[], &[]);
        assert_eq!(idx(&got), vec![5]);
    }

    #[test]
    fn candidates_deduplicate() {
        let got = select_cache_breakpoints(3, &all(3), 0, true, 1, &[], &[]);
        assert_eq!(idx(&got), vec![0, 1]);
        let one = select_cache_breakpoints(2, &all(2), 0, true, 20, &[1], &[Some(0)]);
        assert_eq!(idx(&one), vec![0]);
    }

    #[test]
    fn anchors_walk_through_transcript_map() {
        // Transcript items 3 and 4 were dropped; anchor 5 -> start 4 -> nearest survivor 2 -> wire 7.
        let map = [Some(5), Some(6), Some(7), None, None, Some(8)];
        let got = select_cache_breakpoints(20, &all(20), 0, false, 100, &[5], &map);
        assert_eq!(idx(&got), vec![7]);
        // Largest anchor wins.
        let got = select_cache_breakpoints(20, &all(20), 0, false, 100, &[1, 6, 2], &map);
        assert_eq!(idx(&got), vec![8]);
        // Clamped to wire_len - 2.
        let got = select_cache_breakpoints(8, &all(8), 0, false, 100, &[6], &map);
        assert_eq!(idx(&got), vec![6]);
    }

    #[test]
    fn all_none_map_and_out_of_range_anchors() {
        let nones = [None; 10];
        assert!(select_cache_breakpoints(20, &all(20), 0, false, 100, &[5], &nones).is_empty());
        assert!(select_cache_breakpoints(20, &all(20), 0, false, 100, &[5], &[]).is_empty());
        // Anchor beyond the map walks down from the last entry.
        let map = [Some(1), Some(2)];
        let got = select_cache_breakpoints(20, &all(20), 0, false, 100, &[usize::MAX], &map);
        assert_eq!(idx(&got), vec![2]);
        // Anchor 0 starts at transcript index 0.
        let got = select_cache_breakpoints(20, &all(20), 0, false, 100, &[0], &map);
        assert_eq!(idx(&got), vec![1]);
    }

    #[test]
    fn short_cacheable_mask_is_uncacheable() {
        let got = select_cache_breakpoints(10, &[true], 0, true, 20, &[], &[]);
        assert_eq!(idx(&got), vec![0]);
        assert!(select_cache_breakpoints(10, &[], 0, true, 20, &[], &[]).is_empty());
    }

    #[test]
    fn prune_anchors() {
        let mut a = vec![9, 3, 5, 3, 12];
        prune_cache_anchors(&mut a, TranscriptIdx(5));
        assert_eq!(a, vec![3, 5]);
        prune_cache_anchors(&mut a, TranscriptIdx(0));
        assert!(a.is_empty());
        // Every anchor has to move all the way to the front.
        let mut a = vec![4, 3, 2, 1];
        prune_cache_anchors(&mut a, TranscriptIdx(5));
        assert_eq!(a, vec![1, 2, 3, 4]);
    }

    #[test]
    fn ttl_order() {
        use CacheTtl::{FiveMin as M, OneHour as H};
        assert!(validate_ttl_order(&[]));
        assert!(validate_ttl_order(&[(WireIdx(3), M), (WireIdx(4), M)]));
        assert!(validate_ttl_order(&[(WireIdx(5), M), (WireIdx(1), H)]));
        assert!(!validate_ttl_order(&[(WireIdx(2), H), (WireIdx(2), M)]));
        assert!(!validate_ttl_order(&[(WireIdx(0), M), (WireIdx(1), H)]));
    }
}

#[cfg(kani)]
mod proofs {
    use super::*;

    /// Wire length and map length bound, mirrored in `verify-pure-invariants`.
    const N: usize = 3;

    struct Inputs {
        wire_len: usize,
        cacheable: [bool; N],
        existing: usize,
        sticky: bool,
        stride: usize,
        anchors: [usize; 2],
        map: [Option<usize>; N],
    }

    /// Symbolic 64-bit `%` is very slow to solve, so each proof runs once per concrete stride.
    fn with_stride(check: fn(usize)) {
        if kani::any::<bool>() {
            check(1)
        } else {
            check(N)
        }
    }

    fn any_inputs(stride: usize) -> Inputs {
        let wire_len: usize = kani::any();
        kani::assume(wire_len <= N);
        let existing: usize = kani::any();
        kani::assume(existing <= 8);
        // Monotonic map with `None` holes for dropped messages.
        let mut map = [None; N];
        let mut next_wire = 0usize;
        for slot in &mut map {
            if kani::any::<bool>() && next_wire < wire_len {
                *slot = Some(next_wire);
                next_wire += 1;
            }
        }
        Inputs {
            wire_len,
            cacheable: kani::any(),
            existing,
            sticky: kani::any(),
            stride,
            anchors: [kani::any::<u8>().into(), kani::any::<u8>().into()],
            map,
        }
    }

    fn run(i: &Inputs) -> ([usize; 3], usize) {
        select_into(
            i.wire_len,
            &i.cacheable[..i.wire_len],
            i.existing,
            i.sticky,
            i.stride,
            &i.anchors,
            &i.map,
        )
    }

    #[kani::proof]
    #[kani::unwind(5)]
    fn verify_anthropic_breakpoint_budget_cap() {
        with_stride(budget_cap);
    }

    fn budget_cap(stride: usize) {
        let i = any_inputs(stride);
        let (_, len) = run(&i);
        if i.existing <= 4 {
            assert!(usize::from(i.existing < 4) + i.existing + len <= 4);
        }
        if i.existing <= 3 {
            assert!(len <= 3 - i.existing);
        }
        if i.existing >= 3 {
            assert!(len == 0);
        }
    }

    #[kani::proof]
    #[kani::unwind(5)]
    fn verify_anthropic_breakpoint_indices_valid() {
        with_stride(indices_valid);
    }

    fn indices_valid(stride: usize) {
        let i = any_inputs(stride);
        let (selected, len) = run(&i);
        if i.wire_len < 2 {
            assert!(len == 0);
        }
        assert!(len <= 3);
        let mut prev: Option<usize> = None;
        for &w in selected.iter().take(len) {
            assert!(w + 1 < i.wire_len);
            assert!(i.cacheable[w]);
            if let Some(p) = prev {
                assert!(p < w);
            }
            prev = Some(w);
        }
    }

    #[kani::proof]
    #[kani::unwind(5)]
    fn verify_anthropic_anchor_pruning_and_ttl_order() {
        let mut anchors = Vec::new();
        let n: usize = kani::any();
        kani::assume(n <= 3);
        for _ in 0..n {
            anchors.push(usize::from(kani::any::<u8>() % 8));
        }
        let first_changed = usize::from(kani::any::<u8>() % 8);
        prune_cache_anchors(&mut anchors, TranscriptIdx(first_changed));
        for (k, a) in anchors.iter().enumerate() {
            assert!(*a <= first_changed);
            if k > 0 {
                assert!(anchors[k - 1] < *a);
            }
        }

        let mut slots = Vec::new();
        let m: usize = kani::any();
        kani::assume(m <= 3);
        for _ in 0..m {
            let idx = usize::from(kani::any::<u8>() % 4);
            let ttl = if kani::any::<bool>() {
                CacheTtl::OneHour
            } else {
                CacheTtl::FiveMin
            };
            slots.push((WireIdx(idx), ttl));
        }
        let mut expected = true;
        for (ia, ta) in &slots {
            for (ib, tb) in &slots {
                if *ta == CacheTtl::OneHour && *tb == CacheTtl::FiveMin && ia.0 >= ib.0 {
                    expected = false;
                }
            }
        }
        assert_eq!(validate_ttl_order(&slots), expected);
    }
}
