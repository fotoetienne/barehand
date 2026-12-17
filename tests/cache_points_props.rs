//! Property tests for `select_cache_breakpoints` at lengths beyond the Kani bound.

use barehand_core::cache_points::select_cache_breakpoints;
use proptest::prelude::*;

/// Monotonic transcript-to-wire map with `None` holes for dropped messages.
fn build_map(holes: &[bool], wire_len: usize) -> Vec<Option<usize>> {
    let mut next = 0usize;
    holes
        .iter()
        .map(|&keep| {
            if keep && next < wire_len {
                next += 1;
                Some(next - 1)
            } else {
                None
            }
        })
        .collect()
}

proptest! {
    #[test]
    fn selection_is_valid(
        wire_len in 0usize..=200,
        mask in proptest::collection::vec(any::<bool>(), 0..=200),
        existing in 0usize..=8,
        sticky in any::<bool>(),
        stride in 0usize..=70,
        anchors in proptest::collection::vec(0usize..=300, 0..=5),
        holes in proptest::collection::vec(any::<bool>(), 0..=200),
    ) {
        let mut cacheable = mask;
        cacheable.resize(wire_len, false);
        let map = build_map(&holes, wire_len);
        let got = select_cache_breakpoints(
            wire_len, &cacheable, existing, sticky, stride, &anchors, &map,
        );

        let add_top_level = usize::from(existing < 4);
        prop_assert!(add_top_level + existing + got.len() <= 4 || existing > 4);
        if existing >= 3 || wire_len < 2 {
            prop_assert!(got.is_empty());
        }
        let mut prev = None;
        for w in &got {
            prop_assert!(w.0 + 1 < wire_len);
            prop_assert!(cacheable[w.0]);
            if let Some(p) = prev {
                prop_assert!(p < w.0);
            }
            prev = Some(w.0);
        }
    }
}
