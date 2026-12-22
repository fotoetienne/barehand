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

proptest! {
    /// With every message cacheable and no sticky or anchor candidate, only the stride milestone remains.
    #[test]
    fn milestone_matches_reference(wire_len in 0usize..=200, stride in 0usize..=70) {
        let got = select_cache_breakpoints(wire_len, &vec![true; wire_len], 0, false, stride, &[], &[]);
        let s = stride.max(1);
        if wire_len > s + 1 {
            let m = (wire_len - 2) - (wire_len - 2) % s;
            prop_assert_eq!(got.iter().map(|w| w.0).collect::<Vec<_>>(), vec![m]);
        } else {
            prop_assert!(got.is_empty());
        }
    }
}

#[test]
fn config_cache_ttl_serde_round_trip() {
    use barehand::config::{CacheTtl, Config};
    let mut cfg = Config::defaults(false);
    assert_eq!(serde_json::to_value(&cfg).unwrap()["cache_ttl"], "5m");
    cfg.cache_ttl = CacheTtl::OneHour;
    let v = serde_json::to_value(&cfg).unwrap();
    assert_eq!(v["cache_ttl"], "1h");
    let back: Config = serde_json::from_value(v.clone()).unwrap();
    assert_eq!(back.cache_ttl, CacheTtl::OneHour);
    let mut bad = v;
    bad["cache_ttl"] = "10m".into();
    assert!(serde_json::from_value::<Config>(bad).is_err());
}

/// Interactive sessions wait for a user, who often takes longer than 5 minutes.
#[test]
fn only_interactive_sessions_default_to_the_long_ttl() {
    use barehand::config::{CacheTtl, Config};
    for (interactive, ttl) in [(true, CacheTtl::OneHour), (false, CacheTtl::FiveMin)] {
        let load = |user| {
            Config::load_from_json(user, None, interactive)
                .unwrap()
                .config
        };
        assert_eq!(load(None).cache_ttl, ttl);
        let set = load(Some(r#"{"cache_ttl": "5m"}"#));
        assert_eq!(set.cache_ttl, CacheTtl::FiveMin);
        assert_eq!(set.resume_fresh_tokens, 150_000);
        assert_eq!(set.resume_fresh_tokens_with_savepoint, 100_000);
        // A paid call that the user did not type.
        assert!(!set.auto_savepoint);
        assert_eq!(set.savepoint_lead, 180);
    }
}
