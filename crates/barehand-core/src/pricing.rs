//! Pure per-call cost calculation with split 5m/1h cache write billing and long-context tiers.

use crate::types::CacheTtl;

/// Default token threshold above which long-context pricing applies when `long_above` is unset.
pub const DEFAULT_LONG_CONTEXT_THRESHOLD: u64 = 272_000;

/// Token usage counts for a single model API call.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct UsageTokens {
    /// Total input tokens inclusive of cached reads and cache writes.
    pub input_tokens: u64,
    pub cached_tokens: u64,
    pub cache_write_tokens: u64,
    pub cache_write_5m_tokens: u64,
    pub cache_write_1h_tokens: u64,
    pub output_tokens: u64,
}

/// Per-token USD pricing rates (unrounded `f64`).
#[derive(Debug, Clone, PartialEq)]
pub struct CostRates {
    pub input: f64,
    pub cached_input: f64,
    pub cache_write: Option<f64>,
    pub cache_write_1h: Option<f64>,
    pub output: f64,
    pub long: Option<Box<CostRates>>,
    pub long_above: Option<u64>,
}

/// Computes unrounded USD cost for one model call.
///
/// Uses saturating subtraction for `plain_input` so malformed provider usage payloads
/// where `cached_tokens + cache_write_tokens > input_tokens` never underflow. When
/// `cache_write_5m_tokens` or `cache_write_1h_tokens` is populated, those exact counts
/// are billed directly without double-counting `cache_write_tokens`.
pub fn compute_call_cost(usage: &UsageTokens, rate: &CostRates, ttl: CacheTtl) -> f64 {
    let active = active_rates(usage, rate);

    let (write_5m, write_1h) = if usage.cache_write_5m_tokens > 0 || usage.cache_write_1h_tokens > 0
    {
        (usage.cache_write_5m_tokens, usage.cache_write_1h_tokens)
    } else {
        match ttl {
            CacheTtl::FiveMin => (usage.cache_write_tokens, 0),
            CacheTtl::OneHour => (0, usage.cache_write_tokens),
        }
    };

    let write_total = if usage.cache_write_tokens > 0 {
        usage.cache_write_tokens
    } else {
        write_5m.saturating_add(write_1h)
    };

    let plain_input = usage
        .input_tokens
        .saturating_sub(usage.cached_tokens)
        .saturating_sub(write_total);

    let write_5m_rate = active.cache_write.unwrap_or(active.input);
    let write_1h_rate = active.cache_write_1h.unwrap_or(active.input * 2.0);

    bill(plain_input, active.input)
        + bill(usage.cached_tokens, active.cached_input)
        + bill(write_5m, write_5m_rate)
        + bill(write_1h, write_1h_rate)
        + bill(usage.output_tokens, active.output)
}

/// Returns the rate table that bills every component of a call: `rate.long` when the
/// call's input exceeds `rate.long_above` (or the default threshold), otherwise `rate`.
fn active_rates<'a>(usage: &UsageTokens, rate: &'a CostRates) -> &'a CostRates {
    match rate.long.as_deref() {
        Some(long_rate)
            if usage.input_tokens > rate.long_above.unwrap_or(DEFAULT_LONG_CONTEXT_THRESHOLD) =>
        {
            long_rate
        }
        _ => rate,
    }
}

/// Bills `tokens` at `rate`, returning exactly `0.0` when no tokens were used.
///
/// A derived rate such as the default 1-hour write rate (`input * 2.0`) can overflow
/// to infinity for very large finite rates, and `0.0 * inf` is `NaN`. Skipping the
/// multiplication for zero tokens keeps an unused component from poisoning the total.
fn bill(tokens: u64, rate: f64) -> f64 {
    if tokens == 0 {
        0.0
    } else {
        (tokens as f64) * rate
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn anthropic_sample_rate() -> CostRates {
        CostRates {
            input: 3.0 / 1_000_000.0,
            cached_input: 0.30 / 1_000_000.0,
            cache_write: Some(3.75 / 1_000_000.0),
            cache_write_1h: Some(6.0 / 1_000_000.0),
            output: 15.0 / 1_000_000.0,
            long: Some(Box::new(CostRates {
                input: 6.0 / 1_000_000.0,
                cached_input: 0.60 / 1_000_000.0,
                cache_write: Some(7.50 / 1_000_000.0),
                cache_write_1h: Some(12.0 / 1_000_000.0),
                output: 22.5 / 1_000_000.0,
                long: None,
                long_above: None,
            })),
            long_above: Some(200_000),
        }
    }

    #[test]
    fn bills_split_5m_and_1h_writes_without_double_counting() {
        let rate = anthropic_sample_rate();
        let usage = UsageTokens {
            input_tokens: 10_000,
            cached_tokens: 4_000,
            cache_write_tokens: 3_000,
            cache_write_5m_tokens: 2_000,
            cache_write_1h_tokens: 1_000,
            output_tokens: 500,
        };
        let cost = compute_call_cost(&usage, &rate, CacheTtl::FiveMin);
        let expected =
            (3_000.0 * 3.0 + 4_000.0 * 0.30 + 2_000.0 * 3.75 + 1_000.0 * 6.0 + 500.0 * 15.0)
                / 1_000_000.0;
        assert!((cost - expected).abs() < 1e-12);

        // Only 5m populated (with cache_write_tokens omitted) still bills 5m and deducts from plain input
        let only_5m = UsageTokens {
            input_tokens: 5_000,
            cached_tokens: 0,
            cache_write_tokens: 0,
            cache_write_5m_tokens: 2_000,
            cache_write_1h_tokens: 0,
            output_tokens: 0,
        };
        let c5 = compute_call_cost(&only_5m, &rate, CacheTtl::OneHour);
        assert!((c5 - (3_000.0 * 3.0 + 2_000.0 * 3.75) / 1_000_000.0).abs() < 1e-12);

        // Only 1h populated (even when configured TTL is 5m)
        let only_1h = UsageTokens {
            input_tokens: 5_000,
            cached_tokens: 0,
            cache_write_tokens: 0,
            cache_write_5m_tokens: 0,
            cache_write_1h_tokens: 2_000,
            output_tokens: 0,
        };
        let c1 = compute_call_cost(&only_1h, &rate, CacheTtl::FiveMin);
        assert!((c1 - (3_000.0 * 3.0 + 2_000.0 * 6.0) / 1_000_000.0).abs() < 1e-12);

        // When cache_write_tokens is populated alongside split fields, plain_input deducts cache_write_tokens
        let larger_total = UsageTokens {
            input_tokens: 10_000,
            cached_tokens: 0,
            cache_write_tokens: 3_000,
            cache_write_5m_tokens: 1_000,
            cache_write_1h_tokens: 500,
            output_tokens: 0,
        };
        let ct = compute_call_cost(&larger_total, &rate, CacheTtl::FiveMin);
        assert!((ct - (7_000.0 * 3.0 + 1_000.0 * 3.75 + 500.0 * 6.0) / 1_000_000.0).abs() < 1e-12);
    }

    #[test]
    fn bills_fallback_ttl_and_default_write_multipliers() {
        let rate = CostRates {
            input: 3.0,
            cached_input: 0.3,
            cache_write: None,
            cache_write_1h: None,
            output: 10.0,
            long: None,
            long_above: None,
        };
        let usage = UsageTokens {
            input_tokens: 10,
            cached_tokens: 2,
            cache_write_tokens: 3,
            cache_write_5m_tokens: 0,
            cache_write_1h_tokens: 0,
            output_tokens: 1,
        };
        let c5 = compute_call_cost(&usage, &rate, CacheTtl::FiveMin);
        assert!((c5 - (5.0 * 3.0 + 2.0 * 0.3 + 3.0 * 3.0 + 10.0)).abs() < 1e-12);
        let c1 = compute_call_cost(&usage, &rate, CacheTtl::OneHour);
        assert!((c1 - (5.0 * 3.0 + 2.0 * 0.3 + 3.0 * 6.0 + 10.0)).abs() < 1e-12);
    }

    #[test]
    fn saturates_plain_input_on_malformed_usage() {
        let rate = anthropic_sample_rate();
        let usage = UsageTokens {
            input_tokens: 100,
            cached_tokens: 500,
            cache_write_tokens: 500,
            cache_write_5m_tokens: 0,
            cache_write_1h_tokens: 0,
            output_tokens: 10,
        };
        let cost = compute_call_cost(&usage, &rate, CacheTtl::OneHour);
        assert!(cost.is_finite() && cost >= 0.0);
    }

    #[test]
    fn unused_component_with_overflowing_default_rate_is_not_nan() {
        // Counterexample shape from `verify_cost_non_negative_never_nan`: no 1h writes,
        // no explicit 1h rate, and an input rate whose 2x default overflows to infinity.
        let rate = CostRates {
            input: f64::MAX,
            cached_input: 0.0,
            cache_write: Some(0.0),
            cache_write_1h: None,
            output: 0.0,
            long: None,
            long_above: None,
        };
        let usage = UsageTokens {
            cache_write_tokens: 10,
            input_tokens: 10,
            ..Default::default()
        };
        let cost = compute_call_cost(&usage, &rate, CacheTtl::FiveMin);
        assert!(!cost.is_nan());
        assert!(cost >= 0.0);
    }

    #[test]
    fn switches_to_long_tier_above_threshold() {
        let rate = anthropic_sample_rate();
        let at_limit = UsageTokens {
            input_tokens: 200_000,
            output_tokens: 1_000,
            ..Default::default()
        };
        let above_limit = UsageTokens {
            input_tokens: 200_001,
            output_tokens: 1_000,
            ..Default::default()
        };
        let c1 = compute_call_cost(&at_limit, &rate, CacheTtl::FiveMin);
        let c2 = compute_call_cost(&above_limit, &rate, CacheTtl::FiveMin);
        assert!((c1 - (200_000.0 * 3.0 + 1_000.0 * 15.0) / 1_000_000.0).abs() < 1e-12);
        assert!((c2 - (200_001.0 * 6.0 + 1_000.0 * 22.5) / 1_000_000.0).abs() < 1e-12);
    }
}

#[cfg(kani)]
mod proofs {
    use super::*;

    fn any_non_neg_finite(max: Option<f64>) -> f64 {
        let v: f64 = kani::any();
        kani::assume(v.is_finite() && v >= 0.0);
        if let Some(limit) = max {
            kani::assume(v <= limit);
        }
        v
    }

    fn any_rates(max: Option<f64>) -> CostRates {
        let has_w5 = kani::any();
        let has_w1 = kani::any();
        CostRates {
            input: any_non_neg_finite(max),
            cached_input: any_non_neg_finite(max),
            cache_write: if has_w5 {
                Some(any_non_neg_finite(max))
            } else {
                None
            },
            cache_write_1h: if has_w1 {
                Some(any_non_neg_finite(max))
            } else {
                None
            },
            output: any_non_neg_finite(max),
            long: None,
            long_above: None,
        }
    }

    fn any_ttl() -> CacheTtl {
        if kani::any() {
            CacheTtl::FiveMin
        } else {
            CacheTtl::OneHour
        }
    }

    /// Fault class caught: replacing `saturating_sub` with `-` in `plain_input`
    /// panics on `cached_tokens + cache_write_tokens > input_tokens`.
    #[kani::proof]
    fn verify_cost_non_negative_never_nan() {
        let usage = UsageTokens {
            input_tokens: kani::any(),
            cached_tokens: kani::any(),
            cache_write_tokens: kani::any(),
            cache_write_5m_tokens: kani::any(),
            cache_write_1h_tokens: kani::any(),
            output_tokens: kani::any(),
        };
        let rate = any_rates(None);
        let cost = compute_call_cost(&usage, &rate, any_ttl());
        assert!(!cost.is_nan());
        assert!(cost >= 0.0);
    }

    /// Fault class caught: overflow to infinity within realistic token/rate bounds.
    #[kani::proof]
    fn verify_cost_finite_within_bounds() {
        let max_tokens: u64 = 1u64 << 53;
        let usage = UsageTokens {
            input_tokens: kani::any(),
            cached_tokens: kani::any(),
            cache_write_tokens: kani::any(),
            cache_write_5m_tokens: kani::any(),
            cache_write_1h_tokens: kani::any(),
            output_tokens: kani::any(),
        };
        kani::assume(usage.input_tokens <= max_tokens);
        kani::assume(usage.cached_tokens <= max_tokens);
        kani::assume(usage.cache_write_tokens <= max_tokens);
        kani::assume(usage.cache_write_5m_tokens <= max_tokens);
        kani::assume(usage.cache_write_1h_tokens <= max_tokens);
        kani::assume(usage.output_tokens <= max_tokens);

        let rate = any_rates(Some(1.0));
        let cost = compute_call_cost(&usage, &rate, any_ttl());
        assert!(cost.is_finite());
        assert!(cost >= 0.0);
    }

    /// Fault class caught: billing `cache_write_tokens` again when 5m/1h breakdown is present.
    #[kani::proof]
    fn verify_cost_split_write_billing() {
        let w5: u64 = kani::any();
        let w1: u64 = kani::any();
        kani::assume(w5 <= 1_000_000 && w1 <= 1_000_000);
        kani::assume(w5 > 0 || w1 > 0);
        let total_w = w5 + w1;
        let usage = UsageTokens {
            input_tokens: total_w,
            cached_tokens: 0,
            cache_write_tokens: total_w,
            cache_write_5m_tokens: w5,
            cache_write_1h_tokens: w1,
            output_tokens: 0,
        };
        let rate = CostRates {
            input: 1.0,
            cached_input: 0.1,
            cache_write: Some(1.25),
            cache_write_1h: Some(2.0),
            output: 5.0,
            long: None,
            long_above: None,
        };
        let cost_5m = compute_call_cost(&usage, &rate, CacheTtl::FiveMin);
        let cost_1h = compute_call_cost(&usage, &rate, CacheTtl::OneHour);
        assert_eq!(cost_5m, cost_1h);
        assert_eq!(cost_5m, (w5 as f64) * 1.25 + (w1 as f64) * 2.0);
    }

    /// Fault class caught: selecting the wrong rate table at or around `long_above`
    /// (for example `>=` instead of `>`, or ignoring `long_above`).
    ///
    /// `compute_call_cost` bills every component from the table `active_rates` returns,
    /// so proving the selection proves all components switch together. Rates are
    /// concrete because the property is about which table is chosen, and symbolic `f64`
    /// arithmetic made the end-to-end version of this proof run for over 10 minutes.
    #[kani::proof]
    #[kani::unwind(3)]
    fn verify_cost_long_tier_switch() {
        let long_above: Option<u64> = if kani::any() { Some(kani::any()) } else { None };
        let input: u64 = kani::any();
        let usage = UsageTokens {
            input_tokens: input,
            cached_tokens: 0,
            cache_write_tokens: 0,
            cache_write_5m_tokens: 0,
            cache_write_1h_tokens: 0,
            output_tokens: 0,
        };
        let long_rate = CostRates {
            input: 2.0,
            cached_input: 0.2,
            cache_write: Some(2.5),
            cache_write_1h: Some(4.0),
            output: 10.0,
            long: None,
            long_above: None,
        };
        let base = CostRates {
            input: 1.0,
            cached_input: 0.1,
            cache_write: Some(1.25),
            cache_write_1h: Some(2.0),
            output: 5.0,
            long: Some(Box::new(long_rate)),
            long_above,
        };
        let threshold = long_above.unwrap_or(DEFAULT_LONG_CONTEXT_THRESHOLD);
        let active = active_rates(&usage, &base);
        let long_ref = base.long.as_deref().expect("long tier set");
        if input > threshold {
            assert!(core::ptr::eq(active, long_ref));
        } else {
            assert!(core::ptr::eq(active, &base));
        }

        let flat = CostRates {
            input: 1.0,
            cached_input: 0.1,
            cache_write: Some(1.25),
            cache_write_1h: Some(2.0),
            output: 5.0,
            long: None,
            long_above,
        };
        assert!(core::ptr::eq(active_rates(&usage, &flat), &flat));
    }
}
