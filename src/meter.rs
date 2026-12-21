//! The per-turn telemetry meter and per-call accounting.

use crate::config::{CacheTtl, Config, Meta, ProviderKind, cache_ttl_secs, estimate_call_cost};
use crate::providers::Usage;
use barehand_core::pricing::UsageTokens;

/// Formats `n` with `,` thousands separators.
pub fn group_digits(n: u64) -> String {
    let digits = n.to_string().into_bytes();
    let mut groups: Vec<String> = digits
        .rchunks(3)
        .map(|c| String::from_utf8_lossy(c).into_owned())
        .collect();
    groups.reverse();
    groups.join(",")
}

/// What one model call added to the counters.
#[derive(Debug, Clone, PartialEq)]
pub struct CallAccount {
    /// Unrounded cost of this call, or `None` when no price is known.
    pub cost_usd: Option<f64>,
    pub latency_s: f64,
}

/// Adds `usage` to `meta`. `latency_s` is wall time of the whole call and `retry_sleep_s`
/// the backoff sleep inside it; only the difference counts as model latency.
pub fn account(
    meta: &mut Meta,
    cfg: &Config,
    model: &str,
    usage: &Usage,
    latency_s: f64,
    retry_sleep_s: f64,
    now_ts: f64,
) -> CallAccount {
    let latency = (latency_s - retry_sleep_s).max(0.0);
    meta.model_calls += 1;
    meta.usage_complete &= usage.reported;
    meta.input_tokens += usage.input_tokens;
    meta.cached_tokens += usage.cached_tokens;
    meta.cache_write_tokens += usage.cache_write_tokens;
    meta.cache_write_5m_tokens += usage.cache_write_5m_tokens;
    meta.cache_write_1h_tokens += usage.cache_write_1h_tokens;
    meta.output_tokens += usage.output_tokens;
    meta.reasoning_tokens += usage.reasoning_tokens;
    meta.last_context_tokens = usage.input_tokens;
    meta.last_cached_tokens = usage.cached_tokens;
    meta.last_cache_write_tokens = usage.cache_write_tokens;
    meta.last_call_ts = now_ts;
    meta.last_cache_ttl_s = Some(written_cache_ttl_s(cfg, usage));
    // The cache now holds what this version sent.
    meta.version = env!("CARGO_PKG_VERSION").to_string();
    meta.model_latency_s += latency;
    if retry_sleep_s > 0.0 {
        meta.throttle_waits += 1;
        meta.throttle_wait_s += retry_sleep_s;
    }
    // A response without usage has no token counts to price: its cost is unknown.
    let priceable = usage.reported || usage.reported_cost_usd.is_some();
    let cost = usage.reported_cost_usd.or_else(|| {
        if !priceable {
            return None;
        }
        estimate_call_cost(
            cfg,
            model,
            &UsageTokens {
                input_tokens: usage.input_tokens,
                cached_tokens: usage.cached_tokens,
                cache_write_tokens: usage.cache_write_tokens,
                cache_write_5m_tokens: usage.cache_write_5m_tokens,
                cache_write_1h_tokens: usage.cache_write_1h_tokens,
                output_tokens: usage.output_tokens,
            },
        )
    });
    match cost {
        Some(c) => meta.cost_usd += c,
        None => meta.cost_known = false,
    }
    CallAccount {
        cost_usd: cost,
        latency_s: latency,
    }
}

/// How long the cache that a call with `usage` left behind lives, in seconds.
fn written_cache_ttl_s(cfg: &Config, usage: &Usage) -> u64 {
    // Elsewhere the 5m/1h split only repeats `cache_ttl`, which those requests do not send.
    if cfg.provider == ProviderKind::Anthropic {
        // A request that wrote both ends in the 5m part, because 1h breakpoints come first.
        if usage.cache_write_5m_tokens > 0 {
            return cache_ttl_secs(CacheTtl::FiveMin);
        }
        if usage.cache_write_1h_tokens > 0 {
            return cache_ttl_secs(CacheTtl::OneHour);
        }
    }
    cfg.configured_cache_ttl_s()
}

/// The estimated cost of sending `tokens` of context with nothing cached, or `None` when no
/// price is known.
pub fn rewrite_cost(cfg: &Config, tokens: u64) -> Option<f64> {
    let mut usage = UsageTokens {
        input_tokens: tokens,
        cache_write_tokens: tokens,
        ..UsageTokens::default()
    };
    // Without a split, writes are billed for `cache_ttl`, an Anthropic setting.
    if cfg.provider != ProviderKind::Anthropic {
        usage.cache_write_5m_tokens = tokens;
    }
    estimate_call_cost(cfg, cfg.request_model(), &usage)
}

/// The one-line `[harness] turn ...` meter appended after every turn.
pub fn status_line(meta: &Meta, cfg: &Config) -> String {
    let cached_pct = (meta.last_cached_tokens * 100)
        .checked_div(meta.last_context_tokens)
        .unwrap_or(0);
    let window = cfg
        .context_window
        .map(|w| format!(" / {}", group_digits(w)))
        .unwrap_or_default();
    let write = if meta.last_cache_write_tokens > 0 {
        format!(", {} write", group_digits(meta.last_cache_write_tokens))
    } else {
        String::new()
    };
    let cost = if meta.cost_known {
        format!(" | ${:.2}", meta.cost_usd)
    } else {
        String::new()
    };
    format!(
        "[harness] turn {} | context {}{} tokens ({}% cached{}) | total in {} (cached {}) out {}{} | {:.1} min elapsed",
        meta.turn,
        group_digits(meta.last_context_tokens),
        window,
        cached_pct,
        write,
        group_digits(meta.input_tokens),
        group_digits(meta.cached_tokens),
        group_digits(meta.output_tokens),
        cost,
        meta.elapsed_s / 60.0,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn groups_digits() {
        assert_eq!(group_digits(0), "0");
        assert_eq!(group_digits(999), "999");
        assert_eq!(group_digits(1_000), "1,000");
        assert_eq!(group_digits(1_234_567), "1,234,567");
    }
}
