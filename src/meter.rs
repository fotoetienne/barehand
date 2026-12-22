//! The per-turn telemetry meter and per-call accounting.

use crate::config::{
    CacheTtl, Config, Meta, ProviderKind, cache_ttl_secs, estimate_call_cost, min_cache_tokens,
};
use crate::providers::Usage;
use crate::providers::anthropic::parse_cache_ttl;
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
    let account = account_aside(meta, cfg, model, usage, latency_s, retry_sleep_s);
    meta.last_context_tokens = usage.input_tokens;
    meta.last_cached_tokens = usage.cached_tokens;
    meta.last_cache_write_tokens = usage.cache_write_tokens;
    meta.last_call_ts = now_ts;
    meta.last_cache_ttl_s = Some(written_cache_ttl_s(cfg, usage));
    // The cache now holds what this version sent.
    meta.version = env!("CARGO_PKG_VERSION").to_string();
    account
}

/// [`account`] for a call that did not send the history: adds to the totals only, and leaves alone
/// what is known about the context and the prompt cache.
pub(crate) fn account_aside(
    meta: &mut Meta,
    cfg: &Config,
    model: &str,
    usage: &Usage,
    latency_s: f64,
    retry_sleep_s: f64,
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
    if cfg.sends_cache_ttl() {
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
    // Without a split, writes are billed for `cache_ttl`, which not every request sends.
    if !cfg.sends_cache_ttl() {
        usage.cache_write_5m_tokens = tokens;
    }
    estimate_call_cost(cfg, cfg.request_model(), &usage)
}

/// The price of writing a token to the cache, as a multiple of the uncached input price. Without a
/// known price it is Anthropic's for requests that send `cache_ttl`, and 1 for others.
pub fn cache_write_rate(cfg: &Config) -> f64 {
    relative_to_input(cfg, |tokens| rewrite_cost(cfg, tokens)).unwrap_or_else(|| {
        match cfg.cache_ttl {
            _ if !cfg.sends_cache_ttl() => 1.0,
            CacheTtl::FiveMin => 1.25,
            CacheTtl::OneHour => 2.0,
        }
    })
}

/// The price of reading a token from the cache, as a multiple of the uncached input price.
pub fn cache_read_rate(cfg: &Config) -> f64 {
    relative_to_input(cfg, |tokens| {
        let usage = UsageTokens {
            input_tokens: tokens,
            cached_tokens: tokens,
            ..UsageTokens::default()
        };
        estimate_call_cost(cfg, cfg.request_model(), &usage)
    })
    .unwrap_or(0.1)
}

/// `cost` as a multiple of what the same tokens cost as plain input. `None` without a price.
fn relative_to_input(cfg: &Config, cost: impl Fn(u64) -> Option<f64>) -> Option<f64> {
    // Below every long-context tier: the ratios are about the same there.
    const TOKENS: u64 = 1_000;
    let plain = UsageTokens {
        input_tokens: TOKENS,
        ..UsageTokens::default()
    };
    let input = estimate_call_cost(cfg, cfg.request_model(), &plain)?;
    Some(cost(TOKENS)? / input).filter(|r| r.is_finite())
}

/// How long the provider keeps an unused cache entry, in seconds, as the request asks for it.
fn cache_ttl_s(cfg: &Config) -> f64 {
    // On Anthropic, a marker in `request_extra` replaces the one behind the whole prefix.
    let marker = match cfg.provider {
        ProviderKind::Anthropic => cfg.request_extra.get("cache_control"),
        ProviderKind::OpenaiChat | ProviderKind::OpenaiResponses => None,
    };
    marker
        .and_then(parse_cache_ttl)
        .map_or_else(|| cfg.configured_cache_ttl_s(), cache_ttl_secs) as f64
}

/// The `last_*` counters of the previous call, taken before [`account`] overwrites them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PrevCall {
    pub ts: f64,
    pub context_tokens: u64,
    pub cached_tokens: u64,
    pub cache_write_tokens: u64,
    /// Call-trace index of its request.
    pub request: Option<usize>,
}

impl PrevCall {
    pub fn of(meta: &Meta) -> Self {
        Self {
            ts: meta.last_call_ts,
            context_tokens: meta.last_context_tokens,
            cached_tokens: meta.last_cached_tokens,
            cache_write_tokens: meta.last_cache_write_tokens,
            request: meta.last_call_request,
        }
    }

    /// The tokens the next append-only call should read from the cache.
    pub fn expected_prefix_tokens(&self) -> u64 {
        self.cached_tokens + self.cache_write_tokens
    }

    /// Whether a call with `usage`, answered at `now_ts`, missed a cache entry that this call
    /// should have left. Whether the prefix was changed on purpose is for the caller to check.
    pub fn is_missed_by(&self, cfg: &Config, usage: &Usage, now_ts: f64) -> bool {
        now_ts - self.ts <= cache_ttl_s(cfg) && self.is_mostly_unread_by(cfg, usage)
    }

    /// [`Self::is_missed_by`] whatever the time: the entry may have expired.
    pub fn is_mostly_unread_by(&self, cfg: &Config, usage: &Usage) -> bool {
        self.ts > 0.0
            && usage.reported
            && self.context_tokens >= min_cache_tokens(cfg, cfg.request_model())
            && (usage.cached_tokens == 0 || usage.cached_tokens < self.expected_prefix_tokens() / 2)
    }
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
    use serde_json::json;

    #[test]
    fn cache_miss_needs_a_live_entry_and_a_large_drop() {
        let mut cfg = Config::defaults(false);
        cfg.provider = ProviderKind::Anthropic;
        cfg.model = Some("claude-sonnet-4-6".into());
        let prev = PrevCall {
            ts: 1000.0,
            context_tokens: 1024,
            cached_tokens: 0,
            cache_write_tokens: 1000,
            request: Some(0),
        };
        let usage = |cached_tokens| Usage {
            cached_tokens,
            reported: true,
            ..Usage::default()
        };
        // The write of the previous call counts, and exactly half is still a hit.
        assert!(prev.is_missed_by(&cfg, &usage(0), 1300.0));
        assert!(prev.is_missed_by(&cfg, &usage(499), 1300.0));
        assert!(!prev.is_missed_by(&cfg, &usage(500), 1300.0));
        // No usage says nothing about the cache.
        assert!(!prev.is_missed_by(&cfg, &Usage::default(), 1300.0));
        let first = PrevCall { ts: 0.0, ..prev };
        assert!(!first.is_missed_by(&cfg, &usage(0), 100.0));
        let small = PrevCall {
            context_tokens: 1023,
            ..prev
        };
        assert!(!small.is_missed_by(&cfg, &usage(0), 1300.0));

        assert!(!prev.is_missed_by(&cfg, &usage(0), 1301.0));
        cfg.cache_ttl = CacheTtl::OneHour;
        assert!(prev.is_missed_by(&cfg, &usage(0), 4600.0));
        assert!(!prev.is_missed_by(&cfg, &usage(0), 4601.0));

        cfg.provider = ProviderKind::OpenaiResponses;
        assert!(!prev.is_missed_by(&cfg, &usage(0), 1301.0));
        cfg.prompt_cache_retention = Some("24h".into());
        assert!(prev.is_missed_by(&cfg, &usage(0), 87400.0));
        assert!(!prev.is_missed_by(&cfg, &usage(0), 87401.0));
    }

    #[test]
    fn cache_ttl_is_the_one_the_request_asks_for() {
        let mut cfg = Config::defaults(false);
        // `request_extra` replaces the configured retention, in both directions.
        for provider in [ProviderKind::OpenaiResponses, ProviderKind::OpenaiChat] {
            cfg.provider = provider;
            for (configured, extra, ttl) in [
                (None, Some(json!("24h")), 86400.0),
                (Some("24h"), Some(json!("in_memory")), 300.0),
                (Some("24h"), Some(json!(null)), 300.0),
                (Some("24h"), None, 86400.0),
            ] {
                cfg.prompt_cache_retention = configured.map(str::to_string);
                cfg.request_extra.clear();
                if let Some(extra) = extra {
                    cfg.request_extra
                        .insert("prompt_cache_retention".into(), extra);
                }
                assert_eq!(cache_ttl_s(&cfg), ttl, "{configured:?}");
            }
        }

        // Claude behind OpenRouter gets Anthropic's markers; nothing else in this format does.
        let mut cfg = Config::defaults(false);
        cfg.provider = ProviderKind::OpenaiChat;
        cfg.cache_ttl = CacheTtl::OneHour;
        for (base, model, ttl) in [
            (
                "https://openrouter.ai/api/v1",
                "anthropic/claude-sonnet-4.6",
                3600.0,
            ),
            ("https://openrouter.ai/api/v1", "openai/gpt-5.4", 300.0),
            ("https://api.openai.com/v1", "gpt-5.4", 300.0),
        ] {
            cfg.api_base = Some(base.into());
            cfg.model = Some(model.into());
            assert_eq!(cache_ttl_s(&cfg), ttl, "{base} {model}");
        }

        let mut cfg = Config::defaults(false);
        cfg.provider = ProviderKind::Anthropic;
        cfg.request_extra.insert(
            "cache_control".into(),
            json!({"type": "ephemeral", "ttl": "1h"}),
        );
        assert_eq!(cache_ttl_s(&cfg), 3600.0);
    }

    #[test]
    fn cache_rates_follow_the_provider_and_its_prices() {
        let near = |a: f64, b: f64| assert!((a - b).abs() < 1e-9, "{a} != {b}");
        let mut cfg = Config::defaults(true);
        cfg.provider = ProviderKind::Anthropic;
        for model in ["claude-sonnet-4-6", "no-price"] {
            cfg.model = Some(model.into());
            cfg.cache_ttl = CacheTtl::OneHour;
            near(cache_write_rate(&cfg), 2.0);
            near(cache_read_rate(&cfg), 0.1);
            cfg.cache_ttl = CacheTtl::FiveMin;
            near(cache_write_rate(&cfg), 1.25);
        }
        cfg.provider = ProviderKind::OpenaiResponses;
        cfg.cache_ttl = CacheTtl::OneHour;
        for model in ["gpt-5.4", "no-price"] {
            cfg.model = Some(model.into());
            near(cache_write_rate(&cfg), 1.0);
        }
    }

    #[test]
    fn groups_digits() {
        assert_eq!(group_digits(0), "0");
        assert_eq!(group_digits(999), "999");
        assert_eq!(group_digits(1_000), "1,000");
        assert_eq!(group_digits(1_234_567), "1,234,567");
    }
}
