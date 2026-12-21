//! Property tests for the prompt-cache clock, and the TTL each provider's calls leave.

use barehand::config::{CacheTtl, CachedRequest, Config, Meta, ProviderKind};
use barehand::meter;
use barehand::providers::Usage;
use barehand_core::cache_state::{CacheClock, CacheState, cache_state};
use proptest::prelude::*;
use serde_json::json;

proptest! {
    // Whole seconds, so that `last + ttl` is exact and the boundary can be hit.
    #[test]
    fn warm_becomes_cold_exactly_at_expiry(last in 1u32.., ttl in 1u64..=86_400, back in 1u64..=86_400) {
        let last = f64::from(last);
        let expiry = last + ttl as f64;
        prop_assert_eq!(cache_state(expiry, last, ttl), CacheState::Cold { secs_since: 0.0 });
        let before = expiry - (back.min(ttl) as f64);
        let is_warm = matches!(cache_state(before, last, ttl), CacheState::Warm { secs_left } if secs_left > 0.0);
        prop_assert!(is_warm);
        prop_assert!(matches!(cache_state(expiry.next_down(), last, ttl), CacheState::Warm { .. }), "just before expiry");
    }

    #[test]
    fn secs_left_never_increases(
        last in 1.0f64..4e9, ttl in 0u64..=86_400, a in -1e5f64..2e5, b in -1e5f64..2e5,
    ) {
        let (early, late) = (last + a.min(b), last + a.max(b));
        // Cold and past expiry count as nothing left.
        let left = |now| match cache_state(now, last, ttl) {
            CacheState::Warm { secs_left } => secs_left,
            _ => 0.0,
        };
        prop_assert!(left(late) <= left(early));
        prop_assert!(left(early) <= ttl as f64);
    }

    #[test]
    fn a_version_mismatch_is_always_cold(
        now in any::<f64>(), last in any::<f64>(), ttl in any::<u64>(), documented in any::<bool>(),
        same_request in any::<Option<bool>>(),
    ) {
        let clock = CacheClock {
            last_call_ts: last, ttl_s: ttl, ttl_documented: documented, same_version: false, same_request,
        };
        let is_cold = matches!(clock.state(now), CacheState::Cold { secs_since } if secs_since >= 0.0);
        prop_assert!(is_cold);
    }
}

const PROMPT: &str = "You are a test.";

fn after_call(cfg: &Config, usage: &Usage) -> Meta {
    let mut meta = Meta::new("id".into(), "key".into(), 0.0, None);
    meter::account(&mut meta, cfg, "m", usage, 1.0, 0.0, 1_000.0);
    meta.last_request = Some(CachedRequest::new(cfg, PROMPT));
    meta
}

fn config(provider: ProviderKind) -> Config {
    let mut cfg = Config::defaults(false);
    cfg.provider = provider;
    cfg
}

#[test]
fn anthropic_calls_record_the_ttl_they_wrote() {
    // Claude on OpenRouter gets the same cache markers.
    let mut openrouter = config(ProviderKind::OpenaiChat);
    openrouter.api_base = Some("https://openrouter.ai/api/v1".into());
    openrouter.model = Some("anthropic/claude-sonnet-5.5".into());
    for base in [config(ProviderKind::Anthropic), openrouter] {
        records_the_ttl_it_wrote(&base);
    }
}

fn records_the_ttl_it_wrote(base: &Config) {
    let wrote = |write_5m, write_1h| Usage {
        cache_write_5m_tokens: write_5m,
        cache_write_1h_tokens: write_1h,
        ..Usage::default()
    };
    for (configured, usage, ttl) in [
        (CacheTtl::FiveMin, wrote(10, 0), 300),
        (CacheTtl::OneHour, wrote(0, 10), 3_600),
        // What was written wins over the configuration.
        (CacheTtl::OneHour, wrote(10, 0), 300),
        (CacheTtl::FiveMin, wrote(0, 10), 3_600),
        // The end of the conversation is in the 5m part: 1h breakpoints come first.
        (CacheTtl::OneHour, wrote(10, 10), 300),
        // Nothing written: the configured TTL.
        (CacheTtl::FiveMin, wrote(0, 0), 300),
        (CacheTtl::OneHour, wrote(0, 0), 3_600),
    ] {
        let mut cfg = base.clone();
        cfg.cache_ttl = configured;
        let meta = after_call(&cfg, &usage);
        assert_eq!(meta.last_cache_ttl_s, Some(ttl), "{configured:?} {usage:?}");
        let expiry = 1_000.0 + ttl as f64;
        assert_eq!(
            meta.cache_state(&cfg, PROMPT, expiry - 1.0),
            CacheState::Warm { secs_left: 1.0 }
        );
        assert_eq!(
            meta.cache_state(&cfg, PROMPT, expiry),
            CacheState::Cold { secs_since: 0.0 }
        );
    }
}

#[test]
fn openai_calls_expire_only_with_24h_retention() {
    for provider in [ProviderKind::OpenaiResponses, ProviderKind::OpenaiChat] {
        let mut cfg = config(provider);
        // An Anthropic setting, which these requests do not send.
        cfg.cache_ttl = CacheTtl::OneHour;
        let written = Usage {
            cache_write_tokens: 10,
            cache_write_1h_tokens: 10,
            ..Usage::default()
        };
        for retention in [None, Some("in_memory")] {
            cfg.prompt_cache_retention = retention.map(str::to_string);
            let meta = after_call(&cfg, &written);
            assert_eq!(meta.last_cache_ttl_s, Some(300));
            assert_eq!(
                meta.cache_state(&cfg, PROMPT, 1_299.0),
                CacheState::Warm { secs_left: 1.0 }
            );
            assert_eq!(meta.cache_state(&cfg, PROMPT, 1_300.0), CacheState::Unknown);
        }

        let mut by_extra = cfg.clone();
        by_extra
            .request_extra
            .insert("prompt_cache_retention".into(), json!("24h"));
        cfg.prompt_cache_retention = Some("24h".into());
        for cfg in [cfg, by_extra] {
            let meta = after_call(&cfg, &Usage::default());
            assert_eq!(meta.last_cache_ttl_s, Some(86_400));
            assert_eq!(
                meta.cache_state(&cfg, PROMPT, 87_400.0),
                CacheState::Cold { secs_since: 0.0 }
            );
        }
    }
}

#[test]
fn another_version_is_cold_until_this_one_makes_a_call() {
    let cfg = config(ProviderKind::Anthropic);
    let mut meta = after_call(&cfg, &Usage::default());
    meta.version = "0.0.0-other".into();
    assert_eq!(
        meta.cache_state(&cfg, PROMPT, 1_001.0),
        CacheState::Cold { secs_since: 0.0 }
    );
    meter::account(&mut meta, &cfg, "m", &Usage::default(), 1.0, 0.0, 1_002.0);
    assert_eq!(
        meta.cache_state(&cfg, PROMPT, 1_003.0),
        CacheState::Warm { secs_left: 299.0 }
    );
}

#[test]
fn meta_without_the_ttl_opens_and_uses_the_configured_one() {
    let mut cfg = config(ProviderKind::Anthropic);
    cfg.cache_ttl = CacheTtl::OneHour;
    let mut old = serde_json::to_value(after_call(&cfg, &Usage::default())).unwrap();
    old.as_object_mut().unwrap().remove("last_cache_ttl_s");
    let meta: Meta = serde_json::from_value(old).unwrap();
    assert_eq!(meta.last_cache_ttl_s, None);
    assert_eq!(
        meta.cache_state(&cfg, PROMPT, 4_599.0),
        CacheState::Warm { secs_left: 1.0 }
    );
}

#[test]
fn another_model_provider_or_prompt_is_cold_until_it_is_switched_back() {
    let cfg = config(ProviderKind::Anthropic);
    let meta = after_call(&cfg, &Usage::default());
    let warm = CacheState::Warm { secs_left: 299.0 };
    let cold = CacheState::Cold { secs_since: 0.0 };
    assert_eq!(meta.cache_state(&cfg, PROMPT, 1_001.0), warm);
    // Naming the default model changes nothing.
    let mut named = cfg.clone();
    named.model = Some(cfg.request_model().to_string());
    assert_eq!(meta.cache_state(&named, PROMPT, 1_001.0), warm);

    let mut model = cfg.clone();
    model.model = Some("another-model".into());
    let mut by_extra = cfg.clone();
    by_extra
        .request_extra
        .insert("model".into(), json!("another-model"));
    // The same model name, so that only the provider differs.
    let mut provider = named.clone();
    provider.provider = ProviderKind::OpenaiChat;
    for other in [model, by_extra, provider] {
        assert_eq!(meta.cache_state(&other, PROMPT, 1_001.0), cold);
    }
    assert_eq!(meta.cache_state(&cfg, "Another prompt.", 1_001.0), cold);
}

#[test]
fn meta_without_the_last_request_is_unknown_at_any_time() {
    let cfg = config(ProviderKind::Anthropic);
    let mut old = serde_json::to_value(after_call(&cfg, &Usage::default())).unwrap();
    old.as_object_mut().unwrap().remove("last_request");
    let meta: Meta = serde_json::from_value(old).unwrap();
    let mut other = cfg.clone();
    other.model = Some("another-model".into());
    for cfg in [cfg, other] {
        for now in [1_001.0, 9_000.0] {
            assert_eq!(meta.cache_state(&cfg, PROMPT, now), CacheState::Unknown);
        }
    }
}
