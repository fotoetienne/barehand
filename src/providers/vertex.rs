//! Claude on Google Cloud (Vertex AI): the address of a request, and what differs from the
//! Anthropic API.
//!
//! See
//! https://platform.claude.com/docs/en/build-with-claude/claude-models-on-google-cloud/google-managed
//! and Google's prices at https://cloud.google.com/model-garden/partner-models/pricing (both checked
//! 2026-12-24).

use reqwest::header::{AUTHORIZATION, HeaderMap};

use crate::config::{
    Config, ConfigError, GOOGLE_ADC, PricingModifiers, ProviderKind, VertexConfig, base_model,
    matches_anthropic_prefix,
};
use crate::headers::custom_headers;

/// The location of the global endpoint, where Google can use any region.
pub const GLOBAL: &str = "global";

/// Takes the place of the `anthropic-version` header, in the body.
pub(super) const ANTHROPIC_VERSION: &str = "vertex-2023-10-16";

/// The host of the global endpoint. The others are `<region>-` in front of it, or names below
/// [`MULTI_REGION_SUFFIX`].
const GLOBAL_HOST: &str = "aiplatform.googleapis.com";
const MULTI_REGION_SUFFIX: &str = ".rep.googleapis.com";

/// The models for which Google's list of prices for the global endpoint is the same as
/// Anthropic's, cache prices included. The other endpoints cost 10% more, older models are not on
/// the list or not with every price, and the price of fast mode is set by Google.
const SAME_PRICES: &[&str] = &[
    "claude-fable-5-2",
    "claude-fable-5-1",
    "claude-fable-5",
    "claude-opus-5-6",
    "claude-opus-5-5",
    "claude-opus-5",
    "claude-opus-4-8",
    "claude-opus-4-7",
    "claude-opus-4-6",
    "claude-sonnet-5-6",
    "claude-sonnet-5-5",
    "claude-sonnet-5",
    "claude-sonnet-4-6",
    "claude-haiku-5-5",
    "claude-haiku-4-5",
];

fn invalid(message: impl Into<String>) -> ConfigError {
    ConfigError::Validation(message.into())
}

/// Whether `text` has only `allowed` characters and lowercase letters and digits, and starts and
/// ends with one of the latter.
fn is_name(text: &str, allowed: &str) -> bool {
    let plain = |c: char| c.is_ascii_lowercase() || c.is_ascii_digit();
    text.starts_with(plain)
        && text.ends_with(plain)
        && text.chars().all(|c| plain(c) || allowed.contains(c))
}

/// Checks the names in `vertex` that are set. The location becomes part of the host name that
/// gets the access token, and both become part of the path.
pub(crate) fn check_names(vertex: &VertexConfig) -> Result<(), ConfigError> {
    if !is_name(&vertex.location, "-") {
        return Err(invalid(
            "vertex.location must be \"global\", \"us\", \"eu\", or a region such as \"us-east5\"",
        ));
    }
    // An old one can belong to a domain: `example.com:project`.
    if vertex
        .project
        .as_deref()
        .is_some_and(|project| !is_name(project, "-.:"))
    {
        return Err(invalid(
            "vertex.project must be the ID of a Google Cloud project",
        ));
    }
    Ok(())
}

/// The scheme and host of the location.
pub(crate) fn api_base(vertex: &VertexConfig) -> Result<String, ConfigError> {
    check_names(vertex)?;
    let host = match vertex.location.as_str() {
        GLOBAL => GLOBAL_HOST.to_string(),
        multi_region @ ("us" | "eu") => format!("aiplatform.{multi_region}{MULTI_REGION_SUFFIX}"),
        region => format!("{region}-{GLOBAL_HOST}"),
    };
    Ok(format!("https://{host}"))
}

/// Whether `host` is one that [`api_base`] gives.
pub(crate) fn is_host(host: &str) -> bool {
    let region = host
        .strip_suffix(GLOBAL_HOST)
        .and_then(|rest| rest.strip_suffix('-'));
    let multi_region = host
        .strip_prefix("aiplatform.")
        .and_then(|rest| rest.strip_suffix(MULTI_REGION_SUFFIX));
    host == GLOBAL_HOST
        || region.is_some_and(|name| is_name(name, "-"))
        || matches!(multi_region, Some("us" | "eu"))
}

/// Checks that `cfg`, which has `auth` [`GOOGLE_ADC`], can be used with Vertex AI, and gives the
/// path of a request, up to the method.
fn model_path(cfg: &Config) -> Result<String, ConfigError> {
    if cfg.provider != ProviderKind::Anthropic {
        return Err(invalid(format!(
            "auth {GOOGLE_ADC:?} is for Claude on Vertex AI, so it needs provider \"anthropic\", \
             not {:?}",
            cfg.provider.name()
        )));
    }
    // Not shown: it can hold a password.
    if cfg.api_base.is_some() {
        return Err(invalid(format!(
            "auth {GOOGLE_ADC:?} sends requests only to Vertex AI: remove api_base (--api-base), \
             or use another auth"
        )));
    }
    check_names(&cfg.vertex)?;
    let Some(project) = &cfg.vertex.project else {
        return Err(invalid(format!(
            "auth {GOOGLE_ADC:?} needs a Google Cloud project: set \"vertex\": {{\"project\": \
             \"<ID>\"}} in config.json"
        )));
    };
    let model = cfg.request_model();
    let in_path = |c: char| c.is_ascii_alphanumeric() || "-_.@".contains(c);
    if !model.starts_with("claude-") || !model.chars().all(in_path) {
        return Err(invalid(format!(
            "{model:?} is not the ID of a Claude model on Vertex AI, such as \"claude-opus-5-6\" \
             or \"claude-haiku-4-5@20251001\""
        )));
    }
    let location = &cfg.vertex.location;
    Ok(format!(
        "/v1/projects/{project}/locations/{location}/publishers/anthropic/models/{model}"
    ))
}

/// Checks that `cfg`, which has `auth` [`GOOGLE_ADC`], can be used with Vertex AI.
pub(crate) fn check(cfg: &Config) -> Result<(), ConfigError> {
    model_path(cfg)?;
    check_headers(&custom_headers(cfg, cfg.provider)?)
}

/// Checks that the custom headers do not replace the access token.
pub(super) fn check_headers(headers: &HeaderMap) -> Result<(), ConfigError> {
    if headers.contains_key(AUTHORIZATION) {
        return Err(invalid(format!(
            "auth {GOOGLE_ADC:?} sets the Authorization header itself: remove it from the custom \
             headers"
        )));
    }
    Ok(())
}

/// The URL of a request at `base`, which is what [`api_base`] gives except in tests.
pub(super) fn request_url(cfg: &Config, base: &str, stream: bool) -> Result<String, ConfigError> {
    let path = model_path(cfg)?;
    let method = if stream {
        "streamRawPredict"
    } else {
        "rawPredict"
    };
    Ok(format!("{base}{path}:{method}"))
}

/// Whether the access token may go to `url`.
pub(super) fn takes_token(url: &str) -> bool {
    reqwest::Url::parse(url).is_ok_and(|url| {
        url.scheme() == "https" && url.port().is_none() && url.host_str().is_some_and(is_host)
    })
}

/// Whether `model` costs the same at the endpoint in `cfg` as on the Anthropic API.
pub(crate) fn has_anthropic_prices(cfg: &Config, model: &str, modifiers: PricingModifiers) -> bool {
    let model = base_model(model).to_ascii_lowercase();
    cfg.vertex.location == GLOBAL
        && modifiers == PricingModifiers::default()
        && SAME_PRICES
            .iter()
            .any(|prefix| matches_anthropic_prefix(&model, prefix))
}

#[cfg(test)]
mod tests {
    use super::*;
    use barehand_core::pricing::UsageTokens;
    use serde_json::json;

    use crate::config::{builtin_pricing, estimate_call_cost};

    fn cfg(location: &str, model: &str) -> Config {
        let mut cfg = Config::defaults(false);
        cfg.provider = ProviderKind::Anthropic;
        cfg.auth = GOOGLE_ADC.into();
        cfg.model = Some(model.into());
        cfg.vertex.project = Some("my-project".into());
        cfg.vertex.location = location.into();
        cfg
    }

    #[test]
    fn the_url_names_the_project_the_location_and_the_model() {
        for (location, model, stream, want) in [
            (
                "global",
                "claude-opus-5-6",
                true,
                "https://aiplatform.googleapis.com/v1/projects/my-project/locations/global/\
                 publishers/anthropic/models/claude-opus-5-6:streamRawPredict",
            ),
            (
                "eu",
                "claude-opus-5-6",
                false,
                "https://aiplatform.eu.rep.googleapis.com/v1/projects/my-project/locations/eu/\
                 publishers/anthropic/models/claude-opus-5-6:rawPredict",
            ),
            (
                "us-east5",
                "claude-haiku-4-5@20251001",
                true,
                "https://us-east5-aiplatform.googleapis.com/v1/projects/my-project/locations/\
                 us-east5/publishers/anthropic/models/claude-haiku-4-5@20251001:streamRawPredict",
            ),
        ] {
            let cfg = cfg(location, model);
            let base = cfg.effective_api_base();
            let url = request_url(&cfg, &base, stream).unwrap();
            assert_eq!(url, want);
            assert!(takes_token(&url), "{url}");
            // Nothing in it is changed on the way.
            assert_eq!(reqwest::Url::parse(&url).unwrap().as_str(), want);
        }
    }

    #[test]
    fn the_model_of_request_extra_goes_into_the_url() {
        let mut cfg = cfg("global", "claude-opus-5-6");
        cfg.request_extra
            .insert("model".into(), json!("claude-sonnet-5-6"));
        let url = request_url(&cfg, "", true).unwrap();
        assert!(
            url.ends_with("/models/claude-sonnet-5-6:streamRawPredict"),
            "{url}"
        );
    }

    #[test]
    fn a_name_cannot_change_the_host_or_the_path() {
        for location in [
            "",
            "evil.com/",
            "evil.com#",
            "a@evil.com",
            "us east5",
            "US",
            "us-",
            "-us",
            "..",
            "a/b",
        ] {
            let cfg = cfg(location, "claude-opus-5-6");
            assert!(cfg.validate().is_err(), "{location:?}");
            assert!(check(&cfg).is_err(), "{location:?}");
            assert_eq!(cfg.effective_api_base(), "", "{location:?}");
        }
        for project in ["", "a/b", "a b", "..", "a?b", "a#b", "%2e", "A"] {
            let mut cfg = cfg("global", "claude-opus-5-6");
            cfg.vertex.project = Some(project.into());
            assert!(cfg.validate().is_err(), "{project:?}");
            assert!(check(&cfg).is_err(), "{project:?}");
        }
        let mut old = cfg("global", "claude-opus-5-6");
        old.vertex.project = Some("example.com:my-project".into());
        assert!(old.validate().is_ok() && check(&old).is_ok());
        for model in [
            "gemini-3-pro",
            "claude-/../x",
            "claude-a:rawPredict",
            "claude-a?b",
            "claude-a b",
            "anthropic/claude-opus-5-6",
        ] {
            let error = check(&cfg("global", model)).unwrap_err().to_string();
            assert!(error.contains(model), "{error}");
        }
    }

    #[test]
    fn a_token_only_goes_to_vertex_ai_over_https() {
        for url in [
            "http://aiplatform.googleapis.com/v1",
            "https://aiplatform.googleapis.com:8443/v1",
            "https://aiplatform.googleapis.com.evil.com/v1",
            "https://aiplatform.googleapis.com@evil.com/v1",
            "https://evil-aiplatform.googleapis.com.evil.com/v1",
            "https://evilaiplatform.googleapis.com/v1",
            "https://a.b-aiplatform.googleapis.com/v1",
            "https://-aiplatform.googleapis.com/v1",
            "https://aiplatform.evil.rep.googleapis.com/v1",
            "https://storage.googleapis.com/v1",
            "https://api.anthropic.com/v1/messages",
            "http://127.0.0.1:1234/v1",
            "",
        ] {
            assert!(!takes_token(url), "{url}");
        }
    }

    #[test]
    fn what_vertex_ai_cannot_do_is_an_error_that_says_what_to_change() {
        let good = cfg("global", "claude-opus-5-6");
        check(&good).unwrap();
        let error = |change: &dyn Fn(&mut Config)| {
            let mut cfg = good.clone();
            change(&mut cfg);
            check(&cfg).unwrap_err().to_string()
        };
        let text = error(&|c| c.vertex.project = None);
        assert!(text.contains("\"vertex\": {\"project\""), "{text}");
        let text = error(&|c| c.provider = ProviderKind::OpenaiChat);
        assert!(text.contains("needs provider \"anthropic\""), "{text}");
        let text = error(&|c| c.api_base = Some("https://user:PASSWORD@gateway".into()));
        assert!(text.contains("remove api_base"), "{text}");
        assert!(!text.contains("PASSWORD"), "{text}");
        let text = error(&|c| {
            let headers = &mut c.extra_headers;
            headers.insert("authorization".into(), "Bearer KEY".into());
        });
        assert!(text.contains("remove it from the custom headers"), "{text}");
        assert!(!text.contains("KEY"), "{text}");
    }

    #[test]
    fn a_misspelled_auth_does_not_go_to_the_anthropic_api() {
        let error = Config::from_json_overlay(r#"{"auth": "google-adc"}"#, false).unwrap_err();
        assert!(error.to_string().contains("\"google_adc\""), "{error}");
        assert!(!error.to_string().contains("google-adc"), "{error}");
    }

    #[test]
    fn a_wrong_name_of_a_vertex_setting_is_an_error() {
        let parse = |raw: &str| Config::from_json_overlay(raw, false);
        let cfg = parse(r#"{"vertex": {"project": "p"}}"#).unwrap();
        assert_eq!(cfg.vertex.location, "global");
        let error = parse(r#"{"vertex": {"region": "us"}}"#).unwrap_err();
        assert!(error.to_string().contains("region"), "{error}");
    }

    #[test]
    fn the_cost_is_only_known_where_the_prices_are_those_of_anthropic() {
        let usage = UsageTokens {
            input_tokens: 1_000_000,
            ..UsageTokens::default()
        };
        let cost = |cfg: &Config| estimate_call_cost(cfg, cfg.request_model(), &usage);
        for model in SAME_PRICES {
            let price = builtin_pricing(model).expect(model).input;
            assert!(price > 0.0);
            assert!(cost(&cfg("global", model)).is_some(), "{model}");
            for location in ["us", "eu", "us-east5"] {
                assert_eq!(cost(&cfg(location, model)), None, "{model} in {location}");
            }
        }
        assert_eq!(cost(&cfg("global", "claude-opus-5-6")), Some(4.0));
        // As the API names the model in a response.
        let dated = cfg("global", "claude-haiku-4-5-20251001");
        assert_eq!(cost(&dated), Some(1.0));
        assert_eq!(cost(&cfg("global", "claude-opus-4-1")), None);
        assert_eq!(cost(&cfg("global", "claude-mythos-5-2")), None);

        let mut fast = cfg("global", "claude-opus-5-5");
        fast.request_extra.insert("speed".into(), json!("fast"));
        assert_eq!(cost(&fast), None);
        // The user's prices always count.
        fast.pricing_per_token.insert(
            "*".into(),
            serde_json::from_value(json!({"input": 1e-6, "cached_input": 0.0, "output": 0.0}))
                .unwrap(),
        );
        assert_eq!(cost(&fast), Some(1.0));
    }

    #[test]
    fn a_cache_is_that_of_a_project_a_location_and_a_model() {
        let one = cfg("global", "claude-opus-5-6");
        let mut project = one.clone();
        project.vertex.project = Some("other".into());
        let all = [
            one.cache_backend(),
            project.cache_backend(),
            cfg("us", "claude-opus-5-6").cache_backend(),
            cfg("global", "claude-opus-5-5").cache_backend(),
        ];
        for (n, backend) in all.iter().enumerate() {
            assert!(!all[..n].contains(backend), "{n}");
        }
    }
}
