//! User-supplied HTTP headers for provider requests: parsing, validation, and precedence.
//!
//! Values may be credentials, so no error here ever includes one.

use std::collections::BTreeMap;
use std::fmt;
use std::ops::{Deref, DerefMut};

use reqwest::header::{CONTENT_LENGTH, HeaderMap, HeaderName, HeaderValue, TRANSFER_ENCODING};

use serde::{Deserialize, Serialize};

use crate::config::{Config, ConfigError, ProviderKind};

/// Newline-separated `Name: Value` pairs, as read by Claude Code and the Anthropic SDK.
pub const ANTHROPIC_CUSTOM_HEADERS_ENV: &str = "ANTHROPIC_CUSTOM_HEADERS";

/// Header names and values from the configuration. `Debug` shows only the names.
#[derive(Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ExtraHeaders(pub BTreeMap<String, String>);

impl fmt::Debug for ExtraHeaders {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_map()
            .entries(self.0.keys().map(|name| (name, "<redacted>")))
            .finish()
    }
}

impl Deref for ExtraHeaders {
    type Target = BTreeMap<String, String>;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for ExtraHeaders {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

/// Splits `Name: Value` at the first colon, trims both sides, and checks the name.
pub fn parse_header(raw: &str) -> Result<(String, String), ConfigError> {
    // The input is not echoed: with a missing or misplaced colon, part of the value may sit
    // where the name belongs.
    raw.split_once(':')
        .map(|(name, value)| (name.trim().to_string(), value.trim().to_string()))
        .filter(|(name, _)| HeaderName::from_bytes(name.as_bytes()).is_ok())
        .ok_or_else(|| {
            ConfigError::Validation(
                "header must be \"Name: Value\" with a valid HTTP header name".to_string(),
            )
        })
}

/// Sets `name` in `headers`, replacing any entry whose name differs only in case.
pub fn set_header(headers: &mut BTreeMap<String, String>, name: String, value: String) {
    headers.retain(|k, _| !k.eq_ignore_ascii_case(&name));
    headers.insert(name, value);
}

/// Validates `headers` and converts them, with every value marked sensitive.
pub fn to_header_map(headers: &BTreeMap<String, String>) -> Result<HeaderMap, ConfigError> {
    let mut map = HeaderMap::with_capacity(headers.len());
    for (raw_name, raw_value) in headers {
        let name = HeaderName::from_bytes(raw_name.as_bytes()).map_err(|_| {
            // Not echoed: `{"Authorization: Bearer ...": ""}` puts the value in the name.
            ConfigError::Validation(
                "extra_headers has an invalid HTTP header name (no spaces or colons)".to_string(),
            )
        })?;
        if name == CONTENT_LENGTH || name == TRANSFER_ENCODING {
            return Err(ConfigError::Validation(format!(
                "HTTP header {name} is computed from the request body and cannot be set"
            )));
        }
        let mut value = HeaderValue::from_str(raw_value).map_err(|_| {
            ConfigError::Validation(format!(
                "invalid value for HTTP header {name}: only visible ASCII, spaces, and tabs are allowed"
            ))
        })?;
        value.set_sensitive(true);
        if map.insert(&name, value).is_some() {
            return Err(ConfigError::Validation(format!(
                "HTTP header {name} is set twice with different capitalization"
            )));
        }
    }
    Ok(map)
}

/// The custom headers for a request to `provider`: `ANTHROPIC_CUSTOM_HEADERS` (Anthropic
/// only), overridden by `cfg.extra_headers`.
pub fn custom_headers(cfg: &Config, provider: ProviderKind) -> Result<HeaderMap, ConfigError> {
    let env = match provider {
        ProviderKind::Anthropic => match std::env::var(ANTHROPIC_CUSTOM_HEADERS_ENV) {
            Ok(raw) => Some(raw),
            Err(std::env::VarError::NotPresent) => None,
            Err(std::env::VarError::NotUnicode(_)) => {
                return Err(ConfigError::Validation(format!(
                    "{ANTHROPIC_CUSTOM_HEADERS_ENV} is not valid UTF-8"
                )));
            }
        },
        ProviderKind::OpenaiResponses | ProviderKind::OpenaiChat => None,
    };
    merge_env_headers(env.as_deref(), &cfg.extra_headers)
}

/// Parses `env` (one `Name: Value` per line, blank lines ignored, last duplicate wins) and
/// overlays `extra` on top, matching names case-insensitively.
fn merge_env_headers(
    env: Option<&str>,
    extra: &BTreeMap<String, String>,
) -> Result<HeaderMap, ConfigError> {
    let mut from_env = BTreeMap::new();
    for (i, line) in env.unwrap_or_default().lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let (name, value) = parse_header(line).map_err(|_| {
            ConfigError::Validation(format!(
                "{ANTHROPIC_CUSTOM_HEADERS_ENV} line {} must be \"Name: Value\" with a valid HTTP header name",
                i + 1
            ))
        })?;
        set_header(&mut from_env, name, value);
    }
    // Name the variable, so a stale export is not mistaken for a `config.json` problem.
    let mut map = to_header_map(&from_env).map_err(|e| match e {
        ConfigError::Validation(msg) => {
            ConfigError::Validation(format!("{ANTHROPIC_CUSTOM_HEADERS_ENV}: {msg}"))
        }
        other => other,
    })?;
    // `HeaderMap::extend` replaces entries with the same name.
    map.extend(to_header_map(extra)?);
    Ok(map)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn headers(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect()
    }

    #[test]
    fn parse_header_splits_at_the_first_colon_and_trims() {
        assert_eq!(
            parse_header(" X-Url :  https://a:1/b ").unwrap(),
            ("X-Url".to_string(), "https://a:1/b".to_string())
        );
        assert_eq!(
            parse_header("X-Empty:").unwrap(),
            ("X-Empty".to_string(), String::new())
        );
        for raw in ["s3cret", "Authorization Basic s3cret:pw", ": s3cret"] {
            let err = parse_header(raw).unwrap_err().to_string();
            assert!(!err.contains("s3cret"), "{err}");
        }
    }

    #[test]
    fn set_header_replaces_other_capitalizations() {
        let mut h = headers(&[("X-Project", "a"), ("x-other", "b")]);
        set_header(&mut h, "x-project".into(), "c".into());
        assert_eq!(h, headers(&[("x-project", "c"), ("x-other", "b")]));
    }

    #[test]
    fn invalid_headers_are_rejected_without_echoing_values() {
        for (name, value) in [
            ("", "s3cret"),
            ("bad name", "s3cret"),
            ("Authorization: Bearer s3cret", ""),
            ("x-a", "s3cret\r\nx-b: 1"),
            ("x-a", "s3cret\u{e9}"),
            ("Content-Length", "s3cret"),
            ("transfer-encoding", "s3cret"),
        ] {
            let err = to_header_map(&headers(&[(name, value)]))
                .unwrap_err()
                .to_string();
            assert!(!err.contains("s3cret"), "{name:?}: {err}");
        }
        assert!(to_header_map(&headers(&[("X-A", "1"), ("x-a", "2")])).is_err());
    }

    #[test]
    fn values_are_hidden_from_debug_output() {
        let map = to_header_map(&headers(&[("x-a", "s3cret")])).unwrap();
        assert!(!format!("{map:?}").contains("s3cret"));

        let mut cfg = Config::defaults(false);
        cfg.extra_headers.insert("x-a".into(), "s3cret".into());
        let debug = format!("{cfg:?}");
        assert!(debug.contains("x-a"), "{debug}");
        assert!(!debug.contains("s3cret"), "{debug}");
    }

    #[test]
    fn env_headers_sit_below_explicit_ones() {
        let map = merge_env_headers(
            Some("X-Project: env\r\n\n  x-env-only: a:b \nx-dup: 1\nX-Dup: 2\n"),
            &headers(&[("x-project", "config")]),
        )
        .unwrap();
        assert_eq!(map.len(), 3);
        assert_eq!(map["x-project"], "config");
        assert_eq!(map["x-env-only"], "a:b");
        assert_eq!(map["x-dup"], "2");
    }

    #[test]
    fn malformed_env_lines_are_reported_by_number() {
        let err = merge_env_headers(Some("x-a: 1\ns3cret"), &BTreeMap::new())
            .unwrap_err()
            .to_string();
        assert!(err.contains("ANTHROPIC_CUSTOM_HEADERS line 2"), "{err}");
        assert!(!err.contains("s3cret"), "{err}");
        assert!(merge_env_headers(Some("bad name: 1"), &BTreeMap::new()).is_err());
    }

    #[test]
    fn rejected_env_headers_name_the_variable() {
        for raw in ["x-a: s3cret\u{e9}", "Content-Length: s3cret"] {
            let err = merge_env_headers(Some(raw), &BTreeMap::new())
                .unwrap_err()
                .to_string();
            assert!(err.contains(ANTHROPIC_CUSTOM_HEADERS_ENV), "{err}");
            assert!(!err.contains("s3cret"), "{err}");
        }
        // A bad config header is not blamed on the variable.
        let err = merge_env_headers(Some("x-a: 1"), &headers(&[("x-b", "\n")]))
            .unwrap_err()
            .to_string();
        assert!(!err.contains(ANTHROPIC_CUSTOM_HEADERS_ENV), "{err}");
    }
}
