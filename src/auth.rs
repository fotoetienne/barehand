//! API key resolution and atomic 0600 `$BAREHAND_HOME/auth.json` storage.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::config::Config;

#[derive(Debug, Error)]
pub enum AuthError {
    #[error("I/O error accessing auth store: {0}")]
    Io(#[from] std::io::Error),
    // Not the message, which may quote a key.
    #[error("invalid JSON in auth store (line {}, column {})", .0.line(), .0.column())]
    Json(#[from] serde_json::Error),
    #[error("missing API key (set {env_var} or run `barehand login {service}`)")]
    MissingKey { env_var: String, service: String },
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AuthFile {
    #[serde(default)]
    pub keys: BTreeMap<String, String>,
}

pub fn auth_file_path(barehand_home: &Path) -> PathBuf {
    barehand_home.join("auth.json")
}

/// The value saved under `name` by [`save_api_key`], unless it is blank.
#[cfg(feature = "cli")]
pub(crate) fn stored_value(barehand_home: &Path, name: &str) -> Result<Option<String>, AuthError> {
    let raw = match std::fs::read_to_string(auth_file_path(barehand_home)) {
        Ok(raw) => raw,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(AuthError::Io(e)),
    };
    let mut auth: AuthFile = serde_json::from_str(&raw)?;
    Ok(auth.keys.remove(name).filter(|v| !v.trim().is_empty()))
}

/// Atomically writes `$BAREHAND_HOME/auth.json` creating the temporary file with
/// mode `0600` on Unix before writing any secret bytes.
pub fn save_api_key(barehand_home: &Path, service: &str, key: &str) -> Result<PathBuf, AuthError> {
    std::fs::create_dir_all(barehand_home)?;
    let target = auth_file_path(barehand_home);
    let mut auth = if target.exists() {
        let raw = std::fs::read_to_string(&target)?;
        // A corrupt store is an error, not an empty one: replacing it would silently
        // drop every other saved key.
        serde_json::from_str::<AuthFile>(&raw)?
    } else {
        AuthFile::default()
    };
    auth.keys.insert(service.to_string(), key.to_string());

    let mut payload = serde_json::to_vec_pretty(&auth)?;
    payload.push(b'\n');

    let mut builder = tempfile::Builder::new();
    builder.prefix(".auth.json.").suffix(".tmp");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        builder.permissions(std::fs::Permissions::from_mode(0o600));
    }
    let mut tmp = builder.tempfile_in(barehand_home)?;
    tmp.write_all(&payload)?;
    tmp.as_file().sync_all()?;
    tmp.persist(&target).map_err(|e| e.error)?;
    Ok(target)
}

/// Resolves the active API key for `cfg`: returns `Ok(None)` when `cfg.auth == "none"`,
/// checks `cfg.effective_api_key_env()` first, then `$BAREHAND_HOME/auth.json`.
///
/// The key stored for the provider's own service stands in for a missing one, except when
/// `api_key_env` names another key and `api_base` another host: that host must not get it.
pub fn resolve_api_key(cfg: &Config, barehand_home: &Path) -> Result<Option<String>, AuthError> {
    if cfg.auth == "none" {
        return Ok(None);
    }
    let env_var = cfg.effective_api_key_env();
    let foreign = env_var != cfg.provider.default_api_key_env()
        && cfg.effective_api_base().trim_end_matches('/') != cfg.provider.default_api_base();
    let service = if foreign {
        env_var
    } else {
        provider_service_name(cfg)
    };
    if let Ok(val) = std::env::var(env_var)
        && !val.trim().is_empty()
    {
        return Ok(Some(val));
    }
    let target = auth_file_path(barehand_home);
    if target.exists() {
        let raw = std::fs::read_to_string(&target)?;
        let auth: AuthFile = serde_json::from_str(&raw)?;
        let stored = auth.keys.get(env_var);
        let stored = stored.or_else(|| auth.keys.get(service).filter(|_| !foreign));
        if let Some(val) = stored
            && !val.trim().is_empty()
        {
            return Ok(Some(val.clone()));
        }
    }
    Err(AuthError::MissingKey {
        env_var: env_var.to_string(),
        service: service.to_string(),
    })
}

fn provider_service_name(cfg: &Config) -> &'static str {
    match cfg.provider {
        crate::config::ProviderKind::OpenaiResponses | crate::config::ProviderKind::OpenaiChat => {
            "openai"
        }
        crate::config::ProviderKind::Anthropic => "anthropic",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ProviderKind;

    /// A configuration for `provider` with the key variable `var`, which no test sets, and
    /// `base`.
    fn cfg(provider: ProviderKind, var: &str, base: Option<&str>) -> Config {
        Config {
            provider,
            auth: "api_key".into(),
            api_key_env: Some(var.into()),
            api_base: base.map(str::to_string),
            ..Config::default()
        }
    }

    #[test]
    fn the_stored_key_of_a_provider_stays_at_its_host() {
        let home = tempfile::tempdir().unwrap();
        save_api_key(home.path(), "anthropic", "KEY-A").unwrap();
        let gateway = Some("https://gateway.example.com");
        let resolve = |cfg: Config| resolve_api_key(&cfg, home.path());
        let var = "BH_AUTH_TEST_UNSET";
        // A custom variable at the usual address, and the usual variable at another one.
        let usual = resolve(cfg(ProviderKind::Anthropic, var, None)).unwrap();
        assert_eq!(usual.as_deref(), Some("KEY-A"));
        let other = cfg(ProviderKind::Anthropic, "ANTHROPIC_API_KEY", gateway);
        if std::env::var("ANTHROPIC_API_KEY").is_err() {
            assert_eq!(resolve(other).unwrap().as_deref(), Some("KEY-A"));
        }
        // Both custom: the gateway gets the key stored under its variable, or none.
        let error = resolve(cfg(ProviderKind::Anthropic, var, gateway)).unwrap_err();
        assert!(error.to_string().contains(var), "{error}");
        save_api_key(home.path(), var, "KEY-G").unwrap();
        let both = resolve(cfg(ProviderKind::Anthropic, var, gateway)).unwrap();
        assert_eq!(both.as_deref(), Some("KEY-G"));
    }
}
