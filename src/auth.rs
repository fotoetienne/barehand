//! API key resolution and atomic 0600 `$BAREHAND_HOME/auth.json` storage.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::config::{Config, GOOGLE_ADC};

#[derive(Debug, Error)]
pub enum AuthError {
    #[error("I/O error accessing auth store: {0}")]
    Io(#[from] std::io::Error),
    // Not the message, which may quote a key.
    #[error("invalid JSON in auth store (line {}, column {})", .0.line(), .0.column())]
    Json(#[from] serde_json::Error),
    #[error("missing API key (set {env_var} or run `barehand login {service}`)")]
    MissingKey { env_var: String, service: String },
    /// The Google credentials for `auth` [`GOOGLE_ADC`] are missing, or they cannot
    /// be used. Has nothing from them.
    #[error("{0}")]
    Google(String),
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AuthFile {
    #[serde(default)]
    pub keys: BTreeMap<String, String>,
    /// The values of variables in the settings of MCP servers. Not in `keys`, so that none of them
    /// is taken for the key of a provider, or replaces one.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub mcp: BTreeMap<String, String>,
}

pub fn auth_file_path(barehand_home: &Path) -> PathBuf {
    barehand_home.join("auth.json")
}

/// What is in `auth.json`: nothing if there is no such file.
fn load(barehand_home: &Path) -> Result<AuthFile, AuthError> {
    match std::fs::read_to_string(auth_file_path(barehand_home)) {
        Ok(raw) => Ok(serde_json::from_str(&raw)?),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(AuthFile::default()),
        Err(e) => Err(AuthError::Io(e)),
    }
}

/// The value that [`save_mcp_secret`] saved for the variable `name`, unless it is blank.
#[cfg(feature = "cli")]
pub(crate) fn mcp_secret(barehand_home: &Path, name: &str) -> Result<Option<String>, AuthError> {
    let value = load(barehand_home)?.mcp.remove(name);
    Ok(value.filter(|v| !v.trim().is_empty()))
}

/// Saves the value of the variable `name` in the settings of MCP servers.
#[cfg(feature = "cli")]
pub fn save_mcp_secret(
    barehand_home: &Path,
    name: &str,
    value: &str,
) -> Result<PathBuf, AuthError> {
    update(barehand_home, |auth| {
        auth.mcp.insert(name.to_string(), value.to_string());
    })
}

/// Saves the API key of `service`, or of the variable with that name.
pub fn save_api_key(barehand_home: &Path, service: &str, key: &str) -> Result<PathBuf, AuthError> {
    update(barehand_home, |auth| {
        auth.keys.insert(service.to_string(), key.to_string());
    })
}

/// Atomically writes `$BAREHAND_HOME/auth.json` creating the temporary file with
/// mode `0600` on Unix before writing any secret bytes.
fn update(barehand_home: &Path, change: impl FnOnce(&mut AuthFile)) -> Result<PathBuf, AuthError> {
    std::fs::create_dir_all(barehand_home)?;
    // Two processes that save at once must not drop each other's secret. The lock is on another
    // file, since this one is replaced.
    let mut lock = std::fs::OpenOptions::new();
    lock.create(true).truncate(false).write(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut lock, 0o600);
    let lock = lock.open(barehand_home.join("auth.lock"))?;
    lock.lock()?;
    let target = auth_file_path(barehand_home);
    // A corrupt store is an error, not an empty one: replacing it would silently
    // drop every other saved key.
    let mut auth = load(barehand_home)?;
    change(&mut auth);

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

/// The host that Google access tokens come from. An error about a connection to it names it.
pub const GOOGLE_TOKEN_HOST: &str = crate::google_auth::TOKEN_HOST;

/// Checks that there are Google credentials that `auth` [`GOOGLE_ADC`] can use. Sends nothing.
pub fn check_google_credentials() -> Result<(), AuthError> {
    crate::google_auth::check().map_err(AuthError::Google)
}

/// Resolves the active API key for `cfg`: returns `Ok(None)` when `cfg.auth` is `none` or
/// [`GOOGLE_ADC`], checks `cfg.effective_api_key_env()` first, then `$BAREHAND_HOME/auth.json`.
///
/// The key stored for the provider's own service stands in for a missing one, except when
/// `api_key_env` names another key and `api_base` another host: that host must not get it.
pub fn resolve_api_key(cfg: &Config, barehand_home: &Path) -> Result<Option<String>, AuthError> {
    if cfg.auth == "none" || cfg.auth == GOOGLE_ADC {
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
    let auth = load(barehand_home)?;
    let stored = auth.keys.get(env_var);
    let stored = stored.or_else(|| auth.keys.get(service).filter(|_| !foreign));
    if let Some(val) = stored
        && !val.trim().is_empty()
    {
        return Ok(Some(val.clone()));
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
    fn keys_that_are_saved_at_once_are_all_kept() {
        let home = tempfile::tempdir().unwrap();
        let names: Vec<String> = (0..64).map(|n| format!("service-{n}")).collect();
        let path = home.path();
        std::thread::scope(|scope| {
            for names in names.chunks(8) {
                scope.spawn(move || {
                    for name in names {
                        save_api_key(path, name, "KEY").unwrap();
                    }
                });
            }
        });
        let saved = load(home.path()).unwrap().keys;
        assert_eq!(saved.len(), names.len(), "{saved:?}");
        #[cfg(unix)]
        for file in std::fs::read_dir(home.path()).unwrap() {
            use std::os::unix::fs::PermissionsExt as _;
            let mode = file.unwrap().metadata().unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o600);
        }
    }

    #[cfg(feature = "cli")]
    #[test]
    fn a_value_for_an_mcp_server_is_no_key_of_a_provider() {
        let home = tempfile::tempdir().unwrap();
        let var = "BH_AUTH_TEST_UNSET";
        save_mcp_secret(home.path(), "openai", "VALUE-1").unwrap();
        save_mcp_secret(home.path(), var, "VALUE-2").unwrap();
        let cfg = cfg(ProviderKind::OpenaiResponses, var, None);
        resolve_api_key(&cfg, home.path()).unwrap_err();
        save_api_key(home.path(), "openai", "KEY-O").unwrap();
        let key = resolve_api_key(&cfg, home.path()).unwrap();
        assert_eq!(key.as_deref(), Some("KEY-O"));
        let value = |name: &str| mcp_secret(home.path(), name).unwrap();
        assert_eq!(value("openai").as_deref(), Some("VALUE-1"));
        assert_eq!(value(var).as_deref(), Some("VALUE-2"));
        assert_eq!(value("anthropic"), None);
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
