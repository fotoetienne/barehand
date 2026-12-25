//! Subprocess environment filtering (`shell_environment_policy`).

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::path::Path;

use glob_match::glob_match;

use crate::config::ShellEnvironmentPolicy;

/// What a program needs to run at all. None of these holds a credential.
pub(crate) const CORE_ENV_KEYS: &[&str] = &[
    "PATH", "HOME", "USER", "LOGNAME", "SHELL", "TERM", "LANG", "LC_ALL", "LC_CTYPE", "TMPDIR",
    "TZ",
];

/// The commands get this with the core variables, so that `barehand` finds the same settings there.
/// MCP servers do not.
const HOME_KEY: &str = "BAREHAND_HOME";

const DEFAULT_SECRET_PATTERNS: &[&str] = &["*KEY*", "*SECRET*", "*TOKEN*", "*CUSTOM_HEADERS*"];

/// Filters `base_env` (preserving non-UTF-8 `OsString` keys/values without panicking)
/// according to `policy` and always sets `BAREHAND_SESSION` to `session_dir` afterward.
pub fn filter_env_os<I>(
    base_env: I,
    policy: Option<&ShellEnvironmentPolicy>,
    session_dir: &Path,
) -> BTreeMap<OsString, OsString>
where
    I: IntoIterator<Item = (OsString, OsString)>,
{
    let mut env: BTreeMap<OsString, OsString> = match policy {
        None => base_env.into_iter().collect(),
        Some(pol) => {
            let inherit_mode = pol.inherit.as_deref().unwrap_or("all");
            let mut filtered: BTreeMap<OsString, OsString> = match inherit_mode {
                "none" => BTreeMap::new(),
                "core" => base_env
                    .into_iter()
                    .filter(|(k, _)| {
                        k.to_str()
                            .is_some_and(|s| CORE_ENV_KEYS.contains(&s) || s == HOME_KEY)
                    })
                    .collect(),
                _ => base_env.into_iter().collect(),
            };

            if !pol.ignore_default_excludes {
                filtered.retain(|k, _| {
                    let upper = k.to_string_lossy().to_ascii_uppercase();
                    !DEFAULT_SECRET_PATTERNS
                        .iter()
                        .any(|pat| glob_match(pat, &upper))
                });
            }

            if !pol.exclude.is_empty() {
                filtered.retain(|k, _| {
                    let lossy = k.to_string_lossy();
                    let upper = lossy.to_ascii_uppercase();
                    !pol.exclude.iter().any(|pat| {
                        glob_match(pat, &lossy) || glob_match(&pat.to_ascii_uppercase(), &upper)
                    })
                });
            }

            if !pol.include_only.is_empty() {
                filtered.retain(|k, _| {
                    let lossy = k.to_string_lossy();
                    let upper = lossy.to_ascii_uppercase();
                    pol.include_only.iter().any(|pat| {
                        glob_match(pat, &lossy) || glob_match(&pat.to_ascii_uppercase(), &upper)
                    })
                });
            }

            for (k, v) in &pol.set {
                filtered.insert(OsString::from(k), OsString::from(v));
            }

            filtered
        }
    };

    env.insert(
        OsString::from("BAREHAND_SESSION"),
        session_dir.as_os_str().to_os_string(),
    );
    env
}

/// Filters UTF-8 `base_env` according to `policy` and always sets `BAREHAND_SESSION`
/// to `session_dir` afterward.
pub fn filter_env<I>(
    base_env: I,
    policy: Option<&ShellEnvironmentPolicy>,
    session_dir: &Path,
) -> BTreeMap<String, String>
where
    I: IntoIterator<Item = (String, String)>,
{
    filter_env_os(
        base_env
            .into_iter()
            .map(|(k, v)| (OsString::from(k), OsString::from(v))),
        policy,
        session_dir,
    )
    .into_iter()
    .map(|(k, v)| {
        (
            k.to_string_lossy().into_owned(),
            v.to_string_lossy().into_owned(),
        )
    })
    .collect()
}
