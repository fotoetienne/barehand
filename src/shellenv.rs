//! Subprocess environment filtering (`shell_environment_policy`).

use std::collections::BTreeMap;
use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};

use glob_match::glob_match;

use crate::config::ShellEnvironmentPolicy;

/// What a program needs to run at all. None of these holds a credential.
pub(crate) const CORE_ENV_KEYS: &[&str] = &[
    "PATH", "HOME", "USER", "LOGNAME", "SHELL", "TERM", "LANG", "LC_ALL", "LC_CTYPE", "TMPDIR",
    "TZ",
];

const HOME_KEY: &str = "BAREHAND_HOME";

const DEFAULT_SECRET_PATTERNS: &[&str] = &["*KEY*", "*SECRET*", "*TOKEN*", "*CUSTOM_HEADERS*"];

/// `$BAREHAND_HOME`, else `~/.barehand`, with the variables that `var` returns.
pub(crate) fn home_in(var: impl Fn(&str) -> Option<OsString>) -> PathBuf {
    if let Some(home) = var(HOME_KEY) {
        return PathBuf::from(home);
    }
    var("HOME")
        .map(|home| PathBuf::from(home).join(".barehand"))
        .unwrap_or_else(|| PathBuf::from(".barehand"))
}

/// Makes `barehand` find its settings in `home` with the variables `env` too, whatever `policy` left
/// out of them. `home` is absolute, because a relative path would lead into the project after a `cd`.
/// Only a `BAREHAND_HOME` that `policy` sets wins over it.
pub(crate) fn keep_home(
    env: &mut BTreeMap<OsString, OsString>,
    policy: Option<&ShellEnvironmentPolicy>,
    home: &Path,
) {
    let is_set = policy.is_some_and(|policy| policy.set.contains_key(HOME_KEY));
    if !is_set && home_in(|name| env.get(OsStr::new(name)).cloned()) != home {
        env.insert(HOME_KEY.into(), home.into());
    }
}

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
                    .filter(|(k, _)| k.to_str().is_some_and(|s| CORE_ENV_KEYS.contains(&s)))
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn commands_find_the_same_settings_whatever_the_policy_leaves_out() {
        let policy = |json: &str| -> ShellEnvironmentPolicy { serde_json::from_str(json).unwrap() };
        let custom = [("BAREHAND_HOME", "/custom"), ("HOME", "/me")];
        let relative = [("BAREHAND_HOME", "../home"), ("HOME", "/me")];
        let default = [("HOME", "/me")];
        for (base, policy, home, expected) in [
            // As it is, if that leads to the same folder from everywhere.
            (&custom[..], None, "/custom", Some("/custom")),
            (&default, None, "/me/.barehand", None),
            (
                &default,
                Some(policy(r#"{"inherit": "core"}"#)),
                "/me/.barehand",
                None,
            ),
            (&relative, None, "/x/../home", Some("/x/../home")),
            (
                &custom,
                Some(policy(r#"{"inherit": "none"}"#)),
                "/custom",
                Some("/custom"),
            ),
            (
                &custom,
                Some(policy(r#"{"inherit": "core"}"#)),
                "/custom",
                Some("/custom"),
            ),
            (
                &custom,
                Some(policy(r#"{"exclude": ["BAREHAND_*"]}"#)),
                "/custom",
                Some("/custom"),
            ),
            (
                &custom,
                Some(policy(r#"{"include_only": ["PATH"]}"#)),
                "/custom",
                Some("/custom"),
            ),
            (
                &default,
                Some(policy(r#"{"inherit": "none"}"#)),
                "/me/.barehand",
                Some("/me/.barehand"),
            ),
            (
                &default,
                Some(policy(r#"{"set": {"HOME": "/other"}}"#)),
                "/me/.barehand",
                Some("/me/.barehand"),
            ),
            (
                &custom,
                Some(policy(r#"{"set": {"BAREHAND_HOME": "/chosen"}}"#)),
                "/custom",
                Some("/chosen"),
            ),
        ] {
            let vars = base.iter().map(|(k, v)| (k.into(), v.into()));
            let mut env = filter_env_os(vars, policy.as_ref(), Path::new("/session"));
            keep_home(&mut env, policy.as_ref(), Path::new(home));
            let found = env.get(OsStr::new(HOME_KEY));
            assert_eq!(
                found.map(|v| v.to_str().unwrap()),
                expected,
                "{base:?} {policy:?}"
            );
        }
    }
}
