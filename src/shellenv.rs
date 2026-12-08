//! Subprocess environment filtering (`shell_environment_policy`).

use std::collections::BTreeMap;
use std::path::Path;

use glob_match::glob_match;

use crate::config::ShellEnvironmentPolicy;

const CORE_ENV_KEYS: &[&str] = &[
    "PATH", "HOME", "USER", "LOGNAME", "SHELL", "TERM", "LANG", "LC_ALL", "LC_CTYPE", "TMPDIR",
    "TZ",
];

const DEFAULT_SECRET_PATTERNS: &[&str] = &["*KEY*", "*SECRET*", "*TOKEN*"];

/// Filters `base_env` according to `policy` and always sets `BAREHAND_SESSION`
/// to `session_dir` afterward.
pub fn filter_env<I>(
    base_env: I,
    policy: Option<&ShellEnvironmentPolicy>,
    session_dir: &Path,
) -> BTreeMap<String, String>
where
    I: IntoIterator<Item = (String, String)>,
{
    let mut env: BTreeMap<String, String> = match policy {
        None => base_env.into_iter().collect(),
        Some(pol) => {
            let inherit_mode = pol.inherit.as_deref().unwrap_or("all");
            let mut filtered: BTreeMap<String, String> = match inherit_mode {
                "none" => BTreeMap::new(),
                "core" => base_env
                    .into_iter()
                    .filter(|(k, _)| CORE_ENV_KEYS.contains(&k.as_str()))
                    .collect(),
                _ => base_env.into_iter().collect(),
            };

            if !pol.ignore_default_excludes {
                filtered.retain(|k, _| {
                    let upper = k.to_ascii_uppercase();
                    !DEFAULT_SECRET_PATTERNS
                        .iter()
                        .any(|pat| glob_match(pat, &upper))
                });
            }

            if !pol.exclude.is_empty() {
                filtered.retain(|k, _| {
                    let upper = k.to_ascii_uppercase();
                    !pol.exclude.iter().any(|pat| {
                        glob_match(pat, k) || glob_match(&pat.to_ascii_uppercase(), &upper)
                    })
                });
            }

            if !pol.include_only.is_empty() {
                filtered.retain(|k, _| {
                    let upper = k.to_ascii_uppercase();
                    pol.include_only.iter().any(|pat| {
                        glob_match(pat, k) || glob_match(&pat.to_ascii_uppercase(), &upper)
                    })
                });
            }

            for (k, v) in &pol.set {
                filtered.insert(k.clone(), v.clone());
            }

            filtered
        }
    };

    env.insert(
        "BAREHAND_SESSION".to_string(),
        session_dir.to_string_lossy().to_string(),
    );
    env
}
