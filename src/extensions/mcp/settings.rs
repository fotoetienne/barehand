//! The settings of a server from the user-level `config.json`, with `${VAR}` replaced, and the
//! credentials in them, which must not be printed.
//!
//! No error here has a value from the files or the environment.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::LazyLock;
use std::time::Duration;

use regex::Regex;
use reqwest::Url;
use reqwest::header::{HeaderMap, HeaderName};
use serde_json::{Map, Value};

use crate::attach::percent_decode;
use crate::auth::mcp_secret;
use crate::config::{names_credential, read_optional_file};
use crate::headers::to_header_map;
use crate::markdown::sanitize;
use crate::shellenv::CORE_ENV_KEYS;

/// How long a call may take, with the start of the server. Less than the default of
/// `bash_timeout_s`, so that the model gets an error that says more than that `bash` was killed.
const DEFAULT_TIMEOUT_S: u64 = 100;
const MAX_TIMEOUT_S: u64 = 86_400;

/// The shortest value that is taken out of what is printed. Shorter ones protect nothing, and are
/// part of too many words.
const MIN_SECRET_CHARS: usize = 4;

/// The shortest part of a URL that is taken for a credential if nothing says that it is one, the
/// shortest line of a longer value that is recognized by itself, and the shortest word or number
/// that can be a credential (see [`is_ordinary`]).
const MIN_TOKEN_CHARS: usize = 16;

pub(super) struct Server {
    pub name: String,
    pub transport: Transport,
    pub timeout: Duration,
    pub secrets: Secrets,
}

pub(super) enum Transport {
    /// A program that is started for the call.
    Stdio {
        command: String,
        args: Vec<String>,
        env: BTreeMap<String, String>,
    },
    Http {
        url: Url,
        headers: HeaderMap,
    },
}

impl Server {
    /// The server `name` of the user-level `config.json` in `home`.
    pub(super) fn load(home: &Path, name: &str) -> Result<Self, String> {
        let path = home.join("config.json");
        let shown = path.display();
        let raw = read_optional_file(&path).map_err(|e| format!("cannot read {shown}: {e}"))?;
        let config: Value = match raw {
            // The message of the error could quote a value.
            Some(raw) => serde_json::from_str(&raw).map_err(|e| {
                format!(
                    "{shown} is not valid JSON (line {}, column {})",
                    e.line(),
                    e.column()
                )
            })?,
            None => Value::Null,
        };
        let none = Map::new();
        let servers = match &config["mcp_servers"] {
            Value::Null => &none,
            Value::Object(servers) => servers,
            _ => return Err(format!("mcp_servers in {shown} is not an object")),
        };
        let Some(settings) = servers.get(name) else {
            let mut names: Vec<&str> = servers.keys().map(String::as_str).collect();
            names.sort_unstable();
            let names = match names.as_slice() {
                [] => "none".to_string(),
                names => names.join(", "),
            };
            return Err(format!(
                "there is no MCP server {name:?} in mcp_servers of {shown}; configured: {names}"
            ));
        };
        Self::parse(name, settings, |var| lookup(home, var))
            .map_err(|e| format!("the MCP server {name:?} in {shown} cannot be used: {e}"))
    }

    fn parse(
        name: &str,
        settings: &Value,
        lookup: impl Fn(&str) -> Result<Option<String>, String>,
    ) -> Result<Self, String> {
        let mut found = Found {
            lookup,
            secrets: Vec::new(),
        };
        let string = |key: &str| match &settings[key] {
            Value::Null => Ok(None),
            Value::String(s) if !s.contains('\0') => Ok(Some(s.clone())),
            _ => Err(format!("{key:?} is not a string")),
        };
        if settings["type"] == "sse" {
            return Err(
                "the old HTTP+SSE transport is not supported, only streamable HTTP and stdio"
                    .into(),
            );
        }
        let transport = match (string("command")?, string("url")?) {
            (Some(command), None) => {
                // Relative to the current directory, it would be a file of the project.
                if command.contains('/') && !command.starts_with('/') {
                    return Err(
                        "\"command\" is neither an absolute path nor the name of a program".into(),
                    );
                }
                Transport::Stdio {
                    command,
                    args: found.args(&settings["args"])?,
                    env: found.env(&settings["env"])?,
                }
            }
            (None, Some(url)) => Transport::Http {
                url: found.url(&url)?,
                headers: found.headers(&settings["headers"])?,
            },
            _ => return Err("it needs either a \"command\" or a \"url\"".into()),
        };
        let timeout = match &settings["timeout_s"] {
            Value::Null => DEFAULT_TIMEOUT_S,
            v => v
                .as_u64()
                .filter(|s| (1..=MAX_TIMEOUT_S).contains(s))
                .ok_or(format!("\"timeout_s\" is not in 1..={MAX_TIMEOUT_S}"))?,
        };
        Ok(Self {
            name: name.to_string(),
            transport,
            timeout: Duration::from_secs(timeout),
            secrets: Secrets::new(found.secrets)?,
        })
    }
}

/// The value of the variable `name`: from the environment, or else the one stored in `auth.json`.
/// `None` if there is neither. A blank one counts as missing, as for API keys.
fn lookup(home: &Path, name: &str) -> Result<Option<String>, String> {
    match std::env::var(name) {
        Ok(value) if !value.trim().is_empty() => Ok(Some(value)),
        Err(std::env::VarError::NotUnicode(_)) => {
            Err(format!("the variable {name} is not valid UTF-8"))
        }
        _ => mcp_secret(home, name).map_err(|e| e.to_string()),
    }
}

/// Whether `name` can stand in `${...}`.
pub fn is_variable_name(name: &str) -> bool {
    !name.starts_with(|c: char| c.is_ascii_digit())
        && !name.is_empty()
        && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

/// Reads settings, and notes the credentials in them, each with what is printed in its place.
struct Found<L> {
    lookup: L,
    secrets: Vec<(String, String)>,
}

impl<L: Fn(&str) -> Result<Option<String>, String>> Found<L> {
    fn url(&mut self, raw: &str) -> Result<Url, String> {
        if raw.contains("${") {
            return Err(
                "a ${VAR} is only replaced in \"headers\" and \"env\", not in \"url\"".into(),
            );
        }
        let url = Url::parse(raw)
            .ok()
            .filter(|url| matches!(url.scheme(), "http" | "https") && url.has_host())
            .ok_or("\"url\" is not an http or https URL")?;
        match url.password() {
            Some(password) => self.hide_password(password),
            // A user without a password is a token.
            None => self.hide(url.username()),
        }
        self.hide_passwords(raw);
        let path = url.path_segments().into_iter().flatten();
        let path = path.filter(|part| looks_random(part)).map(str::to_string);
        let query = url.query_pairs().filter(|(key, value)| {
            (names_credential(key) && !is_ordinary(value)) || looks_random(value)
        });
        let query = query.map(|(_, value)| value.into_owned());
        for value in path.chain(query) {
            self.hide(&value);
        }
        Ok(url)
    }

    /// Notes the credential `value`, which has no name.
    fn hide(&mut self, value: &str) {
        for value in [Some(value.to_string()), percent_decode(value)] {
            self.secrets.extend(value.map(|v| (v, HIDDEN.into())));
        }
    }

    /// Notes the passwords in the URLs in `text`.
    fn hide_passwords(&mut self, text: &str) {
        static PASSWORD: LazyLock<Regex> =
            LazyLock::new(|| Regex::new(r"://[^/\s:@]*:([^/\s]+)@").expect("a valid pattern"));
        for found in PASSWORD.captures_iter(text) {
            self.hide_password(&found[1]);
        }
    }

    /// Notes a `password` in a URL.
    fn hide_password(&mut self, password: &str) {
        if is_ordinary(password) {
            let shown = format!(":{HIDDEN}@");
            self.secrets.push((format!(":{password}@"), shown));
        } else {
            self.hide(password);
        }
    }

    fn args(&mut self, value: &Value) -> Result<Vec<String>, String> {
        let error = || "\"args\" is not a list of strings".to_string();
        let items = match value {
            Value::Null => return Ok(Vec::new()),
            Value::Array(items) => items.iter(),
            _ => return Err(error()),
        };
        let args: Option<Vec<String>> = items
            .map(|item| item.as_str().filter(|s| !s.contains('\0')))
            .map(|item| item.map(str::to_string))
            .collect();
        let args = args.ok_or_else(error)?;
        args.iter().for_each(|arg| self.hide_passwords(arg));
        Ok(args)
    }

    fn headers(&mut self, value: &Value) -> Result<HeaderMap, String> {
        // First, because the value can be in the place of a name.
        let is_name = |name: &String| HeaderName::from_bytes(name.as_bytes()).is_ok();
        if value.as_object().is_some_and(|m| !m.keys().all(is_name)) {
            return Err("\"headers\" has an invalid name (no spaces or colons)".into());
        }
        to_header_map(&self.map("headers", value)?).map_err(|e| e.to_string())
    }

    fn env(&mut self, value: &Value) -> Result<BTreeMap<String, String>, String> {
        if value
            .as_object()
            .is_some_and(|m| !m.keys().all(|name| is_variable_name(name)))
        {
            return Err("\"env\" has an invalid name of a variable".into());
        }
        let env = self.map("env", value)?;
        match env.iter().find(|(_, value)| value.contains('\0')) {
            Some((name, _)) => Err(format!("env.{name} has a NUL character")),
            None => Ok(env),
        }
    }

    /// The strings in the object `value`, which is the setting `key`, with each `${VAR}` replaced.
    fn map(&mut self, key: &str, value: &Value) -> Result<BTreeMap<String, String>, String> {
        let entries = match value {
            Value::Null => return Ok(BTreeMap::new()),
            Value::Object(entries) => entries,
            _ => return Err(format!("{key:?} is not an object")),
        };
        let mut map = BTreeMap::new();
        for (name, value) in entries {
            let raw = value
                .as_str()
                .ok_or_else(|| format!("{key}.{name} is not a string"))?;
            let value = self.expand(raw).map_err(|e| match e {
                Unexpanded::Syntax => format!(
                    "{key}.{name} has a ${{ that does not start the name of a variable like ${{VAR}}"
                ),
                Unexpanded::Variable(e) => e,
            })?;
            self.hide_passwords(&value);
            if names_credential(name) {
                self.hide_literals(raw);
            }
            map.insert(name.clone(), value);
        }
        Ok(map)
    }

    /// Notes what the credential `raw` has besides variables, whose values are noted already.
    fn hide_literals(&mut self, raw: &str) {
        static VARIABLE: LazyLock<Regex> =
            LazyLock::new(|| Regex::new(r"\$\{\w+\}").expect("a valid pattern"));
        if !VARIABLE.is_match(raw) && !is_ordinary(raw) {
            self.hide(raw);
        }
        // Also the token alone in `Bearer <token>`.
        for part in raw.split_whitespace() {
            if !VARIABLE.is_match(part) {
                if !is_ordinary(part) {
                    self.hide(part);
                }
                continue;
            }
            let mut has_literals = false;
            for literal in VARIABLE.split(part) {
                let word = literal.trim_matches(|c: char| !c.is_alphanumeric());
                has_literals |= !word.is_empty();
                if !is_ordinary(word) {
                    self.hide(word);
                }
            }
            // One that looks like a word, as `user` in `user:${PASSWORD}`, at least there.
            if has_literals && let Ok(whole) = self.expand(part) {
                self.hide(&whole);
            }
        }
    }

    /// `text` with the value in place of each `${VAR}`. Nothing in a value is replaced again.
    fn expand(&mut self, text: &str) -> Result<String, Unexpanded> {
        let mut expanded = String::new();
        let mut rest = text;
        while let Some((before, after)) = rest.split_once("${") {
            let (name, after) = after
                .split_once('}')
                .filter(|(name, _)| is_variable_name(name))
                .ok_or(Unexpanded::Syntax)?;
            let value = (self.lookup)(name)
                .map_err(Unexpanded::Variable)?
                .ok_or_else(|| {
                    Unexpanded::Variable(format!(
                        "the variable {name} is not set; set it, or store a value for it with \
                         `barehand mcp set-secret {name}`"
                    ))
                })?;
            expanded.push_str(before);
            expanded.push_str(&value);
            // The server has the values of these anyway.
            if !CORE_ENV_KEYS.contains(&name) {
                self.secrets.push((value, format!("${{{name}}}")));
            }
            rest = after;
        }
        expanded.push_str(rest);
        Ok(expanded)
    }
}

/// Why a text could not be expanded.
enum Unexpanded {
    Syntax,
    /// What is wrong with a variable.
    Variable(String),
}

/// Whether `text`, a part of a URL, looks like a token and not like words.
fn looks_random(text: &str) -> bool {
    text.len() >= MIN_TOKEN_CHARS
        && text
            .bytes()
            .any(|b| b.is_ascii_digit() || b.is_ascii_uppercase())
}

/// Whether the literal `value` is a number or a word, such as those of `MAX_TOKENS`, `AUTH_MODE`, or
/// a password like `postgres`. Other texts have it too, and would be wrong without it.
fn is_ordinary(value: &str) -> bool {
    value.len() < MIN_TOKEN_CHARS
        && (value.bytes().all(|b| b.is_ascii_digit() || b == b'.')
            || value.bytes().enumerate().all(|(at, b)| {
                b.is_ascii_lowercase()
                    || matches!(b, b'-' | b'_')
                    || (at == 0 && b.is_ascii_uppercase())
            }))
}

/// Whether other texts have `value` too: a short one, or a word whose replacement would leave
/// invalid JSON behind.
fn is_common(value: &str) -> bool {
    matches!(value, "true" | "false" | "null") || value.chars().count() < MIN_SECRET_CHARS
}

/// Printed in place of a credential that has no name.
const HIDDEN: &str = "<redacted>";

/// The credentials that a server got, to be taken out of what is printed.
#[derive(Default)]
pub(super) struct Secrets {
    /// Matches any of them.
    pattern: Option<Regex>,
    /// Each in all its spellings, with what is printed in its place.
    shown: BTreeMap<String, String>,
}

impl Secrets {
    fn new(values: Vec<(String, String)>) -> Result<Self, String> {
        let mut shown = BTreeMap::new();
        for (value, instead) in values {
            let value = value.trim();
            if is_common(value) {
                continue;
            }
            // A private key can also appear line by line, and `clean` changes the ends of lines.
            let clean = sanitize(value);
            let lines = clean.lines().map(str::trim);
            let lines = lines.filter(|line| line.len() >= MIN_TOKEN_CHARS);
            for part in [value, &clean].into_iter().chain(lines) {
                // Of control sequences nothing is left, which would match everywhere.
                if is_common(part.trim()) {
                    continue;
                }
                for spelling in spellings(part) {
                    shown.entry(spelling).or_insert_with(|| instead.clone());
                }
            }
        }
        // The longest first, because one can be a part of another.
        let mut all: Vec<&String> = shown.keys().collect();
        all.sort_by_key(|value| std::cmp::Reverse(value.len()));
        let all: Vec<String> = all.into_iter().map(|value| regex::escape(value)).collect();
        let pattern = match all.as_slice() {
            [] => None,
            all => Some(
                regex::RegexBuilder::new(&all.join("|"))
                    .size_limit(256 * 1024 * 1024)
                    .build()
                    .map_err(|_| "the values of its variables are too long")?,
            ),
        };
        Ok(Self { pattern, shown })
    }

    /// `text` without the credentials. A `${VAR}` takes the place of its value, which still works
    /// in a shell.
    pub(super) fn hide(&self, text: &str) -> String {
        match &self.pattern {
            Some(pattern) => pattern
                .replace_all(text, |found: &regex::Captures| {
                    self.shown.get(&found[0]).map_or(HIDDEN, String::as_str)
                })
                .into_owned(),
            None => text.to_string(),
        }
    }

    /// [`hide`](Self::hide) for a text that otherwise stays as it is. Only if control sequences
    /// split a credential, which a terminal would show whole, they are taken out.
    pub(super) fn hide_split(&self, text: &str) -> String {
        let is_split = self.pattern.as_ref().is_some_and(|pattern| {
            // Without those that `hide` finds.
            let others = pattern.replace_all(text, "\u{fffd}");
            pattern.is_match(&sanitize(&others))
        });
        match is_split {
            true => self.clean(text),
            false => self.hide(text),
        }
    }

    /// [`hide`](Self::hide) for a message, where control sequences have no place either. They go
    /// first, since one could split a credential.
    pub(super) fn clean(&self, text: &str) -> String {
        self.hide(&sanitize(text))
    }
}

/// `value` as it can appear in a text: also in a JSON string (some encoders escape `/`), and in a
/// URL.
fn spellings(value: &str) -> Vec<String> {
    let json = Value::from(value).to_string();
    let json = json[1..json.len() - 1].to_string();
    let url = value
        .bytes()
        .map(|b| match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'~' => {
                char::from(b).to_string()
            }
            _ => format!("%{b:02X}"),
        })
        .collect();
    let slashes = json.replace('/', "\\/");
    vec![value.to_string(), json, slashes, url]
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn parse(settings: Value) -> Result<Server, String> {
        Server::parse("srv", &settings, |name| {
            Ok(match name {
                "TOKEN" => Some("hunter2/x".into()),
                "NESTED" => Some("${TOKEN}".into()),
                "HOME" => Some("/home/me".into()),
                "FLAG" => Some("1".into()),
                "DEBUG" => Some("true".into()),
                "WORD" => Some("oauth".into()),
                "DB" => Some("postgres://me:hunter4%2B@h/db".into()),
                _ => None,
            })
        })
    }

    fn error(settings: Value) -> String {
        parse(settings).err().expect("an error")
    }

    #[test]
    fn variables_are_replaced_in_headers_and_env() {
        let server = parse(json!({"command": "x", "args": ["${TOKEN}"], "env": {
            "A": "a ${TOKEN}${FLAG} z", "B": "${NESTED}", "C": "$TOKEN {TOKEN}"
        }}))
        .unwrap();
        let Transport::Stdio { args, env, .. } = &server.transport else {
            panic!("not stdio");
        };
        assert_eq!(args, &["${TOKEN}"]);
        assert_eq!(env["A"], "a hunter2/x1 z");
        assert_eq!(env["B"], "${TOKEN}");
        assert_eq!(env["C"], "$TOKEN {TOKEN}");

        let headers = json!({"Authorization": "Bearer ${TOKEN}"});
        let server = parse(json!({"url": "https://h/mcp", "headers": headers})).unwrap();
        let Transport::Http { headers, .. } = &server.transport else {
            panic!("not HTTP");
        };
        assert_eq!(headers["authorization"], "Bearer hunter2/x");
        assert!(headers["authorization"].is_sensitive());
    }

    #[test]
    fn a_missing_variable_is_named_and_nothing_else() {
        let e = error(json!({"command": "x", "env": {"A": "s3cret ${TOKEN} ${GONE}"}}));
        assert!(e.contains("the variable GONE is not set"), "{e}");
        assert!(e.contains("barehand mcp set-secret GONE"), "{e}");
        assert!(!e.contains("s3cret") && !e.contains("hunter2"), "{e}");
    }

    #[test]
    fn broken_settings_are_reported_without_their_values() {
        for (settings, expected) in [
            (json!("s3cret"), "it needs either"),
            (json!({}), "it needs either"),
            (
                json!({"command": "x", "url": "http://h"}),
                "it needs either",
            ),
            (
                json!({"command": ["s3cret"]}),
                "\"command\" is not a string",
            ),
            (json!({"command": "./s3cret"}), "absolute path"),
            (json!({"command": "bin/s3cret"}), "absolute path"),
            (json!({"command": "x", "args": "s3cret"}), "\"args\""),
            (json!({"command": "x", "args": [1]}), "\"args\""),
            (
                json!({"command": "x", "env": "s3cret"}),
                "\"env\" is not an object",
            ),
            (
                json!({"command": "x", "env": {"A": 1}}),
                "env.A is not a string",
            ),
            (
                json!({"command": "x", "env": {"A=s3cret": ""}}),
                "invalid name",
            ),
            (
                json!({"command": "x", "env": {"A": "s3cret\0"}}),
                "env.A has a NUL",
            ),
            (
                json!({"command": "x", "env": {"A": "s3cret${"}}),
                "env.A has a ${ ",
            ),
            (
                json!({"command": "x", "env": {"A": "${GONE:-s3cret}"}}),
                "env.A has a ${ ",
            ),
            (json!({"command": "x", "timeout_s": 0}), "\"timeout_s\""),
            (json!({"url": "s3cret"}), "\"url\" is not"),
            (json!({"url": "file:///s3cret"}), "\"url\" is not"),
            (json!({"url": "https://h/?k=${TOKEN}"}), "not in \"url\""),
            (json!({"url": "https://h", "type": "sse"}), "HTTP+SSE"),
            (
                json!({"url": "https://h", "headers": {"Authorization: s3cret": ""}}),
                "invalid name",
            ),
            (
                json!({"url": "https://h", "headers": {"X-A": "s3cret\n"}}),
                "x-a",
            ),
        ] {
            let e = error(settings.clone());
            assert!(e.contains(expected), "{settings}: {e}");
            assert!(!e.contains("s3cret") && !e.contains("hunter2"), "{e}");
        }
    }

    #[test]
    fn the_values_of_variables_are_replaced_by_their_names() {
        let env = json!({"A": "${TOKEN}", "B": "${HOME}/x", "C": "${FLAG}", "D": "${NESTED}",
            "E": "${DEBUG}", "F": "${DB}", "G": "http://me:${TOKEN}@h/"});
        let secrets = parse(json!({"command": "x", "env": env})).unwrap().secrets;
        for (text, shown) in [
            ("a hunter2/x b", "a ${TOKEN} b"),
            (r#"{"t":"hunter2\/x"}"#, r#"{"t":"${TOKEN}"}"#),
            ("https://h/?t=hunter2%2Fx&u=1", "https://h/?t=${TOKEN}&u=1"),
            // A path would not work any more in the arguments of the next call.
            ("/home/me/x/a.txt", "/home/me/x/a.txt"),
            ("{\"ok\":true}", "{\"ok\":true}"),
            ("at postgres://me:hunter4%2B@h/db", "at ${DB}"),
            ("no user me with hunter4+", "no user me with <redacted>"),
            ("http://me:hunter2/x@h/", "http://me:${TOKEN}@h/"),
            // Too short to be one.
            ("11", "11"),
        ] {
            assert_eq!(secrets.hide(text), shown);
        }
        // A control sequence does not hide it.
        assert_eq!(secrets.clean("hun\x1b[0mter2/x"), "${TOKEN}");
    }

    #[test]
    fn a_value_in_json_is_found_with_its_escapes() {
        let secrets = Secrets::new(vec![("a\"b\nc".into(), "${PEM}".into())]).unwrap();
        let text = json!({"key": "a\"b\nc"}).to_string();
        assert_eq!(secrets.hide(&text), r#"{"key":"${PEM}"}"#);
    }

    #[test]
    fn a_value_with_several_lines_is_found_however_they_end() {
        let pem = "-----BEGIN KEY-----\r\nMIIhunter2hunter2\r\nx=\r\n-----END KEY-----";
        let secrets = Secrets::new(vec![(pem.into(), "${PEM}".into())]).unwrap();
        assert_eq!(secrets.hide(pem), "${PEM}");
        assert_eq!(secrets.clean(pem), "${PEM}");
        assert_eq!(secrets.clean(&pem.replace('\r', "")), "${PEM}");
        assert_eq!(secrets.clean("2 | MIIhunter2hunter2\n"), "2 | ${PEM}\n");
    }

    #[test]
    fn credentials_in_urls_are_hidden_and_the_rest_is_not() {
        for (url, shown) in [
            ("https://me:s3cret-2@h/mcp", "https://me:<redacted>@h/mcp"),
            ("https://s3cret-2@h/mcp", "https://<redacted>@h/mcp"),
            (
                "https://h/api/mcp/s/s3cretPathToken/mcp",
                "https://h/api/mcp/s/s3cretPathToken/mcp",
            ),
            (
                "https://h/api/mcp/s/s3cretPathToken0/mcp",
                "https://h/api/mcp/s/<redacted>/mcp",
            ),
            (
                "https://h/model-context-protocol/mcp?mode=read&v=s3cretQueryToken0",
                "https://h/model-context-protocol/mcp?mode=read&v=<redacted>",
            ),
        ] {
            let secrets = parse(json!({"url": url})).unwrap().secrets;
            assert_eq!(secrets.hide(url), shown);
            let other = "https://h/mcp-guide/intro";
            assert_eq!(secrets.hide(other), other);
        }
        let args = json!(["postgres://me:s3cret@1@h/db", "--db=redis://:s3cret-2@h"]);
        let secrets = parse(json!({"command": "x", "args": args}))
            .unwrap()
            .secrets;
        assert_eq!(
            secrets.hide("me s3cret@1 s3cret-2"),
            "me <redacted> <redacted>"
        );
        // A word is only one in its place.
        let args = json!(["postgres://postgres:postgres@h/db"]);
        let secrets = parse(json!({"command": "x", "args": args}))
            .unwrap()
            .secrets;
        assert_eq!(
            secrets.hide("postgres 17 at postgres://postgres:postgres@h/db"),
            "postgres 17 at postgres://postgres:<redacted>@h/db"
        );
    }

    #[test]
    fn literal_parts_around_a_variable_are_hidden_too() {
        let headers = json!({"Authorization": "Bearer static-secret:${TOKEN}",
            "X-Api-Key": "s3cret-1:${TOKEN}", "Cookie": "user:${WORD}", "X-Token": "(${TOKEN})"});
        let secrets = parse(json!({"url": "https://h", "headers": headers}))
            .unwrap()
            .secrets;
        for (text, shown) in [
            ("got (hunter2/x)", "got (${TOKEN})"),
            (
                "got Bearer static-secret:hunter2/x",
                "got Bearer <redacted>",
            ),
            ("got s3cret-1:hunter2/x", "got <redacted>"),
            ("got s3cret-1", "got <redacted>"),
            ("got user:oauth", "got <redacted>"),
            // The variables alone, and the words in other texts.
            ("Bearer hunter2/x", "Bearer ${TOKEN}"),
            (
                "user: Bearer of static-secret",
                "user: Bearer of static-secret",
            ),
        ] {
            assert_eq!(secrets.hide(text), shown);
        }
    }

    #[test]
    fn a_value_of_control_sequences_changes_nothing_else() {
        for value in [
            "\x1b[31m",
            "\x1b[31m\x1b[0mab",
            "\u{202e}\u{202e}\u{202e}\u{202e}",
        ] {
            let secrets = Secrets::new(vec![(value.into(), "${A}".into())]).unwrap();
            assert_eq!(secrets.clean("abc"), "abc");
            assert_eq!(secrets.hide(&format!("x{value}y")), "x${A}y");
        }
    }

    #[test]
    fn control_sequences_stay_unless_they_split_a_credential() {
        let secrets = Secrets::new(vec![("hunter2/x".into(), "${TOKEN}".into())]).unwrap();
        for (text, shown) in [
            ("\x1b[1mbold\x1b[0m\r\n", "\x1b[1mbold\x1b[0m\r\n"),
            ("\x1b[1mhunter2/x\x1b[0m", "\x1b[1m${TOKEN}\x1b[0m"),
            ("\x1b[1mhun\x1b[0mter2/x", "${TOKEN}"),
            // The first one is within a sequence that a terminal does not show.
            ("\x1b]0;hunter2/x\x07 hun\x1b[0mter2/x", " ${TOKEN}"),
        ] {
            assert_eq!(secrets.hide_split(text), shown);
        }
    }

    #[test]
    fn literal_credentials_are_hidden_if_their_name_says_so() {
        let headers = json!({"Authorization": "Bearer s3cret-1", "X-Region": "us-east-1"});
        let url = "https://me:s3cret-2@h/mcp?api_key=s3cret-3";
        let secrets = parse(json!({"url": url, "headers": headers}))
            .unwrap()
            .secrets;
        let shown = secrets.hide(&format!(
            "s3cret-1 s3cret-2 s3cret-3 us-east-1 Bearer {url}"
        ));
        assert_eq!(
            shown,
            "<redacted> <redacted> <redacted> us-east-1 Bearer \
             https://me:<redacted>@h/mcp?api_key=<redacted>"
        );
        let env = json!({"API_KEY": "s3cret-4", "MODE": "Production", "USE_AUTH": "False"});
        let secrets = parse(json!({"command": "x", "env": env})).unwrap().secrets;
        assert_eq!(
            secrets.hide("s3cret-4 Production False"),
            "<redacted> Production False"
        );
    }

    #[test]
    fn a_literal_number_or_word_stays_whatever_its_name_is() {
        let env = json!({"MAX_TOKENS": "4096", "KEYSPACE": "users", "AUTH_MODE": "oauth",
            "TOKEN_TTL": "0.25", "KEY_TYPE": "api-key", "API_KEY": "abcdefghijklmnop",
            "SECRET": "1234567890123456"});
        let secrets = parse(json!({"command": "x", "env": env})).unwrap().secrets;
        let result =
            r#"{"size": 4096, "table": "users", "login": "oauth", "ttl": 0.25, "a": "api-key"}"#;
        assert_eq!(secrets.hide(result), result);
        assert_eq!(
            secrets.hide("abcdefghijklmnop 1234567890123456"),
            "<redacted> <redacted>"
        );
        let url = "https://h/mcp?auth=oauth&max_tokens=4096";
        let headers = json!({"Authorization": "Bearer hunter"});
        let secrets = parse(json!({"url": url, "headers": headers}))
            .unwrap()
            .secrets;
        assert_eq!(secrets.hide(result), result);
        assert_eq!(
            secrets.hide("a hunter sent Bearer hunter"),
            "a hunter sent <redacted>"
        );

        // As a variable, it is one that was meant to be hidden.
        let env = json!({"AUTH_MODE": "${WORD}"});
        let secrets = parse(json!({"command": "x", "env": env})).unwrap().secrets;
        assert_eq!(secrets.hide("oauth"), "${WORD}");
    }

    #[test]
    fn a_longer_value_wins_over_one_it_contains() {
        let values = [("abcd", "${A}"), ("abcdef", "${B}")];
        let secrets = Secrets::new(values.map(|(v, n)| (v.into(), n.into())).to_vec()).unwrap();
        assert_eq!(secrets.hide("abcdef abcd"), "${B} ${A}");
    }
}
