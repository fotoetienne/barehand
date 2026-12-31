//! Prompting into a session whose prompt cache has expired: whether to resend it or to continue
//! in a fresh session that reads the old one from disk, and the switch itself. The design is in
//! `docs/cache-awareness.md` ("Decision 2").

use std::path::{Component, Path, PathBuf};

use barehand_core::cache_state::CacheState;
use barehand_core::resume::{ResumeLimits, fresh_estimate, reopen_estimate, resumes_fresh};
use serde_json::{Map, Value, json};

use crate::agent::{Agent, AgentBuilder, AgentError};
use crate::calltrace::default_trace_dir;
use crate::config::{Meta, read_optional_file};
use crate::digest::texts;
use crate::extensions::snapshots::UNDO_MARKER;
use crate::journal::now_ts;
use crate::meter;
use crate::session::{Session, SessionError, SessionLock, utc_timestamp, write_json_atomic};

/// The notes of `/undo` after the last reply: the model of a fresh session does not know of them.
fn last_undo_notes(items: &[Value]) -> Vec<&str> {
    // Calls of the Responses API and their outputs have no role. What a command did after a note
    // may make it wrong.
    let last = items.iter().rposition(|item| item["role"] != "user");
    let after_reply = &items[last.map_or(0, |last| last + 1)..];
    // An item can have several.
    let texts = after_reply.iter().flat_map(texts);
    texts.filter(|text| text.starts_with(UNDO_MARKER)).collect()
}

/// The first line of a reply that is a savepoint.
pub const SAVEPOINT_MARKER: &str = "<!-- savepoint -->";

/// What to do with a prompt to a session that was used before.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColdPolicy {
    /// Continue in a fresh session if the cache has expired and the context is over its limit.
    Auto,
    /// Continue in a fresh session, whatever the cache and the context size.
    Fresh,
    /// Resend the session.
    Reopen,
    /// Refuse the prompt if the cache has expired and the context is over its limit.
    Fail,
}

impl ColdPolicy {
    fn name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Fresh => "fresh",
            Self::Reopen => "reopen",
            Self::Fail => "fail",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResumeChoice {
    Reopen,
    Fresh,
    Fail,
}

impl ResumeChoice {
    fn name(self) -> &'static str {
        match self {
            Self::Reopen => "reopen",
            Self::Fresh => "fresh",
            Self::Fail => "fail",
        }
    }
}

/// A decision about one prompt, and the numbers behind it.
#[derive(Debug, Clone, PartialEq)]
pub struct ResumeDecision {
    pub policy: ColdPolicy,
    pub choice: ResumeChoice,
    pub cache: CacheState,
    pub context_tokens: u64,
    pub limit_tokens: u64,
    pub has_savepoint: bool,
    /// The estimated cost of each way, in tokens at the uncached input rate.
    pub reopen_tokens: u64,
    pub fresh_tokens: u64,
}

impl ResumeDecision {
    /// The `resume_decision` journal event. `overridden` is for `/reopen`, which goes back after
    /// the choice was made.
    fn event(&self, overridden: bool) -> Value {
        json!({
            "policy": self.policy.name(),
            "choice": self.choice.name(),
            "overridden": overridden,
            "context_tokens": self.context_tokens,
            "limit_tokens": self.limit_tokens,
            "savepoint": self.has_savepoint,
            "reopen_tokens": self.reopen_tokens,
            "fresh_tokens": self.fresh_tokens,
        })
    }

    fn cache_text(&self) -> Option<String> {
        match self.cache {
            CacheState::Cold { secs_since } if secs_since > 0.0 => {
                Some(format!("cache expired {} ago", format_age(secs_since)))
            }
            // Another model, prompt, or barehand version.
            CacheState::Cold { .. } => Some("cache cannot be reused".to_string()),
            CacheState::Warm { .. } | CacheState::Unknown => None,
        }
    }

    /// What to tell the user after a switch.
    pub fn report(&self) -> String {
        let why = self
            .cache_text()
            .map(|t| format!("{t}; "))
            .unwrap_or_default();
        format!(
            "[harness] {why}continued in a fresh session (reopen ~{} tok, fresh ~{} tok)",
            format_tokens(self.reopen_tokens),
            format_tokens(self.fresh_tokens),
        )
    }
}

pub(crate) fn format_tokens(n: u64) -> String {
    match n {
        0..1_000 => n.to_string(),
        1_000..1_000_000 => format!("{}k", (n + 500) / 1_000),
        _ => {
            let tenths = n.saturating_add(50_000) / 100_000;
            format!("{}.{}M", tenths / 10, tenths % 10)
        }
    }
}

pub(crate) fn format_age(secs: f64) -> String {
    let secs = secs as u64;
    match secs {
        0..60 => format!("{secs}s"),
        60..3_600 => format!("{} min", secs / 60),
        3_600..172_800 => format!("{}h", secs / 3_600),
        _ => format!("{}d", secs / 86_400),
    }
}

/// What a fresh session takes over from the one it continues.
#[derive(Debug, Clone)]
pub(crate) struct PriorSession {
    pub dir: PathBuf,
    pub meta: Meta,
    /// Its system prompt, which may have been edited by hand.
    pub prompt: String,
    /// The `<prior_session>` section for the first message.
    pub section: String,
    /// The [`SAVED_SETTINGS`] in its `config.json`.
    pub saved_settings: Map<String, Value>,
}

/// Settings that a fresh session saves as the old one did, or not at all if that did not: the
/// limits, which flags may have replaced for one run, and headers, which are not copied from
/// other configurations.
pub(crate) const SAVED_SETTINGS: &[&str] = &["extra_headers", "max_turns", "max_cost_usd"];

/// The latest savepoint among `items`, in any provider's format.
pub(crate) fn latest_savepoint(items: &[Value]) -> Option<String> {
    items.iter().rev().find_map(|item| {
        if item.get("role")?.as_str()? != "assistant" {
            return None;
        }
        let text = match item.get("content")? {
            Value::String(s) => s.clone(),
            Value::Array(parts) => parts
                .iter()
                .filter(|p| matches!(p["type"].as_str(), Some("text" | "output_text")))
                .filter_map(|p| p["text"].as_str())
                .collect(),
            _ => return None,
        };
        let text = text.trim();
        (text.lines().next()?.trim_end() == SAVEPOINT_MARKER).then(|| text.to_string())
    })
}

// ----- session.json -----

/// Changes the optional `session.json` of a session, keeping its other keys.
pub(crate) fn update_session_json(
    session_dir: &Path,
    change: impl FnOnce(&mut Map<String, Value>),
) -> Result<(), SessionError> {
    let path = session_dir.join("session.json");
    let mut map = match read_optional_file(&path)? {
        Some(raw) => serde_json::from_str(&raw)?,
        None => Map::new(),
    };
    change(&mut map);
    write_json_atomic(&path, &map)?;
    Ok(())
}

/// The text that `key` in the `session.json` of `session_dir` has, if that can be read.
fn session_text(session_dir: &Path, key: &str) -> Option<String> {
    let raw = read_optional_file(&session_dir.join("session.json")).ok()??;
    let value: Value = serde_json::from_str(&raw).ok()?;
    value.get(key)?.as_str().map(str::to_string)
}

/// The key of the title in `session.json`.
pub(crate) const TITLE: &str = "title";

/// The title of the session in `session_dir`, as it is in the file.
pub(crate) fn title_of(session_dir: &Path) -> Option<String> {
    session_text(session_dir, TITLE).filter(|t| !t.trim().is_empty())
}

/// The session that `key` in the `session.json` of `session_dir` names.
fn linked(session_dir: &Path, key: &str) -> Option<String> {
    let name = session_text(session_dir, key)?;
    // Data on disk that becomes a path.
    let mut parts = Path::new(&name).components();
    (matches!(parts.next(), Some(Component::Normal(_))) && parts.next().is_none()).then_some(name)
}

/// The name of the session that continues the one in `session_dir`.
pub fn continued_in(session_dir: &Path) -> Option<String> {
    linked(session_dir, CONTINUED_IN)
}

/// The session in `dir`, and those that the links in `keys` lead to from there, as far as they
/// exist.
fn chain(dir: &Path, keys: &[&str]) -> Vec<PathBuf> {
    let mut seen = vec![dir.to_path_buf()];
    loop {
        let last = &seen[seen.len() - 1];
        let next = keys
            .iter()
            .find_map(|key| linked(last, key))
            .and_then(|name| Some(last.parent()?.join(name)))
            // It may have been deleted.
            .filter(|next| next.join(".state").join("meta.json").is_file() && !seen.contains(next));
        match next {
            Some(next) => seen.push(next),
            None => return seen,
        }
    }
}

/// Follows the links in `keys` from the session in `dir` to the last one that exists.
fn follow(dir: PathBuf, keys: &[&str]) -> PathBuf {
    chain(&dir, keys).pop().unwrap_or(dir)
}

/// The end of the chain of sessions that starts with the one in `dir`.
pub fn end_of_chain(dir: PathBuf) -> PathBuf {
    follow(dir, &[CONTINUED_IN])
}

/// The directories of the sessions that the one in `dir` continues, the last one first.
pub(crate) fn earlier_sessions(dir: &Path) -> Vec<PathBuf> {
    chain(dir, &[RESUMED_FROM]).split_off(1)
}

/// The link to the session that this one continues.
pub(crate) const RESUMED_FROM: &str = "resumed_from";

/// The link to the session that continues this one.
const CONTINUED_IN: &str = "continued_in";
/// The link to the session of the same chain that was used after this one, and that counts the
/// cost of this one since then.
const COUNTED_IN: &str = "counted_in";

/// Removes the links to other sessions, once the one in `session_dir` counts the whole chain.
fn forget_links(session_dir: &Path) -> Result<(), SessionError> {
    if linked(session_dir, CONTINUED_IN).is_none() && linked(session_dir, COUNTED_IN).is_none() {
        return Ok(());
    }
    update_session_json(session_dir, |map| {
        map.shift_remove(CONTINUED_IN);
        map.shift_remove(COUNTED_IN);
    })
}

// ----- the switch -----

impl Agent {
    /// Makes this session the one that counts what its whole chain has cost, before it is used
    /// again. From every session of a chain, the links lead to the one that counts, and only that
    /// one spends: another takes over the total first, under the lock of the one that has it.
    ///
    /// A session that is used again is not continued elsewhere any more, so `-c` must not skip it.
    pub(crate) fn leave_chain(&mut self) -> Result<(), AgentError> {
        // Links name directories next to the real one.
        let dir = std::fs::canonicalize(&self.session().dir)?;
        let find = || follow(dir.clone(), &[CONTINUED_IN, COUNTED_IN]);
        let last = find();
        if last == dir {
            forget_links(&dir)?;
            return Ok(());
        }
        let busy = || {
            AgentError::Usage(format!(
                "session {} belongs to the same chain and is in use, so the cost of the chain is \
                 not settled; try again when it is closed",
                dir_name(&last)
            ))
        };
        let _lock = SessionLock::acquire(&last).map_err(|e| match e {
            SessionError::SessionBusy => busy(),
            other => other.into(),
        })?;
        // A third session may have taken over before the lock was ours.
        if find() != last {
            return Err(busy());
        }
        let raw = std::fs::read(last.join(".state").join("meta.json"))?;
        let meta: Meta = serde_json::from_slice(&raw).map_err(SessionError::from)?;
        self.take_over_chain(&last, &meta)
    }

    /// Moves the total from the session in `last`, which `meta` describes and which nobody else
    /// may use meanwhile. After a crash or an error in between it can be done again.
    fn take_over_chain(&mut self, last: &Path, meta: &Meta) -> Result<(), AgentError> {
        let dir = std::fs::canonicalize(&self.session().dir)?;
        self.take_chain_cost(meta)?;
        update_session_json(last, |map| {
            map.insert(COUNTED_IN.into(), dir_name(&dir).into());
        })?;
        forget_links(&dir)?;
        Ok(())
    }

    /// Decides where the next prompt goes, and journals the decision. `None` when there is
    /// nothing to decide: the session is empty, or its cache is not known to be cold and
    /// `policy` does not force a fresh session.
    ///
    /// A session that has reached its cost cap is never continued: it stays stopped. Neither is
    /// one without tools, whose model could not read the old session, but [`ColdPolicy::Fail`]
    /// still refuses to resend it.
    pub fn decide_resume(
        &mut self,
        policy: ColdPolicy,
    ) -> Result<Option<ResumeDecision>, AgentError> {
        self.start()?;
        // An edit made while the session was closed changes the context size.
        self.sync_transcript("between turns")?;
        if self.items().is_empty() {
            return Ok(None);
        }
        let cache = self.cache_state(now_ts());
        if policy != ColdPolicy::Fresh && !matches!(cache, CacheState::Cold { .. }) {
            return Ok(None);
        }
        let cfg = self.config();
        if policy == ColdPolicy::Fresh && cfg.no_tools {
            return Err(AgentError::Usage(
                "a session without tools cannot be continued in a fresh one, because the model \
                 could not read the old one"
                    .to_string(),
            ));
        }
        let limits = ResumeLimits {
            with_savepoint: cfg.resume_fresh_tokens_with_savepoint,
            without_savepoint: cfg.resume_fresh_tokens,
        };
        let has_savepoint = latest_savepoint(self.items()).is_some();
        let context_tokens = self.context_tokens();
        let wins = resumes_fresh(cache, context_tokens, has_savepoint, limits);
        let choice = match policy {
            // Sends nothing: the turn stops at the cap.
            _ if self.cost_stop().is_some() => ResumeChoice::Reopen,
            ColdPolicy::Fresh => ResumeChoice::Fresh,
            ColdPolicy::Auto if wins && !cfg.no_tools => ResumeChoice::Fresh,
            // Also where no fresh session is possible: it is the resend that is refused.
            ColdPolicy::Fail if wins => ResumeChoice::Fail,
            ColdPolicy::Auto | ColdPolicy::Fail | ColdPolicy::Reopen => ResumeChoice::Reopen,
        };
        let write_rate = meter::cache_write_rate(cfg);
        let reopen_rate = match cache {
            CacheState::Warm { .. } => meter::cache_read_rate(cfg),
            CacheState::Cold { .. } | CacheState::Unknown => write_rate,
        };
        let decision = ResumeDecision {
            policy,
            choice,
            cache,
            context_tokens,
            limit_tokens: limits.limit(has_savepoint),
            has_savepoint,
            reopen_tokens: reopen_estimate(context_tokens, reopen_rate),
            fresh_tokens: fresh_estimate(
                self.startup_tokens(&self.prior_section()?),
                has_savepoint,
                write_rate,
            ),
        };
        self.journal("resume_decision", decision.event(false));
        Ok(Some(decision))
    }

    /// If [`Self::decide_resume`] chooses a fresh session, creates it with the configuration this
    /// agent runs with, links the two, and returns it. The prompt is still to be given to it.
    /// `customize` adds observers to the new agent, which does not take over those of this one. Nor
    /// does it take over a provider set with [`AgentBuilder::provider`]: unless `customize` sets
    /// it again, the new agent builds its provider from the configuration.
    ///
    /// An error means that the prompt must not be sent; this agent can go on.
    pub fn continue_if_cold(
        &mut self,
        policy: ColdPolicy,
        customize: impl FnOnce(AgentBuilder) -> AgentBuilder,
    ) -> Result<Option<(Agent, ResumeDecision)>, AgentError> {
        let Some(decision) = self.decide_resume(policy)? else {
            return Ok(None);
        };
        match decision.choice {
            ResumeChoice::Reopen => return Ok(None),
            ResumeChoice::Fail => {
                let or_fresh = if self.config().no_tools {
                    ""
                } else {
                    ", or --fresh to continue in a fresh session"
                };
                return Err(AgentError::Usage(format!(
                    "the session's {}, and its context of ~{} tokens is over the limit of {}; \
                     pass --full to resend it{or_fresh}",
                    decision.cache_text().unwrap_or_default(),
                    format_tokens(decision.context_tokens),
                    decision.limit_tokens,
                )));
            }
            ResumeChoice::Fresh => {}
        }
        // If it was continued before, that is counted, and the old link gives way to a new one.
        self.leave_chain()?;
        // A prompt that a stopped turn did not reach is in memory only, and this agent goes away.
        self.save_queued_messages()?;
        let dir = self.session().dir.clone();
        let root = dir.parent().unwrap_or(Path::new("/"));
        let builder = Agent::create(root, self.config().clone())
            .barehand_home(self.home())
            .user_home(self.user_home().map(Path::to_path_buf))
            .interactive(self.is_interactive())
            .continues(self.as_prior_session()?);
        let mut fresh = customize(builder).build()?;
        fresh.preload_shell();
        for note in last_undo_notes(self.items()) {
            fresh.queue_note(note.to_string());
        }
        let fresh_dir = fresh.session().dir.clone();
        if let Err(e) = update_session_json(&dir, |map| {
            map.insert(CONTINUED_IN.into(), dir_name(&fresh_dir).into());
        }) {
            // Its cost could not be found from here, so it must not be used.
            drop(fresh);
            Session::discard_fork(&fresh_dir);
            return Err(e.into());
        }
        Ok(Some((fresh, decision)))
    }

    /// Goes on with this session after `fresh`, which was to continue it by `decision`: counts
    /// what that has cost, and unlinks it. Can be called again after an error.
    pub fn take_back(
        &mut self,
        fresh: &Agent,
        decision: &ResumeDecision,
    ) -> Result<(), AgentError> {
        self.start()?;
        self.take_over_chain(&fresh.session().dir, fresh.meta())?;
        let undone = ResumeDecision {
            choice: ResumeChoice::Reopen,
            ..decision.clone()
        };
        self.journal("resume_decision", undone.event(true));
        Ok(())
    }

    /// The `<prior_session>` section of a session that continues this one.
    fn prior_section(&self) -> Result<String, AgentError> {
        let session = self.session();
        let meta = self.meta();
        Ok(format!(
            "<prior_session id=\"{}\" dir=\"{}\" transcript=\"{}\" journal=\"{}\" trace=\"{}\" \
             items=\"{}\" context_tokens=\"{}\" last_active=\"{}\">\n\
             The user's message continues this earlier session, whose conversation is not repeated \
             here. Before you act, read what you need of it from its files, without editing them. \
             They can be large, so search them or read them from the end. `transcript` is the \
             latest history. `journal` logs every message, command, and result, with full outputs \
             in log/outputs/. `trace` has each request as it was sent, including what was later \
             removed from the history. If `barehand` is installed, `barehand transcript digest \
             <dir>` prints a short version of `transcript` with the index of each item, and \
             `barehand trace body <dir> <n>` prints request <n> of `trace`, counted from 0.{}\n\
             </prior_session>",
            meta.session_id,
            session.dir.display(),
            session.transcript_path().display(),
            session.dir.join("log").join("journal.jsonl").display(),
            // Commands run in another directory than this process.
            std::path::absolute(default_trace_dir(self.home(), &meta.session_id))?.display(),
            self.items().len(),
            self.context_tokens(),
            utc_timestamp(meta.last_call_ts as u64),
            latest_savepoint(self.items())
                .map(|s| format!("\n\nIts latest savepoint:\n\n{s}"))
                .unwrap_or_default(),
        ))
    }

    fn as_prior_session(&self) -> Result<PriorSession, AgentError> {
        let session = self.session();
        let mut saved_settings: Map<String, Value> = read_optional_file(&session.config_path())?
            .and_then(|raw| serde_json::from_str(&raw).ok())
            .unwrap_or_default();
        saved_settings.retain(|key, _| SAVED_SETTINGS.contains(&key.as_str()));
        Ok(PriorSession {
            dir: session.dir.clone(),
            meta: self.meta().clone(),
            prompt: self.system_prompt().to_string(),
            section: self.prior_section()?,
            saved_settings,
        })
    }
}

pub(crate) fn dir_name(dir: &Path) -> String {
    dir.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn undo_notes_stay_in_their_order() {
        let note = |n: u32| format!("{UNDO_MARKER} {n}");
        let text = |text: String| json!({"type": "text", "text": text});
        let items = [
            json!({"role": "user", "content": note(0)}),
            json!({"role": "assistant", "content": "ok"}),
            json!({"role": "user", "content": note(1)}),
            // A switch to another provider joins messages.
            json!({"role": "user", "content": [
                text(note(2)), text("hi".to_string()), text(note(3))]}),
            json!({"role": "user", "content": note(4)}),
        ];
        assert_eq!(last_undo_notes(&items), [1, 2, 3, 4].map(note));
        assert_eq!(last_undo_notes(&items[..1]), [note(0)]);
        assert!(last_undo_notes(&items[..2]).is_empty());
    }

    #[test]
    fn finds_the_latest_savepoint_in_every_format() {
        let save = |n: u32| format!("{SAVEPOINT_MARKER}\ngoal {n}");
        for items in [
            json!([
                {"role": "assistant", "content": save(1)},
                {"role": "assistant", "content": save(2)},
                {"role": "assistant", "content": null, "tool_calls": []},
            ]),
            json!([
                {"role": "assistant", "content": [{"type": "text", "text": save(1)}]},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "hm"}, {"type": "text", "text": save(2)}]},
                {"role": "user", "content": [{"type": "text", "text": save(3)}]},
            ]),
            json!([
                {"type": "message", "role": "assistant",
                 "content": [{"type": "output_text", "text": save(2)}]},
                {"type": "function_call", "name": "bash"},
                {"type": "message", "role": "assistant", "content": [
                    {"type": "output_text", "text": format!("about {SAVEPOINT_MARKER}")}]},
            ]),
        ] {
            assert_eq!(latest_savepoint(items.as_array().unwrap()), Some(save(2)));
        }
        assert_eq!(latest_savepoint(&[]), None);
    }

    #[test]
    fn a_chain_ends_at_the_last_session_that_exists() {
        let root = tempfile::tempdir().unwrap();
        let dir = |name: &str| root.path().join(name);
        let link = |from: &str, to: &str| {
            std::fs::create_dir_all(dir(from).join(".state")).unwrap();
            std::fs::write(dir(from).join(".state/meta.json"), "{}").unwrap();
            update_session_json(&dir(from), |m| {
                m.insert("continued_in".into(), to.into());
            })
            .unwrap();
        };
        link("a", "b");
        link("b", "deleted");
        assert_eq!(end_of_chain(dir("a")), dir("b"));
        link("b", "../a");
        assert_eq!(end_of_chain(dir("a")), dir("b"));
        link("b", "a");
        assert_eq!(end_of_chain(dir("a")), dir("b"), "a loop ends");
        std::fs::write(dir("a").join("session.json"), "{oops").unwrap();
        assert_eq!(end_of_chain(dir("a")), dir("a"));

        // Other metadata stays.
        std::fs::write(
            dir("a").join("session.json"),
            r#"{"title": "t", "continued_in": "b"}"#,
        )
        .unwrap();
        forget_links(&dir("a")).unwrap();
        assert_eq!(continued_in(&dir("a")), None);
        let raw = std::fs::read_to_string(dir("a").join("session.json")).unwrap();
        assert!(raw.contains("\"title\": \"t\""), "{raw}");
    }

    /// The total is found from every session, whichever of them was used last.
    #[test]
    fn links_lead_to_the_session_that_counts() {
        let root = tempfile::tempdir().unwrap();
        let dir = |name: &str| root.path().join(name);
        let link = |from: &str, key: &str, to: &str| {
            std::fs::create_dir_all(dir(from).join(".state")).unwrap();
            std::fs::write(dir(from).join(".state/meta.json"), "{}").unwrap();
            update_session_json(&dir(from), |m| {
                m.insert(key.into(), to.into());
            })
            .unwrap();
        };
        let check = |last: &str| {
            for from in ["a", "b", "c"] {
                let found = follow(dir(from), &[CONTINUED_IN, COUNTED_IN]);
                assert_eq!(found, dir(last), "from {from}");
            }
        };
        link("c", "title", "last");
        link("a", CONTINUED_IN, "b");
        link("b", CONTINUED_IN, "c");
        check("c");
        // `a` is used again, then `b`.
        link("c", COUNTED_IN, "a");
        forget_links(&dir("a")).unwrap();
        check("a");
        link("a", COUNTED_IN, "b");
        forget_links(&dir("b")).unwrap();
        check("b");
        // Being counted elsewhere is no reason to open another session.
        assert_eq!(end_of_chain(dir("c")), dir("c"));
    }

    #[test]
    fn token_counts_have_a_unit_that_fits() {
        for (n, text) in [
            (0, "0"),
            (999, "999"),
            (1_000, "1k"),
            (1_499, "1k"),
            (1_500, "2k"),
            (999_499, "999k"),
            (999_999, "1000k"),
            (1_000_000, "1.0M"),
            (1_049_999, "1.0M"),
            (1_050_000, "1.1M"),
            (3_400_000, "3.4M"),
            (12_960_000, "13.0M"),
        ] {
            assert_eq!(format_tokens(n), text, "{n}");
        }
        assert!(format_tokens(u64::MAX).ends_with('M'));
    }

    #[test]
    fn the_report_names_the_reason_and_both_estimates() {
        let mut d = ResumeDecision {
            policy: ColdPolicy::Auto,
            choice: ResumeChoice::Fresh,
            cache: CacheState::Cold {
                secs_since: 11_000.0,
            },
            context_tokens: 310_000,
            limit_tokens: 100_000,
            has_savepoint: true,
            reopen_tokens: 620_000,
            fresh_tokens: 40_100,
        };
        assert_eq!(
            d.report(),
            "[harness] cache expired 3h ago; continued in a fresh session \
             (reopen ~620k tok, fresh ~40k tok)"
        );
        d.cache = CacheState::Cold { secs_since: 0.0 };
        assert!(d.report().contains("cache cannot be reused; continued"));
        d.cache = CacheState::Unknown;
        assert!(d.report().starts_with("[harness] continued"));
    }
}
