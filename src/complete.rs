//! `Tab` at the prompt: completes `/command`, skill names, and `@path`. Compiled only with the
//! `cli` feature.
//!
//! As in a shell, `Tab` adds what all matches have in common, and lists them below the prompt if
//! there are several. The next key closes the list and does what it always does.

use std::collections::BTreeSet;
use std::ffi::OsStr;
use std::io::{Read as _, Write as _};
use std::os::unix::fs::PermissionsExt as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Once, OnceLock, PoisonError, mpsc};
use std::time::{Duration, Instant};

use reedline::{
    ColumnarMenu, Completer, Editor, Menu, MenuEvent, Painter, Suggestion, UndoBehavior,
    menu_functions,
};
use unicode_width::UnicodeWidthStr;

use crate::agent::Agent;
use crate::attach::{CLOSING, OPENING, escape, expand, read_quoted, read_word};
use crate::cli::{builtin_names, is_builtin};
use crate::input::editor_rows;
use crate::markdown::{DIM, RESET, sanitize};
use crate::output::terminal_size;
use crate::session::{GitRoot, SkillPlaces};

/// How long the prompt waits for the matches. An editor that is to stop has to do so within 5 s.
const LIMIT: Duration = Duration::from_secs(2);

/// How long a folder is read, and how many of its entries, so that there is time left for `git`.
const SCAN_LIMIT: Duration = Duration::from_millis(500);
const SCAN_ENTRIES: usize = 50_000;

/// How much of [`LIMIT`] is left for what comes after `git`.
const AFTER_GIT: Duration = Duration::from_millis(200);

/// The most rows a list takes.
const LIST_ROWS: usize = 10;

/// Rows that are kept free for what else can be on the screen with the text and the list: the
/// separator, the line of a running tool call, and one below everything.
const OTHER_ROWS: usize = 4;

const INCOMPLETE: &str = "(not all files were looked at)";

/// What can be completed in a session.
#[derive(Clone)]
pub(crate) struct Completion {
    /// `None` if the session cannot use skills. The root is only looked up for a trusted folder.
    skills: Option<(SkillPlaces, GitRoot)>,
    workdir: PathBuf,
}

/// What `Tab` does.
#[derive(Debug, Default, PartialEq, Eq)]
struct Completed {
    /// `text` replaces what is from here to `end`, which can be behind the cursor. The cursor is
    /// after it then.
    start: usize,
    end: usize,
    text: String,
    /// What there is to choose from, if that is not clear yet.
    choices: Vec<String>,
    /// There may be more matches, so nothing is inserted.
    incomplete: bool,
}

/// An `@path` that is being typed.
struct Mention<'a> {
    /// Where the path starts in the text, after the `@` and `quote`.
    start: usize,
    raw: &'a str,
    /// The quote in front of it, which is not closed yet.
    quote: Option<char>,
}

struct Match {
    name: String,
    is_dir: bool,
}

impl Completion {
    /// Also starts to look up what `Tab` needs from other programs, so that it does not have to
    /// wait for them.
    pub(crate) fn new(agent: &Agent) -> Self {
        look_up_real_git();
        let skills = agent.skill_places().map(|places| {
            let root = match places.trust_root {
                Some(_) => agent.git_root(),
                None => GitRoot::default(),
            };
            (places, root)
        });
        Self {
            skills,
            workdir: agent.config().workdir.clone(),
        }
    }

    /// Completes `text` at the byte offset `cursor`.
    fn complete(&self, text: &str, cursor: usize, deadline: Instant) -> Option<Completed> {
        let before = &text[..cursor];
        if let Some(name) = command_name(text, before) {
            return self.command(name, text, cursor);
        }
        self.path(&mention(before)?, text, cursor, deadline)
    }

    fn command(&self, typed: &str, text: &str, cursor: usize) -> Option<Completed> {
        // A set, because several skills can have the same name.
        let mut names: BTreeSet<String> = builtin_names().map(str::to_string).collect();
        let skills = self
            .skills
            .iter()
            .flat_map(|(places, root)| places.names(root));
        // The command wins, also with a name that is not offered, such as `/quit`.
        names.extend(skills.filter(|name| !is_builtin(name)));
        // Others cannot be entered, see `command` in `cli.rs`.
        names.retain(|n| n.starts_with(typed) && !n.contains(char::is_whitespace) && is_plain(n));
        let names: Vec<String> = names.into_iter().collect();
        let mut name = common_prefix(&names)?.to_string();
        let after = &text[cursor..];
        let word = after.find(char::is_whitespace).unwrap_or(after.len());
        let mut end = trim_closing(text, cursor, cursor + word);
        let choices = if names.len() > 1 {
            end = cursor + overlap(&text[cursor..end], &name[typed.len()..]);
            names.iter().map(|n| format!("/{n}")).collect()
        } else {
            name.push_str(space_before(&text[end..]));
            Vec::new()
        };
        Some(Completed {
            start: cursor - typed.len(),
            end,
            text: name,
            choices,
            incomplete: false,
        })
    }

    fn path(
        &self,
        mention: &Mention,
        text: &str,
        cursor: usize,
        deadline: Instant,
    ) -> Option<Completed> {
        // The folder stays as it was typed.
        let name_at = mention.raw.rfind('/').map_or(0, |at| at + 1);
        let (folder, raw_name) = mention.raw.split_at(name_at);
        let folder = unquote(folder, mention.quote)?;
        if folder.contains("://") {
            return None;
        }
        let typed = unquote(raw_name, mention.quote)?;
        let (mut found, incomplete) = list(&self.workdir.join(expand(&folder)?), &typed, deadline);
        if mention.quote == Some('\'') {
            // There is no way to write it.
            found.retain(|m| !m.name.contains('\''));
        }
        found.sort_by(|a, b| a.name.cmp(&b.name));
        let start = mention.start + name_at;
        let shown = |m: &Match| format!("{}{}", m.name, if m.is_dir { "/" } else { "" });
        if incomplete {
            return Some(Completed {
                start,
                end: cursor,
                text: raw_name.to_string(),
                choices: found.iter().map(shown).collect(),
                incomplete,
            });
        }
        let names: Vec<&str> = found.iter().map(|m| m.name.as_str()).collect();
        let common = common_prefix(&names)?;
        let added = quoted(&common[typed.len()..], mention.quote);
        let mut end = name_end(mention, text, cursor, &added);
        let rest = &text[cursor..end];
        let after = &text[end..];
        let mut name = quoted(common, mention.quote);
        if folder.is_empty() && common == "~" {
            // A folder with this name. `~/` would be the home directory.
            name.insert_str(0, "./");
        }
        let mut choices = Vec::new();
        match &found[..] {
            [only] if only.is_dir => {
                if !after.starts_with('/') {
                    name.push('/');
                }
            }
            [_] => {
                let closing = mention.quote.filter(|q| !after.starts_with(*q));
                name.extend(closing);
                if closing.is_some() || mention.quote.is_none() {
                    name.push_str(space_before(after));
                }
            }
            _ => {
                if common == typed {
                    // It may have been escaped in another way.
                    name = raw_name.to_string();
                }
                end = cursor + overlap(rest, &added);
                choices = found.iter().map(shown).collect();
            }
        }
        Some(Completed {
            start,
            end,
            text: name,
            choices,
            incomplete,
        })
    }
}

/// The start of the name in a slash command, if the cursor, which follows `before`, is in it. As in
/// `cli.rs`, a command has one line.
fn command_name<'a>(text: &str, before: &'a str) -> Option<&'a str> {
    let name = before.trim_start().strip_prefix('/')?;
    (!name.contains(char::is_whitespace) && !text.trim().contains('\n')).then_some(name)
}

/// The `@path` at the end of `before`, found as in `attach.rs`.
fn mention(before: &str) -> Option<Mention<'_>> {
    let mut at = before.rfind('\n').map_or(0, |newline| newline + 1);
    let mut at_start = true;
    while let Some(c) = before[at..].chars().next() {
        at += c.len_utf8();
        if !(at_start && c == '@') {
            at_start = c.is_ascii_whitespace() || OPENING.contains(&c);
            continue;
        }
        let rest = &before[at..];
        let quote = rest.chars().next().filter(|c| matches!(c, '\'' | '"'));
        if let Some(quote) = quote {
            let Some((_, len)) = read_quoted(&rest[1..], quote) else {
                return Some(Mention {
                    start: at + 1,
                    raw: &rest[1..],
                    quote: Some(quote),
                });
            };
            // Only a part of the path may be quoted, as in `@"my notes"/a.txt`.
            if !rest[1 + len..].contains('/') {
                at += 1 + len;
                at_start = false;
                continue;
            }
        }
        let (_, len) = read_word(rest);
        if len == rest.len() {
            return Some(Mention {
                start: at,
                raw: rest,
                quote: None,
            });
        }
        at += len;
        at_start = false;
    }
    None
}

/// Where the name ends that the cursor is in: the last part of the path so far, not of the path that
/// follows. `added` is what the matches have after what is in front of the cursor.
fn name_end(mention: &Mention, text: &str, cursor: usize, added: &str) -> usize {
    let after = &text[cursor..];
    let Some(quote) = mention.quote else {
        let end = mention.start + read_word(&text[mention.start..]).1;
        let end = trim_closing(text, cursor, end.max(cursor));
        return cursor + text[cursor..end].find('/').unwrap_or(end - cursor);
    };
    let len = after.find([quote, '/', '\n']).unwrap_or(after.len());
    if added.starts_with(&after[..len]) {
        return cursor + len;
    }
    // The quote may belong to something else, so this only takes the rest of the word.
    cursor + after[..len].find(char::is_whitespace).unwrap_or(len)
}

/// `end` without the punctuation in front of it that is not a part of the word, but not before
/// `cursor`.
fn trim_closing(text: &str, cursor: usize, mut end: usize) -> usize {
    while let Some(c) = text[cursor..end].chars().next_back() {
        let start = end - c.len_utf8();
        if !CLOSING.contains(&c) || text[..start].ends_with('\\') {
            break;
        }
        end = start;
    }
    end
}

/// How much of `rest`, which follows the cursor, `added` has already. With several matches, only
/// that is replaced, so that nothing the user typed is lost.
fn overlap(rest: &str, added: &str) -> usize {
    if rest.starts_with(added) {
        added.len()
    } else if added.starts_with(rest) {
        rest.len()
    } else {
        0
    }
}

/// What `raw` stands for: a part of a path that was typed after `quote`, or without one.
fn unquote(raw: &str, quote: Option<char>) -> Option<String> {
    if let Some(quote) = quote {
        return read_quoted(&format!("{raw}{quote}"), quote).map(|(path, _)| path);
    }
    // The last backslash has nothing to escape yet.
    let backslashes = raw.len() - raw.trim_end_matches('\\').len();
    Some(read_word(&raw[..raw.len() - backslashes % 2]).0)
}

/// The reverse of [`unquote`].
fn quoted(name: &str, quote: Option<char>) -> String {
    match quote {
        None => escape(name),
        Some('"') => name.replace('\\', "\\\\").replace('"', "\\\""),
        Some(_) => name.to_string(),
    }
}

/// Whether `name` has nothing that could disguise it on the terminal, such as control characters. A
/// repository chooses the names of its files.
fn is_plain(name: &str) -> bool {
    sanitize(name) == name && !name.contains(char::is_control)
}

/// The space that ends a completed word, unless there is one, or punctuation that closes something.
fn space_before(after: &str) -> &'static str {
    if after.starts_with(char::is_whitespace) || after.starts_with(CLOSING) {
        ""
    } else {
        " "
    }
}

/// `None` if there are no `names`.
fn common_prefix<S: AsRef<str>>(names: &[S]) -> Option<&str> {
    let (first, rest) = names.split_first()?;
    let mut common = first.as_ref();
    for name in rest {
        let same = common
            .char_indices()
            .zip(name.as_ref().chars())
            .take_while(|((_, a), b)| a == b);
        let len = same.map(|((at, a), _)| at + a.len_utf8()).last();
        common = &common[..len.unwrap_or(0)];
    }
    Some(common)
}

/// The entries of `folder` whose names start with `typed`, without those that git ignores, and
/// whether some may be missing. Hidden ones only count if `typed` starts with a dot.
fn list(folder: &Path, typed: &str, deadline: Instant) -> (Vec<Match>, bool) {
    let Ok(entries) = std::fs::read_dir(folder) else {
        return (Vec::new(), false);
    };
    let scan_until = Instant::now() + SCAN_LIMIT;
    let mut found = Vec::new();
    let mut incomplete = false;
    for (n, entry) in entries.flatten().enumerate() {
        if n >= SCAN_ENTRIES || Instant::now() >= scan_until {
            incomplete = true;
            break;
        }
        let Ok(name) = entry.file_name().into_string() else {
            continue;
        };
        if !name.starts_with(typed)
            || name == ".git"
            || (name.starts_with('.') && !typed.starts_with('.'))
            || !is_plain(&name)
        {
            continue;
        }
        let is_dir = entry.file_type().is_ok_and(|t| {
            t.is_dir()
                || (t.is_symlink() && std::fs::metadata(entry.path()).is_ok_and(|m| m.is_dir()))
        });
        found.push(Match { name, is_dir });
    }
    if !found.is_empty() {
        match ignored(folder, &found, deadline) {
            Some(ignored) => found.retain(|m| !ignored.contains(&m.name)),
            None => incomplete = true,
        }
    }
    (found, incomplete)
}

/// Those of `entries` in `folder` that git ignores: none outside of a repository, or without git.
/// `None` if git is not done at the `deadline`.
fn ignored(folder: &Path, entries: &[Match], deadline: Instant) -> Option<BTreeSet<String>> {
    let names = entries.iter().map(|m| m.name.as_str());
    let matching = check_ignore(folder, &["--no-index"], names, deadline)?;
    if matching.is_empty() {
        return Some(matching);
    }
    // Tracked files are not ignored. Only for these, because git compares each name with the whole
    // index, which takes seconds for a large folder of a large repository.
    let names = matching.iter().map(String::as_str);
    check_ignore(folder, &[], names, deadline)
}

/// The `names` in `folder` that `git check-ignore` reports. See [`ignored`].
fn check_ignore<'a>(
    folder: &Path,
    options: &[&str],
    names: impl Iterator<Item = &'a str>,
    deadline: Instant,
) -> Option<BTreeSet<String>> {
    // With `./`, no name is taken for pathspec magic.
    let input: String = names.map(|name| format!("./{name}\0")).collect();
    let start = |git: &Path| {
        Command::new(git)
            .args([
                "-c",
                "core.fsmonitor=false",
                "check-ignore",
                "-z",
                "--stdin",
            ])
            .args(options)
            // In a partial clone, git could run a command from the configuration of the repository
            // to get a missing `.gitignore`.
            .env("GIT_NO_LAZY_FETCH", "1")
            .env("GIT_OPTIONAL_LOCKS", "0")
            .current_dir(folder)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
    };
    // The real one may be gone since, for example after an update of Xcode.
    let real = REAL_GIT.get().and_then(|git| start(git).ok());
    let Some(mut child) = real.or_else(|| start(Path::new("git")).ok()) else {
        return Some(BTreeSet::new());
    };
    let mut stdin = child.stdin.take().expect("it is piped");
    let mut stdout = child.stdout.take().expect("it is piped");
    std::thread::spawn(move || {
        // It fails if git has ended, as it does outside of a repository.
        let _ = stdin.write_all(input.as_bytes());
    });
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let mut output = Vec::new();
        let _ = stdout.read_to_end(&mut output);
        let _ = tx.send(output);
    });
    let output = rx.recv_timeout(deadline.saturating_duration_since(Instant::now()));
    if output.is_err() {
        let _ = child.kill();
    }
    let _ = child.wait();
    let output = output.ok()?;
    let names = output.split(|b| *b == 0).filter_map(|name| {
        let name = std::str::from_utf8(name).ok()?;
        name.strip_prefix("./").map(str::to_string)
    });
    Some(names.collect())
}

/// The git that Apple's `/usr/bin/git` runs, once [`look_up_real_git`] has found it.
static REAL_GIT: OnceLock<PathBuf> = OnceLock::new();

/// On macOS, `/usr/bin/git` looks for the real one each time, which can take longer than the rest.
/// If it is the `git` in `PATH`, this finds the real one on another thread, once per process.
fn look_up_real_git() {
    static ONCE: Once = Once::new();
    if !cfg!(target_os = "macos") {
        return;
    }
    ONCE.call_once(|| {
        std::thread::spawn(|| {
            let path = std::env::var_os("PATH").unwrap_or_default();
            if is_apples_git(&path)
                && let Some(git) = real_git()
            {
                let _ = REAL_GIT.set(git);
            }
        });
    });
}

/// Whether `git` is `/usr/bin/git` with this `PATH`.
fn is_apples_git(path: &OsStr) -> bool {
    let is_program = |file: &Path| {
        std::fs::metadata(file).is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
    };
    let first = std::env::split_paths(path)
        .map(|dir| dir.join("git"))
        // What a relative one has depends on the folder git is started in.
        .find(|git| git.is_relative() || is_program(git));
    first.is_some_and(|git| git == Path::new("/usr/bin/git"))
}

fn real_git() -> Option<PathBuf> {
    let mut xcrun = Command::new("xcrun");
    // Out of reach of `Ctrl-C`, which stops a turn. There is no second try.
    crate::bash::own_group(&mut xcrun);
    found_by_xcrun(&xcrun.args(["-f", "git"]).output().ok()?)
}

fn found_by_xcrun(output: &Output) -> Option<PathBuf> {
    let git = PathBuf::from(std::str::from_utf8(&output.stdout).ok()?.trim_end());
    (output.status.success() && git.is_absolute() && git.is_file()).then_some(git)
}

// ----- the list below the prompt -----

/// What the editor and the list share.
#[derive(Default)]
pub(crate) struct Shared {
    /// `None` until there is a session.
    pub completion: Mutex<Option<Completion>>,
    /// The list is on the screen.
    pub open: AtomicBool,
    /// A lookup is running, maybe one that nobody waits for any more.
    busy: AtomicBool,
}

/// `reedline` has menus of its own, but in those `Enter` picks an entry instead of sending the
/// message. This one does the completion when it is activated, and is active only while it shows
/// a list.
pub(crate) struct CompletionList {
    shared: Arc<Shared>,
    /// Goes in front of the text while the list is there.
    marker: String,
    choices: Vec<String>,
    incomplete: bool,
    rows: Vec<String>,
}

impl CompletionList {
    pub(crate) const NAME: &str = "completion";

    pub(crate) fn new(shared: Arc<Shared>, marker: String) -> Self {
        Self {
            shared,
            marker,
            choices: Vec::new(),
            incomplete: false,
            rows: Vec::new(),
        }
    }

    fn lay_out(&mut self, editor: &Editor) {
        let (columns, rows) = terminal_size();
        let used = editor_rows(editor.get_buffer(), columns) + OTHER_ROWS;
        let room = rows.saturating_sub(used).min(LIST_ROWS);
        self.rows = lay_out(&self.choices, self.incomplete, columns, room);
    }
}

impl Menu for CompletionList {
    fn name(&self) -> &str {
        Self::NAME
    }

    fn indicator(&self) -> &str {
        &self.marker
    }

    fn is_active(&self) -> bool {
        self.shared.open.load(Ordering::SeqCst)
    }

    /// Everything but the activation closes the list.
    fn menu_event(&mut self, _: MenuEvent) {
        self.shared.open.store(false, Ordering::SeqCst);
    }

    fn can_quick_complete(&self) -> bool {
        false
    }

    /// `reedline` calls this when the menu is activated.
    fn can_partially_complete(
        &mut self,
        _: bool,
        editor: &mut Editor,
        _: &mut dyn Completer,
    ) -> bool {
        let completion = self.shared.completion.lock();
        let completion = completion.unwrap_or_else(PoisonError::into_inner).clone();
        let Some(completion) = completion else {
            return false;
        };
        let text = editor.get_buffer().to_string();
        // The only way to learn where the cursor is.
        let menu = ColumnarMenu::default();
        let (_, cursor) =
            menu_functions::resolve_completer_input(editor, &mut None, menu.settings());
        if self.shared.busy.swap(true, Ordering::SeqCst) {
            // The file system does not answer. Another thread would get stuck as well.
            return false;
        }
        let (tx, rx) = mpsc::channel();
        let shared = self.shared.clone();
        // On a thread, because nothing limits how long a file system takes.
        std::thread::spawn(move || {
            let deadline = Instant::now() + LIMIT - AFTER_GIT;
            let done = completion.complete(&text, cursor, deadline);
            shared.busy.store(false, Ordering::SeqCst);
            let _ = tx.send(done);
        });
        let Ok(Some(done)) = rx.recv_timeout(LIMIT) else {
            return false;
        };
        let after = done.start + done.text.len();
        let changed = after != cursor || editor.get_buffer()[done.start..done.end] != done.text;
        if changed {
            // `menu_functions::replace_in_buffer` takes the cursor to be at the end of what it
            // replaces.
            editor.edit_buffer(
                |buffer| {
                    buffer.replace_range(done.start..done.end, &done.text);
                    buffer.set_insertion_point(after);
                },
                UndoBehavior::CreateUndoPoint,
            );
        }
        self.choices = done.choices;
        self.incomplete = done.incomplete;
        self.lay_out(editor);
        self.shared
            .open
            .store(!self.rows.is_empty(), Ordering::SeqCst);
        changed
    }

    fn update_values(&mut self, _: &mut Editor, _: &mut dyn Completer) {}

    /// Called before the list is drawn. The terminal may have another size than the last time.
    fn update_working_details(&mut self, editor: &mut Editor, _: &mut dyn Completer, _: &Painter) {
        self.lay_out(editor);
    }

    fn replace_in_buffer(&self, _: &mut Editor) {}

    fn menu_required_lines(&self, _: u16) -> u16 {
        self.min_rows()
    }

    fn menu_string(&self, available_lines: u16, use_ansi_coloring: bool) -> String {
        let shown = self.rows.len().min(available_lines.into());
        let rows = self.rows[..shown].join("\r\n");
        if use_ansi_coloring {
            format!("{DIM}{rows}{RESET}")
        } else {
            rows
        }
    }

    fn min_rows(&self) -> u16 {
        // At most `LIST_ROWS`.
        self.rows.len() as u16
    }

    fn get_values(&self) -> &[Suggestion] {
        &[]
    }
}

/// `choices` in columns, read from top to bottom, in at most `room` rows. The last row says what is
/// missing. One column of the terminal stays free.
fn lay_out(choices: &[String], incomplete: bool, columns: usize, room: usize) -> Vec<String> {
    const GAP: usize = 2;
    let line = columns.saturating_sub(1).max(1);
    let names: Vec<String> = choices.iter().map(|c| cut(&sanitize(c), line)).collect();
    let widest = names.iter().map(|n| n.width()).max().unwrap_or(0);
    let across = ((line + GAP) / (widest + GAP)).max(1);
    let all_fit = names.len().div_ceil(across) + usize::from(incomplete) <= room;
    let grid = if all_fit {
        names.len().div_ceil(across)
    } else {
        room.saturating_sub(1)
    };
    let shown = names.len().min(grid * across);
    let mut rows: Vec<String> = (0..grid)
        .map(|row| {
            let cells = names[..shown].iter().skip(row).step_by(grid);
            let row: String = cells
                .map(|n| format!("{n}{}", " ".repeat(widest + GAP - n.width())))
                .collect();
            row.trim_end().to_string()
        })
        .collect();
    let missing = names.len() - shown;
    if room > 0 && missing > 0 {
        let note = if incomplete { INCOMPLETE } else { "" };
        let last = format!("... and {missing} more {note}");
        rows.push(cut(last.trim_end(), line));
    } else if room > 0 && incomplete {
        rows.push(cut(INCOMPLETE, line));
    }
    rows
}

/// The start of `text` that fits into `width` columns.
fn cut(text: &str, width: usize) -> String {
    if text.width() <= width {
        return text.to_string();
    }
    let mut out = String::new();
    for c in text.chars() {
        out.push(c);
        if out.width() + 3 > width {
            out.pop();
            break;
        }
    }
    out + &"...".chars().take(width).collect::<String>()
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    /// The text after `Tab`, with `|` as the cursor, and the choices.
    fn tab(dir: &Path, text: &str) -> (String, Vec<String>) {
        let completion = Completion {
            skills: None,
            workdir: dir.to_path_buf(),
        };
        let cursor = text.find('|').expect("a cursor");
        let text = text.replacen('|', "", 1);
        // Longer than at the prompt, for a busy machine.
        let deadline = Instant::now() + Duration::from_secs(30);
        let Some(done) = completion.complete(&text, cursor, deadline) else {
            return (format!("{}|{}", &text[..cursor], &text[cursor..]), vec![]);
        };
        assert!(!done.incomplete);
        let before = format!("{}{}|", &text[..done.start], done.text);
        (before + &text[done.end..], done.choices)
    }

    fn folder(files: &[&str]) -> TempDir {
        let dir = TempDir::new().unwrap();
        for file in files {
            let path = dir.path().join(file);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            if !file.ends_with('/') {
                std::fs::write(path, "").unwrap();
            }
        }
        dir
    }

    #[test]
    fn commands_are_completed_only_where_they_can_be() {
        let dir = folder(&["cost.txt"]);
        let done = |text: &str| tab(dir.path(), text);
        for (text, expected) in [
            ("/hel|", "/help |"),
            ("  /hel|", "  /help |"),
            ("/hel| x", "/help| x"),
            ("/res|", "/resume |"),
            // Not a command.
            ("/bogus|", "/bogus|"),
            ("see /hel|", "see /hel|"),
            ("/hel|\nmore", "/hel|\nmore"),
            ("/model o|", "/model o|"),
            ("hel|", "hel|"),
            ("|", "|"),
        ] {
            assert_eq!(done(text), (expected.to_string(), vec![]), "{text}");
        }
        let choices = ["/compact", "/context", "/cost"].map(String::from);
        assert_eq!(done("/c|"), ("/co|".to_string(), choices.to_vec()));
        assert_eq!(done("/|").1.len(), builtin_names().count());
    }

    #[test]
    fn a_skill_with_any_name_of_a_command_is_not_offered() {
        let dir = folder(&[]);
        for name in ["quit", "cost", "quiz"] {
            let skill = dir.path().join("skills").join(name);
            std::fs::create_dir_all(&skill).unwrap();
            let text = format!("---\nname: {name}\ndescription: d\n---\n");
            std::fs::write(skill.join("SKILL.md"), text).unwrap();
        }
        let places = SkillPlaces {
            workdir: dir.path().to_path_buf(),
            user_home: None,
            barehand_home: dir.path().to_path_buf(),
            trust_root: None,
        };
        let completion = Completion {
            skills: Some((places, GitRoot::default())),
            workdir: dir.path().to_path_buf(),
        };
        let done = |text: &str| completion.complete(text, text.len(), Instant::now());
        assert_eq!(done("/quit"), None);
        assert_eq!(done("/qui").unwrap().text, "quiz ");
        assert_eq!(done("/cos").unwrap().text, "cost ");
    }

    #[test]
    fn paths_are_completed_as_they_have_to_be_written() {
        let dir = folder(&[
            "src/main.rs",
            "src/markdown.rs",
            "my notes/a b.txt",
            "it's.txt",
            "say \"x\".txt",
            "größe.txt",
            ".hidden",
            "$HOME.txt",
            "zz\u{202e}gnp.sh",
            "zz\x1b[2J",
        ]);
        let done = |text: &str| tab(dir.path(), text);
        for (text, expected) in [
            ("@sr|", "@src/|"),
            ("read (@sr|", "read (@src/|"),
            ("a\n@sr|", "a\n@src/|"),
            ("@src/mai|", "@src/main.rs |"),
            ("@src/mai| now", "@src/main.rs| now"),
            ("(@src/mai|)", "(@src/main.rs|)"),
            ("@src/mai|, then", "@src/main.rs|, then"),
            ("@./src/mai|", "@./src/main.rs |"),
            ("@my|", "@my\\ notes/|"),
            ("@my\\|", "@my\\ notes/|"),
            ("@my\\ no|", "@my\\ notes/|"),
            ("@my\\ notes/a|", "@my\\ notes/a\\ b.txt |"),
            ("@\"my notes/a|", "@\"my notes/a b.txt\" |"),
            ("@\"my notes/a|\"", "@\"my notes/a b.txt|\""),
            ("@'my notes/a b|", "@'my notes/a b.txt' |"),
            ("@\"my n|", "@\"my notes/|"),
            ("@it|", "@it\\'s.txt |"),
            ("@'it|", "@'it|"),
            ("@\"say|", "@\"say \\\"x\\\".txt\" |"),
            ("@gr|", "@größe.txt |"),
            ("@.h|", "@.hidden |"),
            ("@$|", "@\\$HOME.txt |"),
            ("@\"my notes\"/a|", "@\"my notes\"/a\\ b.txt |"),
            ("@'my notes'/|", "@'my notes'/a\\ b.txt |"),
            ("@\"my notes\"|", "@\"my notes\"|"),
            ("@\"my notes\" a/b @sr|", "@\"my notes\" a/b @src/|"),
            ("@\"my notes\" @sr|", "@\"my notes\" @src/|"),
            // Not a path.
            ("a@sr|", "a@sr|"),
            ("@src |", "@src |"),
            ("@none|", "@none|"),
            // A name that would look like another one.
            ("@zz|", "@zz|"),
            ("@http://sr|", "@http://sr|"),
        ] {
            assert_eq!(done(text), (expected.to_string(), vec![]), "{text}");
        }
        let choices = vec!["main.rs".to_string(), "markdown.rs".to_string()];
        assert_eq!(done("@src/|"), ("@src/ma|".to_string(), choices.clone()));
        assert_eq!(done("@src/ma|"), ("@src/ma|".to_string(), choices));
        let all = done("@|").1;
        assert!(all.contains(&"src/".to_string()) && !all.contains(&".hidden".to_string()));
    }

    #[test]
    fn a_name_is_completed_from_its_middle() {
        let dir = folder(&[
            "src/main.rs",
            "my notes/a b.txt",
            "my notes/a c.txt",
            "it's (1).txt",
        ]);
        let done = |text: &str| tab(dir.path(), text);
        for (text, expected) in [
            ("/res|ume", "/resume |"),
            ("/res|ume abc", "/resume| abc"),
            ("/res|et", "/resume |"),
            ("@s|rc/main.rs", "@src|/main.rs"),
            ("@src/m|ain.rs now", "@src/main.rs| now"),
            ("(@src/m|ain.rs).", "(@src/main.rs|)."),
            ("@m|y\\ notes/a", "@my\\ notes|/a"),
            ("@it|\\'s\\ \\(1\\).txt", "@it\\'s\\ \\(1\\).txt |"),
            ("@\"m|y notes/a\"", "@\"my notes|/a\""),
            ("@\"src/m|ain.rs\" now", "@\"src/main.rs|\" now"),
            ("@'my| notes'", "@'my notes/|'"),
            // The quote after the cursor opens another word.
            ("@\"src/m| and \"x\"", "@\"src/main.rs\"| and \"x\""),
        ] {
            assert_eq!(done(text), (expected.to_string(), vec![]), "{text}");
        }
        // With several matches, nothing is lost.
        for (text, expected, matches) in [
            ("/c|ost", "/co|st", 3),
            ("/c|xyz", "/co|xyz", 3),
            ("/re|set", "/re|set", 2),
            ("@my\\ notes/|a", "@my\\ notes/a\\ |", 2),
            ("@\"my notes/| b\"", "@\"my notes/a | b\"", 2),
        ] {
            let (text, choices) = (text, done(text));
            assert_eq!(choices.0, expected, "{text}");
            assert_eq!(choices.1.len(), matches, "{text}");
        }
    }

    #[test]
    fn a_folder_named_like_the_home_directory_is_not_mistaken_for_it() {
        let dir = folder(&["~/zz.png"]);
        let done = |text: &str| tab(dir.path(), text).0;
        assert_eq!(done("@|"), "@./\\~/|");
        assert_eq!(done("@~|"), "@./\\~/|");
        assert_eq!(done("@\"~|"), "@\"./~/|");
        assert_eq!(done("@./\\~/|"), "@./\\~/zz.png |");
    }

    /// What is inserted has to name the file when the message is sent.
    #[test]
    fn a_completed_path_is_read_back() {
        for name in [
            "a b.png",
            "it's.png",
            "a\"b\\c.png",
            "x (1) & $y;`z`.png",
            "~é…,.png",
        ] {
            let dir = folder(&[name]);
            for opening in ["@", "@\"", "@'"] {
                if opening == "@'" && name.contains('\'') {
                    continue;
                }
                let (text, _) = tab(dir.path(), &format!("{opening}|"));
                let text = text.replace('|', "");
                let (path, _) = read_word(&text[1..]);
                assert_eq!(path, name, "{text}");
            }
        }
    }

    #[test]
    fn ignored_files_are_left_out() {
        let dir = folder(&[
            "build/out.txt",
            "built.txt",
            "b.log",
            "sub/b.tmp",
            "sub/bc",
            ".git2",
        ]);
        let git = |args: &[&str]| {
            let done = Command::new("git")
                .args(args)
                .current_dir(dir.path())
                .output();
            assert!(done.unwrap().status.success());
        };
        git(&["init", "-q"]);
        std::fs::write(dir.path().join(".gitignore"), "build/\n*.log\n").unwrap();
        std::fs::write(dir.path().join("sub/.gitignore"), "*.tmp\n").unwrap();
        // A tracked file is not ignored.
        std::fs::write(dir.path().join("kept.log"), "").unwrap();
        git(&["add", "-f", "kept.log"]);
        // It must not run.
        let hook = format!("touch '{}'; false", dir.path().join("ran").display());
        git(&["config", "core.fsmonitor", &hook]);
        let done = |text: &str| tab(dir.path(), text);
        assert_eq!(done("@b|"), ("@built.txt |".to_string(), vec![]));
        assert_eq!(done("@k|"), ("@kept.log |".to_string(), vec![]));
        assert_eq!(done("@sub/b|"), ("@sub/bc |".to_string(), vec![]));
        assert_eq!(done("@build/|"), ("@build/|".to_string(), vec![]));
        let choices = vec![".git2".to_string(), ".gitignore".to_string()];
        assert_eq!(done("@.g|"), ("@.git|".to_string(), choices));
        assert!(!dir.path().join("ran").exists());
    }

    #[test]
    fn apples_git_is_only_replaced_if_it_is_the_one_in_path() {
        let dir = folder(&["own/git", "data/git", "empty/"]);
        let own = dir.path().join("own/git");
        std::fs::set_permissions(&own, std::fs::Permissions::from_mode(0o755)).unwrap();
        let has = |dirs: &[&str]| {
            let dirs = dirs.iter().map(|d| match d.strip_prefix("tmp/") {
                Some(name) => dir.path().join(name),
                None => PathBuf::from(d),
            });
            is_apples_git(&std::env::join_paths(dirs).unwrap())
        };
        assert!(!has(&["tmp/own", "/usr/bin"]));
        assert!(!has(&["bin", "/usr/bin"]));
        assert!(!has(&["", "/usr/bin"]));
        assert!(!has(&["tmp/empty"]));
        // There may be none in a Linux container.
        let there = Path::new("/usr/bin/git").exists();
        assert_eq!(has(&["/usr/bin", "tmp/own"]), there);
        assert_eq!(has(&["tmp/empty", "tmp/data", "/usr/bin/"]), there);
    }

    #[test]
    fn only_a_git_that_xcrun_really_found_is_used() {
        let dir = folder(&["git"]);
        let git = dir.path().join("git");
        let found = |code: i32, path: &Path| {
            found_by_xcrun(&Output {
                status: std::os::unix::process::ExitStatusExt::from_raw(code << 8),
                stdout: format!("{}\n", path.display()).into_bytes(),
                stderr: Vec::new(),
            })
        };
        assert_eq!(found(0, &git), Some(git.clone()));
        assert_eq!(found(1, &git), None);
        assert_eq!(found(0, &dir.path().join("none")), None);
        assert_eq!(found(0, dir.path()), None);
        // There is such a file in the folder the tests run in.
        assert_eq!(found(0, Path::new("Cargo.toml")), None);
        assert_eq!(found(0, Path::new("")), None);
    }

    /// `git` gets no time here. A match may be missing or ignored then, so nothing is inserted.
    #[test]
    fn nothing_is_inserted_when_there_is_no_time() {
        let dir = folder(&["one"]);
        let completion = Completion {
            skills: None,
            workdir: dir.path().to_path_buf(),
        };
        let done = completion.complete("@o", 2, Instant::now()).unwrap();
        let expected = Completed {
            start: 1,
            end: 2,
            text: "o".to_string(),
            choices: vec!["one".to_string()],
            incomplete: true,
        };
        assert_eq!(done, expected);
    }

    #[test]
    fn the_list_fits_the_terminal() {
        let names = |n: usize| (0..n).map(|i| format!("f{i}")).collect::<Vec<_>>();
        // 3 columns of 2, and gaps of 2.
        assert_eq!(lay_out(&names(5), false, 11, 10), ["f0  f2  f4", "f1  f3"]);
        assert_eq!(
            lay_out(&names(9), false, 11, 2),
            ["f0  f1  f2", "... and..."]
        );
        assert_eq!(lay_out(&names(2), true, 80, 10), ["f0  f1", INCOMPLETE]);
        assert_eq!(lay_out(&[], true, 80, 10), [INCOMPLETE]);
        let last = lay_out(&names(99), true, 80, 2).pop().unwrap();
        assert_eq!(last, format!("... and 83 more {INCOMPLETE}"));
        assert!(lay_out(&[], false, 80, 10).is_empty());
        assert!(lay_out(&names(3), true, 80, 0).is_empty());
        let long = vec!["x".repeat(50), "y\x1b[2J".to_string()];
        assert_eq!(lay_out(&long, false, 10, 5), ["xxxxxx...", "y"]);
    }
}
