//! Images in what the user types: `@path` and dropped paths in a message, and the image on the
//! clipboard. Compiled only with the `cli` feature.

use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use barehand_core::images::sniff_image_mime;

use crate::message::{ImageError, ImageReader, UserMessage};

/// How long the clipboard tools may take together. The editor waits for it, and an editor that is to stop
/// has to do so within 5 s.
const CLIPBOARD_LIMIT: Duration = Duration::from_secs(3);

/// The most that is read from the clipboard tool. `osascript` prints two characters per byte.
const CLIPBOARD_BYTES: u64 = 256 * 1024 * 1024;

/// The longest path that is looked for, in bytes. Without a limit, a long text without spaces would
/// take very long.
const LONGEST_WORD: usize = 4096;

/// What a path can follow without a space.
pub(crate) const OPENING: &[char] = &[
    '(', '[', '{', '“', '‘', '„', '«', '‹', '（', '［', '「', '『', '【', '《',
];

/// What can follow a path without being a part of it.
pub(crate) const CLOSING: &[char] = &[
    '.', ',', ';', ':', '!', '?', ')', ']', '}', '\'', '"', '”', '’', '“', '»', '›', '…', '，',
    '。', '、', '；', '：', '！', '？', '）', '」', '』', '】',
];

/// Extensions that mark a path as that of an image. Those after the first five are not supported,
/// which the user should hear about.
const EXTENSIONS: [&str; 13] = [
    "png", "jpg", "jpeg", "gif", "webp", "bmp", "tif", "tiff", "heic", "heif", "avif", "ico", "svg",
];

/// `text` as a message with the images it names. The text stays as it is.
pub(crate) fn message(text: &str, reader: &ImageReader) -> Result<UserMessage, ImageError> {
    reader.message(text, image_paths(text, &reader.workdir))
}

/// Whether `text` starts with the path of an image, as when a file is dropped on an empty
/// prompt. It is not a slash command then.
pub(crate) fn starts_with_image(text: &str, workdir: &Path) -> bool {
    let (word, _) = read_word(text);
    image_path(&word, false, workdir).is_some()
}

/// The images named in `text`, each once: `@path`, and absolute paths of files that exist, which
/// is what terminals insert for a dropped file. Both can be quoted or escaped as in a shell. Markdown
/// code is left out.
fn image_paths(text: &str, workdir: &Path) -> Vec<String> {
    let mut found: Vec<String> = Vec::new();
    let mut add = |path: String| {
        if !found.contains(&path) {
            found.push(path);
        }
    };
    let mut at_start = true;
    let mut line_start = 0;
    let mut at = 0;
    while let Some(c) = text[at..].chars().next() {
        let rest = &text[at..];
        if c == '`' {
            let indent = &text[line_start..at];
            let fence = (indent.len() <= 3 && indent.bytes().all(|b| b == b' '))
                .then(|| fence_len(rest))
                .flatten();
            let len = fence.unwrap_or_else(|| span_len(rest));
            if let Some(newline) = rest[..len].rfind('\n') {
                line_start = at + newline + 1;
            }
            at += len;
            // A block ends with its line.
            at_start = fence.is_some();
            continue;
        }
        let name = rest.strip_prefix('@');
        if at_start && (name.is_some() || is_absolute(rest.trim_start_matches(['\'', '"']))) {
            let (word, len) = read_word(name.unwrap_or(rest));
            if let Some(path) = image_path(&word, name.is_some(), workdir) {
                add(path);
                at += len + usize::from(name.is_some());
                at_start = false;
                continue;
            }
        }
        if at_start
            && matches!(c, '\'' | '"')
            && let Some(path) = quoted_mention(&rest[1..], c, workdir)
        {
            add(path);
        }
        if c == '\n' {
            line_start = at + 1;
        }
        // Not any Unicode space: the names of macOS screenshots have a narrow one.
        at_start = c.is_ascii_whitespace() || OPENING.contains(&c);
        at += c.len_utf8();
    }
    found
}

/// The image in `"@my shot.png"` or `"@shot.png is wrong"`; `text` follows the opening `quote`. Only
/// if there is such a file: code has strings like `"@/assets/logo.png"`.
fn quoted_mention(text: &str, quote: char, workdir: &Path) -> Option<String> {
    let name = text.strip_prefix('@')?;
    let quoted = read_quoted(within_limit(name), quote).map(|(quoted, _)| quoted);
    [quoted, Some(read_word(name).0)]
        .into_iter()
        .flatten()
        .filter_map(|word| image_path(&word, true, workdir))
        .find(|path| workdir.join(path).is_file())
}

/// How many backquotes `text` starts with.
fn ticks(text: &str) -> usize {
    text.len() - text.trim_start_matches('`').len()
}

/// The length of the fenced code block that starts a line with `text`, if there is one. It ends with
/// a line of at least as many backquotes and nothing else, or with the text.
fn fence_len(text: &str) -> Option<usize> {
    let fence = ticks(text);
    let (info, _) = text[fence..]
        .split_once('\n')
        .unwrap_or((&text[fence..], ""));
    if fence < 3 || info.contains('`') {
        return None;
    }
    let mut len = 0;
    for (number, line) in text.split_inclusive('\n').enumerate() {
        len += line.len();
        let code = line.trim_start_matches(' ');
        let closing = ticks(code);
        if number > 0
            && line.len() - code.len() <= 3
            && closing >= fence
            && code[closing..].trim().is_empty()
        {
            break;
        }
    }
    Some(len)
}

/// The length of the inline code at the start of `text`, up to exactly as many backquotes on the same
/// line. Without them, the first ones are ordinary text.
fn span_len(text: &str) -> usize {
    let opening = ticks(text);
    let mut at = opening;
    // Looking for the end of the line first would read a long line again for each span in it.
    while let Some(next) = text[at..].find(['`', '\n']) {
        at += next;
        let closing = ticks(&text[at..]);
        if closing == 0 {
            break;
        }
        at += closing;
        if closing == opening {
            return at;
        }
    }
    opening
}

/// Whether `word` starts like the path of a dropped file.
fn is_absolute(word: &str) -> bool {
    ["/", "~/", "file://"].iter().any(|p| word.starts_with(p))
}

/// The start of `text`, up to [`LONGEST_WORD`].
fn within_limit(text: &str) -> &str {
    let end = (0..=LONGEST_WORD.min(text.len()))
        .rfind(|end| text.is_char_boundary(*end))
        .unwrap_or(0);
    &text[..end]
}

/// The shell word at the start of `text`, without its quotes and backslashes, and its length in
/// `text`. A quote without its counterpart on the line, or within a word, is an ordinary
/// character.
pub(crate) fn read_word(text: &str) -> (String, usize) {
    let text = within_limit(text);
    let mut word = String::new();
    let mut at = 0;
    let mut may_quote = true;
    while let Some(c) = text[at..]
        .chars()
        .next()
        .filter(|c| !c.is_ascii_whitespace())
    {
        let after = &text[at + c.len_utf8()..];
        let quoted = (may_quote && matches!(c, '\'' | '"'))
            .then(|| read_quoted(after, c))
            .flatten();
        let escaped = after.chars().next().filter(|e| c == '\\' && *e != '\n');
        if let Some((quoted, len)) = quoted {
            word.push_str(&quoted);
            at += 1 + len;
        } else if let Some(escaped) = escaped {
            word.push(escaped);
            at += 1 + escaped.len_utf8();
            // `'it'\''s.png'` is how a shell quotes an apostrophe.
            may_quote = true;
        } else {
            word.push(c);
            at += c.len_utf8();
            may_quote = false;
        }
    }
    (word, at)
}

/// What is in front of the closing `quote`, and the length up to and including that.
pub(crate) fn read_quoted(text: &str, quote: char) -> Option<(String, usize)> {
    let mut quoted = String::new();
    let mut chars = text.char_indices().peekable();
    while let Some((at, c)) = chars.next() {
        match c {
            '\n' => return None,
            c if c == quote => return Some((quoted, at + 1)),
            '\\' if quote == '"' => match chars.next_if(|(_, c)| matches!(c, '"' | '\\')) {
                Some((_, escaped)) => quoted.push(escaped),
                None => quoted.push('\\'),
            },
            c => quoted.push(c),
        }
    }
    None
}

/// The path to attach for `word`, if it is meant as an image. After an `@` (`named`), one with
/// the extension of an image is, also if there is no such file, so that a typing error is noticed.
/// Punctuation that follows the path is left out.
fn image_path(word: &str, named: bool, workdir: &Path) -> Option<String> {
    if !is_absolute(word) && (!named || word.is_empty() || word.contains("://")) {
        return None;
    }
    // An SVG file is also a text that one may talk about, so its bare path attaches nothing.
    let is_meant = |path: &str| has_image_extension(path) && (named || !path.ends_with(".svg"));
    let trimmed = word.trim_end_matches(CLOSING);
    let trimmed = ["'s", "’s"]
        .iter()
        .find_map(|s| trimmed.strip_suffix(s))
        .unwrap_or(trimmed);
    for candidate in [word, trimmed] {
        let path = expand(candidate)?;
        let file = workdir.join(&path);
        if file.is_file() && (is_meant(&path) || (named && is_image(&file))) {
            return Some(path);
        }
    }
    let path = expand(trimmed)?;
    (named && is_meant(&path)).then_some(path)
}

/// Resolves `~/` and `file://`.
pub(crate) fn expand(word: &str) -> Option<String> {
    if let Some(url) = word.strip_prefix("file://") {
        return percent_decode(url.strip_prefix("localhost").unwrap_or(url));
    }
    match word.strip_prefix("~/") {
        Some(rest) => Path::new(&std::env::var_os("HOME")?)
            .join(rest)
            .into_os_string()
            .into_string()
            .ok(),
        None => Some(word.to_string()),
    }
}

fn percent_decode(text: &str) -> Option<String> {
    let mut bytes = Vec::new();
    let mut rest = text.as_bytes();
    while let [first, after @ ..] = rest {
        rest = after;
        let decoded = (*first == b'%')
            .then(|| hex::decode(after.get(..2)?).ok()?.pop())
            .flatten();
        if decoded.is_some() {
            rest = &after[2..];
        }
        bytes.push(decoded.unwrap_or(*first));
    }
    String::from_utf8(bytes).ok()
}

fn has_image_extension(path: &str) -> bool {
    Path::new(path)
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| EXTENSIONS.iter().any(|known| e.eq_ignore_ascii_case(known)))
}

fn is_image(file: &Path) -> bool {
    // Opening something else, such as a pipe, could block.
    if !file.is_file() {
        return false;
    }
    let mut start = Vec::new();
    let read = std::fs::File::open(file).and_then(|f| f.take(12).read_to_end(&mut start));
    read.is_ok() && sniff_image_mime(&start).is_some()
}

/// `path` as [`image_paths`] finds it in a message.
fn mention(path: &str) -> String {
    format!("@{}", escape(path))
}

/// `path` with backslashes, so that [`read_word`] reads it back.
pub(crate) fn escape(path: &str) -> String {
    let mut out = String::new();
    for c in path.chars() {
        if c.is_ascii() && !c.is_ascii_alphanumeric() && !"/._-+".contains(c) {
            out.push('\\');
        }
        out.push(c);
    }
    out
}

// ----- clipboard -----

/// Prints the path of a copied file, or else the image as `«data PNGf<hex>»` or
/// `«data JPEG<hex>»`. For a copied file,
/// the image would be its icon.
const OSASCRIPT: &str = "\
if (clipboard info for «class furl») is not {} then
    return POSIX path of (the clipboard as «class furl»)
end if
try
    return the clipboard as «class PNGf»
end try
return the clipboard as JPEG picture";

/// Reads the image on the clipboard and returns the text that attaches it. The image goes to a
/// file only the user can read, which is left to the system to clean up: a draft or the history
/// may name it.
pub(crate) fn paste() -> Result<String, String> {
    let path = if cfg!(target_os = "macos") {
        let output = run_tool(
            "osascript",
            &["-e", OSASCRIPT],
            Instant::now() + CLIPBOARD_LIMIT,
        )
        .map_err(|e| e.unwrap_or_else(|| "osascript was not found".to_string()))?;
        from_osascript(&output)?
    } else {
        save(&read_with_linux_tools(|name| {
            std::env::var_os(name).is_some_and(|v| !v.is_empty())
        })?)?
    };
    let path = path.into_os_string().into_string();
    path.map(|p| mention(&p))
        .map_err(|p| format!("{} is not valid UTF-8", p.display()))
}

const NO_IMAGE: &str = "there is no image on the clipboard";

fn from_osascript(output: &[u8]) -> Result<PathBuf, String> {
    let text = String::from_utf8_lossy(output);
    let text = text.trim_end_matches('\n');
    if text.starts_with('/') {
        let path = PathBuf::from(text);
        return if has_image_extension(text) || is_image(&path) {
            Ok(path)
        } else {
            Err(NO_IMAGE.to_string())
        };
    }
    let data = text
        .strip_prefix("«data PNGf")
        .or_else(|| text.strip_prefix("«data JPEG"))
        .and_then(|t| t.strip_suffix('»'))
        .and_then(|t| hex::decode(t).ok());
    save(&data.ok_or(NO_IMAGE)?)
}

fn read_with_linux_tools(is_set: impl Fn(&str) -> bool) -> Result<Vec<u8>, String> {
    // How to list the formats on the clipboard, and what comes before and after the wanted one.
    type Tool = (
        &'static str,
        &'static str,
        &'static [&'static str],
        &'static [&'static str],
    );
    let all: [Tool; 2] = [
        (
            "WAYLAND_DISPLAY",
            "wl-paste",
            &["--list-types"],
            &["--no-newline", "--type"],
        ),
        (
            "DISPLAY",
            "xclip",
            &["-selection", "clipboard", "-o", "-t", "TARGETS"],
            &["-selection", "clipboard", "-o", "-t"],
        ),
    ];
    let tools: Vec<Tool> = all.into_iter().filter(|(d, ..)| is_set(d)).collect();
    if tools.is_empty() {
        return Err(
            "there is no clipboard here: neither WAYLAND_DISPLAY nor DISPLAY is set".to_string(),
        );
    }
    let deadline = Instant::now() + CLIPBOARD_LIMIT;
    for (_, program, list, get) in &tools {
        let formats = match run_tool(program, list, deadline) {
            Ok(formats) => formats,
            Err(Some(e)) => return Err(e),
            Err(None) => continue,
        };
        let format = best_format(&String::from_utf8_lossy(&formats)).ok_or(NO_IMAGE)?;
        let image = run_tool(program, &[get, &[format][..]].concat(), deadline);
        return image.map_err(|e| e.unwrap_or_else(|| format!("{program} is gone")));
    }
    let names: Vec<&str> = tools.iter().map(|(_, program, ..)| *program).collect();
    Err(format!(
        "reading the clipboard needs {}, which is not installed{}",
        names.join(" or "),
        if names.contains(&"wl-paste") {
            " (wl-paste is in the package wl-clipboard)"
        } else {
            ""
        }
    ))
}

/// The supported format in a list with one on each line. PNG first: it loses nothing.
fn best_format(formats: &str) -> Option<&'static str> {
    ["image/png", "image/jpeg", "image/webp", "image/gif"]
        .into_iter()
        .find(|known| formats.lines().any(|line| line.trim() == *known))
}

/// The output of `program`, which has to end before `deadline`. The error is `None` if there is no such program.
fn run_tool(program: &str, args: &[&str], deadline: Instant) -> Result<Vec<u8>, Option<String>> {
    let failed = |e: std::io::Error| Some(format!("{program} failed: {e}"));
    let mut child = Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| match e.kind() {
            std::io::ErrorKind::NotFound => None,
            _ => failed(e),
        })?;
    let stdout = child.stdout.take().expect("it is piped");
    let stderr = child.stderr.take().expect("it is piped");
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let mut output = Vec::new();
        let read = stdout.take(CLIPBOARD_BYTES).read_to_end(&mut output);
        let mut errors = Vec::new();
        let _ = stderr.take(4096).read_to_end(&mut errors);
        let _ = tx.send(read.map(|_| (output, errors)));
    });
    let output = rx.recv_timeout(deadline.saturating_duration_since(Instant::now()));
    let status = loop {
        match child.try_wait().map_err(failed)? {
            Some(status) => break Some(status),
            None if output.is_err() || Instant::now() >= deadline => {
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
            None => std::thread::sleep(Duration::from_millis(5)),
        }
    };
    match (status, output) {
        (Some(status), Ok(output)) => {
            let (output, errors) = output.map_err(failed)?;
            if status.success() && !output.is_empty() {
                return Ok(output);
            }
            // The tools fail if the clipboard has something else, but also for other reasons.
            let errors = String::from_utf8_lossy(&errors);
            let why = errors.lines().map(str::trim).find(|l| !l.is_empty());
            Err(Some(match why {
                // What AppleScript says if it has no such data.
                Some(why) if !why.contains("(-1700)") => format!("{NO_IMAGE} ({program}: {why})"),
                _ => NO_IMAGE.to_string(),
            }))
        }
        _ => Err(Some(format!("{program} does not answer"))),
    }
}

fn save(image: &[u8]) -> Result<PathBuf, String> {
    let kind = sniff_image_mime(image).ok_or(NO_IMAGE)?;
    let saved = tempfile::Builder::new()
        .prefix("barehand-clipboard-")
        .suffix(&format!(".{}", kind.ext()))
        .tempfile()
        .and_then(|mut file| {
            std::io::Write::write_all(&mut file, image)?;
            file.keep().map_err(|e| e.error)
        });
    let (_, path) = saved.map_err(|e| format!("cannot save the image: {e}"))?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    const PNG: &[u8] = b"\x89PNG\r\n\x1a\n";

    fn dir_with(names: &[&str]) -> tempfile::TempDir {
        let dir = tempfile::TempDir::new().unwrap();
        for name in names {
            std::fs::write(dir.path().join(name), PNG).unwrap();
        }
        dir
    }

    #[test]
    fn finds_what_is_named_with_an_at_sign() {
        let dir = dir_with(&["a.png", "b c.png", "it's.png", "photo", "x\u{202f}y.png"]);
        std::fs::write(dir.path().join("notes.txt"), "text").unwrap();
        for (text, expected) in [
            ("@a.png", &["a.png"][..]),
            ("look at @a.png, and (@photo).", &["a.png", "photo"]),
            ("@a.png's colors @a.png", &["a.png"]),
            ("“@a.png” （@photo）。", &["a.png", "photo"]),
            ("@photo， @a.png’s…", &["photo", "a.png"]),
            ("„@a.png“", &["a.png"]),
            (r"@b\ c.png x", &["b c.png"]),
            (r#"@"b c.png" x"#, &["b c.png"]),
            ("@'b c.png'.", &["b c.png"]),
            (r"@'it'\''s.png'", &["it's.png"]),
            (r"@it\'s.png", &["it's.png"]),
            ("@x\u{202f}y.png", &["x\u{202f}y.png"]),
            // There is no such file, but it was meant as one.
            ("@typo.png?", &["typo.png"]),
            ("@photo.heic", &["photo.heic"]),
            // Not images.
            ("@notes.txt @alice @ @/ '@", &[]),
            ("me@a.png `@a.png` @https://x.org/a.png", &[]),
            ("@don't @\"open", &[]),
            ("`cat @a.png | wc` @photo", &["photo"]),
            ("```\n@a.png\n`x\n```\n(@photo)", &["photo"]),
            // A fence is closed by a line of its own, which can be longer.
            ("  ```sh\n@a.png ``` @a.png\n````\n@photo", &["photo"]),
            ("````\n```\n@a.png", &[]),
            ("```@a.png``` @photo", &["photo"]),
            ("x ```@a.png```` @a.png``` @photo", &["photo"]),
            // A quote around it all.
            ("\"@b c.png\" '@a.png is wrong'", &["b c.png", "a.png"]),
            ("import x from \"@/assets/logo.png\"", &[]),
            ("@logo.svg @x.ico", &["logo.svg", "x.ico"]),
            // Not closed on the line.
            ("a ` b @a.png\n`", &["a.png"]),
            // Without the `@`, only an absolute path counts.
            ("a.png", &[]),
        ] {
            assert_eq!(image_paths(text, dir.path()), expected, "{text}");
        }
    }

    #[test]
    fn finds_dropped_paths() {
        let dir = dir_with(&["a.png", "b c.png"]);
        let at = |name: &str| dir.path().join(name).to_str().unwrap().to_string();
        let (a, b) = (at("a.png"), at("b c.png"));
        let escaped = b.replace(' ', r"\ ");
        for (text, expected) in [
            (format!("{a} "), vec![&a]),
            (format!("{escaped} what is this?\n'{b}' {a}"), vec![&b, &a]),
            (format!("file://{}", b.replace(' ', "%20")), vec![&b]),
            // Only a name in the text, such as in a log.
            (at("gone.png"), vec![]),
            (dir.path().to_str().unwrap().to_string(), vec![]),
        ] {
            let found = image_paths(&text, Path::new("/"));
            assert_eq!(found.iter().collect::<Vec<_>>(), expected, "{text}");
        }
        assert!(starts_with_image(&format!("{escaped} x"), Path::new("/")));
        assert!(!starts_with_image("/help a.png", Path::new("/")));
        assert_eq!(image_paths(&mention(&b), Path::new("/")), [b]);
    }

    /// The CPU time this thread has used. Unlike the time on the clock, it leaves out the time the
    /// thread waits for a CPU.
    fn cpu_time() -> Duration {
        let mut time = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: `time` is valid for writes during the call.
        let result = unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &raw mut time) };
        assert_eq!(result, 0, "{}", std::io::Error::last_os_error());
        Duration::new(time.tv_sec as u64, time.tv_nsec as u32)
    }

    /// Compares the CPU time for a text with that for one 8 times as long, so the speed of the
    /// machine does not matter. A linear scan takes 8 times as long, a quadratic one up to 64 times.
    #[test]
    fn a_long_text_without_spaces_takes_no_time() {
        const SHORT: usize = 40_000;
        const GROWTH: usize = 8;
        const LIMIT: f64 = 24.0;
        for part in [r#"{"a":[1,2]},"#, "`", "é", "@", "```a\n", " ``a", "\"@"] {
            let scan = |bytes: usize| {
                let text = part.repeat(bytes / part.len());
                let started = cpu_time();
                assert!(image_paths(&text, Path::new("/")).is_empty());
                (cpu_time() - started).as_secs_f64()
            };
            // Other work can only make a scan slower, so the fastest one is the most exact.
            let short = (0..3).map(|_| scan(SHORT)).fold(f64::INFINITY, f64::min);
            // One long scan that is fast enough shows that the growth is not quadratic.
            let mut growth = f64::INFINITY;
            for _ in 0..3 {
                growth = growth.min(scan(SHORT * GROWTH) / short);
                if growth < LIMIT {
                    break;
                }
            }
            assert!(
                growth < LIMIT,
                "{part:?}: a text {GROWTH} times as long takes {growth:.1} times as long"
            );
        }
    }

    #[test]
    fn percent_signs_that_encode_nothing_stay() {
        assert_eq!(percent_decode("/a%20b%2").as_deref(), Some("/a b%2"));
        assert_eq!(percent_decode("/100%é%zz").as_deref(), Some("/100%é%zz"));
        assert_eq!(percent_decode("%ff"), None);
    }

    #[test]
    fn reads_what_osascript_prints() {
        for (kind, ext, image) in [("PNGf", "png", PNG), ("JPEG", "jpg", b"\xff\xd8\xff\xe0")] {
            let printed = format!("«data {kind}{}»\n", hex::encode_upper(image));
            let path = from_osascript(printed.as_bytes()).unwrap();
            assert_eq!(std::fs::read(&path).unwrap(), image);
            assert_eq!(path.extension().unwrap(), ext);
            std::fs::remove_file(path).unwrap();
        }
        let dir = dir_with(&["a b.png"]);
        let file = dir.path().join("a b.png");
        let printed = format!("{}\n", file.display());
        assert_eq!(from_osascript(printed.as_bytes()), Ok(file));
        for other in ["/etc/hosts\n", "hello\n", "«data PNGfzz»\n", ""] {
            assert_eq!(from_osascript(other.as_bytes()), Err(NO_IMAGE.into()));
        }
    }

    #[test]
    fn picks_a_supported_format() {
        let formats = "text/html\nimage/jpeg\nimage/png\n";
        assert_eq!(best_format(formats), Some("image/png"));
        assert_eq!(best_format("TARGETS\nimage/jpeg\n"), Some("image/jpeg"));
        assert_eq!(best_format("image/tiff\ntext/plain"), None);
    }

    #[test]
    fn says_what_the_clipboard_needs() {
        let run_tool = |program: &str, args: &[&str]| {
            run_tool(program, args, Instant::now() + Duration::from_secs(1))
        };
        let e = read_with_linux_tools(|_| false).unwrap_err();
        assert!(e.contains("neither WAYLAND_DISPLAY nor DISPLAY"), "{e}");
        assert_eq!(run_tool("barehand-no-such-tool", &[]), Err(None));
        assert_eq!(run_tool("false", &[]), Err(Some(NO_IMAGE.into())));
        let script = "echo no display >&2; exit 1";
        let e = run_tool("sh", &["-c", script]).unwrap_err().unwrap();
        assert!(e.ends_with("(sh: no display)"), "{e}");
        let slow = run_tool("sleep", &["60"]).unwrap_err().unwrap();
        assert!(slow.contains("does not answer"), "{slow}");
    }
}
