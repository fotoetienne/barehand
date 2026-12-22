//! Images in what the user types: `@path` and dropped paths in a message, and the image on the
//! clipboard. Compiled only with the `cli` feature.

use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use barehand_core::images::sniff_image_mime;

use crate::message::{ImageError, ImageReader, UserMessage};

/// How long the clipboard tool may take. The editor waits for it, and an editor that is to stop
/// has to do so within 5 s.
const CLIPBOARD_LIMIT: Duration = Duration::from_secs(3);

/// The most that is read from the clipboard tool. `osascript` prints two characters per byte.
const CLIPBOARD_BYTES: u64 = 256 * 1024 * 1024;

/// The longest path that is looked for, in bytes. Without a limit, a long text without spaces would
/// take very long.
const LONGEST_WORD: usize = 4096;

/// What a path can follow without a space.
const OPENING: &[char] = &[
    '(', '[', '{', '“', '‘', '„', '«', '‹', '（', '［', '「', '『', '【', '《',
];

/// What can follow a path without being a part of it.
const CLOSING: &[char] = &[
    '.', ',', ';', ':', '!', '?', ')', ']', '}', '\'', '"', '”', '’', '“', '»', '›', '…', '，',
    '。', '、', '；', '：', '！', '？', '）', '」', '』', '】',
];

/// Extensions that mark a path as that of an image. Those after the first five are not supported,
/// which the user should hear about.
const EXTENSIONS: [&str; 11] = [
    "png", "jpg", "jpeg", "gif", "webp", "bmp", "tif", "tiff", "heic", "heif", "avif",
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
/// is what terminals insert for a dropped file. Both can be quoted or escaped as in a shell. Code in
/// backquotes is left out.
fn image_paths(text: &str, workdir: &Path) -> Vec<String> {
    let mut found: Vec<String> = Vec::new();
    let mut at_start = true;
    let mut rest = text;
    while let Some(c) = rest.chars().next() {
        if let Some(len) = code_len(rest) {
            rest = &rest[len..];
            at_start = false;
            continue;
        }
        let name = rest.strip_prefix('@');
        if at_start && (name.is_some() || is_absolute(rest.trim_start_matches(['\'', '"']))) {
            let (word, len) = read_word(name.unwrap_or(rest));
            if let Some(path) = image_path(&word, name.is_some(), workdir) {
                if !found.contains(&path) {
                    found.push(path);
                }
                rest = &rest[len + usize::from(name.is_some())..];
                at_start = false;
                continue;
            }
        }
        // Not any Unicode space: the names of macOS screenshots have a narrow one.
        at_start = c.is_ascii_whitespace() || OPENING.contains(&c);
        rest = &rest[c.len_utf8()..];
    }
    found
}

/// The length of the Markdown code at the start of `text`: up to as many backquotes as it starts
/// with, on the same line if they are fewer than three.
fn code_len(text: &str) -> Option<usize> {
    let ticks = |text: &str| text.len() - text.trim_start_matches('`').len();
    let fence = ticks(text);
    if fence == 0 {
        return None;
    }
    let mut at = fence;
    while let Some(next) = text[at..].find(['`', '\n']) {
        at += next;
        match ticks(&text[at..]) {
            0 if fence < 3 => break,
            0 => at += 1,
            n if n == fence => return Some(at + n),
            n => at += n,
        }
    }
    // What was not closed is ordinary text.
    Some(fence)
}

/// Whether `word` starts like the path of a dropped file.
fn is_absolute(word: &str) -> bool {
    ["/", "~/", "file://"].iter().any(|p| word.starts_with(p))
}

/// The shell word at the start of `text`, without its quotes and backslashes, and its length in
/// `text`. A quote without its counterpart on the line, or within a word, is an ordinary
/// character.
fn read_word(text: &str) -> (String, usize) {
    let end = (0..=LONGEST_WORD.min(text.len()))
        .rfind(|end| text.is_char_boundary(*end))
        .unwrap_or(0);
    let text = &text[..end];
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
fn read_quoted(text: &str, quote: char) -> Option<(String, usize)> {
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
    let trimmed = word.trim_end_matches(CLOSING);
    let trimmed = ["'s", "’s"]
        .iter()
        .find_map(|s| trimmed.strip_suffix(s))
        .unwrap_or(trimmed);
    for candidate in [word, trimmed] {
        let path = expand(candidate)?;
        let file = workdir.join(&path);
        if file.is_file() && (has_image_extension(&path) || (named && is_image(&file))) {
            return Some(path);
        }
    }
    let path = expand(trimmed)?;
    (named && has_image_extension(&path)).then_some(path)
}

/// Resolves `~/` and `file://`.
fn expand(word: &str) -> Option<String> {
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
    let mut out = "@".to_string();
    for c in path.chars() {
        if c.is_ascii() && !c.is_ascii_alphanumeric() && !"/._-+".contains(c) {
            out.push('\\');
        }
        out.push(c);
    }
    out
}

// ----- clipboard -----

/// Prints the path of a copied file, or else the image as `«data PNGf<hex>»`. For a copied file,
/// the image would be its icon.
const OSASCRIPT: &str = "\
if (clipboard info for «class furl») is not {} then
    return POSIX path of (the clipboard as «class furl»)
end if
return the clipboard as «class PNGf»";

/// Reads the image on the clipboard and returns the text that attaches it. The image goes to a
/// file only the user can read, which is left to the system to clean up: a draft or the history
/// may name it.
pub(crate) fn paste() -> Result<String, String> {
    let path = if cfg!(target_os = "macos") {
        let output = run_tool("osascript", &["-e", OSASCRIPT])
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
        .and_then(|t| t.strip_suffix('»'))
        .and_then(|t| hex::decode(t).ok());
    save(&data.ok_or(NO_IMAGE)?)
}

fn read_with_linux_tools(is_set: impl Fn(&str) -> bool) -> Result<Vec<u8>, String> {
    let tools: Vec<(&str, &str, &[&str])> = [
        (
            "WAYLAND_DISPLAY",
            "wl-paste",
            &["--no-newline", "--type", "image/png"][..],
        ),
        (
            "DISPLAY",
            "xclip",
            &["-selection", "clipboard", "-t", "image/png", "-o"][..],
        ),
    ]
    .into_iter()
    .filter(|(display, ..)| is_set(display))
    .collect();
    if tools.is_empty() {
        return Err(
            "there is no clipboard here: neither WAYLAND_DISPLAY nor DISPLAY is set".to_string(),
        );
    }
    for (_, program, args) in &tools {
        match run_tool(program, args) {
            Ok(image) => return Ok(image),
            Err(Some(e)) => return Err(e),
            Err(None) => {}
        }
    }
    let names: Vec<&str> = tools.iter().map(|(_, program, _)| *program).collect();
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

/// The output of `program`. The error is `None` if there is no such program.
fn run_tool(program: &str, args: &[&str]) -> Result<Vec<u8>, Option<String>> {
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
    let deadline = Instant::now() + CLIPBOARD_LIMIT;
    let output = rx.recv_timeout(CLIPBOARD_LIMIT);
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
            ("```\n@a.png\n`x\n``` (@photo)", &["photo"]),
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

    #[test]
    fn a_long_text_without_spaces_takes_no_time() {
        let started = Instant::now();
        for part in [r#"{"a":[1,2]},"#, "`", "é", "@"] {
            assert!(image_paths(&part.repeat(100_000), Path::new("/")).is_empty());
        }
        assert!(started.elapsed() < Duration::from_secs(5));
    }

    #[test]
    fn percent_signs_that_encode_nothing_stay() {
        assert_eq!(percent_decode("/a%20b%2").as_deref(), Some("/a b%2"));
        assert_eq!(percent_decode("/100%é%zz").as_deref(), Some("/100%é%zz"));
        assert_eq!(percent_decode("%ff"), None);
    }

    #[test]
    fn reads_what_osascript_prints() {
        let printed = format!("«data PNGf{}»\n", hex::encode_upper(PNG));
        let path = from_osascript(printed.as_bytes()).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), PNG);
        std::fs::remove_file(path).unwrap();
        let dir = dir_with(&["a b.png"]);
        let file = dir.path().join("a b.png");
        let printed = format!("{}\n", file.display());
        assert_eq!(from_osascript(printed.as_bytes()), Ok(file));
        for other in ["/etc/hosts\n", "hello\n", "«data PNGfzz»\n", ""] {
            assert_eq!(from_osascript(other.as_bytes()), Err(NO_IMAGE.into()));
        }
    }

    #[test]
    fn says_what_the_clipboard_needs() {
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
