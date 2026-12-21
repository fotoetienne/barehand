//! Formats streamed Markdown for the terminal, and removes control sequences from text that
//! other programs or the model wrote. Compiled only with the `cli` feature.
//!
//! Text is held until its block (a paragraph, list item, heading, or line of code) is
//! complete, so nothing printed ever has to be redrawn.

use pulldown_cmark::{Event, LinkType, Options, Parser, Tag, TagEnd};

pub(crate) const RESET: &str = "\x1b[0m";
pub(crate) const BOLD: &str = "\x1b[1m";
pub(crate) const DIM: &str = "\x1b[2m";
pub(crate) const RED: &str = "\x1b[31m";
const ITALIC: &str = "\x1b[3m";
const UNDERLINE: &str = "\x1b[4m";
const STRIKE: &str = "\x1b[9m";
const CYAN: &str = "\x1b[36m";

/// Stands for a line break inside a block that goes through the inline parser as one line.
const BREAK: char = '\u{2028}';

const RULE_WIDTH: usize = 40;

// ----- control sequences -----

/// Removes terminal control sequences and control characters, except newlines and tabs. A
/// carriage return becomes a newline, so it cannot hide the text before it. Bidirectional
/// embeddings, overrides, and isolates go too: they can show a command in another order than
/// it ran in.
pub(crate) fn sanitize(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(c) = rest.chars().next() {
        rest = &rest[c.len_utf8()..];
        match c {
            '\x1b' => rest = skip_escape(rest),
            '\u{9b}' => rest = skip_csi(rest),
            '\u{90}' | '\u{98}' | '\u{9d}'..='\u{9f}' => rest = skip_string(rest),
            '\r' => {
                rest = rest.trim_start_matches('\r');
                if !rest.starts_with('\n') {
                    out.push('\n');
                }
            }
            '\n' | '\t' => out.push(c),
            '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}' => {}
            c if c.is_control() => {}
            c => out.push(c),
        }
    }
    out
}

/// What follows the escape sequence whose `ESC` was just removed. An incomplete sequence is
/// left in place: without its `ESC` it is plain text.
fn skip_escape(after: &str) -> &str {
    match after.bytes().next() {
        Some(b'[') => skip_csi(&after[1..]),
        Some(b']' | b'P' | b'X' | b'^' | b'_') => skip_string(&after[1..]),
        Some(b' '..=b'~') => {
            let end = after.trim_start_matches(|c| matches!(c, ' '..='/'));
            match end.bytes().next() {
                Some(b'0'..=b'~') => &end[1..],
                _ => after,
            }
        }
        _ => after,
    }
}

fn skip_csi(after: &str) -> &str {
    let end = after
        .trim_start_matches(|c| matches!(c, '0'..='?'))
        .trim_start_matches(|c| matches!(c, ' '..='/'));
    match end.bytes().next() {
        Some(b'@'..=b'~') => &end[1..],
        _ => after,
    }
}

/// Skips an OSC, DCS, or similar string and its terminator. The search ends at any other
/// control character, so an unterminated string neither swallows what follows nor makes
/// [`sanitize`] scan the same text again and again.
fn skip_string(after: &str) -> &str {
    let Some(at) = after.find(|c: char| c.is_control() && c != '\t') else {
        return after;
    };
    let end = &after[at..];
    ["\x07", "\x1b\\", "\u{9c}"]
        .iter()
        .find_map(|terminator| end.strip_prefix(terminator))
        .unwrap_or(after)
}

// ----- blocks -----

/// Turns the pieces of one reply into terminal text. Every returned string is empty or ends
/// with a newline.
pub(crate) struct Markdown {
    /// Without it, lines pass through as they are, except for control sequences.
    styled: bool,
    /// The line still arriving.
    partial: String,
    block: Option<Block>,
    fence: Option<Fence>,
    /// Indented text belongs to a list and is not code.
    in_list: bool,
    /// Some text was printed.
    started: bool,
}

/// A paragraph, list item, or heading that may still grow.
struct Block {
    /// How many block quotes it is in.
    depth: usize,
    /// The column its text starts in, quote markers aside.
    indent: usize,
    /// Printed before its first line and before the others.
    first: String,
    others: String,
    /// Its lines, joined with [`BREAK`].
    text: String,
    item: bool,
    style: &'static str,
}

struct Fence {
    mark: char,
    len: usize,
    depth: usize,
    /// How far a closing fence may be indented. Beyond that it is part of the code.
    max_indent: usize,
}

impl Markdown {
    pub(crate) fn new(styled: bool) -> Self {
        Self {
            styled,
            partial: String::new(),
            block: None,
            fence: None,
            in_list: false,
            started: false,
        }
    }

    /// Whether any text of the reply was printed or is held.
    pub(crate) fn has_text(&self) -> bool {
        self.started || self.block.is_some() || self.fence.is_some() || !self.partial.is_empty()
    }

    /// Adds text and returns what is complete now.
    pub(crate) fn push(&mut self, text: &str) -> String {
        let mut out = String::new();
        for piece in text.split_inclusive('\n') {
            self.partial.push_str(piece);
            if piece.ends_with('\n') {
                let line = std::mem::take(&mut self.partial);
                self.lines(&line, &mut out);
            }
        }
        out
    }

    /// Returns the text still held and starts a new reply.
    pub(crate) fn finish(&mut self) -> String {
        let mut out = String::new();
        let line = std::mem::take(&mut self.partial);
        if !line.is_empty() {
            self.lines(&line, &mut out);
        }
        self.flush(&mut out);
        *self = Self::new(self.styled);
        out
    }

    fn lines(&mut self, raw: &str, out: &mut String) {
        let clean = sanitize(raw);
        for line in clean.strip_suffix('\n').unwrap_or(&clean).split('\n') {
            if self.styled {
                self.line(line, out);
            } else {
                out.push_str(line);
                out.push('\n');
            }
        }
        self.started |= !out.is_empty();
    }

    fn line(&mut self, line: &str, out: &mut String) {
        if let Some(fence) = &self.fence {
            let (depth, body) = strip_quotes(line, fence.depth);
            if depth == fence.depth {
                if fence.closed_by(body) {
                    self.fence = None;
                } else {
                    code_line(depth, body, out);
                }
                return;
            }
            // The quote that the code was in has ended.
            self.fence = None;
        }

        let (depth, body) = strip_quotes(line, usize::MAX);
        let text = body.trim();
        let indent = &body[..body.len() - body.trim_start().len()];
        if text.is_empty() {
            self.flush(out);
            if self.started || !out.is_empty() {
                out.push_str(&bars(depth));
                out.push('\n');
            }
            return;
        }
        // A line without `>` may still continue a quoted paragraph.
        if depth > 0 && self.block.as_ref().is_some_and(|b| b.depth != depth) {
            self.flush(out);
        }
        let columns = columns(indent);
        if self.block.is_none() && !self.in_list && columns >= 4 {
            code_line(depth, body, out);
            return;
        }
        // Indented this far, a fence only continues the text above it.
        let continues = self.block.as_ref().is_some_and(|b| columns >= b.indent + 4);
        if !continues && let Some((fence, _)) = Fence::open(text, depth, columns) {
            self.flush(out);
            self.fence = Some(fence);
            return;
        }
        if let Some(b) = self.block.as_mut().filter(|b| !b.item && b.depth == depth)
            && let Some(style) = underline_style(text)
        {
            b.style = style;
            self.flush(out);
            return;
        }
        if is_rule(text) {
            self.flush(out);
            out.push_str(&bars(depth));
            out.push_str(&format!("{DIM}{}{RESET}\n", "─".repeat(RULE_WIDTH)));
            return;
        }
        let prefix = format!("{}{indent}", bars(depth));
        if let Some((level, title)) = heading(text) {
            self.flush(out);
            self.in_list = false;
            self.block = Some(Block {
                depth,
                indent: columns,
                first: prefix.clone(),
                others: prefix,
                text: title.to_string(),
                item: false,
                style: heading_style(level),
            });
            self.flush(out);
            return;
        }
        if text.starts_with('|') {
            self.flush(out);
            out.push_str(&format!("{prefix}{}\n", table_row(text)));
            return;
        }
        if let Some((marker, rest)) = list_marker(text) {
            self.flush(out);
            self.in_list = true;
            let bullet = if marker.len() == 1 { "•" } else { marker };
            if let Some((fence, info)) = Fence::open(rest, depth, columns + marker.len() + 1) {
                out.push_str(&format!("{prefix}{bullet} {info}\n"));
                self.fence = Some(fence);
                return;
            }
            self.block = Some(Block {
                depth,
                indent: columns + marker.len() + 1,
                first: format!("{prefix}{bullet} "),
                others: format!("{prefix}{}", " ".repeat(marker.len() + 1)),
                text: rest.to_string(),
                item: true,
                style: "",
            });
            return;
        }
        if let Some(b) = &mut self.block {
            // A backslash at the end of a line only marks the line break.
            if b.text.ends_with('\\') && !b.text.ends_with("\\\\") {
                b.text.pop();
            }
            if !b.text.is_empty() {
                b.text.push(BREAK);
            }
            b.text.push_str(text);
            return;
        }
        self.in_list &= !indent.is_empty();
        self.block = Some(Block {
            depth,
            indent: columns,
            first: prefix.clone(),
            others: prefix,
            text: text.to_string(),
            item: false,
            style: "",
        });
    }

    fn flush(&mut self, out: &mut String) {
        if let Some(b) = self.block.take() {
            out.push_str(&b.first);
            out.push_str(&inline(&b.text, b.style, &b.others));
            out.push('\n');
        }
    }
}

impl Fence {
    /// The fence that `text` opens, and the info string after it.
    /// `indent` is where the text of its block starts.
    fn open(text: &str, depth: usize, indent: usize) -> Option<(Self, &str)> {
        let mark = text.chars().next().filter(|c| matches!(c, '`' | '~'))?;
        let info = text.trim_start_matches(mark);
        let len = text.len() - info.len();
        // "```x```" is a code span.
        (len >= 3 && !(mark == '`' && info.contains('`'))).then(|| {
            let fence = Self {
                mark,
                len,
                depth,
                max_indent: indent + 3,
            };
            (fence, info.trim())
        })
    }

    fn closed_by(&self, line: &str) -> bool {
        let text = line.trim();
        let indent = &line[..line.len() - line.trim_start().len()];
        text.len() >= self.len
            && text.chars().all(|c| c == self.mark)
            && columns(indent) <= self.max_indent
    }
}

fn columns(indent: &str) -> usize {
    indent.chars().map(|c| if c == '\t' { 4 } else { 1 }).sum()
}

fn code_line(depth: usize, line: &str, out: &mut String) {
    out.push_str(&bars(depth));
    if !line.is_empty() {
        out.push_str(&format!("{CYAN}{line}{RESET}"));
    }
    out.push('\n');
}

fn bars(depth: usize) -> String {
    format!("{DIM}│{RESET} ").repeat(depth)
}

/// Removes up to `max` block quote markers and returns how many there were.
fn strip_quotes(line: &str, max: usize) -> (usize, &str) {
    let (mut depth, mut rest) = (0, line);
    while depth < max {
        let inner = rest.trim_start_matches(' ');
        if rest.len() - inner.len() > 3 {
            break;
        }
        let Some(inner) = inner.strip_prefix('>') else {
            break;
        };
        rest = inner.strip_prefix(' ').unwrap_or(inner);
        depth += 1;
    }
    (depth, rest)
}

/// The style of the paragraph above when `text` underlines it as a heading.
fn underline_style(text: &str) -> Option<&'static str> {
    ['=', '-']
        .iter()
        .position(|mark| text.chars().all(|c| c == *mark))
        .map(|i| heading_style(i + 1))
}

fn heading_style(level: usize) -> &'static str {
    if level == 1 { "\x1b[1;4m" } else { BOLD }
}

fn is_rule(text: &str) -> bool {
    ['-', '*', '_'].iter().any(|mark| {
        text.chars().all(|c| c == *mark || c.is_whitespace()) && text.matches(*mark).count() >= 3
    })
}

fn heading(text: &str) -> Option<(usize, &str)> {
    let title = text.trim_start_matches('#');
    let level = text.len() - title.len();
    if !(1..=6).contains(&level) || !(title.is_empty() || title.starts_with([' ', '\t'])) {
        return None;
    }
    let title = title.trim();
    // Closing `#`s count only after a space: "C#" keeps its own.
    let open = title.trim_end_matches('#');
    let closed = open.is_empty() || open.ends_with([' ', '\t']);
    Some((level, if closed { open.trim_end() } else { title }))
}

/// Splits a list item into its marker and its text.
fn list_marker(text: &str) -> Option<(&str, &str)> {
    let digits = text.bytes().take_while(u8::is_ascii_digit).count();
    let len = match text.as_bytes().get(digits)? {
        b'-' | b'*' | b'+' if digits == 0 => 1,
        b'.' | b')' if (1..=9).contains(&digits) => digits + 1,
        _ => return None,
    };
    let (marker, rest) = text.split_at(len);
    (rest.is_empty() || rest.starts_with([' ', '\t'])).then(|| (marker, rest.trim()))
}

// ----- text inside a block -----

/// Formats every cell on its own: a `*` in one has nothing to do with a `*` in the next.
fn table_row(row: &str) -> String {
    let mut out = String::new();
    let mut start = 0;
    let bars = row
        .match_indices('|')
        .map(|(at, _)| at)
        .filter(|at| !row[..*at].ends_with('\\'));
    for end in bars.chain([row.len()]) {
        let cell = &row[start..end];
        let text = cell.trim();
        if text.is_empty() {
            out.push_str(cell);
        } else {
            let (before, after) = cell.split_once(text).unwrap_or_default();
            out.push_str(before);
            out.push_str(&inline(text, "", ""));
            out.push_str(after);
        }
        if end < row.len() {
            out.push('|');
        }
        start = end + 1;
    }
    out
}

/// Formats emphasis, code spans, and links in `text`. `others` goes before every line but the
/// first.
fn inline(text: &str, style: &'static str, others: &str) -> String {
    let mut w = Inline {
        out: String::new(),
        styles: Vec::new(),
        others,
    };
    if !style.is_empty() {
        w.open(style);
    }
    // The dot keeps the parser from reading the text as anything but one paragraph, such as a
    // link definition, which would vanish. As punctuation it does not affect emphasis.
    let source = format!(".{text}");
    let mut dot = true;
    let mut links: Vec<(String, String)> = Vec::new();
    let parser = Parser::new_ext(&source, Options::ENABLE_STRIKETHROUGH);
    for (event, range) in parser.into_offset_iter() {
        match event {
            // The parser also accepts single tildes, but those are more often paths.
            Event::Start(Tag::Strikethrough) | Event::End(TagEnd::Strikethrough)
                if !source[range.clone()].starts_with("~~") =>
            {
                w.text("~");
            }
            Event::Start(Tag::Strong) => w.open(BOLD),
            Event::Start(Tag::Emphasis) => w.open(ITALIC),
            Event::Start(Tag::Strikethrough) => w.open(STRIKE),
            Event::End(TagEnd::Strong | TagEnd::Emphasis | TagEnd::Strikethrough) => w.close(),
            Event::Start(
                Tag::Link {
                    link_type,
                    dest_url,
                    ..
                }
                | Tag::Image {
                    link_type,
                    dest_url,
                    ..
                },
            ) => {
                w.open(UNDERLINE);
                // The text of an autolink is its address.
                let auto = matches!(link_type, LinkType::Autolink | LinkType::Email);
                let url = if auto {
                    String::new()
                } else {
                    dest_url.to_string()
                };
                links.push((url, String::new()));
            }
            Event::End(TagEnd::Link | TagEnd::Image) => {
                w.close();
                if let Some((url, label)) = links.pop()
                    && !url.is_empty()
                    && url != label
                {
                    w.text(&if label.is_empty() {
                        url
                    } else {
                        format!(" ({url})")
                    });
                }
            }
            Event::Text(t) | Event::Html(t) | Event::InlineHtml(t) => {
                let t = if std::mem::take(&mut dot) {
                    t.strip_prefix('.').unwrap_or(&t)
                } else {
                    &t
                };
                for (_, label) in &mut links {
                    label.push_str(t);
                }
                w.text(t);
            }
            Event::Code(t) => {
                for (_, label) in &mut links {
                    label.push_str(&t);
                }
                w.open(CYAN);
                w.text(&t);
                w.close();
            }
            _ => {}
        }
    }
    if !style.is_empty() {
        w.close();
    }
    w.out
}

struct Inline<'a> {
    out: String,
    styles: Vec<&'static str>,
    others: &'a str,
}

impl Inline<'_> {
    fn open(&mut self, style: &'static str) {
        self.styles.push(style);
        self.out.push_str(style);
    }

    fn close(&mut self) {
        self.styles.pop();
        self.out.push_str(RESET);
        self.out.extend(self.styles.iter().copied());
    }

    /// Cleaned again, because the parser decodes entities such as `&#27;`.
    fn text(&mut self, text: &str) {
        for c in sanitize(text).chars() {
            if !matches!(c, BREAK | '\n') {
                self.out.push(c);
                continue;
            }
            if !self.styles.is_empty() {
                self.out.push_str(RESET);
            }
            self.out.push('\n');
            self.out.push_str(self.others);
            self.out.extend(self.styles.iter().copied());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Renders in one go, and checks that arriving in single characters changes nothing.
    fn render(text: &str) -> String {
        let mut whole = Markdown::new(true);
        let out = whole.push(text) + &whole.finish();
        let mut split = Markdown::new(true);
        let mut pieces: String = text.chars().map(|c| split.push(&c.to_string())).collect();
        pieces += &split.finish();
        assert_eq!(out, pieces);
        out
    }

    /// The rendered text without its styles.
    fn plain(text: &str) -> String {
        sanitize(&render(text))
    }

    #[test]
    fn sanitize_removes_control_sequences() {
        for (raw, clean) in [
            ("a\x1b[1;31mred\x1b[0m b", "ared b"),
            ("\x1b[2J\x1b[Hx\x1b[?25ly", "xy"),
            (
                "\x1b]0;title\x07x\x1b]8;;http://a\x1b\\link\x1b]8;;\x1b\\",
                "xlink",
            ),
            ("\x1bP1$r0m\x1b\\x\x1b_apc\x1b\\y", "xy"),
            ("\x1bcx\x1b(By\x1b7z", "xyz"),
            ("\u{9b}31mx\u{9d}0;t\u{9c}y\u{85}", "xy"),
            ("a\x08b\x07c\x00\x7f", "abc"),
            ("a\tb\r\nc", "a\tb\nc"),
            ("10%\r20%\r\r\n", "10%\n20%\n"),
            ("héllo 日本", "héllo 日本"),
            (
                "a\u{202e}b\u{202c}\u{2066}c\u{2069} שלום\u{200f}",
                "abc שלום\u{200f}",
            ),
            // Incomplete sequences lose what makes them one, and swallow nothing.
            ("\x1b]0;x\nkept", "0;x\nkept"),
            ("x\x1b", "x"),
            ("x\x1b[12", "x12"),
            ("\x1b\x1b[31mx", "x"),
            ("\x1bé", "é"),
        ] {
            assert_eq!(sanitize(raw), clean, "{raw:?}");
        }
    }

    #[test]
    fn sanitize_is_linear_in_unterminated_sequences() {
        let start = std::time::Instant::now();
        for unit in ["\x1b]", "\u{9d}", "\x1b[1", "\r", "\x1b "] {
            sanitize(&unit.repeat(500_000));
        }
        assert!(start.elapsed() < std::time::Duration::from_secs(20));
    }

    #[test]
    fn blocks_are_held_until_complete() {
        let mut md = Markdown::new(true);
        assert_eq!(md.push("some **bo"), "");
        assert_eq!(md.push("ld**\nmore"), "");
        assert_eq!(
            md.push("\n\nnext"),
            format!("some {BOLD}bold{RESET}\nmore\n\n")
        );
        assert_eq!(md.push("\n- one"), "");
        assert_eq!(md.push("\n- two\n"), "next\n• one\n");
        assert_eq!(md.push("```sh\n"), "• two\n");
        assert_eq!(md.push("ls"), "");
        assert_eq!(md.push(" -l\nx"), format!("{CYAN}ls -l{RESET}\n"));
        assert_eq!(md.finish(), format!("{CYAN}x{RESET}\n"));
        assert!(!md.has_text());
        // The open fence is forgotten with the reply.
        assert_eq!(md.push("*a*\n\n"), format!("{ITALIC}a{RESET}\n\n"));
    }

    #[test]
    fn inline_styles() {
        assert_eq!(
            render("**bold *both*** `a*b*` ~~no~~"),
            format!(
                "{BOLD}bold {ITALIC}both{RESET}{BOLD}{RESET} {CYAN}a*b*{RESET} {STRIKE}no{RESET}\n"
            )
        );
        assert_eq!(
            plain("[docs](http://x.y) <http://a.b>"),
            "docs (http://x.y) http://a.b\n"
        );
        assert_eq!(plain("[http://a](http://a) ![](p.png)"), "http://a p.png\n");
        // Styles stop at line ends and go on after them.
        assert_eq!(
            render("> **a\n> b**"),
            format!("{0}{BOLD}a{RESET}\n{0}{BOLD}b{RESET}\n", bars(1))
        );
    }

    #[test]
    fn text_that_is_not_markup_survives() {
        for text in [
            "2 * 3 * 4 and snake_case_name\n",
            "an **open marker\n",
            "~/a and b~ c\n",
            "| 2*3 | 4*5 |\n| ` | ` |\n",
            "[x]: http://not-swallowed\n",
            "a <b>tag</b> & ~/src or ~/lib\n",
            "<div>\nhtml\n</div>\n",
            "| a | b |\n|---|---|\n| 1 | 2 |\n",
            "...dots\n",
            "#hashtag\n",
            "1986. A year\n2) two\n",
            "-5 and *args\n",
            "[a][b] [^1]\n",
        ] {
            assert_eq!(plain(text), text);
        }
        assert_eq!(plain(r"\*literal\*"), "*literal*\n");
        assert_eq!(plain("line one\\\nline two"), "line one\nline two\n");
    }

    #[test]
    fn table_cells_are_formatted_one_by_one() {
        assert_eq!(
            render("|  **a** | `b` |\n|---|:-:|\n| x\\|y ||"),
            format!("|  {BOLD}a{RESET} | {CYAN}b{RESET} |\n|---|:-:|\n| x|y ||\n")
        );
    }

    #[test]
    fn headings_rules_and_quotes() {
        assert_eq!(render("## Use C#\nx"), format!("{BOLD}Use C#{RESET}\nx\n"));
        assert_eq!(render("# A ##"), format!("\x1b[1;4mA{RESET}\n"));
        assert_eq!(render("Title\n---\n"), format!("{BOLD}Title{RESET}\n"));
        assert_eq!(plain("a\n\n---\n"), format!("a\n\n{}\n", "─".repeat(40)));
        assert_eq!(plain("> a\n> - b\n>> c\n\nd"), "│ a\n│ • b\n│ │ c\n\nd\n");
        assert_eq!(plain("> ```\n> x > y\n> ```\nz"), "│ x > y\nz\n");
        // The end of a quote ends the code in it.
        assert_eq!(render("> ```\n> x\n*z*").matches(ITALIC).count(), 1);
    }

    #[test]
    fn lists_and_code() {
        assert_eq!(
            plain("1. one\n   more\n   - sub\n\n   para\n2. two"),
            "1. one\n   more\n   • sub\n\n   para\n2. two\n"
        );
        // Code is verbatim, whatever it looks like.
        assert_eq!(
            plain("````md\n# *x*\n```\n- y\n\n````\n*z*"),
            "# *x*\n```\n- y\n\nz\n"
        );
        assert_eq!(plain("a\n\n    *p = 1;\n\nb"), "a\n\n    *p = 1;\n\nb\n");
        assert_eq!(plain("- ```sh\n  a *b*\n  ```\n*c*"), "• sh\n  a *b*\nc\n");
        // An indented fence is code, unless the block itself is indented.
        assert_eq!(
            plain("```\n    ```\na*b*c\n  ```\n*d*"),
            "    ```\na*b*c\nd\n"
        );
        assert_eq!(
            plain("1. a\n   - b\n\n     ```\n     *x*\n     ```\n   *c*"),
            "1. a\n   • b\n\n     *x*\n   c\n"
        );
        assert_eq!(plain("para\n    ```\n*y*"), "para\n```\ny\n");
        assert_eq!(plain("- a\n      ```\n*y*"), "• a\n  ```\n  y\n");
        assert_eq!(plain("- a\n    ```\n    *x*\n    ```\n"), "• a\n    *x*\n");
        assert_eq!(plain("```inline``` code"), "inline code\n");
    }

    #[test]
    fn replies_cannot_carry_control_sequences() {
        for text in [
            "a\x1b[2Jb",
            "&#27;[2J&#x1b;]0;t&#7;",
            "[t](http://a/&#27;[2J)",
            "`\u{9b}2J`",
            "```\n\x1b[2J\n```",
        ] {
            let mut out = render(text);
            for style in [RESET, UNDERLINE, CYAN] {
                out = out.replace(style, "");
            }
            assert!(
                !out.contains(|c: char| c.is_control() && c != '\n'),
                "{out:?}"
            );
        }
    }

    #[test]
    fn plain_mode_keeps_the_source() {
        let mut md = Markdown::new(false);
        let text = "\n# T\r\n**b** \x1b[31mred\n\n  - x\n```\ny";
        let out = md.push(text) + &md.finish();
        assert_eq!(out, "\n# T\n**b** red\n\n  - x\n```\ny\n");
    }
}
