//! The list of sessions that `/resume` shows on a terminal: what it matches, how it looks, and what
//! its keys do. `input.rs` reads the keys and draws it.

use crossterm::event::{KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use unicode_segmentation::UnicodeSegmentation;
use unicode_width::UnicodeWidthStr;

use crate::markdown::{BOLD, DIM, RESET, sanitize};

/// Columns for the marks, the time since the last activity, the cost, and the directory, each with
/// the space behind it.
const MARKS: usize = 2;
const AGE: usize = 10;
const COST: usize = 11;
const DIR: usize = 26;
/// A shorter directory says too little.
const MIN_DIR: usize = 12;
/// What the title gets before the directory, and before the other two.
const TITLE: usize = 24;
const MIN_TITLE: usize = 12;

const QUESTION: &str = "Resume a session: ";

/// `text` without control sequences, on one line of at most `max` characters.
pub(crate) fn one_line(text: &str, max: usize) -> String {
    // Of a text that can have megabytes, little is needed. Most of that may be white space.
    let start: String = text.trim_start().chars().take(max * 4).collect();
    let clean = sanitize(&start);
    let line = clean.split_whitespace().collect::<Vec<_>>().join(" ");
    match line.char_indices().nth(max) {
        Some(_) => {
            let mut cut: String = line.chars().take(max - 1).collect();
            cut.push('…');
            cut
        }
        None => line,
    }
}

/// One session. No field has control characters.
#[derive(Debug, Clone, Default)]
pub(crate) struct Row {
    /// It is the open one.
    pub current: bool,
    pub title: String,
    pub dir: String,
    pub age: String,
    pub cost: String,
    pub id: String,
    /// More about it, shown while it is selected.
    pub details: String,
}

/// What a key does to the list.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Step {
    Stay,
    /// Open the row with this index.
    Open(usize),
    Cancel,
    /// Give the terminal to the shell, as `Ctrl-Z` does.
    Suspend,
}

pub(crate) struct Picker {
    rows: Vec<Row>,
    styled: bool,
    filter: String,
    /// Indexes of the rows that match, the best first.
    matches: Vec<usize>,
    /// Index into `matches`.
    selected: usize,
    /// The first of `matches` on the screen.
    top: usize,
    /// How many of them the screen had room for when it was last drawn.
    height: usize,
}

impl Picker {
    pub(crate) fn new(rows: Vec<Row>, styled: bool) -> Self {
        // The open session is no use to select, and often the first one.
        let selected = usize::from(rows.len() > 1 && rows[0].current);
        Self {
            matches: (0..rows.len()).collect(),
            rows,
            styled,
            filter: String::new(),
            selected,
            top: 0,
            height: 1,
        }
    }

    /// Adds typed or pasted text to the filter.
    pub(crate) fn insert(&mut self, text: &str) {
        self.filter.extend(sanitize(text).chars().map(|c| match c {
            c if c.is_whitespace() => ' ',
            c => c,
        }));
        self.search();
    }

    pub(crate) fn key(&mut self, key: KeyEvent) -> Step {
        if key.kind == KeyEventKind::Release {
            return Step::Stay;
        }
        let last = self.matches.len().saturating_sub(1);
        let up = |n: usize| self.selected.saturating_sub(n);
        let down = |n: usize| (self.selected + n).min(last);
        if key.modifiers.contains(KeyModifiers::CONTROL) {
            match key.code {
                KeyCode::Char('c' | 'd') => return Step::Cancel,
                KeyCode::Char('z') => return Step::Suspend,
                KeyCode::Char('p') => self.selected = up(1),
                // Not `Ctrl-J`, which arrives as `Enter`.
                KeyCode::Char('n') => self.selected = down(1),
                KeyCode::Char('u') => {
                    self.filter.clear();
                    self.search();
                }
                KeyCode::Char('w') => {
                    let kept = self.filter.trim_end();
                    let end = kept.rfind(' ').map_or(0, |space| space + 1);
                    self.filter.truncate(end);
                    self.search();
                }
                KeyCode::Char('h') => self.delete(),
                _ => {}
            }
            return Step::Stay;
        }
        match key.code {
            KeyCode::Esc => return Step::Cancel,
            KeyCode::Enter => {
                if let Some(row) = self.matches.get(self.selected) {
                    return Step::Open(*row);
                }
            }
            KeyCode::Up => self.selected = up(1),
            KeyCode::Down => self.selected = down(1),
            KeyCode::PageUp => self.selected = up(self.height),
            KeyCode::PageDown => self.selected = down(self.height),
            KeyCode::Home => self.selected = 0,
            KeyCode::End => self.selected = last,
            KeyCode::Backspace => self.delete(),
            KeyCode::Char(c) if !key.modifiers.contains(KeyModifiers::ALT) => {
                self.insert(c.encode_utf8(&mut [0; 4]));
            }
            _ => {}
        }
        Step::Stay
    }

    fn delete(&mut self) {
        if let Some((at, _)) = self.filter.grapheme_indices(true).next_back() {
            self.filter.truncate(at);
            self.search();
        }
    }

    /// Finds the rows that match the filter, and selects the best one.
    fn search(&mut self) {
        let terms: Vec<Vec<char>> = self.filter.split_whitespace().map(lower).collect();
        let mut found: Vec<(usize, usize)> = self
            .rows
            .iter()
            .enumerate()
            .filter_map(|(index, row)| Some((score(&terms, row)?, index)))
            .collect();
        // Equally good ones stay in their order, the latest first.
        found.sort_by_key(|(score, _)| *score);
        self.matches = found.into_iter().map(|(_, index)| index).collect();
        self.selected = 0;
        self.top = 0;
    }

    /// The whole screen, with the cursor behind the filter.
    pub(crate) fn draw(&mut self, columns: usize, rows: usize) -> String {
        // Some terminals wrap a line that fills the last column.
        let width = columns.saturating_sub(1).max(1);
        // The filter, the heading, and the details.
        self.height = rows.saturating_sub(3).max(1);
        if self.selected < self.top {
            self.top = self.selected;
        } else if self.selected >= self.top + self.height {
            self.top = self.selected + 1 - self.height;
        }
        let count = format!("  {}/{}", self.matches.len(), self.rows.len());
        // The end of a long filter is what is being typed.
        let room = width.saturating_sub(QUESTION.width() + count.width());
        let filter = cut_start(&self.filter, room);
        let question = cut_end(&format!("{QUESTION}{filter}"), width);
        let cursor = question.width() + 1;
        let mut lines = vec![cut_end(&format!("{question}{count}"), width)];
        let heading = columns_of("last use", "cost", "directory", "session", width);
        lines.push(self.style(DIM, &cut_end(&heading, width)));
        for at in self.top..self.top + self.height {
            let Some(row) = self.matches.get(at).map(|index| &self.rows[*index]) else {
                lines.push(String::new());
                continue;
            };
            let selected = at == self.selected;
            let line = format!(
                "{}{}",
                if selected { '>' } else { ' ' },
                if row.current { '*' } else { ' ' },
            ) + &columns_of(&row.age, &row.cost, &row.dir, &row.title, width)[MARKS..];
            let line = cut_end(&line, width);
            lines.push(if selected {
                self.style(BOLD, &line)
            } else {
                line
            });
        }
        let details = match self.matches.get(self.selected) {
            Some(index) => {
                let row = &self.rows[*index];
                format!("Enter opens, Esc goes back | {}  {}", row.id, row.details)
            }
            None => "no session matches; Esc goes back".to_string(),
        };
        lines.push(self.style(DIM, &cut_end(&details, width)));
        // On a tiny terminal, the screen must not scroll.
        lines.truncate(rows.max(1));
        let lines: Vec<String> = lines.iter().map(|l| format!("{l}\x1b[K")).collect();
        format!("\x1b[H{}\x1b[1;{cursor}H", lines.join("\r\n"))
    }

    fn style(&self, style: &str, text: &str) -> String {
        if self.styled {
            format!("{style}{text}{RESET}")
        } else {
            text.to_string()
        }
    }
}

/// A line of the list, with [`MARKS`] columns in front for the marks. On a narrow terminal, the title
/// takes the room of the directory first, then of the cost, then of the age.
fn columns_of(age: &str, cost: &str, dir: &str, title: &str, width: usize) -> String {
    let mut line = " ".repeat(MARKS);
    let mut room = width.saturating_sub(MARKS);
    let mut add = |text: String, size: usize| {
        let pad = size.saturating_sub(text.width());
        line.push_str(&text);
        line.push_str(&" ".repeat(pad));
    };
    if room >= AGE + MIN_TITLE {
        add(cut_end(age, AGE - 2), AGE);
        room -= AGE;
        if room >= COST + MIN_TITLE {
            add(cut_end(cost, COST - 2), COST);
            room -= COST;
            let size = room.saturating_sub(TITLE).min(DIR);
            if size >= MIN_DIR {
                // The end of a path says more than its start.
                add(cut_start(dir, size - 2), size);
            }
        }
    }
    line + title
}

/// The start of `text` that fits into `width` columns.
fn cut_end(text: &str, width: usize) -> String {
    cut(text, width, false)
}

/// The end of `text` that fits into `width` columns.
fn cut_start(text: &str, width: usize) -> String {
    cut(text, width, true)
}

fn cut(text: &str, width: usize, from_start: bool) -> String {
    if text.width() <= width {
        return text.to_string();
    }
    if width == 0 {
        return String::new();
    }
    let mut used = 1;
    let mut fits = |part: &&str| {
        used += part.width();
        used <= width
    };
    if from_start {
        let mut kept: Vec<&str> = text.graphemes(true).rev().take_while(&mut fits).collect();
        kept.reverse();
        format!("…{}", kept.concat())
    } else {
        let kept: String = text.graphemes(true).take_while(&mut fits).collect();
        kept + "…"
    }
}

fn lower(text: &str) -> Vec<char> {
    text.chars().flat_map(char::to_lowercase).collect()
}

/// How badly `row` matches: the sum over all terms, or `None` if one is not in it.
fn score(terms: &[Vec<char>], row: &Row) -> Option<usize> {
    if terms.is_empty() {
        return Some(0);
    }
    let (title, dir, id) = (lower(&row.title), lower(&row.dir), lower(&row.id));
    terms
        .iter()
        .map(|term| {
            let fuzzy = [&title, &dir]
                .into_iter()
                .filter_map(|f| find(term, f, true));
            // Letters scattered over random digits mean nothing.
            fuzzy.chain(find(term, &id, false)).min()
        })
        .sum()
}

/// Finds the characters of `term` in `text` in their order. With `gaps`, others can be in between,
/// but not many. The result is smaller for fewer of those, and at the start of a word.
fn find(term: &[char], text: &[char], gaps: bool) -> Option<usize> {
    let max_gap = if gaps { 2 * term.len() } else { 0 };
    (0..text.len())
        .filter_map(|start| {
            let window = &text[start..text.len().min(start + term.len() + max_gap)];
            if window.first() != term.first() {
                return None;
            }
            let mut end = 0;
            for c in term {
                end += window[end..].iter().position(|w| w == c)? + 1;
            }
            let in_word = start > 0 && text[start - 1].is_alphanumeric();
            Some(2 * (end - term.len()) + usize::from(in_word))
        })
        .min()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(title: &str, dir: &str, id: &str) -> Row {
        Row {
            title: title.into(),
            dir: dir.into(),
            id: id.into(),
            age: "5 min".into(),
            cost: "$0.12".into(),
            ..Row::default()
        }
    }

    fn picker() -> Picker {
        Picker::new(
            vec![
                row("Fix the parser", "~/src/calc", "20261201-aa11"),
                row("Add a session picker", "~/src/barehand", "20261202-bb22"),
                row("Update the docs", "~/notes", "20261203-cc33"),
            ],
            false,
        )
    }

    fn press(picker: &mut Picker, code: KeyCode, modifiers: KeyModifiers) -> Step {
        picker.key(KeyEvent::new(code, modifiers))
    }

    fn ctrl(picker: &mut Picker, c: char) -> Step {
        press(picker, KeyCode::Char(c), KeyModifiers::CONTROL)
    }

    /// The rows that are left after `filter` was typed.
    fn matches(filter: &str) -> Vec<usize> {
        let mut picker = picker();
        for c in filter.chars() {
            press(&mut picker, KeyCode::Char(c), KeyModifiers::NONE);
        }
        picker.matches
    }

    #[test]
    fn a_filter_is_fuzzy_and_takes_several_terms() {
        for (filter, rows) in [
            ("", vec![0, 1, 2]),
            ("parser", vec![0]),
            ("PRSR", vec![0]),
            ("pick bare", vec![1]),
            ("notes update", vec![2]),
            ("bb22", vec![1]),
            // Not with gaps in an id.
            ("b2b", vec![]),
            ("fix docs", vec![]),
            ("zzz", vec![]),
        ] {
            assert_eq!(matches(filter), rows, "{filter:?}");
        }
    }

    #[test]
    fn better_matches_come_first() {
        let rows = ["a doc set", "redocs", "read the docs"];
        let rows = rows.map(|title| row(title, "", "")).to_vec();
        let mut picker = Picker::new(rows, false);
        picker.insert("docs");
        assert_eq!(picker.matches, [2, 1, 0]);
    }

    #[test]
    fn keys_select_edit_and_end() {
        let mut p = picker();
        let none = KeyModifiers::NONE;
        assert_eq!(press(&mut p, KeyCode::Up, none), Step::Stay);
        assert_eq!(press(&mut p, KeyCode::Enter, none), Step::Open(0));
        for _ in 0..5 {
            press(&mut p, KeyCode::Down, none);
        }
        assert_eq!(press(&mut p, KeyCode::Enter, none), Step::Open(2));
        ctrl(&mut p, 'p');
        assert_eq!(press(&mut p, KeyCode::Enter, none), Step::Open(1));
        p.insert("the zz\ny");
        assert_eq!(p.filter, "the zz y");
        assert_eq!(press(&mut p, KeyCode::Enter, none), Step::Stay);
        ctrl(&mut p, 'w');
        ctrl(&mut p, 'w');
        assert_eq!(p.filter, "the ");
        assert_eq!(p.matches, [0, 2]);
        press(&mut p, KeyCode::Backspace, none);
        assert_eq!(p.filter, "the");
        ctrl(&mut p, 'u');
        assert_eq!(p.matches.len(), 3);
        assert_eq!(press(&mut p, KeyCode::Esc, none), Step::Cancel);
        assert_eq!(ctrl(&mut p, 'c'), Step::Cancel);
        assert_eq!(
            press(&mut Picker::new(vec![], false), KeyCode::Down, none),
            Step::Stay
        );
    }

    #[test]
    fn the_open_session_is_not_selected_first() {
        let mut rows = picker().rows;
        rows[0].current = true;
        assert_eq!(Picker::new(rows.clone(), false).selected, 1);
        rows.truncate(1);
        assert_eq!(Picker::new(rows, false).selected, 0);
    }

    #[test]
    fn a_drawing_fits_any_terminal() {
        let mut rows: Vec<Row> = (0..50)
            .map(|i| {
                row(
                    &format!("{i} 日本語 {}", "wide ".repeat(30)),
                    "~/日本/x",
                    "id",
                )
            })
            .collect();
        rows[0].title = "e\u{301}".repeat(90);
        for (columns, height) in [(80, 24), (20, 5), (3, 2), (1, 1), (200, 60)] {
            let mut p = Picker::new(rows.clone(), true);
            for filter in ["", "a long filter that does not fit at all"] {
                p.insert(filter);
                p.selected = p.matches.len().saturating_sub(1);
                let screen = p.draw(columns, height);
                let lines: Vec<String> = screen.split("\r\n").map(sanitize).collect();
                assert!(lines.len() <= height, "{columns}x{height}");
                for line in lines {
                    assert!(line.width() < columns.max(2), "{columns}: {line:?}");
                }
            }
        }
    }

    #[test]
    fn a_narrow_terminal_still_shows_the_titles() {
        for (columns, dir, cost, age) in [
            (80, true, true, true),
            (60, true, true, true),
            (55, false, true, true),
            (40, false, true, true),
            (30, false, false, true),
            (18, false, false, false),
        ] {
            let screen = picker().draw(columns, 10);
            let line = screen.lines().find(|l| l.contains("Fix the par")).unwrap();
            assert_eq!(line.contains("~/src/calc"), dir, "{columns}: {line}");
            assert_eq!(line.contains("$0.12"), cost, "{columns}: {line}");
            assert_eq!(line.contains("5 min"), age, "{columns}: {line}");
        }
    }

    #[test]
    fn the_selected_row_stays_on_the_screen() {
        let rows = (0..50)
            .map(|i| row(&format!("title-{i}."), "", ""))
            .collect();
        let mut p = Picker::new(rows, false);
        for (key, title) in [
            (KeyCode::End, "title-49."),
            (KeyCode::PageUp, "title-42."),
            (KeyCode::Home, "title-0."),
            (KeyCode::PageDown, "title-7."),
        ] {
            press(&mut p, key, KeyModifiers::NONE);
            let screen = p.draw(80, 10);
            let line = screen.lines().find(|l| l.starts_with('>')).unwrap();
            assert!(line.contains(title), "{key:?}: {line}");
        }
    }

    #[test]
    fn one_line_has_no_control_sequences() {
        for (text, line) in [
            ("a\n  b\tc", "a b c"),
            ("\x1b]0;x\x07\x1b[2Ja\rb\u{202e}\u{9b}31mc", "a bc"),
            ("0123456789x", "012345678…"),
            (
                "\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\nx",
                "x",
            ),
        ] {
            assert_eq!(one_line(text, 10), line);
        }
    }
}
