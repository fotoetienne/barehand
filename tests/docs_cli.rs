//! `barehand docs` through the real binary.

use std::io::Read;
use std::path::Path;
use std::process::{Command, Output, Stdio};

fn command(args: &[&str]) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_barehand"));
    cmd.arg("docs").args(args);
    cmd
}

fn docs(args: &[&str]) -> Output {
    command(args).output().unwrap()
}

fn repo_file(path: &str) -> Vec<u8> {
    std::fs::read(Path::new(env!("CARGO_MANIFEST_DIR")).join(path)).unwrap()
}

/// The first word of each line.
fn names(listing: &[u8]) -> Vec<String> {
    String::from_utf8_lossy(listing)
        .lines()
        .filter_map(|l| l.split_whitespace().next())
        .map(str::to_string)
        .collect()
}

#[test]
fn every_file_in_docs_is_listed_and_printed_verbatim() {
    let listing = docs(&[]);
    assert!(listing.status.success());
    let mut listed = names(&listing.stdout);
    listed.sort();

    let mut expected = vec!["readme".to_string()];
    for entry in std::fs::read_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("docs")).unwrap() {
        let file = entry.unwrap().file_name().into_string().unwrap();
        // Skips strays such as `.DS_Store`. Anything else that is not Markdown stays in the
        // list and fails the comparison.
        if !file.starts_with('.') {
            expected.push(file.strip_suffix(".md").unwrap_or(&file).to_string());
        }
    }
    expected.sort();
    assert_eq!(listed, expected, "add new docs to DOCS in src/docs.rs");

    for name in &expected {
        let path = match name.as_str() {
            "readme" => "README.md".to_string(),
            _ => format!("docs/{name}.md"),
        };
        let out = docs(&[name]);
        assert!(out.status.success(), "{name}");
        assert!(out.stdout == repo_file(&path), "{name} differs from {path}");
    }
}

#[test]
fn every_listed_doc_has_a_description() {
    let listing = String::from_utf8(docs(&[]).stdout).unwrap();
    for line in listing.lines() {
        assert!(line.split_whitespace().count() > 1, "{line}");
    }
}

#[test]
fn a_unique_prefix_in_any_case_selects_a_doc() {
    assert!(docs(&["design"]).stdout == repo_file("docs/design-spec.md"));
    assert!(docs(&["README"]).stdout == repo_file("README.md"));
}

#[test]
fn the_path_or_file_name_of_a_doc_selects_it() {
    for arg in ["docs/design-spec.md", "design-spec.md"] {
        assert!(
            docs(&[arg]).stdout == repo_file("docs/design-spec.md"),
            "{arg}"
        );
    }
    assert!(docs(&["README.md"]).stdout == repo_file("README.md"));
}

#[test]
fn an_unknown_or_ambiguous_name_fails_with_the_valid_names() {
    let valid = names(&docs(&[]).stdout);
    for (arg, reason) in [("nope", "no doc matches"), ("", "several docs match")] {
        let out = docs(&[arg]);
        assert_eq!(out.status.code(), Some(1), "{arg:?}");
        assert!(out.stdout.is_empty(), "{arg:?}");
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(err.contains(reason), "{err}");
        let (_, listed) = out.stderr.split_at(err.find('\n').unwrap());
        assert_eq!(names(listed), valid);
    }
}

/// `barehand docs design-spec | head`
#[test]
fn a_reader_that_stops_early_is_not_an_error() {
    let mut child = command(&["design-spec"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    // The document is larger than a pipe buffer, so the write is still in progress.
    let mut stdout = child.stdout.take().unwrap();
    stdout.read_exact(&mut [0; 16]).unwrap();
    drop(stdout);
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    assert!(out.stderr.is_empty());
}
