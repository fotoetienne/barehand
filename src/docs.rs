//! `barehand docs`: the project documentation, compiled into the binary so it matches the
//! installed version and works offline.

use std::io::{self, Write};

struct Doc {
    name: &'static str,
    description: &'static str,
    text: &'static str,
}

/// The document `docs/<name>.md`.
macro_rules! doc {
    ($name:literal, $description:literal) => {
        Doc {
            name: $name,
            description: $description,
            text: include_str!(concat!("../docs/", $name, ".md")),
        }
    };
}

/// Every file in `docs/` needs a line here; `tests/docs_cli.rs` fails if one is missing.
const DOCS: &[Doc] = &[
    Doc {
        name: "readme",
        description: "Overview, quick start, and configuration",
        text: include_str!("../README.md"),
    },
    doc!(
        "design-spec",
        "Architecture, wire contracts, caching invariants, and CLI contract"
    ),
    doc!(
        "cache-awareness",
        "Design for prompt-cache timing: savepoints and fresh sessions (partly built)"
    ),
    doc!(
        "rpc-and-frontends",
        "Why --rpc exists, and a design for multi-session frontends (not built)"
    ),
    doc!(
        "implementation-plan",
        "Rust types, phased milestones, and audit traceability"
    ),
    doc!(
        "verification-plan",
        "TLA+ models, Kani proofs, property tests, and mutation tests"
    ),
    doc!(
        "benchmark-plan",
        "Evaluation against FreeHand, Pi, and Claude Code"
    ),
];

/// One line per document: its name and description.
fn list() -> String {
    let width = DOCS.iter().map(|d| d.name.len()).max().unwrap_or(0);
    DOCS.iter()
        .map(|d| format!("{:width$}  {}\n", d.name, d.description))
        .collect()
}

/// The document called `name`, or else the only one whose name starts with it. Ignores case,
/// and takes the path other documents link to, such as `docs/design-spec.md`.
fn find(name: &str) -> Result<&'static Doc, String> {
    let lower = name.to_lowercase();
    let wanted = lower.strip_prefix("docs/").unwrap_or(&lower);
    let wanted = wanted.strip_suffix(".md").unwrap_or(wanted);
    if let Some(doc) = DOCS.iter().find(|d| d.name == wanted) {
        return Ok(doc);
    }
    let mut matches = DOCS.iter().filter(|d| d.name.starts_with(wanted));
    match (matches.next(), matches.next()) {
        (Some(doc), None) => Ok(doc),
        (Some(_), Some(_)) => Err(format!("several docs match '{name}'")),
        (None, _) => Err(format!("no doc matches '{name}'")),
    }
}

/// Prints the document `name` selects, or the list without one. Returns the exit code.
pub fn run(name: Option<&str>) -> i32 {
    let listing;
    let text = match name.map(find) {
        Some(Ok(doc)) => doc.text,
        Some(Err(e)) => {
            eprint!("barehand: {e}; available docs:\n{}", list());
            return 1;
        }
        None => {
            listing = list();
            &listing
        }
    };
    let mut out = io::stdout().lock();
    match out.write_all(text.as_bytes()).and_then(|()| out.flush()) {
        Ok(()) => 0,
        // The reader, such as `head` or a pager, has seen enough.
        Err(e) if e.kind() == io::ErrorKind::BrokenPipe => 0,
        Err(e) => {
            eprintln!("barehand: cannot write to stdout: {e}");
            1
        }
    }
}
