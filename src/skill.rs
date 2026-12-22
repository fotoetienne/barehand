//! `barehand skill install`: the skill that teaches other agents to use barehand, compiled into
//! the binary so it matches the installed version.

use std::io::{self, Write};
use std::path::{Component, Path, PathBuf};

/// Every file in `contrib/skills/barehand/` needs a line here; `tests/skill_cli.rs` fails if one
/// is missing.
const FILES: &[(&str, &str)] = &[(
    "SKILL.md",
    include_str!("../contrib/skills/barehand/SKILL.md"),
)];

/// The folder of the skill inside a skills directory.
const NAME: &str = "barehand";

/// Where agents look for skills, below the home directory or a project.
const SKILLS_DIR: &str = ".agents/skills";

/// The skills directory the flags select.
fn skills_dir(project: bool, dir: Option<PathBuf>) -> Result<PathBuf, String> {
    if let Some(dir) = dir {
        // Shells leave the `~` of `--dir=~/skills` as it is.
        if dir.components().next() == Some(Component::Normal("~".as_ref())) {
            return Err(format!(
                "the shell did not expand ~ in --dir={0}; write --dir {0} with a space and no \
                 quotes, or ./{0} for a folder named ~",
                dir.display()
            ));
        }
        return Ok(dir);
    }
    if project {
        return Ok(Path::new(".").join(SKILLS_DIR));
    }
    match std::env::var_os("HOME") {
        Some(home) if !home.is_empty() => Ok(Path::new(&home).join(SKILLS_DIR)),
        _ => Err("HOME is not set; choose a skills directory with --dir".into()),
    }
}

/// Puts a new file with the contents `text` at `path`. If there is a symbolic or hard link, the
/// file it shares its contents with stays as it is.
fn replace(path: &Path, text: &str) -> io::Result<()> {
    let mut builder = tempfile::Builder::new();
    builder.prefix(".barehand.").suffix(".tmp");
    // Temporary files are private by default; the umask applies to this mode.
    #[cfg(unix)]
    builder.permissions(std::os::unix::fs::PermissionsExt::from_mode(0o666));
    let mut file = builder.tempfile_in(path.parent().unwrap_or(Path::new(".")))?;
    file.write_all(text.as_bytes())?;
    file.as_file().sync_all()?;
    file.persist(path)?;
    Ok(())
}

/// Writes the skill's files to `target` and returns the paths of those that were not up to date.
/// Unless `force`, writes nothing if a file exists with other contents.
fn install_to(target: &Path, force: bool) -> Result<Vec<PathBuf>, String> {
    let mut outdated = Vec::new();
    for (name, text) in FILES {
        let path = target.join(name);
        match std::fs::read(&path) {
            Ok(found) if found == text.as_bytes() => {}
            Ok(_) if !force => {
                return Err(format!(
                    "{} differs from the skill in this version of barehand: it was edited, or \
                     installed by another version; pass --force to replace it",
                    path.display()
                ));
            }
            Ok(_) => outdated.push((path, text)),
            Err(e) if e.kind() == io::ErrorKind::NotFound && path.is_symlink() && !force => {
                return Err(format!(
                    "{} is a broken link; pass --force to replace it",
                    path.display()
                ));
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => outdated.push((path, text)),
            Err(e) => return Err(format!("cannot read {}: {e}", path.display())),
        }
    }
    let mut written = Vec::new();
    for (path, text) in outdated {
        // Names the folder itself, which may be a broken link.
        if let Some(folder) = path.parent() {
            std::fs::create_dir_all(folder)
                .map_err(|e| format!("cannot create the folder {}: {e}", folder.display()))?;
        }
        replace(&path, text).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
        written.push(path);
    }
    Ok(written)
}

/// The line that reports `path` as written. Adds where the file really is if a link leads there,
/// since that may be in a checkout.
fn wrote(path: &Path) -> String {
    match (std::fs::canonicalize(path), std::path::absolute(path)) {
        (Ok(real), Ok(plain)) if real != plain => {
            format!("wrote {} (really {})\n", path.display(), real.display())
        }
        _ => format!("wrote {}\n", path.display()),
    }
}

/// Installs the skill and prints what was written. Returns the exit code.
pub fn install(project: bool, dir: Option<PathBuf>, force: bool) -> i32 {
    let result = skills_dir(project, dir).and_then(|dir| {
        let target = dir.join(NAME);
        let written = install_to(&target, force)?;
        Ok((target, written))
    });
    let (target, written) = match result {
        Ok(done) => done,
        Err(e) => {
            eprintln!("barehand: {e}");
            return 1;
        }
    };
    let mut report: String = written.iter().map(|path| wrote(path)).collect();
    if written.is_empty() {
        report = format!("{} is already up to date\n", target.display());
    }
    // The skill is installed, whether or not anyone reads this.
    let _ = io::stdout().write_all(report.as_bytes());
    0
}
