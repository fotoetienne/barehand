//! `!cmd` and `!!cmd`: commands the user runs at the prompt. Compiled only with the `cli` feature.
//!
//! They run like those of the model (the same shell, directory, and environment, without input),
//! but their output is printed while they run, they have no time limit, and hooks do not see them.

use std::fs::{File, OpenOptions};
use std::io::{Read as _, Write as _};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};

use tempfile::TempPath;

use crate::agent::Agent;
use crate::bash::{
    ProcessGroupGuard, own_session, read_and_truncate_output, shell_command, with_trailer,
};
use crate::cli::{Sig, Signals};
use crate::output::{Parts, Printed, Printer};

/// How often new output is looked for.
const TICK: Duration = Duration::from_millis(50);

/// How much output is printed between looks at the signals.
const CHUNK: u64 = 64 * 1024;

/// A command entered at the prompt.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct UserCommand<'a> {
    pub command: &'a str,
    /// All of what was entered.
    pub entered: &'a str,
    /// The next message has the command and its output.
    pub attach: bool,
}

impl<'a> UserCommand<'a> {
    /// `text` is what the user entered. It can have several lines. A Markdown image is not a
    /// command.
    pub(crate) fn parse(text: &'a str) -> Option<Self> {
        let rest = text.strip_prefix('!')?;
        if rest.starts_with('[') && rest.lines().next().is_some_and(|l| l.contains("](")) {
            return None;
        }
        let attached = rest.strip_prefix('!');
        Some(Self {
            command: attached.unwrap_or(rest).trim(),
            entered: text,
            attach: attached.is_some(),
        })
    }
}

/// The command and its output, for the next message.
pub(crate) struct Attached {
    pub text: String,
    /// Has the whole output. Deleted if this is dropped, because the model could find it.
    file: TempPath,
}

impl Attached {
    /// Called when a message with `text`, which can name the file, was sent.
    pub(crate) fn sent(self) {
        let _ = self.file.keep();
    }
}

/// How [`run`] ended.
pub(crate) enum Ran {
    /// With what to add to the next message.
    Finished(Option<Attached>),
    /// A signal stopped it. If that was `Ctrl-C`, the session goes on.
    Stopped(Sig),
    /// Nobody reads the output any more.
    Unread,
}

/// Runs `user` in the session of `agent`, which does not notice.
pub(crate) async fn run(
    user: &UserCommand<'_>,
    agent: &Agent,
    printer: &Printer,
    signals: &mut Signals,
) -> std::io::Result<Ran> {
    let (cfg, session_dir) = (agent.config(), &agent.session().dir);
    std::fs::create_dir_all(&cfg.workdir)?;
    let startup = tokio::select! {
        biased;
        sig = signals.next() => return Ok(Ran::Stopped(sig)),
        startup = agent.login_shell().startup(cfg, session_dir) => startup,
    };
    let header = format!("$ {}\n", user.command);
    // The model may read all of an output it got a part of. It does not learn of any other.
    let (mut out, output) = if user.attach {
        let (path, file) = create_output(&session_dir.join("log").join("outputs"))?;
        (file, TempPath::try_from_path(path)?)
    } else {
        let file = tempfile::NamedTempFile::new()?;
        (file.reopen()?, file.into_temp_path())
    };
    out.write_all(header.as_bytes())?;
    let mut command = shell_command(user.command, cfg, session_dir, &startup);
    command
        .stdout(Stdio::from(out.try_clone()?))
        .stderr(Stdio::from(out));
    // Without the terminal, a program that asks for a password there fails; it would be stopped,
    // and wait forever, in the background.
    own_session(command.as_std_mut());
    let start = Instant::now();
    let mut child = command.spawn()?;
    drop(command);
    let mut group = ProcessGroupGuard::new(child.id());

    let mut live = Live::open(&output, header.len() as u64)?;
    let mut status = None;
    let stopped = loop {
        tokio::select! {
            biased;
            sig = signals.next() => break Some(Printed::Stopped(sig)),
            ended = child.wait() => {
                // What it left in the background goes on.
                group.disarm();
                status = Some((ended?, start.elapsed().as_secs_f64()));
            }
            () = tokio::time::sleep(TICK) => {}
        }
        match live.print_new(status.is_some(), printer, signals).await? {
            Printed::Yes if status.is_some() => break None,
            Printed::Yes => {}
            stopped => break Some(stopped),
        }
    };
    if let Some(stopped) = stopped {
        if status.is_none() {
            group.kill_group();
            let _ = child.wait().await;
            group.disarm();
        }
        if !live.parts.line_ended {
            printer.end_line_soon().await;
        }
        return Ok(match stopped {
            Printed::Stopped(sig) => Ran::Stopped(sig),
            _ => Ran::Unread,
        });
    }
    let Some((status, seconds)) = status else {
        unreachable!("it was not stopped, so it ended");
    };
    printer.command_ended(status.code(), seconds);
    if !user.attach {
        return Ok(Ran::Finished(None));
    }
    let body = read_and_truncate_output(&output, header.len() as u64, cfg.tool_output_max_chars)?;
    // Nothing in the output may look like a word of the user after it.
    let body = body.replace("</command_run_by_user", "<\\/command_run_by_user");
    let trailer = format!("[exit {}, {seconds:.1}s]", status.code().unwrap_or(-1));
    let text = format!(
        "<command_run_by_user>\n{header}{}\n</command_run_by_user>",
        with_trailer(&body, &trailer)
    );
    Ok(Ran::Finished(Some(Attached { text, file: output })))
}

/// A new file for the output of a command, which only its owner can read.
fn create_output(dir: &Path) -> std::io::Result<(PathBuf, File)> {
    std::fs::create_dir_all(dir)?;
    let mut number = 1;
    loop {
        let path = dir.join(format!("user_{number:03}.txt"));
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&path);
        match file {
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => number += 1,
            file => return Ok((path, file?)),
        }
    }
}

/// The output of a running command.
struct Live {
    file: File,
    read: u64,
    parts: Parts,
}

impl Live {
    fn open(path: &Path, header_len: u64) -> std::io::Result<Self> {
        use std::io::Seek as _;
        let mut file = File::open(path)?;
        file.seek(std::io::SeekFrom::Start(header_len))?;
        Ok(Self {
            file,
            read: header_len,
            parts: Parts::new(),
        })
    }

    /// Prints what is there and was not printed yet. With `last`, nothing follows: what a
    /// background process still writes is left out.
    async fn print_new(
        &mut self,
        last: bool,
        printer: &Printer,
        signals: &mut Signals,
    ) -> std::io::Result<Printed> {
        let len = self.file.metadata()?.len();
        loop {
            let mut bytes = Vec::new();
            let left = len.saturating_sub(self.read);
            (&self.file).take(left.min(CHUNK)).read_to_end(&mut bytes)?;
            self.read += bytes.len() as u64;
            let at_end = bytes.is_empty() || self.read >= len;
            let mut text = self.parts.push(&bytes, !(last && at_end));
            if last && at_end && !self.parts.line_ended {
                text.push('\n');
                self.parts.line_ended = true;
            }
            if !text.is_empty() {
                let printed = printer
                    .print_part(text, self.parts.line_ended, signals)
                    .await;
                if !matches!(printed, Printed::Yes) {
                    // It has ended the line.
                    self.parts.line_ended = true;
                    return Ok(printed);
                }
            }
            if at_end {
                return Ok(Printed::Yes);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_or_two_marks_start_a_command() {
        let parse = |text| UserCommand::parse(text).map(|c| (c.command, c.attach));
        assert_eq!(parse("!ls -l"), Some(("ls -l", false)));
        assert_eq!(parse("!! git diff"), Some(("git diff", true)));
        assert_eq!(parse("!cat <<E\na\nE"), Some(("cat <<E\na\nE", false)));
        assert_eq!(parse("!"), Some(("", false)));
        assert_eq!(parse("!!"), Some(("", true)));
        assert_eq!(parse("![ -f a ] && ls"), Some(("[ -f a ] && ls", false)));
        assert_eq!(parse("![a shot](a.png) is wrong"), None);
        assert_eq!(parse("ls!"), None);
    }

    #[test]
    fn each_output_gets_a_file_of_its_own() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let (first, _) = create_output(dir.path()).unwrap();
        let (second, file) = create_output(dir.path()).unwrap();
        assert_ne!(first, second);
        assert_eq!(file.metadata().unwrap().permissions().mode() & 0o777, 0o600);
    }
}
