//! Programs that look something up in the background for a session or for the process, and end with
//! it. Compiled only with the `cli` feature.

use std::io::{Error, Read as _, Result};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};
use std::time::Duration;

use crate::bash::{ProcessGroupGuard, own_group};

/// Runs one program after the other, until [`Lookup::stop`].
#[derive(Clone, Debug)]
pub(crate) struct Lookup(Arc<State>);

#[derive(Debug, Default)]
struct State {
    stopped: AtomicBool,
    /// Kills the program when it is dropped. `None` once the program was waited for, because its id
    /// can belong to another one then.
    running: Mutex<Option<ProcessGroupGuard>>,
}

/// Every lookup that something still uses.
static ALL: Mutex<Vec<Weak<State>>> = Mutex::new(Vec::new());

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl State {
    fn stop(&self) {
        self.stopped.store(true, Ordering::SeqCst);
        drop(lock(&self.running).take());
    }
}

impl Lookup {
    pub(crate) fn new() -> Self {
        let state = Arc::default();
        let mut all = lock(&ALL);
        all.retain(|other| other.strong_count() > 0);
        all.push(Arc::downgrade(&state));
        Self(state)
    }

    /// What `cmd` prints on stdout. It runs out of reach of `Ctrl-C`, which stops a turn and
    /// signals the process group of `barehand`.
    pub(crate) fn output(&self, cmd: &mut Command) -> Result<Output> {
        let stopped = || Error::other("the lookup was stopped");
        if self.is_stopped() {
            return Err(stopped());
        }
        own_group(cmd);
        // Without the lock, or `stop` would have to wait if the file system does not answer.
        let mut child = cmd
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()?;
        *lock(&self.0.running) = Some(ProcessGroupGuard::new(Some(child.id())));
        if self.is_stopped() {
            // Maybe before there was something to kill.
            self.stop();
        }
        let mut stdout = Vec::new();
        let read = child.stdout.take().expect("it is piped");
        let read = { read }.read_to_end(&mut stdout);
        // The lock is not held while this waits, so that `stop` still works.
        let status = loop {
            let mut running = lock(&self.0.running);
            if let Some(status) = child.try_wait().transpose() {
                if let Some(mut guard) = running.take() {
                    guard.disarm();
                }
                break status?;
            }
            drop(running);
            std::thread::sleep(Duration::from_millis(5));
        };
        read?;
        if self.is_stopped() {
            return Err(stopped());
        }
        Ok(Output {
            status,
            stdout,
            stderr: Vec::new(),
        })
    }

    pub(crate) fn is_stopped(&self) -> bool {
        self.0.stopped.load(Ordering::SeqCst)
    }

    /// Kills what runs, with the programs it started, and starts nothing any more. Does not wait.
    pub(crate) fn stop(&self) {
        self.0.stop();
    }
}

/// Stops every lookup, for the end of the process.
pub(crate) fn stop_all() {
    for state in lock(&ALL).iter().filter_map(Weak::upgrade) {
        state.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn sh(script: &str) -> Command {
        let mut cmd = Command::new("sh");
        cmd.args(["-c", script]);
        cmd
    }

    #[test]
    fn a_stopped_lookup_leaves_no_program_behind() {
        let dir = tempfile::TempDir::new().unwrap();
        let file = dir.path().join("pid");
        let lookup = Lookup::new();
        let out = lookup.output(&mut sh("echo a; exit 3")).unwrap();
        assert_eq!((out.status.code(), &out.stdout[..]), (Some(3), &b"a\n"[..]));

        // It has a child of its own, which has the pipe open too.
        let script = format!(
            "sleep 600 & echo $! > '{0}.tmp'; mv '{0}.tmp' '{0}'; wait",
            file.display()
        );
        let other = lookup.clone();
        let thread = std::thread::spawn(move || other.output(&mut sh(&script)).is_err());
        let deadline = Instant::now() + Duration::from_secs(60);
        while !file.exists() {
            assert!(Instant::now() < deadline, "it did not start");
            std::thread::sleep(Duration::from_millis(5));
        }
        lookup.stop();
        // Ends only once nothing has the pipe open.
        assert!(thread.join().unwrap());

        let ran = dir.path().join("ran");
        let script = format!("touch '{}'", ran.display());
        assert!(lookup.output(&mut sh(&script)).is_err());
        assert!(!ran.exists());
    }
}
