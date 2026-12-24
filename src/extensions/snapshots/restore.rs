//! Puts files back for `/undo`.
//!
//! Other programs can work in the folder meanwhile. So a file is only replaced or removed if it is
//! still what `/undo` has seen, and saved, there: it is renamed first, and looked at under a name
//! that nobody else uses. The folders are held open and entered one by one, never through a
//! symbolic link, so a link that takes the place of one of them cannot lead out of the working
//! directory.

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Error, Read, Write};
use std::path::Path;
use std::process::Stdio;

use super::{Blob, Files, Restored, RestoredFile, Stamp};

/// What `/undo` has seen at the path of a file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Seen {
    File(Blob),
    /// Its contents are not saved.
    Large(Stamp),
}

/// The files that were restored, and those that were not, with the reason.
pub(super) type Outcomes = (Vec<RestoredFile>, Vec<(String, String)>);

/// What [`Job::run`] does.
pub(super) struct Job {
    /// In the order of their paths.
    pub files: Files,
    /// What is there now. A path that is not in it had no file.
    pub seen: BTreeMap<String, Seen>,
    /// See [`super::Snapshot::closed`].
    pub closed: BTreeMap<String, u32>,
    /// `git cat-file --batch`.
    pub cat: std::process::Command,
}

impl Job {
    #[cfg(unix)]
    pub fn run(self, workdir: &Path) -> Outcomes {
        let mut done = Outcomes::default();
        let folder = match unix::Folder::open(workdir) {
            Ok(folder) => folder,
            Err(e) => {
                let failed = self
                    .files
                    .into_iter()
                    .map(|(path, _)| (path, e.to_string()));
                return (Vec::new(), failed.collect());
            }
        };
        let mut add = |path: String, result: std::io::Result<Restored>| match result {
            Ok(change) => done.0.push(RestoredFile { path, change }),
            Err(e) => done.1.push((path, e.to_string())),
        };
        let mut blobs = Blobs::new(self.cat);
        // First what is in the way: a file can have taken the place of a folder, or the other way
        // round.
        let (old, new): (Vec<_>, Vec<_>) =
            self.files.into_iter().partition(|(_, blob)| blob.is_some());
        for (path, _) in new {
            let removed = folder.remove(&path, self.seen.get(&path), &mut blobs);
            add(path, removed.map(|()| Restored::Removed));
        }
        for (path, blob) in old {
            let Some(blob) = blob else { continue };
            let seen = self.seen.get(&path);
            let written = blobs.read(&blob.sha).and_then(|bytes| {
                folder.write(&path, &blob, &bytes, seen, &self.closed, &mut blobs)
            });
            add(path, written);
        }
        done.0.sort_by(|a, b| a.path.cmp(&b.path));
        done
    }

    #[cfg(not(unix))]
    pub fn run(self, _workdir: &Path) -> Outcomes {
        let why = "files cannot be restored on this system";
        let failed = self
            .files
            .into_iter()
            .map(|(path, _)| (path, why.to_string()));
        (Vec::new(), failed.collect())
    }
}

/// Reads contents from `git cat-file --batch`, which starts when it is needed.
struct Blobs {
    command: std::process::Command,
    git: Option<(
        std::process::Child,
        std::process::ChildStdin,
        BufReader<std::process::ChildStdout>,
    )>,
}

#[cfg_attr(not(unix), allow(dead_code))]
impl Blobs {
    fn new(mut command: std::process::Command) -> Self {
        command.stdin(Stdio::piped()).stderr(Stdio::null());
        Self { command, git: None }
    }

    fn read(&mut self, sha: &str) -> std::io::Result<Vec<u8>> {
        let unreadable = || Error::other("its contents cannot be read from the snapshot");
        if self.git.is_none() {
            let mut child = self.command.spawn()?;
            let stdin = child.stdin.take().ok_or_else(unreadable)?;
            let stdout = child.stdout.take().ok_or_else(unreadable)?;
            self.git = Some((child, stdin, BufReader::new(stdout)));
        }
        let (_, stdin, stdout) = self.git.as_mut().ok_or_else(unreadable)?;
        writeln!(stdin, "{sha}")?;
        stdin.flush()?;
        let mut header = String::new();
        stdout.read_line(&mut header)?;
        let size = match header.split_whitespace().collect::<Vec<_>>()[..] {
            [found, "blob", size] if found == sha => size.parse::<usize>().ok(),
            _ => None,
        };
        // With the newline after it.
        let mut bytes = vec![0; size.ok_or_else(unreadable)? + 1];
        stdout.read_exact(&mut bytes)?;
        bytes.pop();
        Ok(bytes)
    }
}

impl Drop for Blobs {
    fn drop(&mut self) {
        if let Some((mut child, stdin, _)) = self.git.take() {
            // Ends it.
            drop(stdin);
            let _ = child.wait();
        }
    }
}

#[cfg(unix)]
mod unix {
    use std::collections::BTreeMap;
    use std::ffi::OsStr;
    use std::fs::File;
    use std::io::{Error, ErrorKind, Read, Write};
    use std::os::fd::OwnedFd;
    use std::os::unix::ffi::OsStrExt;
    use std::path::Path;

    use rustix::fs::{AtFlags, CWD, Dir, FileType, Mode, OFlags, RawMode, Stat};
    use rustix::io::Errno;

    use super::super::{Blob, MAX_FILE, Restored, Stamp, no_folder};
    use super::{Blobs, Seen};

    const FOLDER: OFlags = OFlags::RDONLY
        .union(OFlags::DIRECTORY)
        .union(OFlags::NOFOLLOW)
        .union(OFlags::CLOEXEC);

    fn changed() -> Error {
        Error::other("it has changed while /undo was running, and was left as it is")
    }

    fn other_files() -> Error {
        Error::other("a folder with other files is in its place")
    }

    fn kind(stat: &Stat) -> FileType {
        FileType::from_raw_mode(stat.st_mode)
    }

    // `RawMode` is another type on each system.
    #[allow(clippy::useless_conversion)]
    fn permissions(stat: &Stat) -> u32 {
        u32::from(stat.st_mode) & 0o777
    }

    #[allow(clippy::unnecessary_cast)]
    fn mode(bits: u32) -> Mode {
        Mode::from_bits_truncate(bits as RawMode)
    }

    /// Whether they are of the same file, with the same contents.
    fn is_same(a: &Stat, b: &Stat) -> bool {
        let of = |stat: &Stat| (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mode);
        of(a) == of(b) && (a.st_mtime, a.st_mtime_nsec) == (b.st_mtime, b.st_mtime_nsec)
    }

    /// The permissions of a file that gets the contents of `blob`, or `None` for those of a new one.
    /// `closed` is what [`super::super::Snapshot::closed`] says, and `now` are those of the file that
    /// it replaces.
    fn new_permissions(blob: &Blob, closed: Option<u32>, now: Option<u32>) -> Option<u32> {
        match (closed, now) {
            // Not more open than it is now either.
            (Some(closed), now) => Some(closed & (now.unwrap_or(0o777) | 0o700)),
            // Git only knows whether a file is executable. The rest stays.
            (None, Some(now)) if blob.mode == "100755" => Some(now | (now & 0o444) >> 2),
            (None, Some(now)) => Some(now & !0o111),
            (None, None) => None,
        }
    }

    /// A folder that is open.
    pub(super) struct Folder(OwnedFd);

    impl Folder {
        pub fn open(path: &Path) -> std::io::Result<Self> {
            Ok(Self(rustix::fs::openat(CWD, path, FOLDER, Mode::empty())?))
        }

        fn folder(&self, name: &str) -> std::io::Result<Self> {
            Ok(Self(rustix::fs::openat(
                &self.0,
                name,
                FOLDER,
                Mode::empty(),
            )?))
        }

        fn stat(&self, name: &str) -> std::io::Result<Option<Stat>> {
            match rustix::fs::statat(&self.0, name, AtFlags::SYMLINK_NOFOLLOW) {
                Ok(stat) => Ok(Some(stat)),
                Err(Errno::NOENT) => Ok(None),
                Err(e) => Err(e.into()),
            }
        }

        /// Opens the folders that `path` is in, the outermost first. `None` if one is not there.
        /// With `create`, which has the permissions of those that are closed, makes them.
        fn enter(
            &self,
            path: &str,
            create: Option<&BTreeMap<String, u32>>,
        ) -> std::io::Result<Option<Vec<Self>>> {
            let mut open: Vec<Self> = Vec::new();
            for (slash, _) in path.match_indices('/') {
                let last = open.last().unwrap_or(self);
                let name = path[..slash].rsplit('/').next().unwrap_or_default();
                if let Some(closed) = create {
                    // Without those of the user, nothing could be put in it.
                    let bits = closed
                        .get(&path[..=slash])
                        .map_or(0o777, |bits| bits | 0o700);
                    match rustix::fs::mkdirat(&last.0, name, mode(bits)) {
                        Ok(()) | Err(Errno::EXIST) => {}
                        Err(e) => return Err(e.into()),
                    }
                }
                let next = match last.folder(name) {
                    Ok(next) => next,
                    Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
                    Err(e) => {
                        return Err(match last.stat(name)?.as_ref().map(kind) {
                            Some(FileType::Directory) => e,
                            _ => Error::other(no_folder(&path[..slash])),
                        });
                    }
                };
                open.push(next);
            }
            Ok(Some(open))
        }

        /// Renames `from`, unless there is something with the name `to`.
        fn rename_new(&self, from: &str, to: &str) -> std::io::Result<()> {
            #[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
            {
                let flags = rustix::fs::RenameFlags::NOREPLACE;
                match rustix::fs::renameat_with(&self.0, from, &self.0, to, flags) {
                    // The file system cannot do that.
                    Err(Errno::INVAL | Errno::NOSYS | Errno::NOTSUP) => {}
                    renamed => return Ok(renamed?),
                }
            }
            if self.stat(to)?.is_some() {
                return Err(ErrorKind::AlreadyExists.into());
            }
            Ok(rustix::fs::renameat(&self.0, from, &self.0, to)?)
        }

        fn remove_file(&self, name: &str) -> std::io::Result<()> {
            Ok(rustix::fs::unlinkat(&self.0, name, AtFlags::empty())?)
        }

        /// Fails if there is anything in it.
        fn remove_folder(&self, name: &str) -> std::io::Result<()> {
            Ok(rustix::fs::unlinkat(&self.0, name, AtFlags::REMOVEDIR)?)
        }

        /// The names in it, and whether each is a folder. `None` for one that is not UTF-8, which is
        /// never a file to remove.
        fn entries(&self) -> std::io::Result<Vec<Option<(String, bool)>>> {
            let mut entries = Vec::new();
            for entry in Dir::read_from(&self.0)? {
                let entry = entry?;
                let name = match entry.file_name().to_str() {
                    Ok("." | "..") => continue,
                    Ok(name) => name.to_string(),
                    Err(_) => {
                        entries.push(None);
                        continue;
                    }
                };
                let is_folder = self.stat(&name)?.as_ref().map(kind) == Some(FileType::Directory);
                entries.push(Some((name, is_folder)));
            }
            Ok(entries)
        }

        fn has_files(&self) -> std::io::Result<bool> {
            for entry in self.entries()? {
                match entry {
                    Some((name, true)) if !self.folder(&name)?.has_files()? => {}
                    _ => return Ok(true),
                }
            }
            Ok(false)
        }

        /// Removes the folder `name`, in which there are only other folders.
        fn remove_empty(&self, name: &str) -> std::io::Result<()> {
            let folder = self.folder(name)?;
            for (name, is_folder) in folder.entries()?.into_iter().flatten() {
                if is_folder {
                    folder.remove_empty(&name)?;
                }
            }
            self.remove_folder(name)
        }

        fn is_as_seen(
            &self,
            name: &str,
            stat: &Stat,
            seen: Option<&Seen>,
            blobs: &mut Blobs,
        ) -> std::io::Result<bool> {
            let blob = match (seen, kind(stat)) {
                (Some(Seen::File(blob)), FileType::Symlink) if blob.mode == "120000" => {
                    let target = rustix::fs::readlinkat(&self.0, name, Vec::new())?;
                    return Ok(blobs.read(&blob.sha)? == target.as_bytes());
                }
                (Some(Seen::File(blob)), FileType::RegularFile) => Some(blob),
                (Some(Seen::Large(_)), FileType::RegularFile) => None,
                _ => return Ok(false),
            };
            // Without waiting for a pipe that has taken its place.
            let flags = OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::CLOEXEC | OFlags::NONBLOCK;
            let mut file = File::from(rustix::fs::openat(&self.0, name, flags, Mode::empty())?);
            let Some(blob) = blob else {
                let is = Stamp::of(&file.metadata()?);
                return Ok(matches!(seen, Some(Seen::Large(stamp)) if *stamp == is));
            };
            let is_program = permissions(stat) & 0o100 != 0;
            let mut bytes = Vec::new();
            Read::by_ref(&mut file)
                .take(MAX_FILE + 1)
                .read_to_end(&mut bytes)?;
            Ok(blob.mode == if is_program { "100755" } else { "100644" }
                && blobs.read(&blob.sha)? == bytes)
        }

        /// Gives the file `name` another name, which this returns, if it is as `seen`. `None` if
        /// there is no file.
        fn set_aside(
            &self,
            name: &str,
            seen: Option<&Seen>,
            blobs: &mut Blobs,
        ) -> std::io::Result<Option<(String, Stat)>> {
            let Some(was) = self.stat(name)? else {
                return Ok(None);
            };
            if !self.is_as_seen(name, &was, seen, blobs)? {
                return Err(changed());
            }
            let aside = temp_name();
            match rustix::fs::renameat(&self.0, name, &self.0, &aside) {
                Ok(()) => {}
                Err(Errno::NOENT) => return Ok(None),
                Err(e) => return Err(e.into()),
            }
            // It can have been replaced or changed just before that.
            if self.stat(&aside)?.is_some_and(|is| is_same(&was, &is)) {
                return Ok(Some((aside, was)));
            }
            self.put_back(&aside, name)?;
            Err(changed())
        }

        fn put_back(&self, aside: &str, name: &str) -> std::io::Result<()> {
            self.rename_new(aside, name).map_err(|e| {
                Error::other(format!(
                    "it has changed while /undo was running. An earlier version is next to it, in \
                     {aside} ({e})"
                ))
            })
        }

        /// Removes the file, and the folders that are empty without it.
        pub fn remove(
            &self,
            path: &str,
            seen: Option<&Seen>,
            blobs: &mut Blobs,
        ) -> std::io::Result<()> {
            let folders = match self.enter(path, None) {
                Ok(Some(folders)) => folders,
                // Something else is in the place of a folder, so the file is gone.
                Ok(None) => return Ok(()),
                Err(e) if e.kind() == ErrorKind::Other => return Ok(()),
                Err(e) => return Err(e),
            };
            let names: Vec<&str> = path.split('/').collect();
            let folder = |depth: usize| match depth {
                0 => self,
                _ => &folders[depth - 1],
            };
            let last = names.len() - 1;
            if let Some((aside, _)) = folder(last).set_aside(names[last], seen, blobs)? {
                folder(last).remove_file(&aside)?;
            }
            for depth in (0..last).rev() {
                if folder(depth).remove_folder(names[depth]).is_err() {
                    break;
                }
            }
            Ok(())
        }

        /// Gives the file the contents of `blob`, which are `bytes`.
        pub fn write(
            &self,
            path: &str,
            blob: &Blob,
            bytes: &[u8],
            seen: Option<&Seen>,
            closed: &BTreeMap<String, u32>,
            blobs: &mut Blobs,
        ) -> std::io::Result<Restored> {
            let folders = self.enter(path, Some(closed))?.ok_or_else(changed)?;
            let folder = folders.last().unwrap_or(self);
            let name = path.rsplit('/').next().unwrap_or(path);
            let was = folder.stat(name)?;
            if was.as_ref().map(kind) == Some(FileType::Directory) {
                if folder.folder(name)?.has_files()? {
                    return Err(other_files());
                }
                folder.remove_empty(name)?;
            }
            let now = was.filter(|stat| kind(stat) == FileType::RegularFile);
            let now = now.as_ref().map(permissions);
            let mode = new_permissions(blob, closed.get(path).copied(), now);
            // Written next to it first, so that it is never there in part.
            let new = temp_name();
            let placed = folder.create(&new, blob, bytes, mode).and_then(|()| {
                let aside = folder.set_aside(name, seen, blobs)?;
                let Err(e) = folder.rename_new(&new, name) else {
                    return Ok(aside);
                };
                if let Some((aside, _)) = aside {
                    folder.put_back(&aside, name)?;
                }
                Err(match e.kind() {
                    ErrorKind::AlreadyExists => changed(),
                    _ => e,
                })
            });
            match placed {
                Ok(Some((aside, _))) => {
                    let _ = folder.remove_file(&aside);
                    Ok(Restored::Reset)
                }
                Ok(None) => Ok(Restored::Recreated),
                Err(e) => {
                    let _ = folder.remove_file(&new);
                    Err(e)
                }
            }
        }

        fn create(
            &self,
            name: &str,
            blob: &Blob,
            bytes: &[u8],
            permissions: Option<u32>,
        ) -> std::io::Result<()> {
            if blob.mode == "120000" {
                let target = OsStr::from_bytes(bytes);
                return Ok(rustix::fs::symlinkat(target, &self.0, name)?);
            }
            // The umask of the user takes something away from those of a new file.
            let at_first = match permissions {
                Some(_) => 0o600,
                None if blob.mode == "100755" => 0o777,
                None => 0o666,
            };
            let flags = OFlags::WRONLY | OFlags::CREATE | OFlags::EXCL | OFlags::CLOEXEC;
            let mut file = File::from(rustix::fs::openat(&self.0, name, flags, mode(at_first))?);
            if let Some(mode) = permissions {
                let mode = std::os::unix::fs::PermissionsExt::from_mode(mode);
                file.set_permissions(mode)?;
            }
            file.write_all(bytes)
        }
    }

    fn temp_name() -> String {
        format!(".barehand-undo-{:016x}", rand::random::<u64>())
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn blobs() -> Blobs {
            Blobs::new(std::process::Command::new("false"))
        }

        #[test]
        fn a_link_in_the_place_of_a_folder_does_not_lead_out() {
            let root = tempfile::TempDir::new().unwrap();
            let path = |name: &str| root.path().join(name);
            for dir in ["work/d", "outside"] {
                std::fs::create_dir_all(path(dir)).unwrap();
                std::fs::write(path(dir).join("f"), "").unwrap();
            }
            let work = Folder::open(&path("work")).unwrap();
            let folders = work.enter("d/f", None).unwrap().unwrap();
            // At the worst moment: the folder was found, and nothing was done in it yet.
            std::fs::rename(path("work/d"), path("work/moved")).unwrap();
            std::os::unix::fs::symlink(path("outside"), path("work/d")).unwrap();
            let blob = Blob {
                mode: "100644".to_string(),
                sha: String::new(),
            };
            folders[0].create("new", &blob, b"", None).unwrap();
            folders[0].remove_file("f").unwrap();
            assert!(path("outside/f").exists() && !path("outside/new").exists());
            assert!(path("work/moved/new").exists() && !path("work/moved/f").exists());

            // From here on, the link is found.
            assert!(work.enter("d/f", None).is_err());
            let closed = BTreeMap::new();
            let written = work.write("d/new", &blob, b"", None, &closed, &mut blobs());
            assert!(
                written
                    .unwrap_err()
                    .to_string()
                    .contains("no folder any more")
            );
            work.remove("d/f", None, &mut blobs()).unwrap();
            assert!(path("outside/f").exists() && !path("outside/new").exists());
        }

        #[test]
        fn nothing_new_is_overwritten() {
            let root = tempfile::TempDir::new().unwrap();
            let folder = Folder::open(root.path()).unwrap();
            for name in ["old", "new"] {
                std::fs::write(root.path().join(name), name).unwrap();
            }
            let e = folder.rename_new("old", "new").unwrap_err();
            assert_eq!(e.kind(), ErrorKind::AlreadyExists);
            // Then it says where the other version is.
            let e = folder.put_back("old", "new").unwrap_err();
            assert!(e.to_string().contains("next to it, in old"), "{e}");
            let read = |name: &str| std::fs::read_to_string(root.path().join(name)).unwrap();
            assert_eq!([read("old"), read("new")], ["old", "new"]);
        }

        #[test]
        fn a_restored_file_is_not_more_open_than_before() {
            let new = |mode: &str, closed, now| {
                let blob = Blob {
                    mode: mode.to_string(),
                    sha: String::new(),
                };
                new_permissions(&blob, closed, now)
            };
            assert_eq!(new("100644", None, None), None);
            assert_eq!(new("100644", None, Some(0o755)), Some(0o644));
            assert_eq!(new("100755", None, Some(0o640)), Some(0o750));
            assert_eq!(new("100644", Some(0o600), None), Some(0o600));
            assert_eq!(new("100644", Some(0o600), Some(0o644)), Some(0o600));
            // The user has closed it since.
            assert_eq!(new("100644", Some(0o640), Some(0o600)), Some(0o600));
            assert_eq!(new("100755", Some(0o700), Some(0o644)), Some(0o700));
        }
    }
}
