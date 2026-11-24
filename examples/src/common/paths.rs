//! Paths for the files examples write.
//!
//! Where an example keeps its files is not part of what it teaches, so it is never an env var a
//! reader has to set. Every path sits under one shared root instead:
//!
//! - On Unix-like systems the root lives in the OS temporary directory (`std::env::temp_dir()`:
//!   `$TMPDIR` on macOS, `/tmp` on Linux).
//! - On Windows it lives in the per-user local data directory (`%LOCALAPPDATA%`), which is
//!   writable and survives temp cleanup; if that variable is absent we fall back to temp.
//!
//! One root keeps the files easy to find and remove, and keeps platform details out of examples.

use std::io;
use std::path::PathBuf;

const ROOT: &str = "opai-agents-examples";

/// A writable path for one example's file or directory, e.g. `example_path("sessions.db")`.
///
/// `name` may contain folders. Its parent is created here because `SqliteSession::open` cannot
/// create one; session backends and trace sinks create their own directory when given one.
pub fn example_path(name: &str) -> io::Result<PathBuf> {
    let path = base_dir().join(ROOT).join(name);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    Ok(path)
}

/// An example file that starts empty, e.g. `fresh_example_file("sessions.db")`.
///
/// The file is removed before the example uses it; the first reader recreates it, schema and all.
/// SQLite's `-wal` / `-shm` sidecars go too, otherwise a crashed run could resurrect old pages.
pub fn fresh_example_file(name: &str) -> io::Result<PathBuf> {
    let path = example_path(name)?;
    for suffix in ["", "-wal", "-shm"] {
        let mut candidate = path.clone().into_os_string();
        candidate.push(suffix);
        match std::fs::remove_file(PathBuf::from(candidate)) {
            Ok(()) => {}
            Err(err) if err.kind() == io::ErrorKind::NotFound => {}
            Err(err) => return Err(err),
        }
    }
    Ok(path)
}

fn base_dir() -> PathBuf {
    if cfg!(windows) {
        std::env::var_os("LOCALAPPDATA")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir)
    } else {
        std::env::temp_dir()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_path_shares_one_named_root() {
        let file = example_path("agents-multi-session.db").unwrap();
        assert_eq!(file.file_name().unwrap(), "agents-multi-session.db");
        assert_eq!(file.parent().unwrap().file_name().unwrap(), ROOT);
        assert!(file.starts_with(base_dir()));
    }

    #[test]
    fn the_parent_is_ready_for_sqlite() {
        let path = example_path("agents-sessions.db").unwrap();
        assert!(path.parent().unwrap().is_dir());
    }

    #[test]
    fn a_fresh_file_is_removed_with_its_sidecars() {
        let name = format!("agents-fresh-test-{}.db", std::process::id());
        let path = fresh_example_file(&name).unwrap();
        std::fs::write(&path, b"old").unwrap();
        let mut wal = path.clone().into_os_string();
        wal.push("-wal");
        let wal = PathBuf::from(wal);
        std::fs::write(&wal, b"old").unwrap();

        let again = fresh_example_file(&name).unwrap();
        assert_eq!(again, path);
        assert!(!path.exists());
        assert!(!wal.exists());
    }
}
