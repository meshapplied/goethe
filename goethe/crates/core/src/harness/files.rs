// Configuration and credential files are changed through checked atomic replacements.

use super::Harness;
use crate::security;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::Path;

pub(super) fn lock(home: &Path) -> Result<File, String> {
    // All persistent harness changes in one Goethe home are serialized across processes.
    fs::create_dir_all(home).map_err(|e| format!("harness lock directory: {e}"))?;
    let file = OpenOptions::new()
        .write(true)
        .create(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW)
        .open(home.join(".harness.lock"))
        .map_err(|e| format!("open harness lock: {e}"))?;
    file.lock()
        .map_err(|e| format!("lock harness settings: {e}"))?;
    Ok(file)
}

pub(super) struct Snapshot {
    pub(super) content: Option<String>,
    mode: u32,
}

impl Snapshot {
    pub(super) fn read(path: &Path) -> Result<Self, String> {
        // Symlinks and special files are refused before content is read or replaced.
        let error = |e| format!("read {}: {e}", path.display());
        let mut file = match OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(path)
        {
            Ok(file) => file,
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                return Ok(Self {
                    content: None,
                    mode: 0o600,
                })
            }
            Err(e) => return Err(error(e)),
        };
        let metadata = file.metadata().map_err(error)?;
        if !metadata.is_file() {
            return Err(format!("{} is not a regular file", path.display()));
        }
        let mut content = String::new();
        file.read_to_string(&mut content).map_err(error)?;
        Ok(Self {
            content: Some(content),
            mode: metadata.permissions().mode() & 0o777,
        })
    }

    pub(super) fn text(&self) -> &str {
        self.content.as_deref().unwrap_or("")
    }

    pub(super) fn replace(
        &self,
        path: &Path,
        content: Option<&str>,
        private: bool,
    ) -> Result<(), String> {
        // A temporary file starts owner-only and is synced before publishing. The input snapshot is checked again before the rename.
        let mode = if private { 0o600 } else { self.mode };
        if self.content.as_deref() == content && (content.is_none() || self.mode == mode) {
            return Ok(());
        }
        let parent = path.parent().ok_or("harness path lacks a directory")?;
        fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
        let temp = parent.join(format!(".goethe-tmp-{}", security::random_hex(16)));
        let result = (|| {
            if let Some(content) = content {
                let mut file = OpenOptions::new()
                    .create_new(true)
                    .write(true)
                    .mode(0o600)
                    .open(&temp)?;
                file.write_all(content.as_bytes())?;
                file.set_permissions(fs::Permissions::from_mode(mode))?;
                file.sync_all()?;
            }
            let latest = Self::read(path).map_err(io::Error::other)?;
            if self.content != latest.content || self.mode != latest.mode {
                return Err(io::Error::other(
                    "file changed while Goethe was preparing the update",
                ));
            }
            match content {
                Some(_) => fs::rename(&temp, path)?,
                None => fs::remove_file(path)?,
            }
            File::open(parent)?.sync_all()
        })();
        if result.is_err() && content.is_some() {
            let _ = fs::remove_file(&temp);
        }
        result.map_err(|e| format!("update {}: {e}", path.display()))
    }
}

fn variable(line: &str, name: &str) -> Option<String> {
    let line = line.trim();
    let bare = line.strip_prefix("export ").unwrap_or(line);
    let (key, value) = bare.split_once('=')?;
    if key.trim_end() != name {
        return None;
    }
    Some(value.trim().to_owned())
}

pub(super) fn credential(h: Harness, file: &Snapshot) -> Result<Option<String>, String> {
    // A user-defined credential occupying the same location is recognized before any overwrite is attempted.
    if h != Harness::Hermes {
        return Ok(file.content.as_ref().map(|text| text.trim().to_owned()));
    }
    let mut matches = file
        .text()
        .lines()
        .filter_map(|line| variable(line, h.env_var()));
    let credential = matches.next();
    if matches.next().is_some() {
        return Err(format!(
            "multiple {} assignments in Hermes credential file",
            h.env_var()
        ));
    }
    Ok(credential)
}

pub(super) fn credential_text(h: Harness, file: &Snapshot, token: Option<&str>) -> Option<String> {
    // Unrelated Hermes assignments and comments are copied byte for byte.
    if h != Harness::Hermes {
        return token.map(|token| format!("{token}\n"));
    }
    let mut updated: String = file
        .text()
        .split_inclusive('\n')
        .filter(|line| variable(line, h.env_var()).is_none())
        .collect();
    if let Some(token) = token {
        if !updated.is_empty() && !updated.ends_with('\n') {
            updated.push('\n');
        }
        updated.push_str(&format!("{}={token}\n", h.env_var()));
    }
    Some(updated)
}
