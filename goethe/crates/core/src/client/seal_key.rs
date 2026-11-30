// GOETHE_HOME/seal_key.json: the node's HPKE sealing key (`SealKey`), made once and rotated on `goethe update` or on demand (D40); `seq` feeds the signed directory entry.

use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine;
use goethe_proto::SealKey;
use serde::{Deserialize, Serialize};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

const FILE: &str = "seal_key.json";

static LOCK: Mutex<()> = Mutex::new(());

#[derive(Serialize, Deserialize)]
struct Stored {
    seq: u64,
    key_b64: String,
}

fn path(home: &Path) -> PathBuf {
    home.join(FILE)
}

fn read_stored(home: &Path) -> Option<Stored> {
    let p = path(home);
    let meta = std::fs::symlink_metadata(&p).ok()?;
    let uid = unsafe { libc::geteuid() };
    if !meta.file_type().is_file() || meta.uid() != uid || meta.mode() & 0o077 != 0 {
        return None;
    }
    let text = std::fs::read_to_string(&p).ok()?;
    serde_json::from_str(&text).ok()
}

fn write_stored(home: &Path, s: &Stored) -> Result<(), String> {
    let data = serde_json::to_vec(s).map_err(|e| e.to_string())?;
    crate::paths::write_private(&path(home), &data).map_err(|e| format!("cannot write {}: {e}", path(home).display()))
}

fn fresh(home: &Path, seq: u64) -> Result<(SealKey, u64), String> {
    let key = SealKey::generate();
    write_stored(home, &Stored { seq, key_b64: URL_SAFE_NO_PAD.encode(key.to_bytes()) })?;
    Ok((key, seq))
}

pub fn load_or_create(home: &Path) -> Result<(SealKey, u64), String> {
    // The pinned seal key and the `seq` of the directory entry it last signed; a damaged or missing file starts a fresh key at seq 1.
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    match read_stored(home).and_then(|s| URL_SAFE_NO_PAD.decode(&s.key_b64).ok().and_then(|b| SealKey::from_bytes(&b)).map(|k| (k, s.seq))) {
        Some(found) => Ok(found),
        None => fresh(home, 1),
    }
}

pub fn rotate(home: &Path) -> Result<(SealKey, u64), String> {
    // A new key, one seq ahead of whatever was pinned (or seq 1 for a node with none yet).
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let next = read_stored(home).map_or(1, |s| s.seq.saturating_add(1));
    fresh(home, next)
}


pub fn signed_entry(home: &Path, node_id: &str, org_id: &str) -> Result<goethe_proto::SignedEntry, String> {
    // The signed directory entry this node sends on its heartbeat: its current seal key at its current seq.
    let (seal, seq) = load_or_create(home)?;
    let key = super::link::node_key(home)?;
    let entry = goethe_proto::DirectoryEntry {
        schema: goethe_proto::NODE_SCHEMA.into(),
        node_id: node_id.into(),
        org_id: org_id.into(),
        seq,
        seal_pub: seal.public_b64(),
        tls_spki: Vec::new(),
        goethe_version: env!("CARGO_PKG_VERSION").into(),
        issued_ms: crate::sys::unix_ms(),
    };
    Ok(key.sign_entry(&entry))
}

pub fn directory_field(home: &Path, node_id: &str, org_id: &str) -> Option<crate::snapshot::Directory> {
    // The heartbeat's `directory` block: the signed entry bytes, its signature (so the install key still checks it), and the seq it carries (SPEC 1.5).
    let signed = signed_entry(home, node_id, org_id).ok()?;
    let (_, seq) = load_or_create(home).ok()?;
    Some(crate::snapshot::Directory { entry_b64: signed.entry_b64, sig_b64: signed.sig_b64, seq })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_key_is_made_once_private_and_rotation_moves_the_seq() {
        let h = tempfile::tempdir().unwrap();
        let (first, seq1) = load_or_create(h.path()).unwrap();
        assert_eq!(seq1, 1);
        assert_eq!(std::fs::metadata(path(h.path())).unwrap().mode() & 0o777, 0o600);
        let (again, seq_again) = load_or_create(h.path()).unwrap();
        assert_eq!((again.public_b64(), seq_again), (first.public_b64(), 1));
        let (rotated, seq2) = rotate(h.path()).unwrap();
        assert_eq!(seq2, 2);
        assert_ne!(rotated.public_b64(), first.public_b64());
        let (loaded, seq_loaded) = load_or_create(h.path()).unwrap();
        assert_eq!((loaded.public_b64(), seq_loaded), (rotated.public_b64(), 2));
    }

    #[test]
    fn a_loose_or_damaged_file_is_replaced_rather_than_trusted() {
        use std::os::unix::fs::PermissionsExt;
        let h = tempfile::tempdir().unwrap();
        let (first, _) = load_or_create(h.path()).unwrap();
        std::fs::set_permissions(path(h.path()), std::fs::Permissions::from_mode(0o644)).unwrap();
        let (replaced, seq) = load_or_create(h.path()).unwrap();
        assert_ne!(replaced.public_b64(), first.public_b64());
        assert_eq!(seq, 1);
        std::fs::write(path(h.path()), "{not json").unwrap();
        assert!(load_or_create(h.path()).is_ok());
    }
}
