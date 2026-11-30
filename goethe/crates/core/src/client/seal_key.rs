// GOETHE_HOME/seal_key.json: the node's HPKE sealing key (`SealKey`), made once and rotated on `goethe update` or on demand (D40); `seq` feeds the signed directory entry, kept signed in seal_entry.json until the key changes.

use crate::errcode::{self, Code};
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine;
use goethe_proto::{SealKey, SignedEntry};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

const FILE: &str = "seal_key.json";
const ENTRY_FILE: &str = "seal_entry.json";
const MAX_BYTES: u64 = 4096;

static LOCK: Mutex<()> = Mutex::new(());

#[derive(Serialize, Deserialize)]
struct Stored {
    seq: u64,
    key_b64: String,
}

fn path(home: &Path) -> PathBuf {
    home.join(FILE)
}

fn entry_path(home: &Path) -> PathBuf {
    home.join(ENTRY_FILE)
}

fn damaged(home: &Path, why: &str) -> String {
    format!("{} {why}; nothing is sealed to this node until you run goethe remote reseal", path(home).display())
}

fn read(home: &Path) -> Result<Option<(SealKey, u64)>, String> {
    // The stored key, None only when the file does not exist; a loose, oversized or damaged file is an error and is left alone.
    let Some(text) = super::link::read_private(&path(home), MAX_BYTES, false)? else {
        return Ok(None);
    };
    let s: Stored = serde_json::from_str(&text).map_err(|_| damaged(home, "is damaged"))?;
    let key = URL_SAFE_NO_PAD.decode(&s.key_b64).ok().and_then(|b| SealKey::from_bytes(&b)).ok_or_else(|| damaged(home, "holds no usable key"))?;
    Ok(Some((key, s.seq)))
}

fn fresh(home: &Path, seq: u64) -> Result<(SealKey, u64), String> {
    let key = SealKey::generate();
    let data = serde_json::to_vec(&Stored { seq, key_b64: URL_SAFE_NO_PAD.encode(key.to_bytes()) }).map_err(|e| e.to_string())?;
    crate::paths::write_private(&path(home), &data).map_err(|e| format!("cannot write {}: {e}", path(home).display()))?;
    Ok((key, seq))
}

fn load_locked(home: &Path) -> Result<(SealKey, u64), String> {
    match read(home) {
        Ok(Some(found)) => Ok(found),
        Ok(None) => fresh(home, 1),
        Err(e) => {
            errcode::record_at(home, Code::RemoteSeal, &e);
            Err(e)
        }
    }
}

pub fn load_or_create(home: &Path) -> Result<(SealKey, u64), String> {
    // The pinned seal key and its `seq`; a node without the file starts one at seq 1, any other failure is logged under REMOTE_SEAL and leaves the file as it is.
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    load_locked(home)
}

pub fn rotate(home: &Path) -> Result<(SealKey, u64), String> {
    // A new key one seq ahead (seq 1 for a node with none yet), for `goethe update`; an unreadable file stays and is an error, since its seq is unknown.
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    match read(home)? {
        Some((_, seq)) => fresh(home, seq.saturating_add(1)),
        None => fresh(home, 1),
    }
}

pub fn reseal(home: &Path) -> Result<(SealKey, u64), String> {
    // `goethe remote reseal`: like `rotate`, and also replaces an unreadable file, at a seq of at least the clock's seconds so it never goes back.
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let seq = match read(home) {
        Ok(Some((_, seq))) => seq.saturating_add(1),
        Ok(None) => 1,
        Err(_) => raw_seq(home).map_or(0, |s| s.saturating_add(1)).max(crate::sys::unix_secs().max(1) as u64),
    };
    fresh(home, seq)
}

fn raw_seq(home: &Path) -> Option<u64> {
    // The seq of a file `read` refused (wrong mode or owner), when it is still a small regular file holding JSON.
    let meta = std::fs::symlink_metadata(path(home)).ok()?;
    if !meta.file_type().is_file() || meta.len() > MAX_BYTES {
        return None;
    }
    serde_json::from_slice::<serde_json::Value>(&std::fs::read(path(home)).ok()?).ok()?.get("seq")?.as_u64()
}

pub fn directory_field(home: &Path, node_id: &str, org_id: &str) -> Option<crate::snapshot::Directory> {
    // The heartbeat's `directory` block: this node's seal key at its seq, signed by the install key once per key (SPEC 1.5); None while the key cannot be read.
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (seal, seq) = load_locked(home).ok()?;
    let node_key = super::link::node_key(home).ok()?;
    let entry = goethe_proto::DirectoryEntry {
        schema: goethe_proto::NODE_SCHEMA.into(),
        node_id: node_id.into(),
        org_id: org_id.into(),
        seq,
        seal_pub: seal.public_b64(),
        tls_spki: Vec::new(),
        goethe_version: env!("CARGO_PKG_VERSION").into(),
        issued_ms: 0,
    };
    let signed = match cached(home, &node_key.public_b64(), &entry) {
        Some(s) => s,
        None => {
            let s = node_key.sign_entry(&goethe_proto::DirectoryEntry { issued_ms: crate::sys::unix_ms(), ..entry });
            if let Ok(data) = serde_json::to_vec(&s) {
                let _ = crate::paths::write_private(&entry_path(home), &data);
            }
            s
        }
    };
    Some(crate::snapshot::Directory { entry_b64: signed.entry_b64, sig_b64: signed.sig_b64, seq })
}

fn cached(home: &Path, install_pub: &str, want: &goethe_proto::DirectoryEntry) -> Option<SignedEntry> {
    // The stored signed entry when this install key signed it for exactly this key, seq, node, workspace and version.
    let signed: SignedEntry = serde_json::from_str(&super::link::read_private(&entry_path(home), MAX_BYTES, false).ok()??).ok()?;
    let e = goethe_proto::verify_entry(install_pub, &signed)?;
    (goethe_proto::DirectoryEntry { issued_ms: 0, ..e } == *want).then_some(signed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn a_key_is_made_once_private_and_rotation_moves_the_seq() {
        use std::os::unix::fs::MetadataExt;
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
        assert_eq!(reseal(h.path()).unwrap().1, 3);
    }

    #[test]
    fn a_loose_or_damaged_file_is_left_alone_and_logged_never_replaced_on_read() {
        let h = tempfile::tempdir().unwrap();
        load_or_create(h.path()).unwrap();
        rotate(h.path()).unwrap();
        std::fs::set_permissions(path(h.path()), std::fs::Permissions::from_mode(0o644)).unwrap();
        let before = std::fs::read(path(h.path())).unwrap();
        assert!(load_or_create(h.path()).is_err());
        assert!(rotate(h.path()).is_err(), "goethe update does not guess a seq");
        assert_eq!(std::fs::read(path(h.path())).unwrap(), before, "the file is untouched");
        assert!(directory_field(h.path(), "n1", "org1").is_none(), "the heartbeat omits the entry");
        assert!(std::fs::read_to_string(h.path().join("errors.log")).unwrap().contains("REMOTE_SEAL"));
        std::fs::write(path(h.path()), "{not json").unwrap();
        std::fs::set_permissions(path(h.path()), std::fs::Permissions::from_mode(0o600)).unwrap();
        assert!(load_or_create(h.path()).is_err());
        assert_eq!(std::fs::read_to_string(path(h.path())).unwrap(), "{not json");
    }

    #[test]
    fn reseal_replaces_an_unreadable_file_without_lowering_the_seq() {
        let h = tempfile::tempdir().unwrap();
        load_or_create(h.path()).unwrap();
        std::fs::set_permissions(path(h.path()), std::fs::Permissions::from_mode(0o644)).unwrap();
        let now = crate::sys::unix_secs() as u64;
        let (_, seq) = reseal(h.path()).unwrap();
        assert!(seq >= now, "seq {seq} is at least the clock");
        assert_eq!(load_or_create(h.path()).unwrap().1, seq);
        let big = u64::MAX / 2;
        std::fs::write(path(h.path()), format!(r#"{{"seq":{big},"key_b64":"bad"}}"#)).unwrap();
        assert_eq!(reseal(h.path()).unwrap().1, big + 1, "a readable old seq above the clock still moves up");
    }

    #[test]
    fn the_directory_entry_is_signed_once_per_key() {
        let h = tempfile::tempdir().unwrap();
        let first = directory_field(h.path(), "n1", "org1").unwrap();
        std::thread::sleep(std::time::Duration::from_millis(2));
        assert_eq!(directory_field(h.path(), "n1", "org1").unwrap(), first, "the same signed bytes on the next heartbeat");
        let install_pub = crate::client::link::node_key(h.path()).unwrap().public_b64();
        let signed = SignedEntry { entry_b64: first.entry_b64.clone(), sig_b64: first.sig_b64.clone() };
        assert_eq!(goethe_proto::verify_entry(&install_pub, &signed).unwrap().seq, 1);
        rotate(h.path()).unwrap();
        let next = directory_field(h.path(), "n1", "org1").unwrap();
        assert_eq!(next.seq, 2);
        assert_ne!(next.entry_b64, first.entry_b64);
        assert_ne!(directory_field(h.path(), "n1", "org2").unwrap().entry_b64, next.entry_b64, "another workspace gets its own entry");
    }
}
