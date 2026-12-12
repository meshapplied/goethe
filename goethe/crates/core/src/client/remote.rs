// GOETHE_HOME/remote.json: which kinds of console change this node accepts (all off until the owner allows one) and the pinned passkeys, with an append-only log of pins.

use goethe_proto::{key_fingerprint, Pairing, Policy, Remote, TrustEntry, CONSOLE_ORIGIN, RP_ID};
pub use goethe_proto::Kind;
use serde::{Deserialize, Serialize};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

const FILE: &str = "remote.json";
const MAX_BYTES: u64 = 256 * 1024;
const MAX_LOG: usize = 1000;
const MAX_ID: usize = 256;
pub const LOCAL: &str = "local";

static LOCK: Mutex<()> = Mutex::new(());

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Stored {
    pub policy: Policy,
    pub trust: Vec<TrustEntry>,
    #[serde(default)]
    pub(crate) log: Vec<LogEntry>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct LogEntry {
    pub t_ms: u64,
    pub event: String,
    pub key_id: String,
    pub user_id: String,
    pub cap: Kind,
    pub by: String,
}

pub fn path(home: &Path) -> PathBuf {
    home.join(FILE)
}

pub fn load(home: &Path) -> Result<Stored, String> {
    // The stored policy and keys; a missing file is everything off and nothing pinned, a damaged or loose one is an error, never read. One open without following a symlink, then every check on that handle, so nothing can swap the file between check and read.
    let p = path(home);
    let file = match std::fs::OpenOptions::new().read(true).custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK).open(&p) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Stored::default()),
        Err(e) => return Err(format!("cannot read {}: {e}; remove it and allow kinds again", p.display())),
    };
    let meta = file.metadata().map_err(|e| format!("cannot read {}: {e}", p.display()))?;
    let uid = unsafe { libc::geteuid() };
    if !meta.file_type().is_file() || meta.uid() != uid || meta.len() > MAX_BYTES {
        return Err(format!("{} is not a regular file of yours under 256 KB; remove it and allow kinds again", p.display()));
    }
    if meta.mode() & 0o077 != 0 {
        return Err(format!("{} can be read or changed by other users; fix it with: chmod 600 {}", p.display(), p.display()));
    }
    let mut text = String::new();
    std::io::Read::read_to_string(&mut std::io::Read::take(file, MAX_BYTES + 1), &mut text).map_err(|e| format!("cannot read {}: {e}", p.display()))?;
    if text.len() as u64 > MAX_BYTES {
        return Err(format!("{} is not a regular file of yours under 256 KB; remove it and allow kinds again", p.display()));
    }
    serde_json::from_str(&text).map_err(|_| format!("{} is damaged; remove it and allow kinds again", p.display()))
}

fn save(home: &Path, s: &Stored) -> Result<(), String> {
    std::fs::create_dir_all(home).map_err(|e| format!("cannot create {}: {e}", home.display()))?;
    let data = serde_json::to_vec_pretty(s).map_err(|e| e.to_string())?;
    crate::paths::write_private(&path(home), &data).map_err(|e| format!("cannot write {}: {e}", path(home).display()))
}

fn change<T>(home: &Path, f: impl FnOnce(&mut Stored) -> Result<T, String>) -> Result<T, String> {
    // Read, change and write back under one lock, so two changes in this process never lose each other.
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut s = load(home)?;
    let out = f(&mut s)?;
    save(home, &s)?;
    Ok(out)
}

pub fn status(home: &Path) -> Remote {
    // Policy and pinned keys (public data only); an unreadable file counts as all off, nothing pinned.
    let s = load(home).unwrap_or_default();
    Remote { policy: s.policy, trust: s.trust }
}

pub fn set_allowed(home: &Path, kind: Kind, on: bool) -> Result<(), String> {
    change(home, |s| {
        let p = s.policy;
        s.policy = match kind {
            Kind::Read => Policy { read: on, ..p },
            Kind::Change => Policy { change: on, ..p },
            Kind::Network => Policy { network: on, ..p },
            Kind::Keys => Policy { keys: on, ..p },
            Kind::Data => Policy { data: on, ..p },
            Kind::Update => Policy { update: on, ..p },
            Kind::Destructive => Policy { destructive: on, ..p },
            Kind::Trust => Policy { trust: on, ..p },
        };
        Ok(())
    })
}

fn logged(s: &mut Stored, event: &str, e: &TrustEntry, by: &str, t_ms: u64) {
    s.log.push(LogEntry { t_ms, event: event.into(), key_id: e.key_id.clone(), user_id: e.user_id.clone(), cap: e.cap, by: by.into() });
    let over = s.log.len().saturating_sub(MAX_LOG);
    s.log.drain(..over);
}

pub fn pin(home: &Path, entry: TrustEntry, by: &str) -> Result<(), String> {
    // Pin a passkey (a second pin of the same key id replaces the first) and log who pinned it; ids are printed by goethe remote status, so no control characters.
    let clean = |s: &str| !s.is_empty() && s.len() <= MAX_ID && !s.chars().any(char::is_control);
    if !clean(&entry.key_id) || !clean(&entry.user_id) || !clean(&entry.added_by) {
        return Err(format!("a pinned key needs a key id, a user and who added it, each up to {MAX_ID} printable characters"));
    }
    change(home, |s| {
        logged(s, "added", &entry, by, entry.added_ms);
        s.trust.retain(|t| t.key_id != entry.key_id);
        s.trust.push(entry);
        Ok(())
    })
}

pub fn unpin(home: &Path, key_id: &str, by: &str, t_ms: u64) -> Result<TrustEntry, String> {
    change(home, |s| {
        let i = s.trust.iter().position(|t| t.key_id == key_id).ok_or_else(|| format!("no pinned key {key_id}; goethe remote trust list shows them"))?;
        let gone = s.trust.remove(i);
        logged(s, "removed", &gone, by, t_ms);
        Ok(gone)
    })
}

pub fn add_pairing(home: &Path, text: &str, now_ms: u64) -> Result<TrustEntry, String> {
    // goethe remote trust add: the console's pairing string, signed by the passkey it names over its key, user and cap.
    let p = Pairing::decode(text).ok_or("that is not a pairing string; copy it again from the console")?;
    pin_pairing(home, p, LOCAL, now_ms)
}

pub fn pin_pairing(home: &Path, p: Pairing, by: &str, now_ms: u64) -> Result<TrustEntry, String> {
    // A pairing pinned only when the credential it names (passkey or browser key, by its kind) signed it over its key, user and cap; also the auth key creator's pairing an enroll carries.
    if !p.signed(&p.pair_challenge(), RP_ID, CONSOLE_ORIGIN) {
        return Err("the pairing string's signature does not verify; nothing was pinned".into());
    }
    let entry = TrustEntry { key_id: p.key_id, public_key: p.public_key, kind: p.kind, user_id: p.user_id.clone(), cap: p.cap, added_by: p.user_id, added_ms: now_ms };
    pin(home, entry.clone(), by)?;
    Ok(entry)
}

pub fn key_line(t: &TrustEntry) -> String {
    format!("{}  {}  user {}  cap {}  fingerprint {}", t.key_id, t.kind.name(), t.user_id, t.cap.name(), key_fingerprint(&t.public_key))
}

pub fn status_text(home: &Path) -> Result<String, String> {
    // goethe remote status: each kind on or off, then the pinned keys.
    let s = load(home)?;
    let mut out = String::from("Console changes this node accepts (goethe remote allow KIND turns one on):\n");
    for k in Kind::ALL {
        out.push_str(&format!("  {:<12} {}\n", k.name(), if s.policy.allows(k) { "on" } else { "off" }));
    }
    out.push('\n');
    out.push_str(&trust_text(&s.trust));
    Ok(out)
}

pub fn trust_text(trust: &[TrustEntry]) -> String {
    if trust.is_empty() {
        return "No pinned keys; goethe remote trust add PAIRING pins one.\n".into();
    }
    let mut out = String::from("Pinned keys (passkeys and browser keys):\n");
    for t in trust {
        out.push_str(&format!("  {}\n", key_line(t)));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use goethe_proto::testkit::Passkey;
    use std::os::unix::fs::PermissionsExt;

    fn pairing(pk: &Passkey, user: &str, cap: Kind) -> Pairing {
        let c = goethe_proto::pair_challenge(&pk.key_id, &pk.public_key_b64(), user, cap);
        Pairing { key_id: pk.key_id.clone(), public_key: pk.public_key_b64(), kind: pk.kind, user_id: user.into(), cap, assertion: pk.assert(&c, RP_ID, CONSOLE_ORIGIN, true) }
    }

    #[test]
    fn a_browser_key_pairs_like_a_passkey_and_status_names_its_kind() {
        let h = tempfile::tempdir().unwrap();
        let bk = Passkey::browser("b1");
        let t = add_pairing(h.path(), &pairing(&bk, "user1", Kind::Change).encode(), 5).unwrap();
        assert_eq!(t.kind, goethe_proto::KeyKind::Browser);
        let text = status_text(h.path()).unwrap();
        assert!(text.contains("b1  browser  user user1"), "{text}");
        let mut lying = pairing(&Passkey::browser("b2"), "user1", Kind::Change);
        lying.kind = goethe_proto::KeyKind::Passkey;
        assert!(add_pairing(h.path(), &lying.encode(), 6).is_err(), "a browser signature passed off as a passkey");
        let stored = std::fs::read_to_string(path(h.path())).unwrap();
        assert!(stored.contains("\"kind\": \"browser\""), "remote.json keeps the kind: {stored}");
    }

    #[test]
    fn every_kind_starts_off_and_each_allow_persists_alone() {
        let h = tempfile::tempdir().unwrap();
        assert_eq!(status(h.path()).policy, Policy::default());
        set_allowed(h.path(), Kind::Network, true).unwrap();
        let p = status(h.path()).policy;
        assert!(p.network && Kind::ALL.iter().filter(|k| p.allows(**k)).count() == 1);
        assert_eq!(std::fs::metadata(path(h.path())).unwrap().mode() & 0o777, 0o600);
        set_allowed(h.path(), Kind::Network, false).unwrap();
        assert_eq!(status(h.path()).policy, Policy::default());
        assert!(status_text(h.path()).unwrap().contains("network      off"));
    }

    #[test]
    fn a_loose_or_damaged_file_fails_closed() {
        let h = tempfile::tempdir().unwrap();
        set_allowed(h.path(), Kind::Change, true).unwrap();
        std::fs::set_permissions(path(h.path()), std::fs::Permissions::from_mode(0o644)).unwrap();
        assert!(load(h.path()).unwrap_err().contains("chmod 600"));
        assert_eq!(status(h.path()).policy, Policy::default(), "an exposed file is not trusted");
        assert!(set_allowed(h.path(), Kind::Change, true).is_err());
        std::fs::set_permissions(path(h.path()), std::fs::Permissions::from_mode(0o600)).unwrap();
        std::fs::write(path(h.path()), r#"{"policy":{"change":true}}"#).unwrap();
        assert!(load(h.path()).unwrap_err().contains("damaged"));
    }

    #[test]
    fn a_symlink_or_fifo_in_place_of_the_file_is_refused_without_reading_it() {
        let h = tempfile::tempdir().unwrap();
        let real = h.path().join("elsewhere.json");
        std::fs::write(&real, r#"{"policy":{},"trust":[]}"#).unwrap();
        std::fs::set_permissions(&real, std::fs::Permissions::from_mode(0o600)).unwrap();
        std::os::unix::fs::symlink(&real, path(h.path())).unwrap();
        assert!(load(h.path()).is_err(), "a symlink is never followed");
        std::fs::remove_file(path(h.path())).unwrap();
        let c = std::ffi::CString::new(path(h.path()).as_os_str().as_encoded_bytes()).unwrap();
        assert_eq!(unsafe { libc::mkfifo(c.as_ptr(), 0o600) }, 0);
        assert!(load(h.path()).unwrap_err().contains("not a regular file"), "a FIFO is refused, and opening it does not block");
    }

    #[test]
    fn a_pairing_string_pins_only_what_its_key_signed() {
        let h = tempfile::tempdir().unwrap();
        let pk = Passkey::new("k1");
        let good = pairing(&pk, "user1", Kind::Change);
        let t = add_pairing(h.path(), &good.encode(), 5).unwrap();
        assert_eq!((t.cap, t.added_ms, t.user_id.as_str()), (Kind::Change, 5, "user1"));
        let mut raised = good.clone();
        raised.cap = Kind::Trust;
        assert!(add_pairing(h.path(), &raised.encode(), 6).unwrap_err().contains("does not verify"));
        let mut borrowed = pairing(&Passkey::new("k2"), "user1", Kind::Change);
        borrowed.key_id = "k1".into();
        assert!(add_pairing(h.path(), &borrowed.encode(), 6).is_err(), "another key's signature");
        assert!(add_pairing(h.path(), "garbage", 6).is_err());
        let escape = pairing(&Passkey::new("k3"), "user1\u{1b}[2J", Kind::Change);
        assert!(add_pairing(h.path(), &escape.encode(), 6).unwrap_err().contains("printable"), "a terminal escape in an id is refused");
        assert_eq!(status(h.path()).trust, vec![t.clone()]);
        assert!(trust_text(&status(h.path()).trust).contains(&key_fingerprint(&pk.public_key_b64())));
        assert_eq!(unpin(h.path(), "k1", LOCAL, 9).unwrap(), t);
        assert!(unpin(h.path(), "k1", LOCAL, 9).is_err());
        let log = load(h.path()).unwrap().log;
        assert_eq!(log.iter().map(|e| (e.event.as_str(), e.t_ms)).collect::<Vec<_>>(), [("added", 5), ("removed", 9)]);
    }
}
