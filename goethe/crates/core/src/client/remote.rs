// GOETHE_HOME/remote.json: whether this node runs signed console commands at all (on unless the owner turned it off) and the pinned passkeys, with an append-only log of pins.

use goethe_proto::{key_fingerprint, Pairing, Policy, Remote, TrustEntry, CONSOLE_ORIGIN, RP_ID};
use serde::de::IgnoredAny;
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

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Stored {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enabled: Option<bool>,
    #[serde(default, rename = "policy", skip_serializing)]
    _policy: IgnoredAny,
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
    // The stored switch and keys; a missing file is on with nothing pinned, a damaged or loose one is an error, never read. One open without following a symlink, then every check on that handle, so nothing can swap the file between check and read.
    let p = path(home);
    let file = match std::fs::OpenOptions::new().read(true).custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK).open(&p) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Stored::default()),
        Err(e) => return Err(format!("cannot read {}: {e}; remove it and pin your keys again", p.display())),
    };
    let meta = file.metadata().map_err(|e| format!("cannot read {}: {e}", p.display()))?;
    let uid = unsafe { libc::geteuid() };
    if !meta.file_type().is_file() || meta.uid() != uid || meta.len() > MAX_BYTES {
        return Err(format!("{} is not a regular file of yours under 256 KB; remove it and pin your keys again", p.display()));
    }
    if meta.mode() & 0o077 != 0 {
        return Err(format!("{} can be read or changed by other users; fix it with: chmod 600 {}", p.display(), p.display()));
    }
    let mut text = String::new();
    std::io::Read::read_to_string(&mut std::io::Read::take(file, MAX_BYTES + 1), &mut text).map_err(|e| format!("cannot read {}: {e}", p.display()))?;
    if text.len() as u64 > MAX_BYTES {
        return Err(format!("{} is not a regular file of yours under 256 KB; remove it and pin your keys again", p.display()));
    }
    serde_json::from_str(&text).map_err(|_| format!("{} is damaged; remove it and pin your keys again", p.display()))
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

impl Stored {
    pub fn enabled(&self) -> bool {
        self.enabled.unwrap_or(true)
    }
}

pub fn policy_for(on: bool) -> Policy {
    // What the node reports and checks: every kind set to the one switch, so the server's early refusal and older consoles keep working.
    Policy { read: on, change: on, network: on, keys: on, data: on, update: on, destructive: on, trust: on }
}

pub fn status(home: &Path) -> Remote {
    // The switch as a policy, the pinned keys (public data only) and the actions this goethe runs; an unreadable file counts as off, nothing pinned.
    let (on, trust) = match load(home) {
        Ok(s) => (s.enabled(), s.trust),
        Err(_) => (false, Vec::new()),
    };
    Remote { policy: policy_for(on), trust, actions: super::exec::actions().iter().map(|a| a.to_string()).collect() }
}

pub fn set_enabled(home: &Path, on: bool) -> Result<(), String> {
    change(home, |s| {
        s.enabled = Some(on);
        Ok(())
    })
}

fn logged(s: &mut Stored, event: &str, e: &TrustEntry, by: &str, t_ms: u64) {
    s.log.push(LogEntry { t_ms, event: event.into(), key_id: e.key_id.clone(), user_id: e.user_id.clone(), cap: e.cap, by: by.into() });
    let over = s.log.len().saturating_sub(MAX_LOG);
    s.log.drain(..over);
}

fn change_trust<T>(home: &Path, by: &str, f: impl FnOnce(&mut Stored) -> Result<(T, Vec<(TrustEntry, &'static str)>), String>) -> Result<T, String> {
    // The trust change is saved first; if its audit cannot be committed, restore the previous remote.json before reporting failure.
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut s = load(home)?;
    let previous = s.clone();
    let existed = path(home).exists();
    let (out, entries) = f(&mut s)?;
    if entries.is_empty() {
        return Ok(out);
    }
    let actor = match by {
        LOCAL => crate::key_lifecycle::actor(),
        "login" | "install-key" => Some(format!("user:{}", entries[0].0.user_id)),
        id => previous.trust.iter().find(|t| t.key_id == id).map(|t| format!("user:{}", t.user_id)).or_else(crate::key_lifecycle::actor),
    };
    std::fs::create_dir_all(home).map_err(|e| format!("cannot create {}: {e}", home.display()))?;
    let con = crate::db::open(home).map_err(|e| e.to_string())?;
    let mut saved = false;
    let result = crate::key_lifecycle::atomic(&con, || {
        for (entry, action) in &entries {
            crate::key_lifecycle::record(&con, crate::key_lifecycle::Event {
                credential: "console_trust",
                key_id: Some(&entry.key_id),
                action,
                success: true,
                actor: actor.as_deref(),
                model_count: None,
                overlap_until: None,
            })?;
        }
        save(home, &s)?;
        saved = true;
        Ok(())
    });
    if let Err(e) = result {
        if saved {
            let restored = if existed { save(home, &previous) } else { std::fs::remove_file(path(home)).map_err(|e| e.to_string()) };
            if let Err(r) = restored {
                return Err(format!("{e}; could not restore {}: {r}", path(home).display()));
            }
        }
        return Err(e);
    }
    Ok(out)
}

pub(crate) fn remove_member(home: &Path, user_id: &str, now_ms: u64) -> Result<Vec<String>, String> {
    // Remove every console key of one user in a single write; other users' pins stay.
    change_trust(home, LOCAL, |s| {
        let mut removed = Vec::new();
        let mut i = 0;
        while i < s.trust.len() {
            if s.trust[i].user_id == user_id {
                let gone = s.trust.remove(i);
                logged(s, "removed", &gone, LOCAL, now_ms);
                removed.push((gone, "remove"));
            } else {
                i += 1;
            }
        }
        let ids = removed.iter().map(|(e, _)| e.key_id.clone()).collect();
        Ok((ids, removed))
    })
}

pub fn pin(home: &Path, entry: TrustEntry, by: &str) -> Result<(), String> {
    // Pin a passkey (a second pin of the same key id replaces the first) and log who pinned it; ids are printed by goethe remote status, so no control characters.
    let clean = |s: &str| !s.is_empty() && s.len() <= MAX_ID && !s.chars().any(char::is_control);
    if !clean(&entry.key_id) || !clean(&entry.user_id) || !clean(&entry.added_by) {
        return Err(format!("a pinned key needs a key id, a user and who added it, each up to {MAX_ID} printable characters"));
    }
    change_trust(home, by, |s| {
        logged(s, "added", &entry, by, entry.added_ms);
        let action = if s.trust.iter().any(|t| t.key_id == entry.key_id) { "update" } else { "add" };
        s.trust.retain(|t| t.key_id != entry.key_id);
        s.trust.push(entry.clone());
        Ok(((), vec![(entry, action)]))
    })
}

pub fn unpin(home: &Path, key_id: &str, by: &str, t_ms: u64) -> Result<TrustEntry, String> {
    change_trust(home, by, |s| {
        let i = s.trust.iter().position(|t| t.key_id == key_id).ok_or_else(|| format!("no pinned key {key_id}; goethe remote trust list shows them"))?;
        let gone = s.trust.remove(i);
        logged(s, "removed", &gone, by, t_ms);
        Ok((gone.clone(), vec![(gone, "remove")]))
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
    // goethe remote status: the switch, then the pinned keys.
    let s = load(home)?;
    let mut out = match s.enabled() {
        true => String::from("Remote commands: on (goethe remote off turns them off)\n"),
        false => String::from("Remote commands: off (goethe remote on turns them on)\n"),
    };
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
    fn remote_commands_start_on_and_one_switch_sets_every_kind() {
        let h = tempfile::tempdir().unwrap();
        assert_eq!(status(h.path()).policy, policy_for(true), "a fresh install is on");
        assert!(status(h.path()).actions.iter().any(|a| a == "model.install"), "the snapshot names the actions this goethe runs");
        set_enabled(h.path(), false).unwrap();
        assert_eq!(status(h.path()).policy, Policy::default(), "off is every kind off");
        assert_eq!(std::fs::metadata(path(h.path())).unwrap().mode() & 0o777, 0o600);
        assert!(status_text(h.path()).unwrap().starts_with("Remote commands: off"));
        set_enabled(h.path(), true).unwrap();
        assert!(Kind::ALL.iter().all(|k| status(h.path()).policy.allows(*k)));
        assert!(status_text(h.path()).unwrap().starts_with("Remote commands: on"));
        assert!(std::fs::read_to_string(path(h.path())).unwrap().contains("\"enabled\": true"));
    }

    #[test]
    fn a_file_written_by_an_older_goethe_with_every_kind_off_reads_as_on() {
        let h = tempfile::tempdir().unwrap();
        let old = r#"{"policy":{"change":false,"network":false,"keys":false,"update":false,"destructive":false,"trust":false},"trust":[]}"#;
        crate::paths::write_private(&path(h.path()), old.as_bytes()).unwrap();
        assert_eq!(status(h.path()).policy, policy_for(true));
        pin(h.path(), Passkey::new("k1").trust("u1", Kind::Trust), LOCAL).unwrap();
        assert!(!std::fs::read_to_string(path(h.path())).unwrap().contains("enabled"), "a pin leaves the switch unwritten");
        assert_eq!(status(h.path()).policy, policy_for(true));
    }

    #[test]
    fn a_remote_json_of_0_4_0_keeps_its_keys_and_loses_the_policy_block_on_the_next_write() {
        // 0.4.0 wrote one flag per kind; this goethe reads the file, ignores the block and no longer writes it.
        let h = tempfile::tempdir().unwrap();
        let pk = Passkey::new("k1");
        let old = serde_json::json!({
            "policy": {"read": true, "change": true, "network": false, "keys": false, "data": true, "update": false, "destructive": false, "trust": false},
            "trust": [pk.trust("u1", Kind::Change)],
            "log": [{"t_ms": 1, "event": "added", "key_id": "k1", "user_id": "u1", "cap": "change", "by": "local"}]
        });
        crate::paths::write_private(&path(h.path()), serde_json::to_string_pretty(&old).unwrap().as_bytes()).unwrap();
        let s = load(h.path()).unwrap();
        assert!(s.enabled() && s.trust.len() == 1 && s.log.len() == 1);
        assert_eq!(status(h.path()).policy, policy_for(true), "the one switch decides, not the stored kinds");
        assert!(std::fs::read_to_string(path(h.path())).unwrap().contains("\"policy\""), "reading never rewrites the file");
        set_enabled(h.path(), false).unwrap();
        let text = std::fs::read_to_string(path(h.path())).unwrap();
        assert!(!text.contains("\"policy\"") && text.contains("\"enabled\": false") && text.contains("\"k1\""), "{text}");
        assert_eq!(load(h.path()).unwrap().trust.len(), 1);
        assert_eq!(status(h.path()).policy, Policy::default());
    }

    #[test]
    fn a_loose_or_damaged_file_fails_closed() {
        let h = tempfile::tempdir().unwrap();
        set_enabled(h.path(), true).unwrap();
        std::fs::set_permissions(path(h.path()), std::fs::Permissions::from_mode(0o644)).unwrap();
        assert!(load(h.path()).unwrap_err().contains("chmod 600"));
        assert_eq!(status(h.path()).policy, Policy::default(), "an exposed file is not trusted");
        assert!(set_enabled(h.path(), true).is_err());
        std::fs::set_permissions(path(h.path()), std::fs::Permissions::from_mode(0o600)).unwrap();
        std::fs::write(path(h.path()), r#"{"policy":{"change":true}}"#).unwrap();
        assert!(load(h.path()).unwrap_err().contains("damaged"));
        assert_eq!(status(h.path()).policy, Policy::default(), "a damaged file is off");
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
