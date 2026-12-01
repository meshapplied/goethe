// SPEC 6 on the node: GOETHE_HOME/workspace_key.json (the newest workspace key record accepted from a heartbeat reply) and sealing the snapshot's private fields to it.

use crate::snapshot::StateSnapshot;
use goethe_proto::{seal_private, ErrorPrivate, WorkspaceKey, DETAIL_MAX_CHARS};
use serde_json::Value;
use std::path::{Path, PathBuf};

const FILE: &str = "workspace_key.json";
const MAX_BYTES: u64 = 16 * 1024;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Received {
    Accepted(u64),
    Held,
    Refused { version: u64, why: String },
}

pub fn path(home: &Path) -> PathBuf {
    home.join(FILE)
}

pub fn load(home: &Path) -> Option<WorkspaceKey> {
    // The accepted record; a missing, loose or damaged file is none, so nothing is sealed until a valid record arrives.
    let text = super::link::read_private(&path(home), MAX_BYTES, false).ok()??;
    serde_json::from_str(&text).ok()
}

pub fn receive(home: &Path, workspace_id: &str, raw: &Value) -> Received {
    // A reply's workspace_key: kept when a pinned passkey of its user signed it for this workspace at a version above the held one; the held record again is no news.
    let held = load(home).filter(|k| k.workspace_id == workspace_id);
    let version = raw.get("version").and_then(Value::as_u64).unwrap_or(0);
    let Ok(record) = serde_json::from_value::<WorkspaceKey>(raw.clone()) else {
        return Received::Refused { version, why: "it is not a workspace key record".into() };
    };
    if held.as_ref() == Some(&record) {
        return Received::Held;
    }
    let trust = super::remote::status(home).trust;
    if let Err(r) = record.check(&trust, workspace_id, held.map_or(0, |k| k.version)) {
        return Received::Refused { version, why: r.why().into() };
    }
    let data = serde_json::to_vec_pretty(&record).unwrap_or_default();
    match crate::paths::write_private(&path(home), &data) {
        Ok(()) => Received::Accepted(record.version),
        Err(e) => Received::Refused { version, why: format!("cannot write {}: {e}", path(home).display()) },
    }
}

pub fn seal(home: &Path, node_id: &str, workspace_id: &str, s: &mut StateSnapshot) {
    // With an accepted record of this workspace: the node envelope and one envelope per error row; without one, neither, and error rows carry no detail at all.
    let Some(k) = load(home).filter(|k| k.workspace_id == workspace_id) else {
        return;
    };
    let to = |kind: &str, reference: &str, pt: Vec<u8>| seal_private(kind, &k.workspace_id, &k.scope, k.version, reference, &k.public_key, &pt);
    s.private = serde_json::to_vec(&s.node_private).ok().and_then(|pt| to("node", node_id, pt));
    for e in &mut s.errors {
        let detail: String = crate::errcode::scrub(&e.detail).chars().take(DETAIL_MAX_CHARS).collect();
        let pt = serde_json::to_vec(&ErrorPrivate { detail }).unwrap_or_default();
        e.private = to("error", &format!("{node_id}\n{}\n{}", e.t, e.code), pt);
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use goethe_proto::testkit::Passkey;
    use goethe_proto::{wdk_challenge, Kind, SealKey, CONSOLE_ORIGIN, RP_ID};
    use std::os::unix::fs::PermissionsExt;

    pub fn record(pk: &Passkey, ws: &str, version: u64, user: &str, key: &SealKey) -> Value {
        let c = wdk_challenge(ws, "workspace", version, &key.public_b64());
        let a = pk.assert(&c, RP_ID, CONSOLE_ORIGIN, true);
        serde_json::json!({"workspace_id": ws, "scope": "workspace", "version": version, "pub": key.public_b64(), "user_id": user, "assertion": a})
    }

    #[test]
    fn only_a_pinned_newer_record_of_this_workspace_is_kept() {
        let h = tempfile::tempdir().unwrap();
        let pk = Passkey::new("k1");
        crate::client::remote::pin(h.path(), pk.trust("u1", Kind::Trust), "login").unwrap();
        let (k1, k2) = (SealKey::generate(), SealKey::generate());
        let refused = |r: Received| matches!(r, Received::Refused { .. });
        assert!(refused(receive(h.path(), "w1", &record(&pk, "w1", 1, "u2", &k1))), "another user id");
        assert!(refused(receive(h.path(), "w1", &record(&pk, "w2", 1, "u1", &k1))), "another workspace");
        assert!(refused(receive(h.path(), "w1", &record(&Passkey::new("k9"), "w1", 1, "u1", &k1))), "an unpinned key");
        assert!(refused(receive(h.path(), "w1", &serde_json::json!({"version": 3}))), "not a record");
        assert!(load(h.path()).is_none());
        assert_eq!(receive(h.path(), "w1", &record(&pk, "w1", 2, "u1", &k1)), Received::Accepted(2));
        assert_eq!(std::fs::metadata(path(h.path())).unwrap().permissions().mode() & 0o777, 0o600);
        let held = load(h.path()).unwrap();
        assert_eq!(receive(h.path(), "w1", &serde_json::to_value(&held).unwrap()), Received::Held);
        assert!(refused(receive(h.path(), "w1", &record(&pk, "w1", 2, "u1", &k2))), "an equal version");
        assert!(refused(receive(h.path(), "w1", &record(&pk, "w1", 1, "u1", &k2))), "a lower version");
        assert_eq!(load(h.path()).unwrap().public_key, k1.public_b64(), "a replay never replaces the held key");
        assert_eq!(receive(h.path(), "w1", &record(&pk, "w1", 3, "u1", &k2)), Received::Accepted(3));
        assert_eq!(receive(h.path(), "w9", &record(&pk, "w9", 1, "u1", &k1)), Received::Accepted(1), "a node linked to another workspace starts over");
        std::fs::set_permissions(path(h.path()), std::fs::Permissions::from_mode(0o644)).unwrap();
        assert!(load(h.path()).is_none(), "a loose file is not used");
    }
}
