// The install key of a node linked before the console recorded one: register it when the heartbeat says it is missing, show it while it waits for the owner's approval, and pin the approver once their signature over this node's key verifies.

use super::api::{ApiError, Client, TrustRoot};
use super::link::{self, Credentials};
use goethe_proto::{InstallKey, TrustEntry};
use serde_json::{json, Value};
use std::path::Path;
use std::time::{Duration, Instant};

const REGISTER_GAP: Duration = Duration::from_secs(600);

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Reply {
    Missing,
    Pending { install_hash: String },
    Approved(Box<TrustRoot>),
}

pub fn parse(v: Option<&Value>) -> Option<Reply> {
    // The heartbeat's install_key field; absent, null or an unknown state is nothing to do, a malformed approval is dropped (and logged by the caller as nothing).
    let v = v.filter(|v| !v.is_null())?;
    match v.get("state").and_then(Value::as_str)? {
        "missing" => Some(Reply::Missing),
        "pending" => Some(Reply::Pending { install_hash: v.get("install_hash").and_then(Value::as_str).unwrap_or_default().to_string() }),
        "approved" => serde_json::from_value(v.get("trust_root")?.clone()).ok().map(|t| Reply::Approved(Box::new(t))),
        _ => None,
    }
}

pub fn fingerprint(node: &InstallKey) -> String {
    // The fingerprint link shows for a key: the first 16 hex characters of sha256 of the raw public key.
    goethe_proto::key_fingerprint(&node.public_b64())
}

pub fn verified_entry(root: &TrustRoot, node_id: &str, node: &InstallKey, now_ms: u64) -> Result<TrustEntry, String> {
    // The approver's key as link pins it, only when it signed this node's install key challenge at the console's origin.
    let challenge = goethe_proto::install_key_challenge(node_id, &node.hash());
    if root.assertion.key_id != root.key_id || !goethe_proto::verify_assertion(&root.assertion, root.kind, &root.public_key, &challenge, goethe_proto::RP_ID, goethe_proto::CONSOLE_ORIGIN) {
        return Err("the console's install key approval does not verify; nothing was pinned".into());
    }
    Ok(TrustEntry { key_id: root.key_id.clone(), public_key: root.public_key.clone(), kind: root.kind, user_id: root.user_id.clone(), cap: root.cap, added_by: root.user_id.clone(), added_ms: now_ms })
}

#[derive(Default)]
pub struct Registrar {
    last_register: Option<Instant>,
}

impl Registrar {
    pub fn step(&mut self, home: &Path, creds: &Credentials, client: &Client, reply: Option<Reply>, state: &mut link::PlatformState) -> Option<String> {
        // One heartbeat's install_key answer; returns a goethed.log line when something happened.
        let node = match link::node_key(home) {
            Ok(n) => n,
            Err(e) => return Some(format!("console: install key not readable: {e}")),
        };
        match reply {
            None => {
                state.install_key_pending = None;
                None
            }
            Some(Reply::Missing) => {
                if self.last_register.is_some_and(|t| t.elapsed() < REGISTER_GAP) {
                    return None;
                }
                self.last_register = Some(Instant::now());
                match client.install_key(&creds.token, &json!({ "action": "register", "install_pub": node.public_b64() })) {
                    Ok(Some(v)) if v.get("state").and_then(Value::as_str) == Some("set") => {
                        state.install_key_pending = None;
                        Some("console: the console already has this node's install key".into())
                    }
                    Ok(_) => {
                        state.install_key_pending = Some(fingerprint(&node));
                        Some(format!("console: install key sent; approve it in the console (fingerprint {})", fingerprint(&node)))
                    }
                    Err(ApiError::Status(409, _)) => Some("console: the console holds another install key for this node; link it again with goethe login".into()),
                    Err(e) => Some(format!("console: install key not sent: {e}")),
                }
            }
            Some(Reply::Pending { install_hash }) => {
                state.install_key_pending = Some(fingerprint(&node));
                (!install_hash.is_empty() && install_hash != node.hash()).then(|| "console: the install key waiting in the console is not this node's; it is sent again when the console asks".to_string())
            }
            Some(Reply::Approved(root)) => match verified_entry(&root, &creds.node_id, &node, crate::sys::unix_ms()) {
                Err(e) => Some(format!("console: {e}")),
                Ok(entry) => {
                    if let Err(e) = super::remote::pin(home, entry, "install-key") {
                        return Some(format!("console: install key approved, but the approver's key was not pinned: {e}"));
                    }
                    state.install_key_pending = None;
                    let ack = client.install_key(&creds.token, &json!({ "action": "pinned" })).err().map(|e| format!("; the console was not told yet ({e}), it asks again")).unwrap_or_default();
                    Some(format!("console: install key approved; pinned the approver's key ({}, fingerprint {}){ack}", link::clean_text(&root.user_id, 64), goethe_proto::key_fingerprint(&root.public_key)))
                }
            },
        }
    }
}

pub fn status_line(home: &Path) -> Option<String> {
    // goethe status, while the console waits for the owner to approve this node's install key.
    let creds = link::load_credentials(home).ok().flatten()?;
    let fp = link::load_state(home, &link::link_key(&creds)).install_key_pending?;
    Some(format!("Console: install key waiting for approval in the console (fingerprint {fp})"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use goethe_proto::testkit::Passkey;
    use goethe_proto::{Kind, CONSOLE_ORIGIN, RP_ID};

    fn node() -> InstallKey {
        InstallKey::from_pkcs8(&InstallKey::generate().unwrap()).unwrap()
    }

    fn root(pk: &Passkey, challenge: &[u8]) -> Value {
        json!({ "key_id": pk.key_id, "public_key": pk.public_key_b64(), "kind": pk.kind, "user_id": "u1", "cap": "trust", "assertion": pk.assert(challenge, RP_ID, CONSOLE_ORIGIN, true) })
    }

    #[test]
    fn heartbeat_states_parse_and_anything_else_is_nothing() {
        assert_eq!(parse(Some(&json!({ "state": "missing" }))), Some(Reply::Missing));
        assert_eq!(parse(Some(&json!({ "state": "pending", "install_hash": "ab" }))), Some(Reply::Pending { install_hash: "ab".into() }));
        assert_eq!(parse(None), None);
        assert_eq!(parse(Some(&Value::Null)), None);
        assert_eq!(parse(Some(&json!({ "state": "approved", "trust_root": { "key_id": "k" } }))), None, "a malformed approval pins nothing");
        assert_eq!(parse(Some(&json!({ "state": "other" }))), None);
    }

    #[test]
    fn only_a_signature_over_this_nodes_install_key_challenge_is_pinned() {
        let (n, other) = (node(), node());
        for pk in [Passkey::new("k1"), Passkey::browser("k1")] {
            let good = goethe_proto::install_key_challenge("n1", &n.hash());
            let Some(Reply::Approved(r)) = parse(Some(&json!({ "state": "approved", "trust_root": root(&pk, &good) }))) else { panic!() };
            let e = verified_entry(&r, "n1", &n, 7).unwrap();
            assert_eq!((e.cap, e.added_ms, e.kind), (Kind::Trust, 7, pk.kind));
            assert!(verified_entry(&r, "n2", &n, 7).is_err(), "another node");
            assert!(verified_entry(&r, "n1", &other, 7).is_err(), "another install key");
            let link = goethe_proto::link_challenge("n1", &n.hash());
            let Some(Reply::Approved(l)) = parse(Some(&json!({ "state": "approved", "trust_root": root(&pk, &link) }))) else { panic!() };
            assert!(verified_entry(&l, "n1", &n, 7).is_err(), "a link signature is not an install key approval");
        }
    }

    fn linked(url: &str) -> (tempfile::TempDir, Credentials) {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
        let c = Credentials { platform_url: url.into(), node_id: "n1".into(), workspace: link::Workspace { id: "w1".into(), name: "Lab".into() }, token: link::Secret::new("mesh_node_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"), linked_at: "t".into() };
        link::save_credentials(dir.path(), &c).unwrap();
        (dir, c)
    }

    #[test]
    fn missing_registers_once_pending_shows_in_status_and_an_approval_pins_and_acknowledges() {
        let m = super::super::api::mock::serve(vec![(202, r#"{"state":"pending"}"#.into()), (204, String::new())]);
        let (dir, creds) = linked(&m.url);
        let client = Client::new(&m.url, Duration::from_secs(5)).unwrap();
        let node = link::node_key(dir.path()).unwrap();
        let mut st = link::PlatformState::default();
        let mut r = Registrar::default();
        assert!(r.step(dir.path(), &creds, &client, Some(Reply::Missing), &mut st).unwrap().contains(&fingerprint(&node)));
        assert_eq!(r.step(dir.path(), &creds, &client, Some(Reply::Missing), &mut st), None, "not again right away");
        st.link = link::link_key(&creds);
        link::save_state(dir.path(), &st).unwrap();
        assert_eq!(status_line(dir.path()), Some(format!("Console: install key waiting for approval in the console (fingerprint {})", fingerprint(&node))));
        let pk = Passkey::new("k1");
        let bad = root(&pk, &goethe_proto::install_key_challenge("n9", &node.hash()));
        let Some(bad) = parse(Some(&json!({ "state": "approved", "trust_root": bad }))) else { panic!() };
        assert!(r.step(dir.path(), &creds, &client, Some(bad), &mut st).unwrap().contains("does not verify"));
        assert!(super::super::remote::status(dir.path()).trust.is_empty(), "refused: nothing pinned");
        let good = root(&pk, &goethe_proto::install_key_challenge("n1", &node.hash()));
        let good = parse(Some(&json!({ "state": "approved", "trust_root": good }))).unwrap();
        assert!(r.step(dir.path(), &creds, &client, Some(good), &mut st).unwrap().contains("pinned the approver's key"));
        assert_eq!(super::super::remote::status(dir.path()).trust[0].key_id, "k1");
        assert_eq!(st.install_key_pending, None);
        let seen = m.seen.lock().unwrap();
        let bodies: Vec<Value> = seen.iter().map(|s| serde_json::from_str(&s.body).unwrap()).collect();
        assert_eq!(bodies, [json!({ "action": "register", "install_pub": node.public_b64() }), json!({ "action": "pinned" })]);
        assert!(seen.iter().all(|s| s.path == "/api/device/install-key" && s.authorization.as_deref().is_some_and(|a| a.starts_with("Bearer mesh_node_"))));
    }
}
