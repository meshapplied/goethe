// Workspace API key records (SPEC 6 section 16, D78): a goethe_ck_ key's hash and limits, signed by an owner's or admin's passkey, so every node of the workspace checks the key itself.

use crate::command::TrustEntry;
use crate::webauthn::{verify, Assertion};
use crate::{sha256, CONSOLE_ORIGIN, RP_ID};
use serde::{Deserialize, Serialize};

pub const WSKEY_PREFIX: &str = "goethe_ck_";

#[allow(clippy::too_many_arguments)]
pub fn wskey_challenge(workspace_id: &str, key_id: &str, key_hash: &str, cluster_id: &str, models: &[String], rpm: Option<u64>, expires: Option<i64>) -> [u8; 32] {
    // What an owner or admin signs for one workspace key: every field that decides where and how the key works; an absent limit is an empty line.
    let opt = |v: Option<String>| v.unwrap_or_default();
    sha256(
        format!(
            "goethe-wskey-v1\n{workspace_id}\n{key_id}\n{key_hash}\n{cluster_id}\n{}\n{}\n{}",
            models.join(","),
            opt(rpm.map(|r| r.to_string())),
            opt(expires.map(|e| e.to_string()))
        )
        .as_bytes(),
    )
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkspaceApiKey {
    pub key_id: String,
    pub key_hash: String,
    pub prefix: String,
    #[serde(default)]
    pub cluster_id: Option<String>,
    #[serde(default)]
    pub models: Vec<String>,
    #[serde(default)]
    pub rpm: Option<u64>,
    #[serde(default)]
    pub expires: Option<i64>,
    pub user_id: String,
    pub assertion: Assertion,
}

impl WorkspaceApiKey {
    pub fn cluster(&self) -> &str {
        self.cluster_id.as_deref().unwrap_or("")
    }

    pub fn challenge(&self, workspace_id: &str) -> [u8; 32] {
        wskey_challenge(workspace_id, &self.key_id, &self.key_hash, self.cluster(), &self.models, self.rpm, self.expires)
    }

    pub fn signed(&self, trust: &[TrustEntry], workspace_id: &str) -> bool {
        // True when a pinned passkey with the assertion's key id and the record's user signed it for this workspace, and the hash is a sha256 in hex.
        let hash_ok = self.key_hash.len() == 64 && self.key_hash.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b));
        let c = self.challenge(workspace_id);
        hash_ok
            && !self.key_id.is_empty()
            && trust.iter().any(|t| t.key_id == self.assertion.key_id && t.user_id == self.user_id && verify(&self.assertion, t.kind, &t.public_key, &c, RP_ID, CONSOLE_ORIGIN))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::Passkey;
    use crate::{hex, Kind};

    pub(crate) fn signed(pk: &Passkey, ws: &str, user: &str) -> WorkspaceApiKey {
        let mut r = WorkspaceApiKey {
            key_id: "ck1".into(),
            key_hash: hex(&sha256(b"goethe_ck_secret")),
            prefix: "goethe_ck_sec".into(),
            cluster_id: None,
            models: vec!["org/a".into(), "org/b".into()],
            rpm: Some(60),
            expires: None,
            user_id: user.into(),
            assertion: pk.assert(&[0; 32], RP_ID, CONSOLE_ORIGIN, true),
        };
        r.assertion = pk.assert(&r.challenge(ws), RP_ID, CONSOLE_ORIGIN, true);
        r
    }

    #[test]
    fn a_record_holds_only_as_signed_for_this_workspace_by_that_user() {
        let pk = Passkey::new("k1");
        let trust = vec![pk.trust("u1", Kind::Trust)];
        let r = signed(&pk, "w1", "u1");
        assert!(r.signed(&trust, "w1"));
        assert!(!r.signed(&trust, "w2"), "another workspace");
        assert!(!signed(&pk, "w1", "u2").signed(&trust, "w1"), "another user");
        assert!(!r.signed(&[Passkey::new("k1").trust("u1", Kind::Trust)], "w1"), "same key id, another key");
        let bk = Passkey::browser("k1");
        assert!(signed(&bk, "w1", "u1").signed(&[bk.trust("u1", Kind::Trust)], "w1"), "a browser key signs records too");
        assert!(!r.signed(&[TrustEntry { kind: crate::KeyKind::Browser, ..trust[0].clone() }], "w1"), "pinned as the other kind");
        let edits: [fn(&mut WorkspaceApiKey); 6] = [
            |r| r.models.reverse(),
            |r| r.models.clear(),
            |r| r.rpm = None,
            |r| r.expires = Some(1),
            |r| r.cluster_id = Some("c2".into()),
            |r| r.key_hash = hex(&sha256(b"other")),
        ];
        for e in edits {
            let mut x = r.clone();
            e(&mut x);
            assert!(!x.signed(&trust, "w1"), "{x:?}");
        }
        let mut empty = r.clone();
        empty.cluster_id = Some(String::new());
        assert!(empty.signed(&trust, "w1"), "an empty cluster id and none are the same line");
        let mut bad = r.clone();
        bad.key_hash = "ABC".into();
        assert!(!bad.signed(&trust, "w1"));
        assert_eq!(
            wskey_challenge("w", "k", "h", "", &[], None, None),
            sha256(b"goethe-wskey-v1\nw\nk\nh\n\n\n\n"),
            "absent limits are empty lines"
        );
    }
}
