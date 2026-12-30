// End-to-end encryption to the workspace: the signed workspace key record a node accepts, the envelope it seals private (class P) fields in, and the feature counter names; class A fields are analytics sent in clear.

use crate::command::TrustEntry;
use crate::seal::{open_once, public_key, seal_once};
use crate::webauthn::{verify, Assertion};
use crate::{sha256, SealKey, CONSOLE_ORIGIN, RP_ID};
use serde::{Deserialize, Serialize};

pub const PRIVATE_MAX_BYTES: usize = 16 * 1024;
pub const SCOPE_WORKSPACE: &str = "workspace";
pub const ENVELOPE_V: u32 = 1;
pub const KINDS: &[&str] = &["node", "name"];
pub const NAME_MAX_CHARS: usize = 200;

pub const FEATURES: &[&str] = &[
    "cli.api",
    "cli.ask",
    "cli.attach",
    "cli.completion",
    "cli.config",
    "cli.connect",
    "cli.container",
    "cli.detach",
    "cli.disconnect",
    "cli.doctor",
    "cli.down",
    "cli.gpu",
    "cli.install",
    "cli.launch",
    "cli.learn",
    "cli.load",
    "cli.login",
    "cli.logout",
    "cli.logs",
    "cli.metrics",
    "cli.models",
    "cli.ps",
    "cli.receipt",
    "cli.remote",
    "cli.remove",
    "cli.run",
    "cli.setup",
    "cli.start",
    "cli.status",
    "cli.trace",
    "cli.uninstall",
    "cli.unload",
    "cli.up",
    "cli.update",
    "sdk.openai-python",
    "sdk.openai-node",
    "sdk.anthropic-python",
    "sdk.anthropic-node",
    "sdk.curl",
    "sdk.other",
    "api.chat",
    "api.completions",
    "api.messages",
    "api.embeddings",
    "api.responses",
    "api.models",
    "api.other",
];

pub fn wdk_challenge(workspace_id: &str, scope: &str, version: u64, pub_b64: &str) -> [u8; 32] {
    // What an owner or admin signs to publish a workspace key: this public key as this version of this workspace and scope.
    sha256(format!("goethe-wdk-v1\n{workspace_id}\n{scope}\n{version}\n{pub_b64}").as_bytes())
}

pub fn grant_info(workspace_id: &str, scope: &str, version: u64, recipient: &str) -> String {
    // The HPKE info of a grant (the workspace private key sealed to one member key or the recovery key).
    format!("goethe-wdk-grant-v1\n{workspace_id}\n{scope}\n{version}\n{recipient}")
}

fn private_info(kind: &str, ws: &str, scope: &str, ver: u64, reference: &str) -> Vec<u8> {
    // Binds every header field, so a ciphertext cannot move to another workspace, key version, row or kind.
    format!("goethe-private-v1\n{kind}\n{ws}\n{scope}\n{ver}\n{reference}").into_bytes()
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkspaceKey {
    pub workspace_id: String,
    pub scope: String,
    pub version: u64,
    #[serde(rename = "pub")]
    pub public_key: String,
    pub user_id: String,
    pub assertion: Assertion,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeyRefusal {
    Workspace,
    Scope,
    Version,
    Key,
    Signature,
}

impl KeyRefusal {
    pub fn why(self) -> &'static str {
        match self {
            KeyRefusal::Workspace => "it names another workspace",
            KeyRefusal::Scope => "its scope is not workspace",
            KeyRefusal::Version => "its version is not newer than the one held",
            KeyRefusal::Key => "its public key is not an X25519 key",
            KeyRefusal::Signature => "no pinned passkey of that user signed it",
        }
    }
}

impl WorkspaceKey {
    pub fn challenge(&self) -> [u8; 32] {
        wdk_challenge(
            &self.workspace_id,
            &self.scope,
            self.version,
            &self.public_key,
        )
    }

    pub fn check(
        &self,
        trust: &[TrustEntry],
        workspace_id: &str,
        held: u64,
    ) -> Result<(), KeyRefusal> {
        // Accepted only for this workspace, scope workspace, a version above `held`, and an assertion by a pinned key with the same key id and user.
        if self.workspace_id != workspace_id {
            return Err(KeyRefusal::Workspace);
        }
        if self.scope != SCOPE_WORKSPACE {
            return Err(KeyRefusal::Scope);
        }
        if self.version <= held {
            return Err(KeyRefusal::Version);
        }
        if public_key(&self.public_key).is_none() {
            return Err(KeyRefusal::Key);
        }
        let c = self.challenge();
        let signed = trust.iter().any(|t| {
            t.key_id == self.assertion.key_id
                && t.user_id == self.user_id
                && verify(
                    &self.assertion,
                    t.kind,
                    &t.public_key,
                    &c,
                    RP_ID,
                    CONSOLE_ORIGIN,
                )
        });
        if signed {
            Ok(())
        } else {
            Err(KeyRefusal::Signature)
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct NodePrivate {
    pub hostname: String,
    pub addresses: Vec<PrivateAddress>,
    pub gateway: PrivateGateway,
    pub gpus: Vec<PrivateGpu>,
    pub apis: Vec<PrivateApi>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PrivateApi {
    pub id: String,
    pub name: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PrivateAddress {
    pub ip: String,
    pub interface: String,
    pub scope: String,
    pub tunnel: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PrivateGateway {
    pub url: String,
    pub bind: String,
    pub interface: Option<String>,
    pub public_url: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PrivateGpu {
    pub index: u32,
    pub uuid: Option<String>,
    pub pci_bus_id: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct NamePrivate {
    #[cfg_attr(test, schemars(length(max = 200)))]
    pub name: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Envelope {
    pub v: u32,
    pub ws: String,
    pub scope: String,
    pub ver: u64,
    pub kind: String,
    #[serde(rename = "ref")]
    pub reference: String,
    pub enc: String,
    pub ct: String,
}

pub fn seal_private(
    kind: &str,
    ws: &str,
    scope: &str,
    ver: u64,
    reference: &str,
    pub_b64: &str,
    plaintext: &[u8],
) -> Option<Envelope> {
    // One single-shot HPKE seal to the workspace key; None for an unknown kind, a bad key, or an envelope over 16 KiB.
    if !KINDS.contains(&kind) {
        return None;
    }
    let (enc, ct) = seal_once(
        pub_b64,
        &private_info(kind, ws, scope, ver, reference),
        plaintext,
    )?;
    let e = Envelope {
        v: ENVELOPE_V,
        ws: ws.into(),
        scope: scope.into(),
        ver,
        kind: kind.into(),
        reference: reference.into(),
        enc,
        ct,
    };
    (serde_json::to_vec(&e).ok()?.len() <= PRIVATE_MAX_BYTES).then_some(e)
}

pub fn open_private(key: &SealKey, e: &Envelope) -> Option<Vec<u8>> {
    // The plaintext, read with the header as sealed; any changed header field, another key or an oversize envelope gives None.
    if e.v != ENVELOPE_V
        || !KINDS.contains(&e.kind.as_str())
        || serde_json::to_vec(e).ok()?.len() > PRIVATE_MAX_BYTES
    {
        return None;
    }
    open_once(
        key,
        &private_info(&e.kind, &e.ws, &e.scope, e.ver, &e.reference),
        &e.enc,
        &e.ct,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::Passkey;
    use crate::{b64, unb64, Kind};
    use serde_json::Value;

    fn record(pk: &Passkey, ws: &str, version: u64, user: &str, key: &SealKey) -> WorkspaceKey {
        let c = wdk_challenge(ws, SCOPE_WORKSPACE, version, &key.public_b64());
        WorkspaceKey {
            workspace_id: ws.into(),
            scope: SCOPE_WORKSPACE.into(),
            version,
            public_key: key.public_b64(),
            user_id: user.into(),
            assertion: pk.assert(&c, RP_ID, CONSOLE_ORIGIN, true),
        }
    }

    #[test]
    fn a_record_is_accepted_only_when_every_rule_holds() {
        let pk = Passkey::new("k1");
        let trust = vec![pk.trust("u1", Kind::Trust)];
        let wdk = SealKey::generate();
        let good = record(&pk, "w1", 2, "u1", &wdk);
        assert_eq!(good.check(&trust, "w1", 1), Ok(()));
        assert_eq!(
            good.check(&trust, "w1", 2),
            Err(KeyRefusal::Version),
            "an equal version"
        );
        assert_eq!(
            good.check(&trust, "w1", 3),
            Err(KeyRefusal::Version),
            "a lower version"
        );
        assert_eq!(good.check(&trust, "w2", 0), Err(KeyRefusal::Workspace));
        assert_eq!(
            record(&pk, "w1", 2, "u2", &wdk).check(&trust, "w1", 0),
            Err(KeyRefusal::Signature),
            "another user id"
        );
        let mut other_user = trust.clone();
        other_user[0].user_id = "u2".into();
        assert_eq!(
            good.check(&other_user, "w1", 0),
            Err(KeyRefusal::Signature),
            "pinned for another user"
        );
        assert_eq!(
            record(&Passkey::new("k1"), "w1", 2, "u1", &wdk).check(&trust, "w1", 0),
            Err(KeyRefusal::Signature),
            "same key id, another key"
        );
        assert_eq!(
            good.check(&[], "w1", 0),
            Err(KeyRefusal::Signature),
            "nothing pinned"
        );
        let bk = Passkey::browser("b1");
        assert_eq!(
            record(&bk, "w1", 2, "u1", &wdk).check(&[bk.trust("u1", Kind::Trust)], "w1", 1),
            Ok(()),
            "a browser key signs the workspace key"
        );
        let mut raised = good.clone();
        raised.version = 9;
        assert_eq!(
            raised.check(&trust, "w1", 0),
            Err(KeyRefusal::Signature),
            "the version is signed"
        );
        let mut swapped = good.clone();
        swapped.public_key = SealKey::generate().public_b64();
        assert_eq!(
            swapped.check(&trust, "w1", 0),
            Err(KeyRefusal::Signature),
            "the key is signed"
        );
        let mut scoped = good.clone();
        scoped.scope = "cluster".into();
        assert_eq!(scoped.check(&trust, "w1", 0), Err(KeyRefusal::Scope));
        let mut junk = good.clone();
        junk.public_key = b64(&[0u8; 32]);
        assert_eq!(junk.check(&trust, "w1", 0), Err(KeyRefusal::Key));
        let text = serde_json::to_value(&good).unwrap();
        assert!(text.get("pub").is_some());
        let mut extra = text.clone();
        extra["extra"] = Value::Bool(true);
        assert!(
            serde_json::from_value::<WorkspaceKey>(extra).is_err(),
            "unknown fields are refused"
        );
    }

    #[test]
    fn an_envelope_opens_only_with_its_own_header_and_key() {
        let wdk = SealKey::generate();
        let e = seal_private(
            "name",
            "w1",
            "workspace",
            3,
            "node:n1",
            &wdk.public_b64(),
            br#"{"name":"x"}"#,
        )
        .unwrap();
        assert_eq!(
            open_private(&wdk, &e).as_deref(),
            Some(&br#"{"name":"x"}"#[..])
        );
        let tamper: [fn(&mut Envelope); 6] = [
            |e| e.ws = "w2".into(),
            |e| e.scope = "cluster".into(),
            |e| e.ver = 4,
            |e| e.kind = "node".into(),
            |e| e.reference = "cluster:n1".into(),
            |e| e.v = 2,
        ];
        for t in tamper {
            let mut moved = e.clone();
            t(&mut moved);
            assert_eq!(open_private(&wdk, &moved), None, "{moved:?}");
        }
        assert_eq!(open_private(&SealKey::generate(), &e), None, "another key");
        assert!(
            seal_private("error", "w1", "workspace", 3, "r", &wdk.public_b64(), b"{}").is_none(),
            "revision 1's error kind is gone"
        );
        assert!(
            seal_private(
                "node",
                "w1",
                "workspace",
                3,
                "r",
                &wdk.public_b64(),
                &vec![b'x'; PRIVATE_MAX_BYTES]
            )
            .is_none(),
            "over 16 KiB"
        );
        let wire = serde_json::to_value(&e).unwrap();
        let keys: Vec<&str> = wire
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(
            keys,
            ["ct", "enc", "kind", "ref", "scope", "v", "ver", "ws"]
        );
    }

    #[test]
    fn the_private_schema_is_current() {
        // goethe-web renders the plaintexts by this file; it is generated from the typed plaintexts.
        let kinds = serde_json::json!({"node": schemars::schema_for!(NodePrivate), "name": schemars::schema_for!(NamePrivate)});
        let doc = serde_json::json!({"comment": "Generated by goethe-proto: GOETHE_WRITE_PRIVATE_SCHEMA=1 cargo test -p goethe-proto private_schema", "kinds": kinds});
        let want = serde_json::to_string_pretty(&doc).unwrap() + "\n";
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("private.schema.json");
        if std::env::var_os("GOETHE_WRITE_PRIVATE_SCHEMA").is_some() {
            std::fs::write(&path, &want).unwrap();
        }
        assert!(std::fs::read_to_string(&path).unwrap_or_default() == want, "private.schema.json is out of date; refresh it with: GOETHE_WRITE_PRIVATE_SCHEMA=1 cargo test -p goethe-proto private_schema");
        assert_eq!(
            doc["kinds"]["name"]["properties"]["name"]["maxLength"],
            NAME_MAX_CHARS
        );
    }

    #[test]
    fn feature_names_are_unique_and_at_most_64() {
        let mut seen = std::collections::HashSet::new();
        assert!(FEATURES.len() <= 64);
        for f in FEATURES {
            assert!(
                seen.insert(f) && ["cli.", "sdk.", "api."].iter().any(|p| f.starts_with(p)),
                "{f}"
            );
        }
    }

    fn base32(bytes: &[u8]) -> String {
        // RFC 4648 base32 without padding, as the console shows a recovery code.
        const A: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ234567";
        let (mut out, mut acc, mut bits) = (String::new(), 0u32, 0);
        for &b in bytes {
            acc = (acc << 8) | b as u32;
            bits += 8;
            while bits >= 5 {
                out.push(A[((acc >> (bits - 5)) & 31) as usize] as char);
                bits -= 5;
            }
        }
        if bits > 0 {
            out.push(A[((acc << (5 - bits)) & 31) as usize] as char);
        }
        out
    }

    #[test]
    fn the_fixture_vectors_hold() {
        // crates/proto/fixtures/private.json, which goethe-web checks too: every derivation, record, envelope and grant in it.
        let v: Value = serde_json::from_str(include_str!("../fixtures/private.json")).unwrap();
        let s = |p: &str| {
            v.pointer(p)
                .and_then(Value::as_str)
                .unwrap_or_else(|| panic!("{p}"))
                .to_string()
        };
        let raw = |p: &str| unb64(&s(p)).unwrap_or_else(|| panic!("{p} is not base64url"));

        let wdk = SealKey::derive(&raw("/wdk/ikm"));
        assert_eq!(
            (b64(&wdk.to_bytes()), wdk.public_b64()),
            (s("/wdk/private"), s("/wdk/pub"))
        );

        assert_eq!(raw("/mk/prf_eval_first"), sha256(b"goethe-mk-v1").to_vec());
        let mk = SealKey::derive(&raw("/mk/prf_output"));
        assert_eq!(mk.public_b64(), s("/mk/pub"));

        let code = raw("/rk/code_bytes");
        assert_eq!((code.len(), base32(&code)), (16, s("/rk/code")));
        let mut ikm = format!("goethe-rk-v1\n{}\n", s("/rk/workspace_id")).into_bytes();
        ikm.extend_from_slice(&code);
        assert_eq!(b64(&ikm), s("/rk/ikm"));
        assert_eq!(SealKey::derive(&ikm).public_b64(), s("/rk/pub"));

        let g = &v["grant"];
        let info = grant_info(
            &s("/grant/workspace_id"),
            &s("/grant/scope"),
            g["version"].as_u64().unwrap(),
            &s("/grant/recipient"),
        );
        assert_eq!(
            (info.as_str(), s("/grant/recipient_pub")),
            (s("/grant/info").as_str(), mk.public_b64())
        );
        assert_eq!(
            open_once(&mk, info.as_bytes(), &s("/grant/enc"), &s("/grant/ct")),
            Some(wdk.to_bytes()),
            "the grant opens to the WDK private key"
        );
        assert_eq!(
            open_once(&wdk, info.as_bytes(), &s("/grant/enc"), &s("/grant/ct")),
            None
        );

        for e in v["envelopes"].as_array().unwrap() {
            let env: Envelope = serde_json::from_value(e["envelope"].clone()).unwrap();
            let info = String::from_utf8(private_info(
                &env.kind,
                &env.ws,
                &env.scope,
                env.ver,
                &env.reference,
            ))
            .unwrap();
            assert_eq!(info, e["info"].as_str().unwrap());
            let pt = open_private(&wdk, &env).expect("the envelope opens");
            assert_eq!(
                String::from_utf8(pt.clone()).unwrap(),
                e["plaintext"].as_str().unwrap()
            );
            let typed = match env.kind.as_str() {
                "node" => serde_json::from_slice::<NodePrivate>(&pt).map(|_| ()),
                _ => serde_json::from_slice::<NamePrivate>(&pt).map(|_| ()),
            };
            assert!(
                typed.is_ok(),
                "the {} plaintext has the schema's shape",
                env.kind
            );
            assert_eq!(
                env.ver,
                v.pointer("/record/record/version")
                    .and_then(Value::as_u64)
                    .unwrap()
            );
        }

        let rec: WorkspaceKey = serde_json::from_value(v["record"]["record"].clone()).unwrap();
        let trust: TrustEntry = serde_json::from_value(v["record"]["trust"].clone()).unwrap();
        assert_eq!(b64(&rec.challenge()), s("/record/challenge"));
        assert_eq!(rec.public_key, wdk.public_b64());
        assert_eq!(
            rec.check(std::slice::from_ref(&trust), &rec.workspace_id, 0),
            Ok(())
        );
        assert_eq!(
            rec.check(&[trust], &rec.workspace_id, rec.version),
            Err(KeyRefusal::Version)
        );

        let brec: WorkspaceKey = serde_json::from_value(v["browser"]["record"].clone()).unwrap();
        let btrust: TrustEntry = serde_json::from_value(v["browser"]["trust"].clone()).unwrap();
        assert_eq!(
            (btrust.kind, b64(&brec.challenge())),
            (crate::KeyKind::Browser, s("/browser/challenge"))
        );
        assert!(
            brec.assertion.authenticator_data_b64.is_none()
                && unb64(&brec.assertion.signature_b64).unwrap().len() == 64
        );
        assert_eq!(
            brec.check(std::slice::from_ref(&btrust), &brec.workspace_id, 0),
            Ok(()),
            "the browser key's signature verifies"
        );
        assert_eq!(
            brec.check(
                &[TrustEntry {
                    kind: crate::KeyKind::Passkey,
                    ..btrust
                }],
                &brec.workspace_id,
                0
            ),
            Err(KeyRefusal::Signature)
        );

        let k: crate::WorkspaceApiKey =
            serde_json::from_value(v["wskey"]["record"].clone()).unwrap();
        let ktrust: TrustEntry = serde_json::from_value(v["wskey"]["trust"].clone()).unwrap();
        let ws = s("/wskey/workspace_id");
        assert_eq!(
            k.key_hash,
            crate::hex(&sha256(s("/wskey/secret").as_bytes())),
            "key_hash is hex sha256 of the secret"
        );
        assert!(
            s("/wskey/secret").starts_with(&k.prefix) && k.prefix.starts_with(crate::WSKEY_PREFIX)
        );
        assert_eq!(b64(&k.challenge(&ws)), s("/wskey/challenge"));
        assert_eq!(
            b64(&sha256(s("/wskey/challenge_text").as_bytes())),
            s("/wskey/challenge"),
            "the line format, spelled out"
        );
        assert!(k.signed(std::slice::from_ref(&ktrust), &ws));
        assert!(!k.signed(&[ktrust], "another-workspace"));
    }
}
