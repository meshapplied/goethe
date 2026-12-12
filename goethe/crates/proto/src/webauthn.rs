// Signatures by a person's credential: a passkey's WebAuthn ES256 assertion or a browser key's plain P-256 signature, and the one check the platform and nodes both run on them.

use crate::action::Kind;
use crate::{b64, hex, sha256, unb64};
use ring::signature::{UnparsedPublicKey, ECDSA_P256_SHA256_ASN1, ECDSA_P256_SHA256_FIXED};
use serde::{Deserialize, Serialize};

pub(crate) const USER_PRESENT: u8 = 0x01;
pub(crate) const USER_VERIFIED: u8 = 0x04;
const AUTH_DATA_MIN: usize = 37;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(rename_all = "lowercase")]
pub enum KeyKind {
    #[default]
    Passkey,
    Browser,
}

impl KeyKind {
    pub fn is_passkey(&self) -> bool {
        *self == KeyKind::Passkey
    }

    pub fn name(self) -> &'static str {
        match self {
            KeyKind::Passkey => "passkey",
            KeyKind::Browser => "browser",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Assertion {
    pub key_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub authenticator_data_b64: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub client_data_json_b64: Option<String>,
    pub signature_b64: String,
}

#[derive(Deserialize)]
struct ClientData {
    #[serde(rename = "type")]
    kind: String,
    challenge: String,
    origin: String,
}

pub fn verify(a: &Assertion, kind: KeyKind, public_key_b64: &str, challenge: &[u8], rp_id: &str, origin: &str) -> bool {
    // The one signature check, by the signer's kind: a passkey's user-verified WebAuthn assertion over `challenge` from `origin` for `rp_id`, or a browser key's IEEE P1363 ECDSA P-256 SHA-256 signature over `challenge` itself; the other shape fails.
    match kind {
        KeyKind::Passkey => checked(a, public_key_b64, challenge, rp_id, origin).is_some(),
        KeyKind::Browser => browser_signed(a, public_key_b64, challenge).is_some(),
    }
}

fn browser_signed(a: &Assertion, public_key_b64: &str, challenge: &[u8]) -> Option<()> {
    if a.authenticator_data_b64.is_some() || a.client_data_json_b64.is_some() {
        return None;
    }
    let sig = unb64(&a.signature_b64).filter(|s| s.len() == 64)?;
    UnparsedPublicKey::new(&ECDSA_P256_SHA256_FIXED, unb64(public_key_b64)?).verify(challenge, &sig).ok()
}

fn checked(a: &Assertion, public_key_b64: &str, challenge: &[u8], rp_id: &str, origin: &str) -> Option<()> {
    let auth = unb64(a.authenticator_data_b64.as_deref()?)?;
    let client = unb64(a.client_data_json_b64.as_deref()?)?;
    let sig = unb64(&a.signature_b64)?;
    let key = unb64(public_key_b64)?;
    let data: ClientData = serde_json::from_slice(&client).ok()?;
    let flags = USER_PRESENT | USER_VERIFIED;
    let fresh = data.kind == "webauthn.get" && data.origin == origin && unb64(&data.challenge).as_deref() == Some(challenge);
    let scoped = auth.len() >= AUTH_DATA_MIN && auth[..32] == sha256(rp_id.as_bytes()) && auth[32] & flags == flags;
    if !(fresh && scoped) {
        return None;
    }
    let mut signed = auth;
    signed.extend_from_slice(&sha256(&client));
    UnparsedPublicKey::new(&ECDSA_P256_SHA256_ASN1, key).verify(&signed, &sig).ok()
}

pub fn link_challenge(device_code_hash: &str, install_hash: &str) -> [u8; 32] {
    // What the approving person signs when linking a node: this device code for this install key, nothing else.
    sha256(format!("goethe-link-v1\n{device_code_hash}\n{install_hash}").as_bytes())
}

pub fn install_key_challenge(node_id: &str, install_hash: &str) -> [u8; 32] {
    // What the workspace owner signs to approve the install key of a node linked without one: the link challenge with its own label, bound to the node id (lowercase UUID text) instead of a device code.
    sha256(format!("goethe.install_key.v1\n{}\n{install_hash}", node_id.to_ascii_lowercase()).as_bytes())
}

pub fn pair_challenge(key_id: &str, public_key: &str, user_id: &str, cap: Kind) -> [u8; 32] {
    // What a person signs in the console to hand an unattended node their passkey with this cap.
    sha256(format!("goethe-pair-v1\n{key_id}\n{public_key}\n{user_id}\n{}", cap.name()).as_bytes())
}

pub fn key_fingerprint(public_key_b64: &str) -> String {
    // The short form people compare between goethe login and the console: the first 16 hex characters of sha256 of the raw key.
    hex(&sha256(&unb64(public_key_b64).unwrap_or_default()))[..16].to_string()
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Pairing {
    pub key_id: String,
    pub public_key: String,
    #[serde(default, skip_serializing_if = "KeyKind::is_passkey")]
    pub kind: KeyKind,
    pub user_id: String,
    pub cap: Kind,
    pub assertion: Assertion,
}

impl Pairing {
    pub fn decode(text: &str) -> Option<Pairing> {
        // The pairing string the console shows: base64url of this JSON.
        serde_json::from_slice(&unb64(text.trim())?).ok()
    }

    pub fn encode(&self) -> String {
        b64(&serde_json::to_vec(self).unwrap_or_default())
    }

    pub fn pair_challenge(&self) -> [u8; 32] {
        pair_challenge(&self.key_id, &self.public_key, &self.user_id, self.cap)
    }

    pub fn signed(&self, challenge: &[u8], rp_id: &str, origin: &str) -> bool {
        // True when this key itself made the assertion over `challenge`, as a pairing string or a link's trust root carries it.
        self.assertion.key_id == self.key_id && !self.user_id.is_empty() && verify(&self.assertion, self.kind, &self.public_key, challenge, rp_id, origin)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::Passkey;
    use crate::{CONSOLE_ORIGIN, RP_ID};

    #[test]
    fn a_link_assertion_binds_device_code_and_install() {
        let pk = Passkey::new("k1");
        let c = link_challenge("dch", "ih");
        let a = pk.assert(&c, RP_ID, CONSOLE_ORIGIN, true);
        assert!(verify(&a, KeyKind::Passkey, &pk.public_key_b64(), &c, RP_ID, CONSOLE_ORIGIN));
        assert!(!verify(&a, KeyKind::Passkey, &pk.public_key_b64(), &link_challenge("dch", "other"), RP_ID, CONSOLE_ORIGIN));
    }

    #[test]
    fn the_install_key_challenge_matches_the_shared_vector() {
        // The fixed vector goethe-web's test uses too; both print the challenge so the two can be compared.
        let install_pub = "AAECAwQFBgcICQoLDA0ODxAREhMUFRYXGBkaGxwdHh8";
        let install_hash = crate::install_hash(&unb64(install_pub).unwrap());
        let c = install_key_challenge("6f1c2b0e-0000-4000-8000-0000000e2e41", &install_hash);
        println!("install_key_challenge vector: install_hash {install_hash} challenge {}", b64(&c));
        assert_eq!(install_hash, "630dcd2966c4336691125448bbb25b4ff412a49c732db2c8abc1b8581bd710dd");
        assert_eq!(b64(&c), "chV77lJQOgfGzJufHp07ypCnN3tt8_aoVD18LKzc4fo");
        assert_eq!(install_key_challenge("6F1C2B0E-0000-4000-8000-0000000E2E41", &install_hash), c, "the node id is read lowercase");
        assert_ne!(c, link_challenge("6f1c2b0e-0000-4000-8000-0000000e2e41", &install_hash), "never valid as a link approval");
    }

    #[test]
    fn the_signers_kind_picks_the_check_and_the_other_shape_is_refused() {
        let c = link_challenge("dch", "ih");
        let (bk, pk) = (Passkey::browser("b1"), Passkey::new("p1"));
        let b = bk.assert(&c, RP_ID, CONSOLE_ORIGIN, true);
        assert!(b.authenticator_data_b64.is_none() && b.client_data_json_b64.is_none() && unb64(&b.signature_b64).unwrap().len() == 64);
        let v = |a: &Assertion, kind: KeyKind, key: &Passkey, c: &[u8]| verify(a, kind, &key.public_key_b64(), c, RP_ID, CONSOLE_ORIGIN);
        assert!(v(&b, KeyKind::Browser, &bk, &c));
        assert!(!v(&b, KeyKind::Passkey, &bk, &c), "a browser signature checked as a passkey");
        assert!(!v(&b, KeyKind::Browser, &bk, &link_challenge("dch", "other")), "another challenge");
        assert!(!v(&b, KeyKind::Browser, &Passkey::browser("b1"), &c), "another key");
        let p = pk.assert(&c, RP_ID, CONSOLE_ORIGIN, true);
        assert!(v(&p, KeyKind::Passkey, &pk, &c) && !v(&p, KeyKind::Browser, &pk, &c), "a WebAuthn assertion checked as a browser key");
        let mut padded = b.clone();
        padded.client_data_json_b64 = p.client_data_json_b64.clone();
        assert!(!v(&padded, KeyKind::Browser, &bk, &c), "a browser signature with WebAuthn fields");
        let mut half = p.clone();
        half.authenticator_data_b64 = None;
        assert!(!v(&half, KeyKind::Passkey, &pk, &c), "a passkey assertion without authenticator data");
        let wire = serde_json::to_value(&b).unwrap();
        assert_eq!(wire.as_object().unwrap().len(), 2, "only key_id and signature_b64: {wire}");
        let p = Pairing { key_id: "b1".into(), public_key: bk.public_key_b64(), kind: KeyKind::Browser, user_id: "u1".into(), cap: Kind::Change, assertion: bk.assert(&pair_challenge("b1", &bk.public_key_b64(), "u1", Kind::Change), RP_ID, CONSOLE_ORIGIN, true) };
        let back = Pairing::decode(&p.encode()).unwrap();
        assert!(back.kind == KeyKind::Browser && back.signed(&back.pair_challenge(), RP_ID, CONSOLE_ORIGIN));
        assert!(!Pairing { kind: KeyKind::Passkey, ..back }.signed(&p.pair_challenge(), RP_ID, CONSOLE_ORIGIN));
    }

    #[test]
    fn a_pairing_string_binds_key_user_and_cap() {
        let pk = Passkey::new("k1");
        let c = pair_challenge("k1", &pk.public_key_b64(), "user1", Kind::Change);
        let p = Pairing { key_id: "k1".into(), public_key: pk.public_key_b64(), kind: KeyKind::Passkey, user_id: "user1".into(), cap: Kind::Change, assertion: pk.assert(&c, RP_ID, CONSOLE_ORIGIN, true) };
        let back = Pairing::decode(&p.encode()).unwrap();
        assert_eq!(back, p);
        assert!(back.signed(&back.pair_challenge(), RP_ID, CONSOLE_ORIGIN));
        let mut raised = back.clone();
        raised.cap = Kind::Trust;
        assert!(!raised.signed(&raised.pair_challenge(), RP_ID, CONSOLE_ORIGIN), "a raised cap breaks the signature");
        let mut other = back.clone();
        other.user_id = "user2".into();
        assert!(!other.signed(&other.pair_challenge(), RP_ID, CONSOLE_ORIGIN));
        assert!(Pairing::decode("not base64 json").is_none());
        assert_eq!(key_fingerprint(&pk.public_key_b64()).len(), 16);
        assert_ne!(key_fingerprint(&pk.public_key_b64()), key_fingerprint(&Passkey::new("k2").public_key_b64()));
    }
}
