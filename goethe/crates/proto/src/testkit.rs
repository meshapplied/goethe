// Test helpers (feature testkit): a software passkey that signs commands like a browser would, or a browser key (SPEC 6 section 20).

use crate::command::{prepare, Command, SignedCommand, TrustEntry};
use crate::v2::{prepare_v2, CommandV2, Session, SessionCommand};
use crate::webauthn::{Assertion, USER_PRESENT, USER_VERIFIED};
use crate::{b64, sha256, Kind, KeyKind, CONSOLE_ORIGIN, RP_ID};
use ring::rand::SystemRandom;
use ring::signature::{EcdsaKeyPair, KeyPair, ECDSA_P256_SHA256_ASN1_SIGNING, ECDSA_P256_SHA256_FIXED_SIGNING};

pub struct Passkey {
    pair: EcdsaKeyPair,
    pub key_id: String,
    pub kind: KeyKind,
}

impl Passkey {
    pub fn new(key_id: &str) -> Self {
        Self::made(key_id, KeyKind::Passkey)
    }

    pub fn browser(key_id: &str) -> Self {
        // A browser key: the same P-256 key, signing the challenge itself in IEEE P1363 form as WebCrypto does.
        Self::made(key_id, KeyKind::Browser)
    }

    fn made(key_id: &str, kind: KeyKind) -> Self {
        let alg = if kind.is_passkey() { &ECDSA_P256_SHA256_ASN1_SIGNING } else { &ECDSA_P256_SHA256_FIXED_SIGNING };
        let rng = SystemRandom::new();
        let pkcs8 = EcdsaKeyPair::generate_pkcs8(alg, &rng).expect("p256 key");
        let pair = EcdsaKeyPair::from_pkcs8(alg, pkcs8.as_ref(), &rng).expect("p256 key");
        Passkey { pair, key_id: key_id.into(), kind }
    }

    pub fn public_key_b64(&self) -> String {
        b64(self.pair.public_key().as_ref())
    }

    pub fn trust(&self, user_id: &str, cap: Kind) -> TrustEntry {
        TrustEntry { key_id: self.key_id.clone(), public_key: self.public_key_b64(), kind: self.kind, user_id: user_id.into(), cap, added_by: user_id.into(), added_ms: 0 }
    }

    pub fn assert(&self, challenge: &[u8], rp_id: &str, origin: &str, verified: bool) -> Assertion {
        // What navigator.credentials.get returns: authenticator data, client data JSON, and a DER signature over both; a browser key signs the challenge alone.
        if !self.kind.is_passkey() {
            let sig = self.pair.sign(&SystemRandom::new(), challenge).expect("sign");
            return Assertion { key_id: self.key_id.clone(), authenticator_data_b64: None, client_data_json_b64: None, signature_b64: b64(sig.as_ref()) };
        }
        let mut auth = sha256(rp_id.as_bytes()).to_vec();
        auth.push(if verified { USER_PRESENT | USER_VERIFIED } else { USER_PRESENT });
        auth.extend_from_slice(&[0, 0, 0, 1]);
        let client = format!(r#"{{"type":"webauthn.get","challenge":"{}","origin":"{origin}","crossOrigin":false}}"#, b64(challenge));
        let mut signed = auth.clone();
        signed.extend_from_slice(&sha256(client.as_bytes()));
        let sig = self.pair.sign(&SystemRandom::new(), &signed).expect("sign");
        Assertion {
            key_id: self.key_id.clone(),
            authenticator_data_b64: Some(b64(&auth)),
            client_data_json_b64: Some(b64(client.as_bytes())),
            signature_b64: b64(sig.as_ref()),
        }
    }

    pub fn sign(&self, commands: &[Command]) -> Vec<SignedCommand> {
        self.sign_as(commands, RP_ID, CONSOLE_ORIGIN, true)
    }

    pub(crate) fn sign_as(&self, commands: &[Command], rp_id: &str, origin: &str, verified: bool) -> Vec<SignedCommand> {
        // One tap over the whole batch, then one signed command per node, as the console submits them.
        let p = prepare(commands).expect("commands share one batch");
        let assertion = self.assert(&p.challenge, rp_id, origin, verified);
        p.bodies_b64
            .into_iter()
            .map(|body_b64| SignedCommand { manifest_b64: p.manifest_b64.clone(), body_b64, assertion: assertion.clone() })
            .collect()
    }

    pub fn sign_v2(&self, commands: &[CommandV2]) -> Vec<SignedCommand> {
        // v2 writes: one tap over the batch of v2 bodies, one signed command per node.
        let p = prepare_v2(commands).expect("v2 commands share one batch");
        let assertion = self.assert(&p.challenge, RP_ID, CONSOLE_ORIGIN, true);
        p.bodies_b64.into_iter().map(|body_b64| SignedCommand { manifest_b64: p.manifest_b64.clone(), body_b64, assertion: assertion.clone() }).collect()
    }

    pub fn delegate(&self, session: &Session) -> (String, Assertion) {
        // The tap that delegates reads to a session key: the delegation bytes and the assertion over their sha256.
        let bytes = serde_json::to_vec(session).expect("a session serializes");
        (b64(&bytes), self.assert(&sha256(&bytes), RP_ID, CONSOLE_ORIGIN, true))
    }
}

pub struct SessionKey(EcdsaKeyPair);

impl SessionKey {
    pub fn new() -> Self {
        let rng = SystemRandom::new();
        let pkcs8 = EcdsaKeyPair::generate_pkcs8(&ECDSA_P256_SHA256_FIXED_SIGNING, &rng).expect("p256 key");
        SessionKey(EcdsaKeyPair::from_pkcs8(&ECDSA_P256_SHA256_FIXED_SIGNING, pkcs8.as_ref(), &rng).expect("p256 key"))
    }

    pub fn public_b64(&self) -> String {
        b64(self.0.public_key().as_ref())
    }

    pub fn sign(&self, body: &CommandV2, delegation: &(String, Assertion)) -> SessionCommand {
        // The session form of `body`, signed by this key under `delegation`.
        let bytes = serde_json::to_vec(body).expect("a command serializes");
        let sig = self.0.sign(&SystemRandom::new(), &bytes).expect("sign");
        SessionCommand { body_b64: b64(&bytes), delegation_b64: delegation.0.clone(), delegation_assertion: delegation.1.clone(), sig_b64: b64(sig.as_ref()) }
    }
}

impl Default for SessionKey {
    fn default() -> Self {
        Self::new()
    }
}
