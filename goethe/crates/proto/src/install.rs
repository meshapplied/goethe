// The node's install key: Ed25519, made once per install; its hash names the install, its signature opens the node connection and signs the node's directory entry (its public sealing and TLS keys).

use crate::{b64, hex, sha256, unb64};
use ring::rand::SystemRandom;
use ring::signature::{Ed25519KeyPair, KeyPair, UnparsedPublicKey, ED25519};
use serde::{Deserialize, Serialize};

pub const CONNECT_UPGRADE: &str = "goethe-node/1";
pub const PROOF_HEADER: &str = "goethe-proof";
pub const NODE_SCHEMA: &str = "goethe.node.v1";

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DirectoryEntry {
    pub schema: String,
    pub node_id: String,
    pub org_id: String,
    pub seq: u64,
    pub seal_pub: String,
    pub tls_spki: Vec<TlsPin>,
    pub goethe_version: String,
    pub issued_ms: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TlsPin {
    pub host: String,
    pub spki_sha256: String,
    pub not_after_ms: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SignedEntry {
    pub entry_b64: String,
    pub sig_b64: String,
}

pub struct InstallKey(Ed25519KeyPair);

impl InstallKey {
    pub fn generate() -> Option<Vec<u8>> {
        // A new key as PKCS#8 bytes, for the node to store once (mode 0600) and load with `from_pkcs8`.
        Ed25519KeyPair::generate_pkcs8(&SystemRandom::new()).ok().map(|d| d.as_ref().to_vec())
    }

    pub fn from_pkcs8(bytes: &[u8]) -> Option<Self> {
        Ed25519KeyPair::from_pkcs8(bytes).ok().map(InstallKey)
    }

    pub fn public_b64(&self) -> String {
        b64(self.0.public_key().as_ref())
    }

    pub fn hash(&self) -> String {
        install_hash(self.0.public_key().as_ref())
    }

    pub fn connect_proof(&self, nonce: &str, node_id: &str) -> String {
        b64(self.0.sign(&connect_message(nonce, node_id)).as_ref())
    }

    pub fn sign_entry(&self, entry: &DirectoryEntry) -> SignedEntry {
        let bytes = serde_json::to_vec(entry).expect("an entry serializes");
        SignedEntry { sig_b64: b64(self.0.sign(&bytes).as_ref()), entry_b64: b64(&bytes) }
    }
}

pub fn verify_entry(install_pub_b64: &str, signed: &SignedEntry) -> Option<DirectoryEntry> {
    // The entry, when this install key signed exactly these bytes and they are a well-formed `goethe.node.v1` with a usable seal key.
    let (key, sig, bytes) = (unb64(install_pub_b64)?, unb64(&signed.sig_b64)?, unb64(&signed.entry_b64)?);
    UnparsedPublicKey::new(&ED25519, key).verify(&bytes, &sig).ok()?;
    let entry: DirectoryEntry = serde_json::from_slice(&bytes).ok()?;
    (entry.schema == NODE_SCHEMA && crate::seal::public_key(&entry.seal_pub).is_some()).then_some(entry)
}

pub fn install_hash(public_key: &[u8]) -> String {
    hex(&sha256(public_key))
}

pub fn verify_connect(install_pub_b64: &str, nonce: &str, node_id: &str, proof_b64: &str) -> bool {
    // True when the install key signed this nonce for this node; the platform also checks the key's hash against the one it stored at enroll.
    match (unb64(install_pub_b64), unb64(proof_b64)) {
        (Some(key), Some(sig)) => UnparsedPublicKey::new(&ED25519, key).verify(&connect_message(nonce, node_id), &sig).is_ok(),
        _ => false,
    }
}

fn connect_message(nonce: &str, node_id: &str) -> Vec<u8> {
    format!("goethe-connect-v1\n{nonce}\n{node_id}").into_bytes()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_install_key_opens_the_connection_for_that_nonce_and_node() {
        let key = InstallKey::from_pkcs8(&InstallKey::generate().unwrap()).unwrap();
        let proof = key.connect_proof("nonce1", "n1");
        assert!(verify_connect(&key.public_b64(), "nonce1", "n1", &proof));
        assert!(!verify_connect(&key.public_b64(), "nonce2", "n1", &proof));
        assert!(!verify_connect(&key.public_b64(), "nonce1", "n2", &proof));
        let other = InstallKey::from_pkcs8(&InstallKey::generate().unwrap()).unwrap();
        assert!(!verify_connect(&other.public_b64(), "nonce1", "n1", &proof));
        assert_eq!(key.hash(), install_hash(&unb64(&key.public_b64()).unwrap()));
        assert_eq!(key.hash().len(), 64);
    }

    #[test]
    fn a_directory_entry_verifies_only_with_its_install_key_and_exact_bytes() {
        let key = InstallKey::from_pkcs8(&InstallKey::generate().unwrap()).unwrap();
        let seal = crate::SealKey::generate();
        let pin = TlsPin { host: "acme.api.goethe.sh".into(), spki_sha256: "ab".repeat(32), not_after_ms: 2 };
        let entry = DirectoryEntry { schema: NODE_SCHEMA.into(), node_id: "n1".into(), org_id: "o1".into(), seq: 3, seal_pub: seal.public_b64(), tls_spki: vec![pin], goethe_version: "0.3.8".into(), issued_ms: 1 };
        let signed = key.sign_entry(&entry);
        assert_eq!(verify_entry(&key.public_b64(), &signed), Some(entry.clone()));
        let other = InstallKey::from_pkcs8(&InstallKey::generate().unwrap()).unwrap();
        assert_eq!(verify_entry(&other.public_b64(), &signed), None, "another install's key");
        let mut swapped = entry.clone();
        swapped.seal_pub = crate::SealKey::generate().public_b64();
        let forged = SignedEntry { entry_b64: b64(&serde_json::to_vec(&swapped).unwrap()), sig_b64: signed.sig_b64.clone() };
        assert_eq!(verify_entry(&key.public_b64(), &forged), None, "a swapped seal key");
        let unusable = key.sign_entry(&DirectoryEntry { seal_pub: b64(&[0u8; 32]), ..entry.clone() });
        assert_eq!(verify_entry(&key.public_b64(), &unusable), None, "an unusable seal key");
        let wrong = key.sign_entry(&DirectoryEntry { schema: "goethe.node.v0".into(), ..entry });
        assert_eq!(verify_entry(&key.public_b64(), &wrong), None);
    }
}
