// Sealing (HPKE, RFC 9180 base mode, X25519 + HKDF-SHA256 + AES-256-GCM): arguments to a node's seal key, results to a command's reply key.

use crate::{b64, unb64};
use hpke::aead::{AeadCtxR, AeadCtxS, AesGcm256};
use hpke::kdf::HkdfSha256;
use hpke::kem::X25519HkdfSha256;
use hpke::{Deserializable, Kem as _, OpModeR, OpModeS, Serializable};
use serde::{Deserialize, Serialize};

pub const SEALED_SCHEMA: &str = "goethe.sealed.v1";
type Kem = X25519HkdfSha256;
type PublicKey = <Kem as hpke::Kem>::PublicKey;
type PrivateKey = <Kem as hpke::Kem>::PrivateKey;
type EncappedKey = <Kem as hpke::Kem>::EncappedKey;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Purpose {
    Args,
    Result,
}

impl Purpose {
    fn name(self) -> &'static str {
        match self {
            Purpose::Args => "args",
            Purpose::Result => "result",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Header {
    pub purpose: Purpose,
    pub cmd_id: String,
    pub node_id: String,
    pub seq: u64,
    #[serde(rename = "final")]
    pub last: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sealed {
    pub schema: String,
    pub hdr: Header,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enc: Option<String>,
    pub ct: String,
}

fn info(purpose: Purpose, cmd_id: &str, node_id: &str) -> Vec<u8> {
    // Binds a stream to its purpose, command and node: a sealed body moved to another command, node or direction does not open.
    format!("goethe.seal.v1\n{}\n{cmd_id}\n{node_id}", purpose.name()).into_bytes()
}

fn aad(h: &Header) -> Vec<u8> {
    serde_json::to_vec(h).expect("a header serializes")
}

pub fn public_key(b64url: &str) -> Option<PublicKey> {
    // A public X25519 key in base64url (32 bytes); the all-zero point is refused.
    let raw = unb64(b64url).filter(|r| r.len() == 32 && r.iter().any(|&b| b != 0))?;
    PublicKey::from_bytes(&raw).ok()
}

pub struct SealKey(PrivateKey, PublicKey);

impl SealKey {
    pub fn generate() -> SealKey {
        let (sk, pk) = Kem::gen_keypair();
        SealKey(sk, pk)
    }

    pub fn derive(ikm: &[u8]) -> SealKey {
        // RFC 9180 DeriveKeyPair: the same secret bytes always give the same key pair (member, workspace and recovery keys).
        let (sk, pk) = Kem::derive_keypair(ikm);
        SealKey(sk, pk)
    }

    pub fn from_bytes(raw: &[u8]) -> Option<SealKey> {
        let sk = PrivateKey::from_bytes(raw).ok()?;
        let pk = Kem::sk_to_pk(&sk);
        Some(SealKey(sk, pk))
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        // The 32 private bytes, for the node to keep in its home (0600).
        self.0.to_bytes().to_vec()
    }

    pub fn public_b64(&self) -> String {
        b64(&self.1.to_bytes())
    }
}

pub(crate) fn seal_once(recipient_b64: &str, info: &[u8], plaintext: &[u8]) -> Option<(String, String)> {
    // Single-shot base mode with empty aad: the encapsulated key and the ciphertext, both base64url.
    let pk = public_key(recipient_b64)?;
    let (enc, ct) = hpke::single_shot_seal::<AesGcm256, HkdfSha256, Kem>(&OpModeS::Base, &pk, info, plaintext, b"").ok()?;
    Some((b64(&enc.to_bytes()), b64(&ct)))
}

pub(crate) fn open_once(key: &SealKey, info: &[u8], enc_b64: &str, ct_b64: &str) -> Option<Vec<u8>> {
    let enc = EncappedKey::from_bytes(&unb64(enc_b64)?).ok()?;
    hpke::single_shot_open::<AesGcm256, HkdfSha256, Kem>(&OpModeR::Base, &key.0, &enc, info, &unb64(ct_b64)?, b"").ok()
}

pub struct Sealer {
    ctx: AeadCtxS<AesGcm256, HkdfSha256, Kem>,
    enc: Option<String>,
    hdr: Header,
}

impl Sealer {
    pub fn new(recipient_b64: &str, purpose: Purpose, cmd_id: &str, node_id: &str) -> Option<Sealer> {
        let pk = public_key(recipient_b64)?;
        let (enc, ctx) = hpke::setup_sender::<AesGcm256, HkdfSha256, Kem>(&OpModeS::Base, &pk, &info(purpose, cmd_id, node_id)).ok()?;
        let hdr = Header { purpose, cmd_id: cmd_id.into(), node_id: node_id.into(), seq: 0, last: false };
        Some(Sealer { ctx, enc: Some(b64(&enc.to_bytes())), hdr })
    }

    pub fn seal(&mut self, plaintext: &[u8], last: bool) -> Option<Sealed> {
        // The next message; after a `last` one the stream is closed and sealing fails.
        if self.hdr.last {
            return None;
        }
        self.hdr.last = last;
        let ct = self.ctx.seal(plaintext, &aad(&self.hdr)).ok()?;
        let sealed = Sealed { schema: SEALED_SCHEMA.into(), hdr: self.hdr.clone(), enc: self.enc.take(), ct: b64(&ct) };
        self.hdr.seq += 1;
        Some(sealed)
    }
}

pub struct Opener<'a> {
    key: &'a SealKey,
    ctx: Option<AeadCtxR<AesGcm256, HkdfSha256, Kem>>,
    want: Header,
}

impl<'a> Opener<'a> {
    pub fn new(key: &'a SealKey, purpose: Purpose, cmd_id: &str, node_id: &str) -> Opener<'a> {
        Opener { key, ctx: None, want: Header { purpose, cmd_id: cmd_id.into(), node_id: node_id.into(), seq: 0, last: false } }
    }

    pub fn open(&mut self, m: &Sealed) -> Option<Vec<u8>> {
        let w = &self.want;
        let expected = m.schema == SEALED_SCHEMA && m.hdr.purpose == w.purpose && m.hdr.cmd_id == w.cmd_id && m.hdr.node_id == w.node_id && m.hdr.seq == w.seq;
        if !expected || w.last {
            return None;
        }
        if self.ctx.is_none() {
            let enc = EncappedKey::from_bytes(&unb64(m.enc.as_deref()?)?).ok()?;
            let ctx = hpke::setup_receiver::<AesGcm256, HkdfSha256, Kem>(&OpModeR::Base, &self.key.0, &enc, &info(w.purpose, &w.cmd_id, &w.node_id)).ok()?;
            self.ctx = Some(ctx);
        } else if m.enc.is_some() {
            return None;
        }
        let pt = self.ctx.as_mut()?.open(&unb64(&m.ct)?, &aad(&m.hdr)).ok()?;
        (self.want.seq, self.want.last) = (w.seq + 1, m.hdr.last);
        Some(pt)
    }

    pub fn finished(&self) -> bool {
        self.want.last
    }
}

pub fn seal_args(node_seal_b64: &str, cmd_id: &str, node_id: &str, args: &serde_json::Value) -> Option<Sealed> {
    // Seals a whole argument object as one final message to a node's seal key.
    Sealer::new(node_seal_b64, Purpose::Args, cmd_id, node_id)?.seal(&serde_json::to_vec(args).ok()?, true)
}

pub fn open_args(key: &SealKey, cmd_id: &str, node_id: &str, sealed: &Sealed) -> Option<serde_json::Value> {
    // Opens sealed arguments for this command and node; None when they were sealed for another, edited, or not one final message.
    let mut o = Opener::new(key, Purpose::Args, cmd_id, node_id);
    let pt = o.open(sealed)?;
    o.finished().then(|| serde_json::from_slice(&pt).ok()).flatten()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};

    fn unhex(s: &str) -> Vec<u8> {
        (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()
    }

    #[test]
    fn the_suite_opens_the_rfc_9180_vectors() {
        // Our exact suite on the receiving side: the recipient key, encapsulated key and info of the published vector open its ciphertexts in order.
        let v: Value = serde_json::from_str(include_str!("../fixtures/hpke_x25519_sha256_aes256gcm.json")).unwrap();
        let s = |k: &str| unhex(v[k].as_str().unwrap());
        let sk = PrivateKey::from_bytes(&s("skRm")).unwrap();
        assert_eq!(Kem::sk_to_pk(&sk).to_bytes().to_vec(), s("pkRm"));
        let enc = EncappedKey::from_bytes(&s("enc")).unwrap();
        let mut ctx = hpke::setup_receiver::<AesGcm256, HkdfSha256, Kem>(&OpModeR::Base, &sk, &enc, &s("info")).unwrap();
        for e in v["encryptions"].as_array().unwrap() {
            let h = |k: &str| unhex(e[k].as_str().unwrap());
            assert_eq!(ctx.open(&h("ct"), &h("aad")).unwrap(), h("pt"));
        }
    }

    #[test]
    fn a_stream_opens_in_order_and_says_when_it_is_complete() {
        let reply = SealKey::generate();
        let mut s = Sealer::new(&reply.public_b64(), Purpose::Result, "c1", "n1").unwrap();
        let msgs: Vec<Sealed> = [("a", false), ("b", false), ("c", true)].iter().map(|(t, last)| s.seal(t.as_bytes(), *last).unwrap()).collect();
        assert!(s.seal(b"more", false).is_none(), "nothing after the final message");
        let mut o = Opener::new(&reply, Purpose::Result, "c1", "n1");
        let got: Vec<Vec<u8>> = msgs.iter().map(|m| o.open(m).unwrap()).collect();
        assert_eq!((got, o.finished()), (vec![b"a".to_vec(), b"b".to_vec(), b"c".to_vec()], true));

        let fresh = || Opener::new(&reply, Purpose::Result, "c1", "n1");
        let mut dropped = fresh();
        assert!(dropped.open(&msgs[0]).is_some() && dropped.open(&msgs[2]).is_none(), "a dropped message");
        let mut reordered = fresh();
        assert!(reordered.open(&msgs[1]).is_none(), "out of order");
        let mut cut = fresh();
        assert!(cut.open(&msgs[0]).is_some() && cut.open(&msgs[1]).is_some() && !cut.finished(), "a cut stream is not complete");
        let mut edited = msgs[1].clone();
        edited.hdr.last = true;
        let mut e = fresh();
        assert!(e.open(&msgs[0]).is_some() && e.open(&edited).is_none(), "the header is authenticated");
    }

    #[test]
    fn sealed_arguments_open_only_for_their_command_node_and_key() {
        let node = SealKey::generate();
        let args = json!({"model_id": "m", "hf_token": "secret"});
        let sealed = seal_args(&node.public_b64(), "c1", "n1", &args).unwrap();
        assert!(!serde_json::to_string(&sealed).unwrap().contains("secret"));
        assert_eq!(open_args(&node, "c1", "n1", &sealed), Some(args));
        let mut moved = sealed.clone();
        moved.hdr.cmd_id = "c2".into();
        assert_eq!(open_args(&node, "c2", "n1", &moved), None, "moved to another command");
        moved = sealed.clone();
        moved.hdr.node_id = "n2".into();
        assert_eq!(open_args(&node, "c1", "n2", &moved), None, "moved to another node");
        assert_eq!(open_args(&SealKey::generate(), "c1", "n1", &sealed), None, "another key");
        assert!(open_args(&SealKey::from_bytes(&node.to_bytes()).unwrap(), "c1", "n1", &sealed).is_some(), "the stored key opens");
        assert!(public_key(&b64(&[0u8; 32])).is_none() && public_key("short").is_none());
    }
}
