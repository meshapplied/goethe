// Command v2 (`goethe.command.v2`): the browser builds each body with a required reply key and a declared kind; writes are signed with the passkey over a batch (as v1), reads with a short-lived session key the passkey delegated (`goethe.session.v1`). Checks follow the node's order.

use crate::action::{Action, Kind};
use crate::command::{Batch, Expect, Refusal, SignedCommand, TrustEntry, Verified, BATCH_SCHEMA, CLOCK_SKEW_MS};
use crate::seal::{self, SealKey, Sealed};
use crate::webauthn::{self, Assertion};
use crate::{b64, hex, sha256, unb64};
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const COMMAND_V2_SCHEMA: &str = "goethe.command.v2";
pub const SESSION_SCHEMA: &str = "goethe.session.v1";
pub const SESSION_MAX_MS: u64 = 12 * 3_600_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Auth {
    Passkey,
    Session,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CommandV2 {
    pub schema: String,
    pub cmd_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub batch_id: Option<String>,
    pub org_id: String,
    pub node_id: String,
    pub action: String,
    pub kind: Kind,
    pub auth: Auth,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub args: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub args_sealed: Option<Sealed>,
    pub reply_pub: String,
    pub issued_by: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub key_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    pub issued_ms: u64,
    pub expires_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rollout_id: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Session {
    pub schema: String,
    pub session_id: String,
    pub org_id: String,
    pub user_id: String,
    pub key_id: String,
    pub session_pub: String,
    pub cap: Kind,
    pub nodes: Value,
    pub issued_ms: u64,
    pub expires_ms: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SessionCommand {
    pub body_b64: String,
    pub delegation_b64: String,
    pub delegation_assertion: Assertion,
    pub sig_b64: String,
}

impl SessionCommand {
    pub fn cmd_id(&self) -> Option<String> {
        // The command id before any check, so a refusal can name the command it refuses.
        let body: Value = serde_json::from_slice(&unb64(&self.body_b64)?).ok()?;
        body.get("cmd_id")?.as_str().map(str::to_string)
    }
}

impl Session {
    fn reaches(&self, node_id: &str) -> bool {
        self.nodes == "*" || self.nodes.as_array().is_some_and(|a| a.iter().any(|n| n == node_id))
    }
}

fn parse(body: &[u8], auth: Auth) -> Result<CommandV2, Refusal> {
    // Check 1: the body parses as v2, names a known action whose catalog kind it declares, and carries exactly one form of arguments.
    let cmd: CommandV2 = serde_json::from_slice(body).map_err(|_| Refusal::Args)?;
    if cmd.schema != COMMAND_V2_SCHEMA || cmd.auth != auth || cmd.args.is_some() == cmd.args_sealed.is_some() {
        return Err(Refusal::Args);
    }
    let kind = Action::kind_of(&cmd.action).ok_or(Refusal::ActionUnknown)?;
    let ids = match auth {
        Auth::Passkey => cmd.batch_id.is_some() && cmd.key_id.is_some() && cmd.session_id.is_none(),
        Auth::Session => cmd.session_id.is_some() && cmd.key_id.is_none() && cmd.batch_id.is_none() && cmd.rollout_id.is_none(),
    };
    if kind != cmd.kind || !ids {
        return Err(Refusal::Args);
    }
    Ok(cmd)
}

fn gates(cmd: &CommandV2, signer: &TrustEntry, x: &Expect) -> Result<(), Refusal> {
    // Checks 5, 7 and the reply key of 8, after the signature: time, policy and cap.
    let window = cmd.expires_ms.saturating_sub(cmd.issued_ms);
    let early = cmd.issued_ms > x.now_ms.saturating_add(CLOCK_SKEW_MS);
    if early || x.now_ms >= cmd.expires_ms || window == 0 || window > Action::max_window_ms(&cmd.action) {
        return Err(Refusal::Expired);
    }
    if !x.policy.allows(cmd.kind) {
        return Err(Refusal::Policy);
    }
    if cmd.kind > signer.cap {
        return Err(Refusal::KeyCap);
    }
    seal::public_key(&cmd.reply_pub).ok_or(Refusal::Seal)?;
    Ok(())
}

fn finish(cmd: CommandV2, body: &[u8], signer: &TrustEntry, x: &Expect, seal_key: Option<&SealKey>) -> Result<Verified, Refusal> {
    // The rest of 8 and 9 on the node: sealed arguments open with its seal key, then the arguments match the action.
    gates(&cmd, signer, x)?;
    let args = match (&cmd.args, &cmd.args_sealed, seal_key) {
        (Some(a), None, _) => a.clone(),
        (None, Some(s), Some(k)) => seal::open_args(k, &cmd.cmd_id, &cmd.node_id, s).ok_or(Refusal::Seal)?,
        _ => return Err(Refusal::Seal),
    };
    let action = Action::parse(&cmd.action, &args).ok_or(Refusal::Args)?;
    let command = crate::Command {
        schema: cmd.schema.clone(),
        cmd_id: cmd.cmd_id.clone(),
        batch_id: cmd.batch_id.clone().unwrap_or_default(),
        org_id: cmd.org_id.clone(),
        node_id: cmd.node_id.clone(),
        action: cmd.action.clone(),
        args,
        issued_by: cmd.issued_by.clone(),
        key_id: signer.key_id.clone(),
        issued_ms: cmd.issued_ms,
        expires_ms: cmd.expires_ms,
        rollout_id: cmd.rollout_id.clone(),
    };
    Ok(Verified { command, action, signer: signer.clone(), body_sha256: hex(&sha256(body)), reply_pub: Some(cmd.reply_pub), auth: cmd.auth, session_id: cmd.session_id })
}

pub(crate) fn verify_passkey(signed: &SignedCommand, x: &Expect, seal_key: Option<&SealKey>) -> Result<Verified, Refusal> {
    // A v2 write: the batch checks of v1 over a v2 body. `seal_key` opens sealed arguments; without it they are refused.
    let (cmd, body, signer) = signed_passkey(signed, x)?;
    finish(cmd, &body, signer, x, seal_key)
}

fn signed_passkey<'a>(signed: &SignedCommand, x: &Expect<'a>) -> Result<(CommandV2, Vec<u8>, &'a TrustEntry), Refusal> {
    // Checks 1 to 3 of a v2 write: the body, its node, the batch and the passkey's assertion over it; the passkey is pinned for the person in `issued_by`.
    let body = unb64(&signed.body_b64).ok_or(Refusal::Args)?;
    let cmd = parse(&body, Auth::Passkey)?;
    if cmd.node_id != x.node_id || cmd.org_id != x.org_id {
        return Err(Refusal::WrongNode);
    }
    let manifest = unb64(&signed.manifest_b64).ok_or(Refusal::Sig)?;
    let batch: Batch = serde_json::from_slice(&manifest).map_err(|_| Refusal::Sig)?;
    let key_id = cmd.key_id.as_deref().unwrap_or_default();
    let listed = batch.schema == BATCH_SCHEMA
        && Some(&batch.batch_id) == cmd.batch_id.as_ref()
        && batch.org_id == cmd.org_id
        && batch.issued_by == cmd.issued_by
        && batch.key_id == key_id
        && batch.issued_ms == cmd.issued_ms
        && batch.expires_ms == cmd.expires_ms
        && batch.commands.contains(&hex(&sha256(&body)))
        && signed.assertion.key_id == key_id;
    if !listed {
        return Err(Refusal::Sig);
    }
    let signer = x.trust.iter().find(|t| t.key_id == key_id).ok_or(Refusal::KeyUnknown)?;
    if !webauthn::verify(&signed.assertion, signer.kind, &signer.public_key, &sha256(&manifest), x.rp_id, x.origin) || signer.user_id != cmd.issued_by {
        return Err(Refusal::Sig);
    }
    Ok((cmd, body, signer))
}

pub fn verify_session(s: &SessionCommand, x: &Expect, seal_key: Option<&SealKey>) -> Result<Verified, Refusal> {
    // A v2 read: the delegation verifies with a pinned passkey, covers this person, workspace and node, is current and caps at `read`; the session key signed the body; a session signs only `read`, or `data` when the passkey's own cap reaches `data`.
    let (cmd, body, signer) = signed_session(s, x)?;
    finish(cmd, &body, signer, x, seal_key)
}

fn signed_session<'a>(s: &SessionCommand, x: &Expect<'a>) -> Result<(CommandV2, Vec<u8>, &'a TrustEntry), Refusal> {
    // Checks 1 to 4 of a v2 read: the body, its node, the delegation chain and the session key's signature, and what a session may sign; the passkey is pinned for the person the delegation names. The signature is ECDSA P-256 with SHA-256 over the body bytes, IEEE P1363 (r || s), as WebCrypto returns it.
    let body = unb64(&s.body_b64).ok_or(Refusal::Args)?;
    let cmd = parse(&body, Auth::Session)?;
    if cmd.node_id != x.node_id || cmd.org_id != x.org_id {
        return Err(Refusal::WrongNode);
    }
    let delegation = unb64(&s.delegation_b64).ok_or(Refusal::Sig)?;
    let d: Session = serde_json::from_slice(&delegation).map_err(|_| Refusal::Sig)?;
    let names = d.schema == SESSION_SCHEMA
        && Some(&d.session_id) == cmd.session_id.as_ref()
        && d.org_id == cmd.org_id
        && d.user_id == cmd.issued_by
        && d.key_id == s.delegation_assertion.key_id
        && d.cap == Kind::Read
        && d.reaches(&cmd.node_id);
    let current = d.issued_ms <= x.now_ms.saturating_add(CLOCK_SKEW_MS) && x.now_ms < d.expires_ms && d.expires_ms - d.issued_ms <= SESSION_MAX_MS;
    if !(names && current) {
        return Err(Refusal::Sig);
    }
    let signer = x.trust.iter().find(|t| t.key_id == d.key_id).ok_or(Refusal::KeyUnknown)?;
    if !webauthn::verify(&s.delegation_assertion, signer.kind, &signer.public_key, &sha256(&delegation), x.rp_id, x.origin) || signer.user_id != d.user_id {
        return Err(Refusal::Sig);
    }
    let session_pub = unb64(&d.session_pub).ok_or(Refusal::Sig)?;
    let sig = unb64(&s.sig_b64).ok_or(Refusal::Sig)?;
    ring::signature::UnparsedPublicKey::new(&ring::signature::ECDSA_P256_SHA256_FIXED, session_pub).verify(&body, &sig).map_err(|_| Refusal::Sig)?;
    let session_may = cmd.kind == Kind::Read || (cmd.kind == Kind::Data && signer.cap >= Kind::Data);
    if !session_may {
        return Err(Refusal::KeyCap);
    }
    Ok((cmd, body, signer))
}

pub fn relay_passkey(signed: &SignedCommand, x: &Expect) -> Result<CommandV2, Refusal> {
    // What a relay can check without the node's seal key: everything a node checks except opening sealed arguments (plain ones must parse). The platform runs this before relaying, so a bad signature never reaches a node; the node then checks all of it again.
    let (cmd, _, signer) = signed_passkey(signed, x)?;
    relayable(cmd, signer, x)
}

pub fn relay_session(s: &SessionCommand, x: &Expect) -> Result<CommandV2, Refusal> {
    let (cmd, _, signer) = signed_session(s, x)?;
    relayable(cmd, signer, x)
}

fn relayable(cmd: CommandV2, signer: &TrustEntry, x: &Expect) -> Result<CommandV2, Refusal> {
    gates(&cmd, signer, x)?;
    if let Some(args) = &cmd.args {
        Action::parse(&cmd.action, args).ok_or(Refusal::Args)?;
    }
    Ok(cmd)
}

pub fn prepare_v2(commands: &[CommandV2]) -> Option<crate::Prepared> {
    // The batch one passkey tap signs for v2 bodies (the v1 batch format; the console builds the bodies, this is the reference).
    let first = commands.first()?;
    let shared = |c: &CommandV2| {
        c.batch_id.is_some()
            && c.batch_id == first.batch_id
            && c.org_id == first.org_id
            && c.issued_by == first.issued_by
            && c.key_id.is_some()
            && c.key_id == first.key_id
            && c.issued_ms == first.issued_ms
            && c.expires_ms == first.expires_ms
    };
    if !commands.iter().all(shared) {
        return None;
    }
    let bodies: Vec<Vec<u8>> = commands.iter().map(serde_json::to_vec).collect::<Result<_, _>>().ok()?;
    let batch = Batch {
        schema: BATCH_SCHEMA.into(),
        batch_id: first.batch_id.clone()?,
        org_id: first.org_id.clone(),
        issued_by: first.issued_by.clone(),
        key_id: first.key_id.clone()?,
        issued_ms: first.issued_ms,
        expires_ms: first.expires_ms,
        commands: bodies.iter().map(|b| hex(&sha256(b))).collect(),
    };
    let manifest = serde_json::to_vec(&batch).ok()?;
    Some(crate::Prepared { manifest_b64: b64(&manifest), challenge: sha256(&manifest), bodies_b64: bodies.iter().map(|b| b64(b)).collect() })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::command::{verify_sealed, Policy};
    use crate::testkit::{Passkey, SessionKey};
    use crate::{CONSOLE_ORIGIN, RP_ID};
    use serde_json::json;

    const NOW: u64 = 1_800_000_000_000;
    const ALL: Policy = Policy { read: true, change: true, network: true, keys: true, data: true, update: true, destructive: true, trust: true };

    fn reply() -> String {
        SealKey::generate().public_b64()
    }

    fn write(action: &str, args: Value) -> CommandV2 {
        CommandV2 {
            schema: COMMAND_V2_SCHEMA.into(),
            cmd_id: "c1".into(),
            batch_id: Some("b1".into()),
            org_id: "org1".into(),
            node_id: "n1".into(),
            action: action.into(),
            kind: Action::kind_of(action).unwrap_or(Kind::Change),
            auth: Auth::Passkey,
            args: Some(args),
            args_sealed: None,
            reply_pub: reply(),
            issued_by: "user1".into(),
            key_id: Some("k1".into()),
            session_id: None,
            issued_ms: NOW,
            expires_ms: NOW + 60_000,
            rollout_id: None,
        }
    }

    fn read(action: &str, args: Value) -> CommandV2 {
        CommandV2 { auth: Auth::Session, batch_id: None, key_id: None, session_id: Some("s1".into()), ..write(action, args) }
    }

    fn session(sk: &SessionKey) -> Session {
        Session {
            schema: SESSION_SCHEMA.into(),
            session_id: "s1".into(),
            org_id: "org1".into(),
            user_id: "user1".into(),
            key_id: "k1".into(),
            session_pub: sk.public_b64(),
            cap: Kind::Read,
            nodes: json!(["n1"]),
            issued_ms: NOW,
            expires_ms: NOW + 3_600_000,
        }
    }

    fn expect<'a>(trust: &'a [TrustEntry], policy: Policy) -> Expect<'a> {
        Expect { org_id: "org1", node_id: "n1", rp_id: RP_ID, origin: CONSOLE_ORIGIN, now_ms: NOW, policy, trust }
    }

    #[test]
    fn a_v2_write_verifies_with_its_reply_key_and_every_broken_rule_is_refused() {
        let pk = Passkey::new("k1");
        let trust = [pk.trust("user1", Kind::Trust)];
        let load = || write("model.load", json!({"model_id": "qwen"}));
        let v = verify_sealed(&pk.sign_v2(&[load()])[0], &expect(&trust, ALL), None).unwrap();
        assert_eq!((v.auth, v.command.cmd_id.as_str(), v.reply_pub.is_some()), (Auth::Passkey, "c1", true));

        let cases: Vec<(&str, CommandV2, Refusal)> = vec![
            ("kind not the action's", CommandV2 { kind: Kind::Read, ..load() }, Refusal::Args),
            ("unknown action", write("shell.run", json!({})), Refusal::ActionUnknown),
            ("session auth on a batch", CommandV2 { auth: Auth::Session, ..load() }, Refusal::Args),
            ("no arguments at all", CommandV2 { args: None, ..load() }, Refusal::Args),
            ("bad reply key", CommandV2 { reply_pub: b64(&[0u8; 32]), ..load() }, Refusal::Seal),
            ("another node", CommandV2 { node_id: "n2".into(), ..load() }, Refusal::WrongNode),
            ("expired", CommandV2 { issued_ms: NOW - 120_000, expires_ms: NOW - 60_000, ..load() }, Refusal::Expired),
            ("bad arguments", write("model.load", json!({})), Refusal::Args),
        ];
        for (why, cmd, want) in cases {
            assert_eq!(verify_sealed(&pk.sign_v2(&[cmd])[0], &expect(&trust, ALL), None).map(|_| ()), Err(want), "{why}");
        }
        assert_eq!(verify_sealed(&pk.sign_v2(&[load()])[0], &expect(&trust, Policy { change: false, ..ALL }), None).map(|_| ()), Err(Refusal::Policy));
        let other_person = [pk.trust("user2", Kind::Trust)];
        assert_eq!(verify_sealed(&pk.sign_v2(&[load()])[0], &expect(&other_person, ALL), None).map(|_| ()), Err(Refusal::Sig), "issued_by names another person than the key's");
        assert_eq!(relay_passkey(&pk.sign_v2(&[load()])[0], &expect(&other_person, ALL)).map(|_| ()), Err(Refusal::Sig));
        let low = [pk.trust("user1", Kind::Read)];
        assert_eq!(verify_sealed(&pk.sign_v2(&[load()])[0], &expect(&low, ALL), None).map(|_| ()), Err(Refusal::KeyCap));

        let mut swapped = pk.sign_v2(&[load()]).remove(0);
        let mut body: CommandV2 = serde_json::from_slice(&unb64(&swapped.body_b64).unwrap()).unwrap();
        body.reply_pub = reply();
        swapped.body_b64 = b64(&serde_json::to_vec(&body).unwrap());
        assert_eq!(crate::verify(&swapped, &expect(&trust, ALL)).map(|_| ()), Err(Refusal::Sig), "a relay cannot swap in its own reply key");
    }

    #[test]
    fn a_browser_key_signs_writes_and_delegates_sessions_but_only_as_its_own_kind() {
        let (bk, sk) = (Passkey::browser("k1"), SessionKey::new());
        let trust = [bk.trust("user1", Kind::Trust)];
        let signed = bk.sign_v2(&[write("model.load", json!({"model_id": "qwen"}))]).remove(0);
        assert!(verify_sealed(&signed, &expect(&trust, ALL), None).is_ok());
        let delegation = bk.delegate(&session(&sk));
        assert!(verify_session(&sk.sign(&read("status.read", json!({})), &delegation), &expect(&trust, ALL), None).is_ok());
        let as_passkey = [TrustEntry { kind: crate::KeyKind::Passkey, ..trust[0].clone() }];
        assert_eq!(verify_sealed(&signed, &expect(&as_passkey, ALL), None).map(|_| ()), Err(Refusal::Sig), "pinned as a passkey");
        let pk = Passkey::new("k1");
        let as_browser = [TrustEntry { kind: crate::KeyKind::Browser, ..pk.trust("user1", Kind::Trust) }];
        let webauthn = pk.sign_v2(&[write("model.load", json!({"model_id": "qwen"}))]).remove(0);
        assert_eq!(verify_sealed(&webauthn, &expect(&as_browser, ALL), None).map(|_| ()), Err(Refusal::Sig), "a passkey assertion for a key pinned as a browser key");
    }

    #[test]
    fn sealed_arguments_open_only_on_the_node_they_were_sealed_for() {
        let (pk, node) = (Passkey::new("k1"), SealKey::generate());
        let trust = [pk.trust("user1", Kind::Trust)];
        let args = json!({"model_id": "qwen"});
        let sealed = |node_id: &str| CommandV2 { args: None, args_sealed: seal::seal_args(&node.public_b64(), "c1", node_id, &args), ..write("model.install", json!({})) };
        let signed = pk.sign_v2(&[sealed("n1")]).remove(0);
        assert_eq!(verify_sealed(&signed, &expect(&trust, ALL), Some(&node)).unwrap().command.args, args);
        assert_eq!(crate::verify(&signed, &expect(&trust, ALL)).map(|_| ()), Err(Refusal::Seal), "a node without its seal key cannot open them");
        let relayed = relay_passkey(&signed, &expect(&trust, ALL)).expect("a relay checks the signature without opening the arguments");
        assert!(relayed.args.is_none() && relayed.args_sealed.is_some());
        let elsewhere = pk.sign_v2(&[sealed("n2")]).remove(0);
        assert_eq!(verify_sealed(&elsewhere, &expect(&trust, ALL), Some(&node)).map(|_| ()), Err(Refusal::Seal), "sealed for another node");
    }

    #[test]
    fn a_session_signs_reads_only_within_its_delegation() {
        let (pk, sk) = (Passkey::new("k1"), SessionKey::new());
        let admin = [pk.trust("user1", Kind::Update)];
        let operator = [pk.trust("user1", Kind::Change)];
        let status = || read("status.read", json!({}));
        let logs = || read("logs.read", json!({"target": "qwen", "lines": 10}));
        let delegation = pk.delegate(&session(&sk));
        let ok = verify_session(&sk.sign(&status(), &delegation), &expect(&admin, ALL), None).unwrap();
        assert_eq!((ok.auth, ok.session_id.as_deref(), ok.command.key_id.as_str()), (Auth::Session, Some("s1"), "k1"));
        assert!(verify_session(&sk.sign(&logs(), &delegation), &expect(&admin, ALL), None).is_ok(), "data with a passkey capped at update");

        let check = |cmd: CommandV2, d: &(String, Assertion), trust: &[TrustEntry], key: &SessionKey| verify_session(&key.sign(&cmd, d), &expect(trust, ALL), None).map(|_| ());
        assert_eq!(check(logs(), &delegation, &operator, &sk), Err(Refusal::KeyCap), "data needs the passkey's cap at data");
        assert_eq!(check(read("model.load", json!({"model_id": "q"})), &delegation, &admin, &sk), Err(Refusal::KeyCap), "a session never signs a write");
        assert_eq!(check(status(), &delegation, &admin, &SessionKey::new()), Err(Refusal::Sig), "another browser key");
        assert_eq!(check(status(), &delegation, &[Passkey::new("k1").trust("user1", Kind::Trust)], &sk), Err(Refusal::Sig), "a delegation from another passkey under the same id");
        assert_eq!(check(status(), &delegation, &[], &sk), Err(Refusal::KeyUnknown), "an unpinned passkey");
        assert_eq!(check(status(), &delegation, &[pk.trust("user2", Kind::Update)], &sk), Err(Refusal::Sig), "the passkey is pinned for another person");
        for (why, d) in [
            ("expired", Session { issued_ms: NOW - 7_200_000, expires_ms: NOW - 1, ..session(&sk) }),
            ("longer than 12 h", Session { expires_ms: NOW + SESSION_MAX_MS + 1, ..session(&sk) }),
            ("another node", Session { nodes: json!(["n2"]), ..session(&sk) }),
            ("cap change", Session { cap: Kind::Change, ..session(&sk) }),
            ("another person", Session { user_id: "user2".into(), ..session(&sk) }),
            ("another session", Session { session_id: "s2".into(), ..session(&sk) }),
        ] {
            assert_eq!(check(status(), &pk.delegate(&d), &admin, &sk), Err(Refusal::Sig), "{why}");
        }
        assert!(check(status(), &pk.delegate(&Session { nodes: json!("*"), ..session(&sk) }), &admin, &sk).is_ok(), "every node");
        assert_eq!(verify_session(&sk.sign(&status(), &delegation), &expect(&admin, Policy { read: false, ..ALL }), None).map(|_| ()), Err(Refusal::Policy));
        assert!(relay_session(&sk.sign(&status(), &delegation), &expect(&admin, ALL)).is_ok());
        assert_eq!(relay_session(&SessionKey::new().sign(&status(), &delegation), &expect(&admin, ALL)).map(|_| ()), Err(Refusal::Sig), "the relay refuses what the node would");
    }
}
