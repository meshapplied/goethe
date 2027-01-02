// Signed console commands on the node: verify against remote.json and the link, refuse replays, run the action through the code the CLI and goethed use, and keep each outcome.

use super::remote;
use crate::errcode::{self, Code};
use crate::supervisor::LoadParams;
use goethe_proto::{verify_sealed, verify_session, Action, CommandEvent, Expect, Kind, Purpose, Refusal, Sealer, SessionCommand, SignedCommand, TrustEntry, Verified, CONSOLE_ORIGIN, RP_ID};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

const SEEN_FILE: &str = "remote_cmds.json";
const KEEP_OUTCOMES: usize = 256;
const MAX_READS: usize = 4;
const KEEP_RESULT_BYTES: usize = 64 * 1024;

static SEEN_LOCK: Mutex<()> = Mutex::new(());
static RUNNING: Mutex<Vec<Running>> = Mutex::new(Vec::new());

struct Running {
    home: PathBuf,
    lane: Lane,
    cmd_id: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lane {
    Read,
    Write(Kind),
    Install,
    Free,
}

fn lane(a: &Action) -> Lane {
    // Reads share up to four slots; a long install has its own slot so loads and its cancel still run; a cancel only signals, so it takes none.
    match a {
        Action::ModelInstall(_) => Lane::Install,
        Action::ModelInstallCancel(_) => Lane::Free,
        a if is_read(a.kind()) => Lane::Read,
        a => Lane::Write(a.kind()),
    }
}

pub struct Engines {
    pub load: fn(LoadParams) -> Result<Value, String>,
    pub unload: fn(&str) -> Result<(), String>,
    pub cli: super::remote_cli::Runner,
}

const SUPERVISOR: Engines = Engines { load: supervisor_load, unload: supervisor_unload, cli: super::remote_cli::run };

const ACTIONS: [&str; 22] = [
    "status.read",
    "models.catalog",
    "doctor.read",
    "logs.read",
    "model.install",
    "model.install.cancel",
    "model.remove",
    "model.load",
    "model.unload",
    "gpu.allow",
    "gpu.deny",
    "api.key.create",
    "api.key.rotate",
    "api.key.revoke",
    "api.expose",
    "api.allow",
    "api.share",
    "api.share.stop",
    "goethe.update",
    "goethe.update.rollback",
    "trust.add",
    "trust.remove",
];

pub fn actions() -> &'static [&'static str] {
    // The catalog actions this goethe runs remotely, as the snapshot reports them (remote.actions).
    &ACTIONS
}

fn supervisor_load(params: LoadParams) -> Result<Value, String> {
    // What goethed's load RPC runs, after the limits check the CLI makes first; nothing waits here, the console sees the instance come up in the state.
    crate::config::validate_limits(&crate::paths::goethe_home(), &params.model_id, params.ctx, params.max_conc)?;
    crate::supervisor::handle_load(params).map(|(v, _)| v).map_err(|(_, msg, _)| msg)
}

fn supervisor_unload(instance_id: &str) -> Result<(), String> {
    // Only this instance; the model's other instances keep serving.
    crate::supervisor::handle_unload_instance(instance_id, false).map(|_| ()).map_err(|(_, msg)| msg)
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct Seen {
    cmd_id: String,
    body_sha256: String,
    expires_ms: u64,
    seen_ms: u64,
    events: Vec<CommandEvent>,
}

struct Failure {
    code: Code,
    message: String,
}

fn fail(code: Code, message: impl Into<String>) -> Failure {
    Failure { code, message: message.into() }
}

struct Claim {
    home: PathBuf,
    cmd_id: String,
}

impl Drop for Claim {
    fn drop(&mut self) {
        RUNNING.lock().unwrap_or_else(|e| e.into_inner()).retain(|r| !(r.home == self.home && r.cmd_id == self.cmd_id));
    }
}

fn is_read(kind: Kind) -> bool {
    matches!(kind, Kind::Read | Kind::Data)
}

fn claim(home: &Path, lane: Lane, cmd_id: &str) -> Option<Claim> {
    // Per home, one write of a kind at a time, one install, up to four reads and any number of cancels; None while that is taken.
    let mut running = RUNNING.lock().unwrap_or_else(|e| e.into_inner());
    let full = match lane {
        Lane::Read => running.iter().filter(|r| r.home == home && r.lane == Lane::Read).count() >= MAX_READS,
        Lane::Free => false,
        other => running.iter().any(|r| r.home == home && r.lane == other),
    };
    if full {
        return None;
    }
    running.push(Running { home: home.to_path_buf(), lane, cmd_id: cmd_id.to_string() });
    Some(Claim { home: home.to_path_buf(), cmd_id: cmd_id.to_string() })
}

fn is_running(home: &Path, cmd_id: &str) -> bool {
    RUNNING.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|r| r.home == home && r.cmd_id == cmd_id)
}

pub fn handle(home: &Path, signed: &SignedCommand, emit: &mut dyn FnMut(CommandEvent)) {
    // Blocking: verify, check replay, run, and emit accepted or refused, progress, then done.
    handle_with(home, signed.cmd_id().unwrap_or_default(), is_v2(&signed.body_b64), checked_signed(home, signed, crate::sys::unix_ms()), &SUPERVISOR, crate::sys::unix_ms(), emit)
}

pub fn handle_session(home: &Path, session: &SessionCommand, emit: &mut dyn FnMut(CommandEvent)) {
    // Blocking: the same flow as `handle`, for a session-signed read or data command.
    handle_with(home, session.cmd_id().unwrap_or_default(), true, checked_session(home, session, crate::sys::unix_ms()), &SUPERVISOR, crate::sys::unix_ms(), emit)
}

fn handle_with(home: &Path, cmd_id: String, v2: bool, checked: Result<Verified, (Refusal, String)>, engines: &Engines, now_ms: u64, emit: &mut dyn FnMut(CommandEvent)) {
    // The replay check, the claim and the stored accepted event happen under one lock, so two copies of a command never both run.
    let v = match checked {
        Ok(v) => v,
        Err((r, msg)) => return refuse(home, &cmd_id, r, &msg, v2, emit),
    };
    let lane = lane(&v.action);
    let accepted = CommandEvent::Accepted { cmd_id: cmd_id.clone() };
    let claimed = {
        let _guard = SEEN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut seen = match load_seen(home) {
            Ok(s) => s,
            Err(e) => return refuse(home, &cmd_id, Refusal::Busy, &e, v2, emit),
        };
        match seen.iter_mut().find(|s| s.cmd_id == cmd_id) {
            Some(s) if s.body_sha256 != v.body_sha256 => Err(Refusal::Replay),
            Some(s) if finished(&s.events) => Ok(Err(s.events.clone())),
            Some(_) if is_running(home, &cmd_id) => Err(Refusal::Busy),
            Some(s) => {
                let message = (!v2).then(|| "goethed stopped before the command finished".to_string());
                s.events.push(CommandEvent::Done { cmd_id: cmd_id.clone(), ok: false, result: None, code: Some(Code::RemoteInterrupted.label().into()), message, sealed: None });
                let events = s.events.clone();
                let _ = save_seen(home, &seen);
                Ok(Err(events))
            }
            None => match claim(home, lane, &cmd_id) {
                None => Err(Refusal::Busy),
                Some(c) => {
                    keep(&mut seen, Seen { cmd_id: cmd_id.clone(), body_sha256: v.body_sha256.clone(), expires_ms: v.command.expires_ms, seen_ms: now_ms, events: vec![accepted.clone()] }, now_ms);
                    match save_seen(home, &seen) {
                        Ok(()) => Ok(Ok(c)),
                        Err(e) => return refuse(home, &cmd_id, Refusal::Busy, &e, v2, emit),
                    }
                }
            },
        }
    };
    let _claim = match claimed {
        Err(r) => return refuse(home, &cmd_id, r, "", v2, emit),
        Ok(Err(events)) => return events.into_iter().for_each(&mut *emit),
        Ok(Ok(c)) => c,
    };
    emit(accepted.clone());
    let progress = CommandEvent::Progress { cmd_id: cmd_id.clone(), phase: v.action.name().into(), pct: None, message: None, sealed: None };
    emit(progress.clone());
    let done = match crate::key_lifecycle::with_actor(format!("user:{}", v.signer.user_id), || run(home, &v, engines, now_ms, &cmd_id, emit)) {
        Ok(result) => {
            crate::client::link::state_changed();
            sealed_done(&v, &cmd_id, true, result, None, None)
        }
        Err(f) => {
            errcode::record_at(home, f.code, if v2 { v.action.name() } else { &f.message });
            sealed_done(&v, &cmd_id, false, None, Some(f.code.label().into()), Some(f.message))
        }
    };
    let done = match within(&done, goethe_proto::RESULT_MAX_BYTES) {
        Some(d) => d,
        None => {
            errcode::record_at(home, Code::RemoteResultDropped, v.action.name());
            code_only(&done)
        }
    };
    let kept = within(&done, KEEP_RESULT_BYTES).unwrap_or_else(|| code_only(&done));
    let events = vec![accepted, progress, kept];
    if let Err(e) = remember(home, Seen { cmd_id, body_sha256: v.body_sha256, expires_ms: v.command.expires_ms, seen_ms: now_ms, events }, now_ms) {
        errcode::record_at(home, Code::RemoteStorage, &e);
    }
    emit(done);
    super::remote_actions::after_done(home, &v.command.cmd_id);
}

fn is_v2(body_b64: &str) -> bool {
    // Whether a passkey-signed body is command v2 by its schema, as `verify_sealed` tells them apart, read before it verifies so a refusal knows to carry its code only.
    use base64::engine::general_purpose::URL_SAFE_NO_PAD;
    use base64::Engine;
    let body = URL_SAFE_NO_PAD.decode(body_b64).ok().and_then(|b| serde_json::from_slice::<Value>(&b).ok());
    body.is_some_and(|v| v.get("schema").and_then(Value::as_str) == Some(goethe_proto::COMMAND_V2_SCHEMA))
}

fn within(done: &CommandEvent, max: usize) -> Option<CommandEvent> {
    // The event when its wire form fits in `max` bytes.
    (serde_json::to_vec(done).map_or(usize::MAX, |b| b.len()) <= max).then(|| done.clone())
}

fn code_only(done: &CommandEvent) -> CommandEvent {
    // A done without its result or message: its own code, or REMOTE_RESULT_DROPPED when it had none.
    match done {
        CommandEvent::Done { cmd_id, ok, code, .. } => {
            let code = code.clone().unwrap_or_else(|| goethe_proto::RESULT_DROPPED.into());
            CommandEvent::Done { cmd_id: cmd_id.clone(), ok: *ok, result: None, code: Some(code), message: None, sealed: None }
        }
        other => other.clone(),
    }
}

fn seal_to(reply_pub: &str, cmd_id: &str, node_id: &str, payload: &Value) -> Option<goethe_proto::Sealed> {
    Sealer::new(reply_pub, Purpose::Result, cmd_id, node_id)?.seal(&serde_json::to_vec(payload).ok()?, true)
}

fn sealed_done(v: &Verified, cmd_id: &str, ok: bool, result: Option<Value>, code: Option<String>, message: Option<String>) -> CommandEvent {
    match &v.reply_pub {
        Some(reply) => {
            let sealed = seal_to(reply, cmd_id, &v.command.node_id, &json!({ "result": result, "message": message }));
            CommandEvent::Done { cmd_id: cmd_id.to_string(), ok, result: None, code, message: None, sealed }
        }
        None => CommandEvent::Done { cmd_id: cmd_id.to_string(), ok, result, code, message, sealed: None },
    }
}

fn finished(events: &[CommandEvent]) -> bool {
    events.iter().any(|e| matches!(e, CommandEvent::Done { .. }))
}

fn check_setup(home: &Path) -> Result<(crate::client::link::Credentials, goethe_proto::SealKey, goethe_proto::Remote), (Refusal, String)> {
    // Every stateless check against this node's link, remote.json and seal key; a node that is not linked has no workspace, so every command is for another node.
    let creds = crate::client::link::load_credentials(home).ok().flatten().ok_or((Refusal::WrongNode, "this node is not linked".to_string()))?;
    let seal = crate::client::seal_key::load_or_create(home).map_err(|e| (Refusal::Seal, e))?.0;
    let r = remote::status(home);
    Ok((creds, seal, r))
}

fn checked_signed(home: &Path, signed: &SignedCommand, now_ms: u64) -> Result<Verified, (Refusal, String)> {
    let (creds, seal, r) = check_setup(home)?;
    let x = Expect { org_id: &creds.workspace.id, node_id: &creds.node_id, rp_id: RP_ID, origin: CONSOLE_ORIGIN, now_ms, policy: r.policy, trust: &r.trust };
    finish_checked(verify_sealed(signed, &x, Some(&seal)).map_err(|r| (r, String::new()))?)
}

fn checked_session(home: &Path, session: &SessionCommand, now_ms: u64) -> Result<Verified, (Refusal, String)> {
    // The same checks as `checked_signed`, for a session-delegated read or data command.
    let (creds, seal, r) = check_setup(home)?;
    let x = Expect { org_id: &creds.workspace.id, node_id: &creds.node_id, rp_id: RP_ID, origin: CONSOLE_ORIGIN, now_ms, policy: r.policy, trust: &r.trust };
    finish_checked(verify_session(session, &x, Some(&seal)).map_err(|r| (r, String::new()))?)
}

fn finish_checked(v: Verified) -> Result<Verified, (Refusal, String)> {
    if !supported(&v.action) {
        return Err((Refusal::ActionUnknown, format!("{} is not run remotely by this goethe yet", v.action.name())));
    }
    Ok(v)
}

fn supported(a: &Action) -> bool {
    ACTIONS.contains(&a.name())
}

fn not_admin(home: &Path, key_id: &str, why: &str) -> Result<(), Failure> {
    // Admin keys are managed only at the machine: the console never rotates or revokes one.
    let admin: Option<bool> = db(home)?.query_row("SELECT is_admin FROM api_keys WHERE key_id = ?1", [key_id], |r| r.get(0)).ok();
    match admin {
        None => Err(fail(Code::RemoteArgs, format!("key {key_id} not found"))),
        Some(true) => Err(fail(Code::RemoteArgs, format!("an admin key {why}"))),
        Some(false) => Ok(()),
    }
}

fn refuse(home: &Path, cmd_id: &str, r: Refusal, detail: &str, v2: bool, emit: &mut dyn FnMut(CommandEvent)) {
    // Every refusal is logged under its code too, so it reaches the console like any other error; a v2 refusal carries the code only, on the wire and in the log.
    let message = if detail.is_empty() || v2 { refusal_text(r).to_string() } else { detail.to_string() };
    errcode::record_at(home, refusal_code(r), &message);
    let wire_message = if v2 { String::new() } else { message };
    emit(CommandEvent::Refused { cmd_id: cmd_id.to_string(), code: r, message: wire_message });
}

fn refusal_code(r: Refusal) -> Code {
    match r {
        Refusal::ActionUnknown => Code::RemoteActionUnknown,
        Refusal::Args => Code::RemoteArgs,
        Refusal::WrongNode => Code::RemoteWrongNode,
        Refusal::Sig => Code::RemoteSig,
        Refusal::KeyUnknown => Code::RemoteKeyUnknown,
        Refusal::KeyCap => Code::RemoteKeyCap,
        Refusal::Policy => Code::RemotePolicy,
        Refusal::Expired => Code::RemoteExpired,
        Refusal::Replay => Code::RemoteReplay,
        Refusal::Busy => Code::RemoteBusy,
        Refusal::Seal => Code::RemoteSeal,
    }
}

fn refusal_text(r: Refusal) -> &'static str {
    match r {
        Refusal::ActionUnknown => "action not in this node's catalog",
        Refusal::Args => "malformed command or bad arguments",
        Refusal::WrongNode => "command is for another node or workspace",
        Refusal::Sig => "signature or batch does not verify",
        Refusal::KeyUnknown => "passkey not pinned on this node",
        Refusal::KeyCap => "passkey not allowed this kind of change",
        Refusal::Policy => "Remote commands are off on this node (goethe remote on turns them on).",
        Refusal::Expired => "command expired or validity window too long",
        Refusal::Replay => "command id reused for a different command",
        Refusal::Busy => "a command of the same kind is already running",
        Refusal::Seal => "reply key invalid or sealed arguments do not open for this node",
    }
}

fn seen_path(home: &Path) -> PathBuf {
    home.join(SEEN_FILE)
}

fn load_seen(home: &Path) -> Result<Vec<Seen>, String> {
    // The commands this node has seen; a missing file is none, an unreadable or damaged one refuses every command, since forgetting would let a replay through.
    let p = seen_path(home);
    match std::fs::read_to_string(&p) {
        Ok(t) => serde_json::from_str(&t).map_err(|_| format!("{} is damaged; remove it once every command sent in the last two hours has expired", p.display())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(e) => Err(format!("cannot read {}: {e}", p.display())),
    }
}

fn save_seen(home: &Path, seen: &[Seen]) -> Result<(), String> {
    let data = serde_json::to_vec(seen).map_err(|e| e.to_string())?;
    crate::paths::write_private(&seen_path(home), &data).map_err(|e| format!("cannot write {}: {e}", seen_path(home).display()))
}

fn keep(seen: &mut Vec<Seen>, entry: Seen, now_ms: u64) {
    // Store or replace one outcome; an id is kept until its command expires, and the newest 256 outcomes are kept whatever their age.
    seen.retain(|s| s.cmd_id != entry.cmd_id);
    seen.push(entry);
    seen.sort_by_key(|s| std::cmp::Reverse(s.seen_ms));
    let mut i = 0;
    seen.retain(|s| {
        i += 1;
        i <= KEEP_OUTCOMES || s.expires_ms > now_ms
    });
}

fn remember(home: &Path, entry: Seen, now_ms: u64) -> Result<(), String> {
    let _guard = SEEN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut seen = load_seen(home)?;
    keep(&mut seen, entry, now_ms);
    save_seen(home, &seen)
}

pub fn outcome(home: &Path, cmd_id: &str) -> Option<Vec<CommandEvent>> {
    // The stored events of a command this node has seen, for GET /cmd/{id} after a reconnect.
    let _guard = SEEN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    load_seen(home).ok()?.into_iter().find(|s| s.cmd_id == cmd_id).map(|s| s.events)
}

fn load_params(a: &goethe_proto::ModelLoad) -> Result<LoadParams, String> {
    // The load goethe load sends goethed: GPUs as a list, tensor parallel from the GPUs when they are given; never past busy GPUs or foreign processes (no --yes).
    if let (Some(g), Some(tp)) = (&a.gpus, a.tp) {
        if g.len() != tp as usize {
            return Err(format!("tp {tp} does not match the {} GPUs given", g.len()));
        }
    }
    let gpus = a.gpus.as_ref().map(|g| g.iter().map(u32::to_string).collect::<Vec<_>>().join(","));
    let tp = a.gpus.as_ref().map_or(a.tp.map(u64::from), |g| Some(g.len() as u64));
    serde_json::from_value(json!({ "model_id": a.model_id, "gpus": gpus, "ctx": a.ctx, "max_conc": a.max_conc, "tp": tp, "numerics": a.numerics, "mem_fraction": a.mem_fraction })).map_err(|e| e.to_string())
}

fn db(home: &Path) -> Result<rusqlite::Connection, Failure> {
    crate::db::open(home).map_err(|e| fail(Code::RemoteDbOpen, e.to_string()))
}

fn run(home: &Path, v: &Verified, engines: &Engines, now_ms: u64, cmd_id: &str, emit: &mut dyn FnMut(CommandEvent)) -> Result<Option<Value>, Failure> {
    // One action, through the functions the CLI and goethed's local RPC call, or the goethe command itself; the node never sees a raw key secret.
    let failed = |e: String| fail(Code::RemoteActionFailed, e);
    if let Some(r) = super::remote_actions::run(home, &v.action, cmd_id, engines.cli, emit) {
        return r.map_err(|(code, message)| fail(code, message));
    }
    match &v.action {
        Action::ModelLoad(a) => {
            let params = load_params(a).map_err(|e| fail(Code::RemoteArgs, e))?;
            let r = (engines.load)(params).map_err(failed)?;
            Ok(Some(match r.get("instance_id") {
                Some(id) => json!({ "instance_id": id }),
                None => r,
            }))
        }
        Action::ModelUnload(a) => {
            let known: Option<i64> = db(home)?.query_row("SELECT 1 FROM loaded_instances WHERE instance_id = ?1", [&a.instance_id], |r| r.get(0)).ok();
            known.ok_or_else(|| fail(Code::RemoteArgs, format!("no instance {} on this node", a.instance_id)))?;
            (engines.unload)(&a.instance_id).map_err(failed).map(|()| None)
        }
        Action::GpuAllow(a) | Action::GpuDeny(a) => {
            let deny = matches!(v.action, Action::GpuDeny(_));
            for g in &a.gpus {
                crate::gpu_policy::validate_gpu_index(home, *g).map_err(|e| fail(Code::RemoteArgs, e))?;
            }
            let con = db(home)?;
            for g in &a.gpus {
                crate::gpu_policy::set_denied(&con, *g, deny).map_err(failed)?;
            }
            Ok(None)
        }
        Action::KeyCreate(a) => {
            let models = a.models.as_ref().map(|m| m.join(","));
            let key_id = crate::security::create_key_from_hash(home, &a.name, &a.key_hash, &a.prefix, a.rpm.map(i64::from), a.expires.as_deref(), models.as_deref())
                .map_err(|e| fail(Code::RemoteArgs, e))?;
            Ok(Some(json!({ "key_id": key_id })))
        }
        Action::KeyRotate(a) => {
            not_admin(home, &a.key_id, "gets a new secret only at the machine (goethe api keys rotate)")?;
            crate::security::rotate_from_hash(home, &a.key_id, &a.key_hash, &a.prefix).map_err(failed)?;
            Ok(Some(json!({ "key_id": a.key_id })))
        }
        Action::KeyRevoke(a) => {
            not_admin(home, &a.key_id, "is revoked only at the machine (goethe api keys)")?;
            crate::security::revoke_key(home, &a.key_id).map_err(|e| fail(Code::RemoteArgs, e)).map(|()| None)
        }
        Action::TrustAdd(a) => {
            let entry = TrustEntry { key_id: a.key_id.clone(), public_key: a.public_key.clone(), kind: a.kind, user_id: a.user_id.clone(), cap: a.cap, added_by: v.signer.user_id.clone(), added_ms: now_ms };
            remote::pin(home, entry, &v.signer.key_id).map_err(failed).map(|()| None)
        }
        Action::TrustRemove(a) => remote::unpin(home, &a.key_id, &v.signer.key_id, now_ms).map_err(|e| fail(Code::RemoteArgs, e)).map(|_| None),
        Action::StatusRead(_) => {
            let snap = crate::snapshot::Collector::new(crate::snapshot::now_rfc3339()).build(home, "status", None);
            let mut out = serde_json::to_value(&snap).map_err(|e| fail(Code::RemoteSnapshot, e.to_string()))?;
            if v.reply_pub.is_some() {
                out["node_private"] = serde_json::to_value(&snap.node_private).map_err(|e| fail(Code::RemoteSnapshot, e.to_string()))?;
            }
            Ok(Some(out))
        }
        Action::LogsRead(a) => {
            let lines = crate::logs::tail_text(home, &a.target, a.lines as usize).map_err(|e| fail(Code::RemoteArgs, e))?;
            Ok(Some(json!({ "lines": lines })))
        }
        other => Err(fail(Code::RemoteActionUnknown, format!("{} is not run remotely by this goethe yet", other.name()))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::client::link::{Credentials, Secret, Workspace};
    use goethe_proto::testkit::Passkey;
    use goethe_proto::{Command, COMMAND_SCHEMA};

    const NOW: u64 = 1_800_000_000_000;

    fn fake_load(p: LoadParams) -> Result<Value, String> {
        if p.model_id == "missing" {
            return Err("missing is not installed".into());
        }
        Ok(json!({ "instance_id": format!("inst-{}", p.model_id), "port": 1 }))
    }

    fn fake_unload(instance_id: &str) -> Result<(), String> {
        if instance_id == "inst-1" { Ok(()) } else { Err("unexpected instance".into()) }
    }

    fn fake_cli(_: &Path, args: &[String], _: &mut dyn FnMut(&str)) -> Result<super::super::remote_cli::Out, String> {
        Ok(super::super::remote_cli::Out { ok: args.first().is_some_and(|a| a == "install"), stdout: String::new(), tail: "refused".into() })
    }

    const FAKE: Engines = Engines { load: fake_load, unload: fake_unload, cli: fake_cli };

    fn linked() -> tempfile::TempDir {
        let h = tempfile::tempdir().unwrap();
        let c = Credentials {
            platform_url: "https://platform.example.com".into(),
            node_id: "n1".into(),
            workspace: Workspace { id: "org1".into(), name: "Lab".into() },
            token: Secret::new("mesh_node_0123456789abcdef0123456789abcdef"),
            linked_at: "2026-11-11T10:00:00Z".into(),
        };
        crate::client::link::save_credentials(h.path(), &c).unwrap();
        h
    }

    fn cmd(id: &str, action: &str, args: Value) -> Command {
        Command {
            schema: COMMAND_SCHEMA.into(),
            cmd_id: id.into(),
            batch_id: "b1".into(),
            org_id: "org1".into(),
            node_id: "n1".into(),
            action: action.into(),
            args,
            issued_by: "user1".into(),
            key_id: "k1".into(),
            issued_ms: NOW,
            expires_ms: NOW + 60_000,
            rollout_id: None,
        }
    }

    fn pinned(home: &Path, cap: Kind) -> Passkey {
        let pk = Passkey::new("k1");
        remote::pin(home, pk.trust("user1", cap), remote::LOCAL).unwrap();
        pk
    }

    fn send(home: &Path, signed: &SignedCommand, now: u64) -> Vec<CommandEvent> {
        let mut out = Vec::new();
        let cmd_id = signed.cmd_id().unwrap_or_default();
        handle_with(home, cmd_id, is_v2(&signed.body_b64), checked_signed(home, signed, now), &FAKE, now, &mut |e| out.push(e));
        out
    }

    fn refusal(events: &[CommandEvent]) -> Option<Refusal> {
        match events {
            [CommandEvent::Refused { code, .. }] => Some(*code),
            _ => None,
        }
    }

    fn done(events: &[CommandEvent]) -> (bool, Option<Value>, Option<String>) {
        match events.last() {
            Some(CommandEvent::Done { ok, result, code, .. }) => (*ok, result.clone(), code.clone()),
            other => panic!("no done: {other:?}"),
        }
    }

    fn load(model: &str) -> Value {
        json!({ "model_id": model })
    }

    #[test]
    fn a_signed_load_runs_once_and_a_retry_gets_the_stored_outcome() {
        let h = linked();
        let pk = pinned(h.path(), Kind::Change);
        let signed = pk.sign(&[cmd("c1", "model.load", load("org/m"))]).remove(0);
        let first = send(h.path(), &signed, NOW);
        assert!(matches!(first[0], CommandEvent::Accepted { .. }) && matches!(first[1], CommandEvent::Progress { .. }));
        assert_eq!(done(&first), (true, Some(json!({ "instance_id": "inst-org/m" })), None));
        assert_eq!(send(h.path(), &signed, NOW + 1), first, "the same bytes again replay the stored events");
        assert_eq!(outcome(h.path(), "c1"), Some(first));
        let other = pk.sign(&[cmd("c1", "model.load", load("org/other"))]).remove(0);
        assert_eq!(refusal(&send(h.path(), &other, NOW)), Some(Refusal::Replay));
        let failed = send(h.path(), &pk.sign(&[cmd("c2", "model.load", load("missing"))]).remove(0), NOW);
        assert_eq!(done(&failed), (false, None, Some("REMOTE_ACTION_FAILED".into())));
    }

    #[test]
    fn each_broken_rule_is_refused_with_its_code_and_logged() {
        let h = linked();
        let pk = pinned(h.path(), Kind::Change);
        let good = pk.sign(&[cmd("c1", "model.load", load("org/m"))]).remove(0);
        let mut tampered = pk.sign(&[cmd("c2", "model.load", load("org/m"))]).remove(0);
        tampered.body_b64 = good.body_b64.clone();
        let mut unsigned = good.clone();
        unsigned.assertion.signature_b64 = String::new();
        let mut wrong = cmd("c3", "model.load", load("org/m"));
        wrong.node_id = "n2".into();
        let mut stranger_cmd = cmd("c4", "model.load", load("org/m"));
        stranger_cmd.key_id = "k9".into();
        let cases = [
            (unsigned, NOW, Refusal::Sig),
            (tampered, NOW, Refusal::Sig),
            (good.clone(), NOW + 60_000, Refusal::Expired),
            (pk.sign(&[wrong]).remove(0), NOW, Refusal::WrongNode),
            (Passkey::new("k9").sign(&[stranger_cmd]).remove(0), NOW, Refusal::KeyUnknown),
            (pk.sign(&[cmd("c5", "model.remove", load("org/m"))]).remove(0), NOW, Refusal::KeyCap),
            (pk.sign(&[cmd("c6", "model.load", json!({ "model_id": "m", "gpus": [] }))]).remove(0), NOW, Refusal::Args),
        ];
        for (i, (signed, now, want)) in cases.into_iter().enumerate() {
            assert_eq!(refusal(&send(h.path(), &signed, now)), Some(want), "case {i}");
        }
        let log = std::fs::read_to_string(h.path().join("errors.log")).unwrap();
        for code in ["REMOTE_SIG", "REMOTE_EXPIRED", "REMOTE_WRONG_NODE", "REMOTE_KEY_UNKNOWN", "REMOTE_KEY_CAP", "REMOTE_ARGS"] {
            assert!(log.contains(code), "{code} not logged");
        }
        remote::set_enabled(h.path(), false).unwrap();
        assert_eq!(refusal(&send(h.path(), &good, NOW)), Some(Refusal::Policy));
        assert!(std::fs::read_to_string(h.path().join("errors.log")).unwrap().contains("Remote commands are off on this node (goethe remote on turns them on)."));
        assert_eq!(outcome(h.path(), "c1"), None, "a refused command leaves no outcome");
    }

    #[test]
    fn an_unlinked_node_refuses_everything_and_a_busy_kind_waits() {
        let h = tempfile::tempdir().unwrap();
        let pk = pinned(h.path(), Kind::Trust);
        let signed = pk.sign(&[cmd("c1", "model.load", load("org/m"))]).remove(0);
        assert_eq!(refusal(&send(h.path(), &signed, NOW)), Some(Refusal::WrongNode));
        let h = linked();
        let pk = pinned(h.path(), Kind::Trust);
        let signed = pk.sign(&[cmd("c1", "model.load", load("org/m"))]).remove(0);
        let held = claim(h.path(), Lane::Write(Kind::Change), "other").unwrap();
        assert_eq!(refusal(&send(h.path(), &signed, NOW)), Some(Refusal::Busy));
        assert!(done(&send(h.path(), &pk.sign(&[cmd("c2", "trust.remove", json!({ "key_id": "kx" }))]).remove(0), NOW)).2.is_some(), "another kind still runs");
        drop(held);
        assert!(done(&send(h.path(), &signed, NOW)).0);
        let install = pk.sign(&[cmd("c3", "model.install", load("org/m"))]).remove(0);
        let installing = claim(h.path(), Lane::Write(Kind::Change), "busy-load").unwrap();
        assert_eq!(done(&send(h.path(), &install, NOW)), (true, Some(json!({ "model_id": "org/m" })), None), "an install has its own slot");
        let cancel = pk.sign(&[cmd("c4", "model.install.cancel", json!({}))]).remove(0);
        assert_eq!(done(&send(h.path(), &cancel, NOW)), (true, Some(json!({ "stopped": false })), None));
        drop(installing);
        let remove = pk.sign(&[cmd("c5", "model.remove", load("org/m"))]).remove(0);
        assert_eq!(done(&send(h.path(), &remove, NOW)).2.as_deref(), Some("REMOTE_ACTION_FAILED"), "a failed goethe remove keeps its code");
    }

    #[test]
    fn a_browser_key_pins_the_passkey_added_later_and_trust_add_keeps_the_kind() {
        let h = linked();
        let browser = Passkey::browser("k1");
        remote::pin(h.path(), browser.trust("user1", Kind::Trust), remote::LOCAL).unwrap();
        let later = Passkey::new("k2");
        let add = json!({ "key_id": "k2", "public_key": later.public_key_b64(), "user_id": "user1", "cap": "trust" });
        assert!(done(&send(h.path(), &browser.sign(&[cmd("c1", "trust.add", add)]).remove(0), NOW)).0, "signed by the browser key");
        let other = Passkey::browser("k3");
        let add = json!({ "key_id": "k3", "public_key": other.public_key_b64(), "kind": "browser", "user_id": "user1", "cap": "change" });
        let mut by_later = cmd("c2", "trust.add", add);
        by_later.key_id = "k2".into();
        assert!(done(&send(h.path(), &later.sign(&[by_later]).remove(0), NOW)).0, "signed by the passkey it pinned");
        let kinds: Vec<(String, goethe_proto::KeyKind)> = remote::status(h.path()).trust.into_iter().map(|t| (t.key_id, t.kind)).collect();
        assert_eq!(kinds, [("k1".into(), goethe_proto::KeyKind::Browser), ("k2".into(), goethe_proto::KeyKind::Passkey), ("k3".into(), goethe_proto::KeyKind::Browser)]);
    }

    #[test]
    fn a_trusted_key_adds_the_next_one_and_a_lower_cap_cannot() {
        let h = linked();
        let owner = pinned(h.path(), Kind::Trust);
        let member = Passkey::new("k2");
        let add = json!({ "key_id": "k2", "public_key": member.public_key_b64(), "user_id": "user2", "cap": "change" });
        assert!(done(&send(h.path(), &owner.sign(&[cmd("c1", "trust.add", add.clone())]).remove(0), NOW)).0);
        let entry = remote::status(h.path()).trust.into_iter().find(|t| t.key_id == "k2").unwrap();
        assert_eq!((entry.cap, entry.added_by.as_str()), (Kind::Change, "user1"));
        assert_eq!(remote::load(h.path()).unwrap().log.last().unwrap().by, "k1");
        let mut by_member = cmd("c2", "model.load", load("org/m"));
        by_member.key_id = "k2".into();
        let mut impostor = by_member.clone();
        impostor.cmd_id = "c2x".into();
        assert_eq!(refusal(&send(h.path(), &member.sign(&[impostor]).remove(0), NOW)), Some(Refusal::Sig), "k2 cannot sign as user1");
        by_member.issued_by = "user2".into();
        assert!(done(&send(h.path(), &member.sign(&[by_member]).remove(0), NOW)).0, "the new key signs within its cap");
        let mut escalate = cmd("c3", "trust.add", json!({ "key_id": "k3", "public_key": member.public_key_b64(), "user_id": "user2", "cap": "trust" }));
        escalate.key_id = "k2".into();
        escalate.issued_by = "user2".into();
        assert_eq!(refusal(&send(h.path(), &member.sign(&[escalate]).remove(0), NOW)), Some(Refusal::KeyCap));
        assert!(done(&send(h.path(), &owner.sign(&[cmd("c4", "trust.remove", json!({ "key_id": "k2" }))]).remove(0), NOW)).0);
        let mut after = cmd("c5", "model.load", load("org/m"));
        after.key_id = "k2".into();
        after.issued_by = "user2".into();
        assert_eq!(refusal(&send(h.path(), &member.sign(&[after]).remove(0), NOW)), Some(Refusal::KeyUnknown));
    }

    fn hash_of(secret: &str) -> String {
        crate::security::token_hash(secret)
    }

    #[test]
    fn create_and_rotate_store_only_the_hash_the_caller_sends() {
        let h = linked();
        let pk = pinned(h.path(), Kind::Keys);
        let secret = "goethe_sk_0123456789abcdef";
        let create = json!({ "name": "phone", "models": ["org/m"], "key_hash": hash_of(secret), "prefix": &secret[..14] });
        let events = send(h.path(), &pk.sign(&[cmd("c1", "api.key.create", create)]).remove(0), NOW);
        let (ok, result, _) = done(&events);
        assert!(ok);
        let key_id = result.unwrap()["key_id"].as_str().unwrap().to_string();
        let stored = std::fs::read_to_string(h.path().join(SEEN_FILE)).unwrap();
        assert!(!stored.contains(secret), "the raw secret never reaches the node");
        let con = crate::db::open(h.path()).unwrap();
        let (hash, admin, scope): (String, bool, String) = con.query_row("SELECT token_hash, is_admin, model_scope FROM api_keys WHERE key_id = ?1", [&key_id], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?))).unwrap();
        assert_eq!((hash, admin, scope.as_str()), (hash_of(secret), false, "org/m"));
        let fresh = "goethe_sk_fedcba9876543210";
        let rotate = json!({ "key_id": key_id, "key_hash": hash_of(fresh), "prefix": &fresh[..14] });
        assert!(done(&send(h.path(), &pk.sign(&[cmd("c2", "api.key.rotate", rotate)]).remove(0), NOW)).0);
        let hash: String = con.query_row("SELECT token_hash FROM api_keys WHERE key_id = ?1", [&key_id], |r| r.get(0)).unwrap();
        assert_eq!(hash, hash_of(fresh));
        let (admin_id, _) = crate::security::create_key(h.path(), "ops", None, None, None, true).unwrap();
        let rotate = json!({ "key_id": admin_id, "key_hash": hash_of("goethe_sk_aaaaaaaaaaaaaaaa"), "prefix": "goethe_sk_aaaa" });
        assert_eq!(done(&send(h.path(), &pk.sign(&[cmd("c3", "api.key.rotate", rotate)]).remove(0), NOW)).2.as_deref(), Some("REMOTE_ARGS"));
        let revoke = json!({ "key_id": admin_id });
        assert_eq!(done(&send(h.path(), &pk.sign(&[cmd("c4", "api.key.revoke", revoke)]).remove(0), NOW)).2.as_deref(), Some("REMOTE_ARGS"));
        assert!(crate::db::open(h.path()).unwrap().query_row("SELECT 1 FROM api_keys WHERE key_id = ?1", [&admin_id], |_| Ok(())).is_ok(), "the admin key stays");
    }

    #[test]
    fn a_key_made_with_the_cli_shows_with_its_prefix_and_the_console_can_revoke_it_once() {
        let h = linked();
        let pk = pinned(h.path(), Kind::Keys);
        let (key_id, secret) = crate::security::create_key(h.path(), "laptop", None, None, None, false).unwrap();
        let snap = crate::snapshot::Collector::new(String::new()).build(h.path(), "interval", None);
        let listed = snap.apis.iter().find(|a| a.id == key_id).expect("in the heartbeat inventory");
        assert!(!listed.prefix.is_empty() && secret.starts_with(&listed.prefix));
        let revoke = json!({ "key_id": key_id });
        assert!(done(&send(h.path(), &pk.sign(&[cmd("c1", "api.key.revoke", revoke.clone())]).remove(0), NOW)).0);
        assert_eq!(
            done(&send(h.path(), &pk.sign(&[cmd("c2", "api.key.revoke", revoke)]).remove(0), NOW)).2.as_deref(),
            Some("REMOTE_ARGS"),
            "a key already gone at the machine refuses with the node's code"
        );
    }

    #[test]
    fn unload_stops_only_the_named_instance() {
        let h = linked();
        let pk = pinned(h.path(), Kind::Change);
        let con = crate::db::open(h.path()).unwrap();
        con.execute(
            "INSERT INTO loaded_instances (instance_id, model_id, pid, pgid, internal_port, gpu_indices, allocated_vram_gb_per_gpu, mem_fraction_static, ctx_len, max_conc, status) VALUES ('inst-1', 'org/m', 1, 1, 9000, '0', 1.0, 0.8, 4096, 4, 'RUNNING')",
            [],
        )
        .unwrap();
        assert!(done(&send(h.path(), &pk.sign(&[cmd("c1", "model.unload", json!({ "instance_id": "inst-1" }))]).remove(0), NOW)).0);
        let gone = send(h.path(), &pk.sign(&[cmd("c2", "model.unload", json!({ "instance_id": "inst-2" }))]).remove(0), NOW);
        assert_eq!(done(&gone).2.as_deref(), Some("REMOTE_ARGS"));
    }

    #[test]
    fn load_arguments_map_onto_the_load_goethe_load_sends() {
        let a = |gpus: Option<Vec<u32>>, tp: Option<u32>| goethe_proto::ModelLoad { model_id: "org/m".into(), gpus, ctx: Some(8192), max_conc: Some(4), tp, numerics: Some(goethe_proto::Numerics::Tolerance), mem_fraction: goethe_proto::MemFraction::try_from(0.8).ok() };
        let p = load_params(&a(Some(vec![2, 3]), None)).unwrap();
        assert_eq!((p.gpus.as_deref(), p.tp, p.ctx, p.max_conc, p.yes, p.force, p.replica), (Some("2,3"), Some(2), Some(8192), Some(4), false, false, false));
        assert_eq!((p.numerics, p.mem_fraction), (Some(goethe_proto::Numerics::Tolerance), goethe_proto::MemFraction::try_from(0.8).ok()));
        assert_eq!(load_params(&a(None, Some(4))).unwrap().tp, Some(4));
        assert!(load_params(&a(Some(vec![2]), Some(2))).is_err());
    }

    #[test]
    fn two_concurrent_copies_of_the_same_load_never_both_run() {
        // Hostile: a relay or dup delivery races the same signed command id on several threads at once.
        let h = linked();
        let pk = pinned(h.path(), Kind::Change);
        let signed = std::sync::Arc::new(pk.sign(&[cmd("race1", "model.load", load("org/m"))]).remove(0));
        let home = std::sync::Arc::new(h.path().to_path_buf());
        let mut handles = Vec::new();
        for _ in 0..8 {
            let signed = signed.clone();
            let home = home.clone();
            handles.push(std::thread::spawn(move || send(home.as_path(), &signed, NOW)));
        }
        let results: Vec<_> = handles.into_iter().map(|t| t.join().unwrap()).collect();
        let dones: Vec<_> = results.iter().filter(|r| matches!(r.last(), Some(CommandEvent::Done { .. }))).map(|r| done(r)).collect();
        let busies = results.iter().filter(|r| refusal(r) == Some(Refusal::Busy)).count();
        assert_eq!(dones.len() + busies, 8, "every racer is either a completion or a busy refusal, nothing else: {results:?}");
        assert!(!dones.is_empty(), "at least one racer must see the command actually run");
        let first = &dones[0];
        assert!(dones.iter().all(|d| d == first), "every completion is the exact same single outcome, so the load ran once: {dones:?}");
        assert_eq!(dones.iter().filter(|d| d.0).count(), dones.len(), "no racer sees a failed run of what should be one success");
    }

    #[test]
    fn a_clock_moved_backward_does_not_resurrect_an_expired_or_replayed_command() {
        // Hostile: the node's clock is set back after a command already ran and another already expired.
        let h = linked();
        let pk = pinned(h.path(), Kind::Change);
        let signed = pk.sign(&[cmd("clk1", "model.load", load("org/m"))]).remove(0);
        let first = send(h.path(), &signed, NOW);
        assert!(matches!(first.first(), Some(CommandEvent::Accepted { .. })));
        let replayed = send(h.path(), &signed, NOW - 86_400_000);
        assert!(matches!(refusal(&replayed), Some(Refusal::Expired)) || replayed == first, "a backward clock neither resurrects nor re-runs the command: {replayed:?}");
        assert_eq!(outcome(h.path(), "clk1"), Some(first), "the stored outcome stays exactly the one real run");
        let mut stale = cmd("clk2", "model.load", load("org/m"));
        stale.expires_ms = NOW - 1000;
        let stale_signed = pk.sign(&[stale]).remove(0);
        assert_eq!(refusal(&send(h.path(), &stale_signed, NOW)), Some(Refusal::Expired));
        assert_eq!(refusal(&send(h.path(), &stale_signed, NOW - 2000)), Some(Refusal::Expired), "the clock moving back must not revive an expired window");
    }

    #[test]
    fn a_damaged_replay_record_refuses_instead_of_forgetting() {
        let h = linked();
        let pk = pinned(h.path(), Kind::Change);
        let signed = pk.sign(&[cmd("c1", "model.load", load("org/m"))]).remove(0);
        assert!(done(&send(h.path(), &signed, NOW)).0);
        std::fs::write(h.path().join(SEEN_FILE), "{not json").unwrap();
        assert_eq!(refusal(&send(h.path(), &signed, NOW + 1)), Some(Refusal::Busy), "the same command again is not run a second time");
        assert_eq!(refusal(&send(h.path(), &pk.sign(&[cmd("c2", "model.load", load("org/m"))]).remove(0), NOW)), Some(Refusal::Busy));
        std::fs::remove_file(h.path().join(SEEN_FILE)).unwrap();
        std::fs::create_dir(h.path().join(SEEN_FILE)).unwrap();
        assert_eq!(refusal(&send(h.path(), &pk.sign(&[cmd("c3", "model.load", load("org/m"))]).remove(0), NOW)), Some(Refusal::Busy), "an outcome that cannot be kept is not run");
    }

    fn v2_command(kind: Kind, action: &str, args: Value, reply: &str) -> goethe_proto::CommandV2 {
        goethe_proto::CommandV2 {
            schema: goethe_proto::COMMAND_V2_SCHEMA.into(),
            cmd_id: "c1".into(),
            batch_id: Some("b1".into()),
            org_id: "org1".into(),
            node_id: "n1".into(),
            action: action.into(),
            kind,
            auth: goethe_proto::Auth::Passkey,
            args: Some(args),
            args_sealed: None,
            reply_pub: reply.into(),
            issued_by: "user1".into(),
            key_id: Some("k1".into()),
            session_id: None,
            issued_ms: NOW,
            expires_ms: NOW + 60_000,
            rollout_id: None,
        }
    }

    #[test]
    fn a_v2_write_seals_its_result_and_leaves_the_clear_fields_empty() {
        let h = linked();
        let pk = pinned(h.path(), Kind::Change);
        let reply = goethe_proto::SealKey::generate();
        let signed = pk.sign_v2(&[v2_command(Kind::Change, "model.load", load("org/m"), &reply.public_b64())]).remove(0);
        let events = send(h.path(), &signed, NOW);
        let (ok, result, code) = done(&events);
        assert_eq!((ok, result, code), (true, None, None), "the clear done carries no content");
        match events.last().unwrap() {
            CommandEvent::Done { sealed: Some(s), message: None, .. } => {
                let mut o = goethe_proto::Opener::new(&reply, goethe_proto::Purpose::Result, "c1", "n1");
                let pt = o.open(s).expect("opens with the reply key");
                let v: Value = serde_json::from_slice(&pt).unwrap();
                assert_eq!(v["result"]["instance_id"], json!("inst-org/m"));
            }
            other => panic!("expected a sealed done: {other:?}"),
        }
    }

    #[test]
    fn a_v2_refusal_carries_the_code_only_no_free_text() {
        let h = linked();
        remote::set_enabled(h.path(), false).unwrap();
        let pk = pinned(h.path(), Kind::Trust);
        let reply = goethe_proto::SealKey::generate();
        let signed = pk.sign_v2(&[v2_command(Kind::Change, "model.load", load("org/m"), &reply.public_b64())]).remove(0);
        let events = send(h.path(), &signed, NOW);
        match events.as_slice() {
            [CommandEvent::Refused { code, message, .. }] => assert_eq!((*code, message.as_str()), (Refusal::Policy, "")),
            other => panic!("expected one refusal: {other:?}"),
        }
    }

    #[test]
    fn a_session_signed_read_runs_status_and_a_session_signed_write_is_refused() {
        use goethe_proto::testkit::SessionKey;
        use goethe_proto::{Session, SESSION_SCHEMA};
        let h = linked();
        let pk = pinned(h.path(), Kind::Update);
        let sk = SessionKey::new();
        let session = Session {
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
        };
        let delegation = pk.delegate(&session);
        let reply = goethe_proto::SealKey::generate();
        let status = goethe_proto::CommandV2 { auth: goethe_proto::Auth::Session, batch_id: None, key_id: None, session_id: Some("s1".into()), ..v2_command(Kind::Read, "status.read", json!({}), &reply.public_b64()) };
        let mut out = Vec::new();
        let session_cmd = sk.sign(&status, &delegation);
        let cmd_id = session_cmd.cmd_id().unwrap();
        handle_with(h.path(), cmd_id.clone(), true, checked_session(h.path(), &session_cmd, NOW), &FAKE, NOW, &mut |e| out.push(e));
        let (ok, result, _) = done(&out);
        assert!(ok && result.is_none());
        match out.last().unwrap() {
            CommandEvent::Done { sealed: Some(s), .. } => {
                let mut o = goethe_proto::Opener::new(&reply, goethe_proto::Purpose::Result, &cmd_id, "n1");
                let pt = o.open(s).expect("opens with the reply key");
                let v: Value = serde_json::from_slice(&pt).unwrap();
                assert!(v["result"]["node_private"]["hostname"].is_string(), "the sealed status result carries the class P part for the operator");
            }
            other => panic!("expected a sealed status: {other:?}"),
        }
        let write = goethe_proto::CommandV2 { auth: goethe_proto::Auth::Session, batch_id: None, key_id: None, session_id: Some("s1".into()), ..v2_command(Kind::Change, "model.load", load("org/m"), &reply.public_b64()) };
        let mut rejected = Vec::new();
        let write_cmd = sk.sign(&write, &delegation);
        handle_with(h.path(), write_cmd.cmd_id().unwrap(), true, checked_session(h.path(), &write_cmd, NOW), &FAKE, NOW, &mut |e| rejected.push(e));
        match rejected.as_slice() {
            [CommandEvent::Refused { code, .. }] => assert_eq!(*code, Refusal::KeyCap),
            other => panic!("a session never signs a write: {other:?}"),
        }
    }

    #[test]
    fn a_v2_failure_logs_its_code_without_free_text_and_a_crash_replays_no_message() {
        let h = linked();
        let pk = pinned(h.path(), Kind::Change);
        let reply = goethe_proto::SealKey::generate();
        let signed = pk.sign_v2(&[v2_command(Kind::Change, "model.load", load("missing"), &reply.public_b64())]).remove(0);
        let events = send(h.path(), &signed, NOW);
        assert_eq!(done(&events), (false, None, Some("REMOTE_ACTION_FAILED".into())));
        let log = std::fs::read_to_string(h.path().join("errors.log")).unwrap();
        assert!(log.contains("REMOTE_ACTION_FAILED\t") && log.contains("model.load") && !log.contains("not installed"), "{log}");
        let mut seen = load_seen(h.path()).unwrap();
        seen[0].events.truncate(1);
        save_seen(h.path(), &seen).unwrap();
        match send(h.path(), &signed, NOW + 1).last() {
            Some(CommandEvent::Done { code: Some(c), message: None, sealed: None, .. }) => assert_eq!(c, "REMOTE_INTERRUPTED"),
            other => panic!("expected a code-only done: {other:?}"),
        }
        let v1 = pk.sign(&[cmd("c9", "model.load", load("missing"))]).remove(0);
        assert!(matches!(send(h.path(), &v1, NOW).last(), Some(CommandEvent::Done { message: Some(m), .. }) if m.contains("not installed")), "v1 keeps its text");
    }

    #[test]
    fn a_seal_key_that_cannot_be_read_refuses_with_its_code_and_stays() {
        use std::os::unix::fs::PermissionsExt;
        let h = linked();
        let pk = pinned(h.path(), Kind::Change);
        crate::client::seal_key::load_or_create(h.path()).unwrap();
        let key = h.path().join("seal_key.json");
        std::fs::set_permissions(&key, std::fs::Permissions::from_mode(0o644)).unwrap();
        let before = std::fs::read(&key).unwrap();
        let reply = goethe_proto::SealKey::generate();
        let signed = pk.sign_v2(&[v2_command(Kind::Change, "model.load", load("org/m"), &reply.public_b64())]).remove(0);
        assert_eq!(refusal(&send(h.path(), &signed, NOW)), Some(Refusal::Seal));
        assert_eq!(std::fs::read(&key).unwrap(), before);
    }

    #[test]
    fn a_big_result_is_sent_but_kept_code_only_and_one_past_the_cap_is_dropped() {
        use goethe_proto::testkit::SessionKey;
        let h = linked();
        let pk = pinned(h.path(), Kind::Update);
        std::fs::create_dir_all(h.path().join("logs")).unwrap();
        std::fs::write(h.path().join("logs/goethed.log"), "x".repeat(200 * 1024)).unwrap();
        let sk = SessionKey::new();
        let session = goethe_proto::Session {
            schema: goethe_proto::SESSION_SCHEMA.into(),
            session_id: "s1".into(),
            org_id: "org1".into(),
            user_id: "user1".into(),
            key_id: "k1".into(),
            session_pub: sk.public_b64(),
            cap: Kind::Read,
            nodes: json!("*"),
            issued_ms: NOW,
            expires_ms: NOW + 3_600_000,
        };
        let reply = goethe_proto::SealKey::generate();
        let logs = goethe_proto::CommandV2 { auth: goethe_proto::Auth::Session, batch_id: None, key_id: None, session_id: Some("s1".into()), ..v2_command(Kind::Data, "logs.read", json!({ "target": "goethed", "lines": 10 }), &reply.public_b64()) };
        let signed = sk.sign(&logs, &pk.delegate(&session));
        let mut out = Vec::new();
        handle_with(h.path(), "c1".into(), true, checked_session(h.path(), &signed, NOW), &FAKE, NOW, &mut |e| out.push(e));
        assert!(matches!(out.last(), Some(CommandEvent::Done { ok: true, sealed: Some(_), .. })), "the live result is sent");
        match outcome(h.path(), "c1").unwrap().last() {
            Some(CommandEvent::Done { ok: true, code: Some(c), sealed: None, .. }) => assert_eq!(c, goethe_proto::RESULT_DROPPED),
            other => panic!("expected a code-only stored done: {other:?}"),
        }
        assert!(std::fs::metadata(h.path().join(SEEN_FILE)).unwrap().len() < KEEP_RESULT_BYTES as u64);
        let huge = CommandEvent::Done { cmd_id: "c2".into(), ok: true, result: Some(json!("y".repeat(goethe_proto::RESULT_MAX_BYTES))), code: None, message: None, sealed: None };
        assert!(within(&huge, goethe_proto::RESULT_MAX_BYTES).is_none());
        assert_eq!(code_only(&huge), CommandEvent::Done { cmd_id: "c2".into(), ok: true, result: None, code: Some("REMOTE_RESULT_DROPPED".into()), message: None, sealed: None });
    }

    #[test]
    fn four_reads_run_at_once_and_writes_stay_one_per_kind() {
        let h = tempfile::tempdir().unwrap();
        let reads: Vec<Claim> = (0..4).map(|i| claim(h.path(), Lane::Read, &format!("r{i}")).unwrap()).collect();
        assert!(claim(h.path(), Lane::Read, "r4").is_none(), "a fifth read waits");
        let write = claim(h.path(), Lane::Write(Kind::Change), "w1").unwrap();
        assert!(claim(h.path(), Lane::Write(Kind::Change), "w2").is_none());
        let install = claim(h.path(), Lane::Install, "i1").unwrap();
        assert!(claim(h.path(), Lane::Install, "i2").is_none(), "one install at a time");
        assert!(claim(h.path(), Lane::Free, "x1").is_some() && claim(h.path(), Lane::Free, "x2").is_some(), "cancels never wait");
        drop(install);
        assert!(is_running(h.path(), "r2") && !is_running(h.path(), "r4"));
        drop(reads);
        drop(write);
        assert!(claim(h.path(), Lane::Read, "r4").is_some());
    }

    #[test]
    fn old_outcomes_go_once_expired_but_the_newest_256_stay() {
        let h = tempfile::tempdir().unwrap();
        for i in 0..300u64 {
            remember(h.path(), Seen { cmd_id: format!("c{i}"), body_sha256: String::new(), expires_ms: NOW + i, seen_ms: i, events: Vec::new() }, NOW + 1000).unwrap();
        }
        assert_eq!(load_seen(h.path()).unwrap().len(), KEEP_OUTCOMES);
        assert!(outcome(h.path(), "c299").is_some() && outcome(h.path(), "c10").is_none());
        remember(h.path(), Seen { cmd_id: "live".into(), body_sha256: String::new(), expires_ms: NOW + 5000, seen_ms: 0, events: Vec::new() }, NOW + 1000).unwrap();
        assert!(outcome(h.path(), "live").is_some(), "an unexpired id stays even past 256");
    }
}
