// The remote actions beyond 0.4.0's base set, each through the goethe command the console shows for it (or the library call that command makes), with the result shape the console prints.

use super::remote_cli::{plain_word, Out, Runner};
use crate::errcode::Code;
use goethe_proto::{Action, CommandEvent, ExposeMode};
use serde_json::{json, Value};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const UPDATE_WAIT: Duration = Duration::from_secs(2 * 3600);
const ACK_DELAY: Duration = Duration::from_secs(2);
pub const HANDOFF_ENV: &str = "GOETHE_UPDATE_HANDOFF";

pub type Failed = (Code, String);

fn args_err(msg: impl Into<String>) -> Failed {
    (Code::RemoteArgs, msg.into())
}

fn action_err(msg: impl Into<String>) -> Failed {
    (Code::RemoteActionFailed, msg.into())
}

fn words(list: &[&str]) -> Vec<String> {
    list.iter().map(|s| s.to_string()).collect()
}

fn checked(values: &[&str]) -> Result<(), Failed> {
    // Every value that goes on the goethe command line is a plain word, never a flag.
    match values.iter().find(|v| !plain_word(v)) {
        Some(v) => Err(args_err(format!("{v:?} is not a value goethe takes here"))),
        None => Ok(()),
    }
}

fn ok_or_tail(out: Out, what: &str) -> Result<Out, Failed> {
    if out.ok {
        Ok(out)
    } else {
        Err(action_err(if out.tail.is_empty() { format!("goethe {what} failed") } else { out.tail.clone() }))
    }
}

pub fn duration(s: u64) -> String {
    // Seconds as goethe api share takes them, the way the console writes them: whole days, hours or minutes.
    match s {
        s if s % 86_400 == 0 => format!("{}d", s / 86_400),
        s if s % 3600 == 0 => format!("{}h", s / 3600),
        s => format!("{}m", s.div_ceil(60)),
    }
}

pub fn command_line(action: &Action) -> Result<Option<Vec<String>>, Failed> {
    // The goethe command an action runs as, when it runs as one: the same words goethe-web's cliFor shows, with --yes where the signed command is the confirmation.
    Ok(Some(match action {
        Action::ModelsCatalog(_) => words(&["models", "--json"]),
        Action::DoctorRead(_) => words(&["doctor", "--json"]),
        Action::ModelInstall(a) => {
            let mut v = words(&["install", &a.model_id]);
            checked(&[&a.model_id])?;
            if let Some(q) = &a.quant {
                checked(&[q])?;
                v.extend(words(&["--quant", q]));
            }
            if let Some(e) = &a.runtime {
                checked(&[e])?;
                v.extend(words(&["--engine", e]));
            }
            v
        }
        Action::ModelRemove(a) => {
            checked(&[&a.model_id])?;
            words(&["remove", &a.model_id, "--yes"])
        }
        Action::Expose(a) => {
            let mode = match a.mode {
                ExposeMode::Local => "local",
                ExposeMode::Vpn => "vpn",
                ExposeMode::Public => "public",
            };
            let mut v = words(&["api", "expose", mode]);
            match (&a.address, a.mode) {
                (Some(ip), ExposeMode::Vpn) => {
                    checked(&[ip])?;
                    v.extend(words(&["--ip", ip]));
                }
                (Some(_), _) => return Err(args_err("an address goes with vpn only")),
                (None, _) => {}
            }
            v.push("--yes".into());
            v
        }
        Action::UpdateRollback(_) => words(&["update", "rollback"]),
        _ => return Ok(None),
    }))
}

pub fn run(home: &Path, action: &Action, cmd_id: &str, cli: Runner, emit: &mut dyn FnMut(CommandEvent)) -> Option<Result<Option<Value>, Failed>> {
    // None for an action of the base set (exec runs those); otherwise its outcome.
    let r = match action {
        Action::ModelsCatalog(_) | Action::DoctorRead(_) => read_json(home, action, cli),
        Action::ModelInstall(a) => install(home, action, cmd_id, cli, emit).map(|()| Some(json!({ "model_id": a.model_id }))),
        Action::ModelInstallCancel(_) => Ok(Some(json!({ "stopped": super::remote_cli::cancel_install(home) }))),
        Action::ModelRemove(_) | Action::Expose(_) | Action::UpdateRollback(_) => plain(home, action, cli),
        Action::Allow(a) => allow(home, a, cli),
        Action::Share(a) => share(home, a),
        Action::ShareStop(_) => crate::public_share::shutdown(home).map(|was| Some(json!({ "was_open": was }))).map_err(action_err),
        Action::Update(a) => update(home, &a.version, cmd_id, emit),
        _ => return None,
    };
    Some(r)
}

fn read_json(home: &Path, action: &Action, cli: Runner) -> Result<Option<Value>, Failed> {
    // goethe models --json and goethe doctor --json; doctor exits 1 when a check fails, its rows are the answer all the same.
    let line = command_line(action)?.unwrap_or_default();
    let out = cli(home, &line, &mut |_| {}).map_err(action_err)?;
    let rows: Value = serde_json::from_str(out.stdout.trim()).map_err(|_| action_err(if out.tail.is_empty() { format!("goethe {} printed no JSON", line[0]) } else { out.tail.clone() }))?;
    if !rows.is_array() {
        return Err(action_err(format!("goethe {} printed no list", line[0])));
    }
    let key = if matches!(action, Action::DoctorRead(_)) { "checks" } else { "models" };
    Ok(Some(json!({ key: rows })))
}

fn plain(home: &Path, action: &Action, cli: Runner) -> Result<Option<Value>, Failed> {
    let line = command_line(action)?.unwrap_or_default();
    ok_or_tail(cli(home, &line, &mut |_| {}).map_err(action_err)?, &line[0]).map(|_| None)
}

fn install(home: &Path, action: &Action, cmd_id: &str, cli: Runner, emit: &mut dyn FnMut(CommandEvent)) -> Result<(), Failed> {
    // goethe install, its download percent sent as progress events (each change once); model.install.cancel stops it like ^C and the partial download stays.
    let line = command_line(action)?.unwrap_or_default();
    let mut last = None;
    let out = cli(home, &line, &mut |l| {
        if let Some(p) = crate::progress::parse_pct(l).filter(|p| Some(*p) != last) {
            last = Some(p);
            emit(CommandEvent::Progress { cmd_id: cmd_id.to_string(), phase: "download".into(), pct: Some(p), message: None, sealed: None });
        }
    })
    .map_err(action_err)?;
    ok_or_tail(out, "install").map(|_| ())
}

fn allow(home: &Path, a: &goethe_proto::Allow, cli: Runner) -> Result<Option<Value>, Failed> {
    // goethe api allow add CIDR… && goethe api allow remove CIDR…, stopping at the first failure.
    let (add, remove) = (a.add.clone().unwrap_or_default(), a.remove.clone().unwrap_or_default());
    if add.is_empty() && remove.is_empty() {
        return Err(args_err("name an address to add or remove"));
    }
    for (verb, list) in [("add", add), ("remove", remove)].into_iter().filter(|(_, l)| !l.is_empty()) {
        checked(&list.iter().map(String::as_str).collect::<Vec<_>>())?;
        let mut line = words(&["api", "allow", verb]);
        line.extend(list);
        ok_or_tail(cli(home, &line, &mut |_| {}).map_err(action_err)?, "api allow")?;
    }
    Ok(None)
}

fn share(home: &Path, a: &goethe_proto::Share) -> Result<Option<Value>, Failed> {
    // What goethe api share DURATION --key K… --allow CIDR… runs: the keys by id, never a new secret; the answer names the public address and when it closes.
    let secs = i64::try_from(a.ttl_s).map_err(|_| args_err("ttl out of range"))?;
    let args = crate::public_share::OpenArgs { secs, keys: &a.keys, allow: &a.allow, port: None, dangerously_allow_all_inbound: false };
    let o = crate::public_share::open(home, args).map_err(action_err)?;
    Ok(Some(json!({ "public_ip": o.public_ip.map(|i| i.to_string()), "port": o.share.port, "until": o.share.until, "warnings": o.warnings })))
}

fn handoff_path(home: &Path, cmd_id: &str) -> PathBuf {
    let safe: String = cmd_id.chars().filter(|c| c.is_ascii_alphanumeric() || *c == '-').take(64).collect();
    home.join("run").join(format!("remote-update-{safe}"))
}

fn update(home: &Path, version: &str, cmd_id: &str, emit: &mut dyn FnMut(CommandEvent)) -> Result<Option<Value>, Failed> {
    // goethe update --yes in its own session, so it outlives this goethed: once it has staged everything and only the goethed restart is left it says so (GOETHE_UPDATE_HANDOFF), this command answers, and the ack after the answer lets it restart goethed.
    if version == env!("CARGO_PKG_VERSION") {
        return Err(args_err(format!("this node already runs goethe {version}")));
    }
    checked(&[version])?;
    let path = handoff_path(home, cmd_id);
    std::fs::create_dir_all(home.join("run")).map_err(|e| action_err(e.to_string()))?;
    let _ = std::fs::remove_file(&path);
    let _ = std::fs::remove_file(path.with_extension("ack"));
    crate::nginx::private_dir(&home.join("logs"), false).map_err(|e| action_err(e.to_string()))?;
    let log_path = home.join("logs/remote-update.log");
    let log = std::fs::File::create(&log_path).map_err(|e| action_err(e.to_string()))?;
    let mut cmd = Command::new(super::remote_cli::goethe_bin(home));
    cmd.args(["update", "--yes"])
        .env("GOETHE_HOME", home)
        .env(HANDOFF_ENV, &path)
        .stdin(Stdio::null())
        .stdout(Stdio::from(log.try_clone().map_err(|e| action_err(e.to_string()))?))
        .stderr(Stdio::from(log));
    unsafe {
        cmd.pre_exec(|| {
            libc::setsid();
            Ok(())
        });
    }
    let mut child = cmd.spawn().map_err(|e| action_err(format!("cannot run goethe update: {e}")))?;
    emit(CommandEvent::Progress { cmd_id: cmd_id.to_string(), phase: "update".into(), pct: None, message: None, sealed: None });
    let end = Instant::now() + UPDATE_WAIT;
    while Instant::now() < end {
        if let Some(v) = std::fs::read_to_string(&path).ok().and_then(|t| t.strip_prefix("ready ").map(|v| v.trim().to_string())) {
            crate::supervisor::append_goethed_log(home, &format!("remote update: goethe {v} is staged; goethed restarts once the console has the answer\n"));
            return Ok(Some(json!({ "version": v })));
        }
        match child.try_wait() {
            Ok(Some(s)) if s.success() => return Ok(Some(json!({ "version": version }))),
            Ok(Some(_)) => {
                let text = std::fs::read_to_string(&log_path).unwrap_or_default();
                let tail: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).rev().take(6).collect();
                let tail: Vec<&str> = tail.into_iter().rev().collect();
                return Err(action_err(crate::client::link::clean_text(&tail.join("; "), 1000)));
            }
            _ => std::thread::sleep(Duration::from_millis(250)),
        }
    }
    Err(action_err("goethe update did not finish within two hours; goethe logs goethed and logs/remote-update.log show where it is"))
}

pub fn after_done(home: &Path, cmd_id: &str) {
    // After a remote update's answer went out: give it a moment on the wire, then let the waiting goethe update restart goethed.
    let path = handoff_path(home, cmd_id);
    if path.is_file() {
        std::thread::sleep(ACK_DELAY);
        let _ = std::fs::write(path.with_extension("ack"), b"ok\n");
    }
}

pub fn handoff_before_restart(version: &str) {
    // In goethe update: when goethed asked for a handoff, say everything is staged and wait (up to 20 s) for its ack before restarting goethed, so the console gets the answer first.
    let Some(path) = std::env::var_os(HANDOFF_ENV).map(PathBuf::from) else { return };
    if std::fs::write(&path, format!("ready {version}\n")).is_err() {
        return;
    }
    let ack = path.with_extension("ack");
    let end = Instant::now() + Duration::from_secs(20);
    while !ack.is_file() && Instant::now() < end {
        std::thread::sleep(Duration::from_millis(200));
    }
    let _ = std::fs::remove_file(&ack);
    let _ = std::fs::remove_file(&path);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(name: &str, args: Value) -> Action {
        Action::parse(name, &args).unwrap_or_else(|| panic!("{name}"))
    }

    #[test]
    fn each_action_runs_as_the_command_the_console_shows() {
        let line = |name: &str, args: Value| command_line(&parse(name, args)).unwrap().unwrap().join(" ");
        assert_eq!(line("models.catalog", json!({})), "models --json");
        assert_eq!(line("doctor.read", json!({})), "doctor --json");
        assert_eq!(line("model.install", json!({ "model_id": "Qwen/Qwen3-8B", "quant": "q4_k_m", "runtime": "sglang" })), "install Qwen/Qwen3-8B --quant q4_k_m --engine sglang");
        assert_eq!(line("model.remove", json!({ "model_id": "Qwen/Qwen3-8B" })), "remove Qwen/Qwen3-8B --yes");
        assert_eq!(line("api.expose", json!({ "mode": "vpn", "address": "100.64.1.2" })), "api expose vpn --ip 100.64.1.2 --yes");
        assert_eq!(line("api.expose", json!({ "mode": "local" })), "api expose local --yes");
        assert_eq!(line("goethe.update.rollback", json!({})), "update rollback");
        assert_eq!((duration(18_000), duration(172_800), duration(90)), ("5h".into(), "2d".into(), "2m".into()));
    }

    #[test]
    fn a_value_that_would_read_as_a_flag_is_refused_before_anything_runs() {
        for (name, args) in [
            ("model.install", json!({ "model_id": "--load" })),
            ("model.install", json!({ "model_id": "org/m", "quant": "--x" })),
            ("model.remove", json!({ "model_id": "-f" })),
            ("api.expose", json!({ "mode": "public", "address": "1.2.3.4" })),
        ] {
            assert_eq!(command_line(&parse(name, args)).unwrap_err().0, Code::RemoteArgs, "{name}");
        }
    }

    fn fake(home: &Path, args: &[String], on_line: &mut dyn FnMut(&str)) -> Result<Out, String> {
        let _ = home;
        match args.join(" ").as_str() {
            "models --json" => Ok(Out { ok: true, stdout: r#"[{"id":"org/m","status":"available","gb":4.5,"fit":"fits"}]"#.into(), tail: String::new() }),
            "doctor --json" => Ok(Out { ok: false, stdout: r#"[{"name":"disk","status":"FAIL","hint":"full"}]"#.into(), tail: "x".into() }),
            "install org/m" => {
                for l in ["fetching", "goethe-progress 10", "goethe-progress 10", "goethe-progress 55"] {
                    on_line(l);
                }
                Ok(Out { ok: true, stdout: String::new(), tail: String::new() })
            }
            "api allow add 10.0.0.0/8" => Ok(Out { ok: false, stdout: String::new(), tail: "bad range".into() }),
            _ => Ok(Out { ok: true, stdout: String::new(), tail: String::new() }),
        }
    }

    #[test]
    fn reads_answer_in_the_console_shape_install_reports_each_percent_once_and_a_failure_keeps_its_text() {
        let h = tempfile::tempdir().unwrap();
        let mut events = Vec::new();
        let mut emit = |e| events.push(e);
        let catalog = run(h.path(), &parse("models.catalog", json!({})), "c1", fake, &mut emit).unwrap().unwrap().unwrap();
        assert_eq!(catalog["models"][0]["id"], "org/m");
        let doctor = run(h.path(), &parse("doctor.read", json!({})), "c1", fake, &mut emit).unwrap().unwrap().unwrap();
        assert_eq!(doctor["checks"][0]["status"], "FAIL", "a failing check is still an answer");
        let done = run(h.path(), &parse("model.install", json!({ "model_id": "org/m" })), "c2", fake, &mut emit).unwrap().unwrap();
        assert_eq!(done, Some(json!({ "model_id": "org/m" })));
        let refused = run(h.path(), &parse("api.allow", json!({ "add": ["10.0.0.0/8"] })), "c3", fake, &mut emit).unwrap().unwrap_err();
        assert_eq!(refused, (Code::RemoteActionFailed, "bad range".to_string()));
        assert!(run(h.path(), &parse("status.read", json!({})), "c4", fake, &mut emit).is_none(), "the base set stays with exec");
        let cancel = run(h.path(), &parse("model.install.cancel", json!({})), "c5", fake, &mut emit).unwrap().unwrap();
        assert_eq!(cancel, Some(json!({ "stopped": false })));
        let pcts: Vec<Option<u8>> = events.iter().map(|e| match e { CommandEvent::Progress { pct, phase, .. } if phase == "download" => *pct, _ => None }).collect();
        assert_eq!(pcts, [Some(10), Some(55)]);
    }

    #[test]
    fn an_update_to_the_running_version_is_refused() {
        let h = tempfile::tempdir().unwrap();
        let r = run(h.path(), &parse("goethe.update", json!({ "version": env!("CARGO_PKG_VERSION") })), "c1", fake, &mut |_| {}).unwrap();
        assert_eq!(r.unwrap_err().0, Code::RemoteArgs);
    }
}
