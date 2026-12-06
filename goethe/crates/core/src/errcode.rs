// Error codes and ask's outcomes: stable labels (cdn/install.sh writes the INSTALL_ ones itself; a test keeps both equal), the log at <home>/errors.log (scrubbed, SPEC 6 section 15), and the rows a linked node sends.

use serde::Serialize;
use std::fs;
use std::io::Write;
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

const FILE: &str = "errors.log";
const MAX_BYTES: usize = 64 * 1024;
const REPEAT_S: i64 = 3_600;
const DOCTOR_REPEAT_S: i64 = 86_400;
const PANIC_FRAMES: usize = 12;
const SEND_MAX: usize = 20;
const SENT_KEY: &str = "errors_sent_t";
const RUNNING_MARK: &str = "goethed.running";

static RECORDED: AtomicBool = AtomicBool::new(false);
static PROCESS: OnceLock<&'static str> = OnceLock::new();
const COMPONENTS: [&str; 9] = ["cli", "daemon", "gateway", "engine", "doctor", "install", "update", "remote", "link"];

macro_rules! codes {
    ($($v:ident = $l:literal),* $(,)?) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum Code { $($v),* }
        impl Code {
            pub const ALL: &'static [Code] = &[$(Code::$v),*];
            pub fn label(self) -> &'static str { match self { $(Code::$v => $l),* } }
        }
    };
}

codes! {
    InstallArgs = "INSTALL_ARGS",
    InstallOs = "INSTALL_OS",
    InstallArch = "INSTALL_ARCH",
    InstallGlibc = "INSTALL_GLIBC",
    InstallTools = "INSTALL_TOOLS",
    InstallUrl = "INSTALL_URL",
    InstallNoKey = "INSTALL_NO_KEY",
    InstallDownload = "INSTALL_DOWNLOAD",
    InstallSignature = "INSTALL_SIGNATURE",
    InstallNoBuild = "INSTALL_NO_BUILD",
    InstallBinary = "INSTALL_BINARY",
    ModelDownload = "MODEL_DOWNLOAD",
    ModelFiles = "MODEL_FILES",
    ModelFit = "MODEL_FIT",
    ModelPack = "MODEL_PACK",
    ModelLoad = "MODEL_LOAD",
    EnvDeps = "ENV_DEPS",
    EnvFix = "ENV_FIX",
    CmdFailed = "CMD_FAILED",
    DoctorHardware = "DOCTOR_HARDWARE",
    DoctorDriver = "DOCTOR_DRIVER",
    DoctorConsole = "DOCTOR_CONSOLE",
    DoctorGlibc = "DOCTOR_GLIBC",
    DoctorNginx = "DOCTOR_NGINX",
    DoctorGoetheHome = "DOCTOR_GOETHE_HOME",
    DoctorDisk = "DOCTOR_DISK",
    DoctorRam = "DOCTOR_RAM",
    DoctorStateDb = "DOCTOR_STATE_DB",
    DoctorEnvironment = "DOCTOR_ENVIRONMENT",
    DoctorCloud = "DOCTOR_CLOUD",
    DoctorPyEnv = "DOCTOR_PY_ENV",
    DoctorPorts = "DOCTOR_PORTS",
    DoctorGoethed = "DOCTOR_GOETHED",
    DoctorGateway = "DOCTOR_GATEWAY",
    DoctorNetwork = "DOCTOR_NETWORK",
    DoctorTls = "DOCTOR_TLS",
    DoctorHuggingface = "DOCTOR_HUGGINGFACE",
    DoctorRegistry = "DOCTOR_REGISTRY",
    DoctorNvidiaDriver = "DOCTOR_NVIDIA_DRIVER",
    DoctorCompiler = "DOCTOR_COMPILER",
    DoctorFfmpeg = "DOCTOR_FFMPEG",
    DoctorAskModel = "DOCTOR_ASK_MODEL",
    DoctorLlamaCpp = "DOCTOR_LLAMA_CPP",
    RemoteActionUnknown = "REMOTE_ACTION_UNKNOWN",
    RemoteArgs = "REMOTE_ARGS",
    RemoteWrongNode = "REMOTE_WRONG_NODE",
    RemoteSig = "REMOTE_SIG",
    RemoteKeyUnknown = "REMOTE_KEY_UNKNOWN",
    RemoteKeyCap = "REMOTE_KEY_CAP",
    RemotePolicy = "REMOTE_POLICY",
    RemoteExpired = "REMOTE_EXPIRED",
    RemoteReplay = "REMOTE_REPLAY",
    RemoteBusy = "REMOTE_BUSY",
    RemoteSeal = "REMOTE_SEAL",
    RemoteResultDropped = "REMOTE_RESULT_DROPPED",
    AskRan = "ASK_RAN",
    AskChanged = "ASK_CHANGED",
    AskDropped = "ASK_DROPPED",
    PrivateKeyUntrusted = "PRIVATE_KEY_UNTRUSTED",
    CrashPanic = "CRASH_PANIC",
    CrashRestart = "CRASH_RESTART",
    EngineExit = "ENGINE_EXIT",
    EngineOom = "ENGINE_OOM",
    GatewayUpstream = "GATEWAY_UPSTREAM",
    RemoteDbOpen = "REMOTE_DB_OPEN",
    RemoteStorage = "REMOTE_STORAGE",
    RemoteInterrupted = "REMOTE_INTERRUPTED",
    RemoteActionFailed = "REMOTE_ACTION_FAILED",
    RemoteSnapshot = "REMOTE_SNAPSHOT",
    UpdateFailed = "UPDATE_FAILED",
    ShareOpen = "SHARE_OPEN",
    DoctorExposure = "DOCTOR_EXPOSURE",
    DoctorCuda = "DOCTOR_CUDA",
    DoctorJit = "DOCTOR_JIT",
}

impl Code {
    pub fn meaning(self) -> (&'static str, &'static str) {
        // (what happened, what to do next): the pair docs/errors.md and `doctor --explain` render for every code.
        match self {
            Code::InstallArgs => ("The install script got arguments it does not understand.", "Re-run install.sh with no extra flags, or check cdn/install.sh usage."),
            Code::InstallOs => ("This OS is not supported.", "Install goethe on Linux, macOS or WSL."),
            Code::InstallArch => ("This CPU architecture is not supported.", "Install goethe on an x86_64 or arm64 machine."),
            Code::InstallGlibc => ("The system glibc is too old.", "Upgrade the OS, or use the container image instead."),
            Code::InstallTools => ("A required tool (curl, tar, etc.) is missing.", "Install the missing tool and re-run install.sh."),
            Code::InstallUrl => ("The install package URL is invalid.", "Check GOETHE_PKG_URL, or drop it to use the default."),
            Code::InstallNoKey => ("No release key is compiled into this build.", "Use an official release binary."),
            Code::InstallDownload => ("The install package failed to download.", "Check network access to the package CDN and retry."),
            Code::InstallSignature => ("The downloaded package's signature did not verify.", "Do not run it; re-download from the official CDN and retry."),
            Code::InstallNoBuild => ("No prebuilt binary exists for this platform.", "Build from source, or request a build for this platform."),
            Code::InstallBinary => ("The installed binary failed to run.", "Re-run install.sh; file a bug if it persists."),
            Code::ModelDownload => ("A model file failed to download.", "Check network access to Hugging Face and retry; run goethe login if the repo is gated."),
            Code::ModelFiles => ("The model's files are missing or malformed.", "Check the model id and that its repo has config.json and weights."),
            Code::ModelFit => ("The model does not fit this hardware.", "Pick a smaller model, quantization, or add GPUs; see goethe models recommend."),
            Code::ModelPack => ("No runnable pack matched this model and engine.", "Pick a model with a pack for this engine, or run goethe login for gated packs."),
            Code::ModelLoad => ("The engine failed to load the model.", "Check the engine log named in the error and retry; it may need more memory."),
            Code::EnvDeps => ("A required Python or system dependency is missing.", "Run goethe doctor --fix."),
            Code::EnvFix => ("goethe doctor --fix failed to repair the environment.", "Read the detail and fix it by hand, then re-run goethe doctor."),
            Code::CmdFailed => ("A command failed for a reason not yet given its own code.", "Read the detail in the error message."),
            Code::DoctorHardware | Code::DoctorNvidiaDriver | Code::DoctorDriver => ("No supported GPU or driver was found.", "Install a supported NVIDIA driver, or run CPU-only workloads."),
            Code::DoctorConsole => ("This node is not linked to the console.", "Run goethe login."),
            Code::DoctorGlibc => ("The system glibc is too old for an engine.", "Upgrade the OS or use the container image."),
            Code::DoctorNginx => ("nginx is missing or misconfigured.", "Run goethe doctor --fix."),
            Code::DoctorGoetheHome => ("The goethe home directory is missing or unwritable.", "Check permissions on ~/.goethe (or GOETHE_HOME)."),
            Code::DoctorDisk => ("Disk space is too low.", "Free space in the goethe home, or point GOETHE_HOME elsewhere."),
            Code::DoctorRam => ("System RAM is too low for any model.", "Add RAM, or run on a bigger machine."),
            Code::DoctorStateDb => ("The local state database failed to open.", "Back up and remove state.db in the goethe home, then restart goethed."),
            Code::DoctorEnvironment => ("The Python environment is broken.", "Run goethe doctor --fix."),
            Code::DoctorCloud => ("A cloud-only limit was hit (ports, quota).", "Check the cloud provider's firewall and quota."),
            Code::DoctorPyEnv => ("The pinned Python environment layer is missing.", "Run goethe doctor --fix to reinstall it."),
            Code::DoctorPorts => ("A required port is already in use.", "Free the port or stop the conflicting process."),
            Code::DoctorGoethed => ("goethed is not running.", "Run goethe up."),
            Code::DoctorGateway => ("The gateway is not answering.", "Check goethed logs and restart with goethe up."),
            Code::DoctorNetwork => ("Outbound network access failed.", "Check DNS and firewall rules for pkg.goethe.sh and huggingface.co."),
            Code::DoctorTls => ("The TLS certificate is missing or invalid.", "Run goethe doctor --fix to regenerate it."),
            Code::DoctorHuggingface => ("Hugging Face is unreachable or the token is invalid.", "Run goethe login, or check HF_TOKEN."),
            Code::DoctorRegistry => ("The model registry could not be read.", "Check network access to pkg.goethe.sh and retry."),
            Code::DoctorCompiler => ("No C/C++ compiler was found.", "Install build-essential (or equivalent) for this OS."),
            Code::DoctorFfmpeg => ("ffmpeg is missing.", "Install ffmpeg for audio or video models."),
            Code::DoctorAskModel => ("The ask model failed its check.", "Run goethe doctor --fix, or reinstall with goethe install."),
            Code::DoctorLlamaCpp => ("The llama.cpp engine is missing or broken.", "Run goethe doctor --fix to reinstall it."),
            Code::RemoteActionUnknown => ("The console sent an action this node does not know.", "Update goethe to the latest version."),
            Code::RemoteArgs => ("The console sent arguments this node rejected.", "Check the command's arguments in the console."),
            Code::RemoteWrongNode => ("The signed command targets a different node.", "Resend it to the right node."),
            Code::RemoteSig => ("The command's signature did not verify.", "Re-issue it from the console; do not retry a tampered copy."),
            Code::RemoteKeyUnknown => ("The signing key is not trusted by this node.", "Re-link the console with goethe login."),
            Code::RemoteKeyCap => ("The signing key lacks the capability for this action.", "Use a key with the right capability."),
            Code::RemotePolicy => ("This node's policy refused the action.", "Check the node's allowlist or admin settings."),
            Code::RemoteExpired => ("The signed command expired before it ran.", "Re-issue it from the console."),
            Code::RemoteReplay => ("The same command body was already seen.", "No action needed; it was not run twice."),
            Code::RemoteBusy => ("Another copy of this command is already running.", "Wait for it to finish, then retry."),
            Code::RemoteSeal => ("The reply could not be sealed for the console.", "Re-issue the command."),
            Code::RemoteResultDropped => ("The result was too large to return in full.", "Use goethe status locally for the full detail."),
            Code::RemoteDbOpen => ("The local state database could not be opened for a console command.", "Check disk space and permissions on the goethe home, then retry."),
            Code::RemoteStorage => ("The command's outcome could not be saved locally.", "Check disk space in the goethe home."),
            Code::RemoteInterrupted => ("goethed stopped or restarted before this command finished.", "Re-issue it from the console."),
            Code::RemoteActionFailed => ("The requested action itself failed.", "Read the detail in the error message."),
            Code::RemoteSnapshot => ("Building the status snapshot for the console failed.", "Run goethe status locally to see the underlying error."),
            Code::AskRan => ("goethe ask ran a suggested command.", "No action needed; informational."),
            Code::AskChanged => ("goethe ask's suggestion was edited before running.", "No action needed; informational."),
            Code::AskDropped => ("goethe ask's suggestion was declined.", "No action needed; informational."),
            Code::PrivateKeyUntrusted => ("A private key presented by the console link is not trusted.", "Re-link with goethe login; do not trust an unexpected link."),
            Code::CrashPanic => ("The process panicked.", "Check the detail and file a bug with the frames shown."),
            Code::CrashRestart => ("goethed did not stop cleanly last run.", "Check system logs for what killed it (OOM killer, power loss)."),
            Code::EngineExit => ("An engine process exited while serving.", "Check the engine log path in the detail."),
            Code::EngineOom => ("An engine process ran out of memory: SIGKILL (usually the kernel OOM killer, host RAM) or a CUDA out-of-memory error in its log (GPU memory).", "Lower --ctx or --max-conc, or free GPU/host memory."),
            Code::GatewayUpstream => ("The gateway could not reach the engine it was proxying to.", "Check the engine is still running (goethe status) and its log."),
            Code::UpdateFailed => ("goethe update failed.", "Read the detail; retry, or run goethe update --check to see what changed."),
            Code::ShareOpen => ("Opening public sharing failed.", "Read the detail; check the port and allowed addresses."),
            Code::DoctorExposure => ("The gateway's public exposure could not be read.", "Run goethe api expose to see bind, port and allowlist."),
            Code::DoctorCuda => ("CUDA versions used by the driver, the Python engine env and llama.cpp could not be read or disagree.", "Run goethe doctor --fix, or reinstall the mismatched engine."),
            Code::DoctorJit => ("A small CUDA op failed to run in the engine's Python environment (goethe doctor --deep).", "Check the CUDA toolkit and driver match (goethe doctor --fix), or reinstall the engine layer."),
        }
    }

    pub fn for_check(name: &str) -> Option<Code> {
        // A doctor row's code is its fixed name in capitals.
        let want: String = name.chars().map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_uppercase() } else { '_' }).collect();
        Code::ALL.iter().copied().find(|c| c.label().strip_prefix("DOCTOR_") == Some(want.as_str()))
    }
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Event {
    pub t: i64,
    pub code: String,
    pub v: String,
    pub component: String,
    pub detail: String,
}

pub fn set_component(c: &'static str) {
    // The component of this process's rows (cli for goethe, daemon for goethed) where the code names none.
    let _ = PROCESS.set(c);
}

fn component_of(code: &str) -> &'static str {
    match code {
        c if c.starts_with("INSTALL_") => "install",
        c if c.starts_with("DOCTOR_") => "doctor",
        c if c.starts_with("REMOTE_") => "remote",
        "ENGINE_EXIT" => "engine",
        "PRIVATE_KEY_UNTRUSTED" => "link",
        _ => PROCESS.get().copied().unwrap_or("cli"),
    }
}

pub fn record(code: Code, detail: &str) {
    // Best effort and never fatal: a failure that cannot be logged is still reported to the user as before.
    record_at(&log_home(), code, detail);
}

fn log_home() -> std::path::PathBuf {
    // The home whose log a failure goes to; unit tests use one temp home, never the developer's (a linked node would send the rows).
    if cfg!(test) {
        return std::env::temp_dir().join("goethe-core-unit-tests");
    }
    crate::paths::goethe_home()
}

pub fn record_at(home: &Path, code: Code, detail: &str) {
    // The same row in a named home, for goethed acting on a command.
    RECORDED.store(true, Ordering::Relaxed);
    let t = chrono::Utc::now().timestamp();
    let _ = append(home, t, code.label(), env!("CARGO_PKG_VERSION"), &crate::scrub::scrub(detail));
}

pub fn install_panic_hook() {
    // A panic in this binary writes CRASH_PANIC: the message and goethe's own frames, scrubbed (a closed stdout pipe is not a crash); the default hook still prints it.
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let message = info.payload().downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| info.payload().downcast_ref::<String>().cloned()).unwrap_or_default();
        if !message.starts_with("failed printing to std") {
            let trace = std::backtrace::Backtrace::force_capture().to_string();
            record(Code::CrashPanic, &panic_detail(&message, &trace));
        }
        previous(info);
    }));
}

pub fn daemon_started(home: &Path) {
    // goethed at start: a mark left by the last run means it did not stop cleanly (CRASH_RESTART); then this run's mark.
    let mark = home.join(RUNNING_MARK);
    if mark.exists() {
        record_at(home, Code::CrashRestart, "goethed started again after an unclean stop");
    }
    let _ = crate::paths::write_private(&mark, std::process::id().to_string().as_bytes());
}

pub fn daemon_stopped(home: &Path) {
    let _ = fs::remove_file(home.join(RUNNING_MARK));
}

fn panic_detail(message: &str, backtrace: &str) -> String {
    // The message, then the goethe frames of the backtrace as crate::module::function, without hashes, addresses or file paths.
    let frames: Vec<String> = backtrace
        .lines()
        .filter_map(|l| l.trim().split_once(": ").map(|(_, f)| f.trim()))
        .filter(|f| ["goethe::", "goethe_core::", "goethed::", "goethe_proto::"].iter().any(|p| f.starts_with(p)))
        .map(|f| f.rsplit_once("::h").filter(|(_, h)| h.len() == 16 && h.chars().all(|c| c.is_ascii_hexdigit())).map_or(f, |(name, _)| name).to_string())
        .filter(|f| !f.contains("errcode::install_panic_hook"))
        .take(PANIC_FRAMES)
        .collect();
    if frames.is_empty() { message.to_string() } else { format!("{message} | at {}", frames.join(" < ")) }
}


pub fn coded(code: Code, msg: String) -> String {
    // Logs the failure under its code and hands the message back, so a site reads `Err(coded(Code::X, format!(..)))`.
    record(code, &msg);
    msg
}

pub fn recorded() -> bool {
    RECORDED.load(Ordering::Relaxed)
}

fn append(home: &Path, t: i64, code: &str, v: &str, detail: &str) -> std::io::Result<()> {
    // The same failure (code and detail) once an hour (a doctor finding once a day), and one row per code and second, the key the console and the send cursor use; over the size cap the newest half stays.
    let path = home.join(FILE);
    let old = fs::read_to_string(&path).unwrap_or_default();
    let repeat = if code.starts_with("DOCTOR_") { DOCTOR_REPEAT_S } else { REPEAT_S };
    if rows(&old).any(|e| e.code == code && (e.t == t || (e.detail == detail && t - e.t < repeat))) {
        return Ok(());
    }
    fs::create_dir_all(home)?;
    let mut line = format!("{t}\t{code}\t{v}\t{}\t{detail}\n", component_of(code));
    if old.len() + line.len() > MAX_BYTES {
        let keep = old.len() / 2;
        let from = old.as_bytes()[keep..].iter().position(|&b| b == b'\n').map_or(old.len(), |i| keep + i + 1);
        line = format!("{}{line}", &old[from..]);
        crate::paths::write_private(&path, line.as_bytes())?;
        return Ok(());
    }
    fs::OpenOptions::new().create(true).append(true).mode(0o600).open(path)?.write_all(line.as_bytes())
}

fn rows(text: &str) -> impl Iterator<Item = Event> + '_ {
    // t, code, v, component, detail; a line with four fields (install.sh, or a goethe before components) takes its code's component. Lines that do not parse (a half-written one) are skipped.
    text.lines().filter_map(|l| {
        let f: Vec<&str> = l.splitn(5, '\t').collect();
        let (component, detail) = match f.len() {
            5 if COMPONENTS.contains(&f[3]) => (f[3].to_string(), f[4].to_string()),
            4 => (component_of(f[1]).to_string(), f[3].to_string()),
            _ => return None,
        };
        Some(Event { t: f[0].parse().ok()?, code: f[1].to_string(), v: f[2].to_string(), component, detail })
    })
}

pub fn last(home: &Path, n: usize) -> Vec<Event> {
    // The newest n recorded errors, oldest first: the block goethe doctor --report pastes.
    let text = fs::read_to_string(home.join(FILE)).unwrap_or_default();
    let mut v: Vec<Event> = rows(&text).collect();
    let cut = v.len().saturating_sub(n);
    v.split_off(cut)
}

pub fn pending(home: &Path, after: &(i64, String)) -> Vec<Event> {
    // The oldest unsent rows, at most SEND_MAX per heartbeat, ordered by (time, code): a row's key, since a code is logged at most once a second, so a second with many rows (one doctor run) is never cut.
    let text = fs::read_to_string(home.join(FILE)).unwrap_or_default();
    let mut rows: Vec<Event> = rows(&text).filter(|e| (e.t, &e.code) > (after.0, &after.1)).collect();
    rows.sort_by(|a, b| (a.t, &a.code).cmp(&(b.t, &b.code)));
    rows.truncate(SEND_MAX);
    for r in &mut rows {
        r.detail = crate::scrub::scrub(&r.detail);
    }
    rows
}

pub fn sent_to(con: &rusqlite::Connection) -> (i64, String) {
    crate::db::setting(con, SENT_KEY).and_then(|v| v.split_once(' ').and_then(|(t, code)| Some((t.parse().ok()?, code.to_string())))).unwrap_or((0, String::new()))
}

pub fn mark_sent(home: &Path, last: &Event) {
    // The console has every row up to and including `last`.
    if let Ok(con) = crate::db::open(home) {
        let _ = crate::db::set_setting(&con, SENT_KEY, &format!("{} {}", last.t, last.code));
    }
}

#[cfg(test)]
fn docs_table() -> String {
    // docs/errors.md's body: one row per code, generated from Code::meaning so the table can never drift from the enum.
    let mut out = String::from("# Error codes\n\nGenerated from `crates/core/src/errcode.rs`; do not edit by hand. Regenerate with `cargo test -p goethe-core --lib errcode::tests::write_docs_errors_md -- --ignored` after changing a code, then commit the diff.\n\n| Code | Meaning | Next step |\n| --- | --- | --- |\n");
    for c in Code::ALL {
        let (meaning, next) = c.meaning();
        out.push_str(&format!("| `{}` | {meaning} | {next} |\n", c.label()));
    }
    out
}

pub fn explain(code: &str) -> Option<String> {
    // What `goethe doctor --explain CODE` prints: looked up by label, case-insensitive.
    let upper = code.to_ascii_uppercase();
    let c = Code::ALL.iter().copied().find(|c| c.label() == upper)?;
    let (meaning, next) = c.meaning();
    Some(format!("{}\n{meaning}\nNext step: {next}", c.label()))
}

#[cfg(test)]
mod tests {
    use super::*;


    #[test]
    fn unit_tests_log_into_their_own_temp_home() {
        assert!(log_home().starts_with(std::env::temp_dir()), "{}", log_home().display());
        assert_ne!(log_home(), crate::paths::goethe_home(), "a test failure never lands in a real home's log");
    }

    #[test]
    fn labels_are_unique_and_shout() {
        let mut seen = std::collections::HashSet::new();
        for c in Code::ALL {
            assert!(seen.insert(c.label()), "{} twice", c.label());
            assert!(c.label().chars().all(|ch| ch.is_ascii_uppercase() || ch == '_'), "{}", c.label());
        }
    }

    #[test]
    fn install_sh_uses_exactly_the_install_labels() {
        let sh = fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../cdn/install.sh")).unwrap();
        for c in Code::ALL.iter().filter(|c| c.label().starts_with("INSTALL_")) {
            assert!(sh.contains(&format!("die {} ", c.label())), "{} unused in install.sh", c.label());
        }
        for w in sh.split_whitespace().filter(|w| w.starts_with("INSTALL_") && w.chars().all(|c| c.is_ascii_uppercase() || c == '_')) {
            assert!(Code::ALL.iter().any(|c| c.label() == w), "{w} is not a code");
        }
    }

    #[test]
    #[ignore]
    fn write_docs_errors_md() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../../docs/errors.md");
        fs::write(path, docs_table()).unwrap();
    }

    #[test]
    fn docs_errors_md_is_current() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../../docs/errors.md");
        let on_disk = fs::read_to_string(path).unwrap_or_default();
        assert_eq!(on_disk, docs_table(), "docs/errors.md is stale; regenerate it from Code::meaning (see the file's own header) and commit");
    }

    #[test]
    fn explain_covers_every_code() {
        for c in Code::ALL {
            assert!(explain(c.label()).unwrap().contains(c.label()));
        }
        assert!(explain("not_a_code").is_none());
    }

    #[test]
    fn the_same_failure_is_logged_once_an_hour_and_different_ones_each() {
        let h = tempfile::tempdir().unwrap();
        append(h.path(), 1000, "CMD_FAILED", "1.0", "login").unwrap();
        append(h.path(), 1500, "CMD_FAILED", "1.0", "install").unwrap();
        append(h.path(), 1500, "CMD_FAILED", "1.0", "load").unwrap();
        append(h.path(), 1600, "CMD_FAILED", "1.0", "login").unwrap();
        append(h.path(), 1600, "ENV_FIX", "1.0", "x").unwrap();
        append(h.path(), 1000 + REPEAT_S, "CMD_FAILED", "1.0", "login").unwrap();
        let text = fs::read_to_string(h.path().join(FILE)).unwrap();
        let got: Vec<(i64, String)> = rows(&text).map(|e| (e.t, e.detail)).collect();
        assert_eq!(got, [(1000, "login".into()), (1500, "install".into()), (1600, "x".into()), (1000 + REPEAT_S, "login".into())]);
    }

    #[test]
    fn the_log_stays_under_its_cap_and_keeps_the_newest() {
        let h = tempfile::tempdir().unwrap();
        for i in 0..2000 {
            append(h.path(), i * REPEAT_S, "ENV_DEPS", "1.0", &"x".repeat(100)).unwrap();
        }
        let text = fs::read_to_string(h.path().join(FILE)).unwrap();
        assert!(text.len() <= MAX_BYTES);
        assert_eq!(rows(&text).last().unwrap().t, 1999 * REPEAT_S);
    }

    #[test]
    fn the_cap_cuts_on_a_line_even_inside_non_ascii_text() {
        let h = tempfile::tempdir().unwrap();
        for i in 0..2000 {
            append(h.path(), i * REPEAT_S, "ENV_DEPS", "1.0", &"\u{e9}".repeat(50)).unwrap();
        }
        let text = fs::read_to_string(h.path().join(FILE)).unwrap();
        assert!(text.len() <= MAX_BYTES && rows(&text).all(|e| e.detail.chars().all(|c| c == '\u{e9}')));
    }

    #[test]
    fn last_keeps_the_newest_n_oldest_first() {
        let h = tempfile::tempdir().unwrap();
        for i in 1..=25 {
            append(h.path(), i, &format!("C{i}"), "1.0", "d").unwrap();
        }
        let got = last(h.path(), 20);
        assert_eq!((got.len(), got.first().unwrap().t, got.last().unwrap().t), (20, 6, 25));
        assert_eq!(last(h.path(), 100).len(), 25, "never more than what is logged");
    }

    #[test]
    fn pending_sends_oldest_first_after_the_cursor() {
        let h = tempfile::tempdir().unwrap();
        for i in 1..=25 {
            append(h.path(), i, &format!("C{i}"), "1.0", "d").unwrap();
        }
        let got = pending(h.path(), &(3, "C3".into()));
        assert_eq!((got.len(), got[0].t, got[SEND_MAX - 1].t), (SEND_MAX, 4, 23));
    }

    #[test]
    fn a_second_with_more_rows_than_one_heartbeat_takes_is_sent_whole() {
        let h = tempfile::tempdir().unwrap();
        for i in 0..SEND_MAX + 5 {
            append(h.path(), 7, &format!("DOCTOR_{i:02}"), "1.0", "d").unwrap();
        }
        let first = pending(h.path(), &(0, String::new()));
        let last = first.last().unwrap();
        let rest = pending(h.path(), &(last.t, last.code.clone()));
        assert_eq!((first.len(), rest.len()), (SEND_MAX, 5));
    }

    #[test]
    fn rows_carry_their_component_and_a_scrubbed_detail() {
        let h = tempfile::tempdir().unwrap();
        record_at(h.path(), Code::ModelLoad, "engine died on 10.1.2.3 reading /srv/models/x with hf_abc");
        record_at(h.path(), Code::DoctorDisk, "disk full");
        std::fs::OpenOptions::new().append(true).open(h.path().join(FILE)).unwrap().write_all(b"5\tINSTALL_DOWNLOAD\t0.4.1\tcould not download https://pkg.example/x\n").unwrap();
        let text = fs::read_to_string(h.path().join(FILE)).unwrap();
        assert!(!text.contains("10.1.2.3") && !text.contains("/srv/models") && !text.contains("hf_abc"), "scrubbed before it is written: {text}");
        let got: Vec<(String, String, String)> = pending(h.path(), &(0, String::new())).into_iter().map(|e| (e.code, e.component, e.detail)).collect();
        assert_eq!(
            got,
            [
                ("INSTALL_DOWNLOAD".into(), "install".into(), "could not download https://<host>".into()),
                ("DOCTOR_DISK".into(), "doctor".into(), "disk full".into()),
                ("MODEL_LOAD".into(), "cli".into(), "engine died on <ip> reading <path> with <secret>".into()),
            ],
            "a row install.sh wrote is scrubbed when it is sent"
        );
        let row = serde_json::to_value(&pending(h.path(), &(0, String::new()))[0]).unwrap();
        let keys: Vec<&String> = row.as_object().unwrap().keys().collect();
        assert_eq!(keys, ["code", "component", "detail", "t", "v"]);
        assert!(COMPONENTS.contains(&component_of("ENGINE_EXIT")) && component_of("PRIVATE_KEY_UNTRUSTED") == "link");
    }

    #[test]
    fn a_doctor_finding_repeats_once_a_day_and_others_once_an_hour() {
        let h = tempfile::tempdir().unwrap();
        append(h.path(), 0, "DOCTOR_DISK", "1.0", "full").unwrap();
        append(h.path(), REPEAT_S, "DOCTOR_DISK", "1.0", "full").unwrap();
        append(h.path(), 0, "MODEL_LOAD", "1.0", "x").unwrap();
        append(h.path(), REPEAT_S - 1, "MODEL_LOAD", "1.0", "x").unwrap();
        append(h.path(), REPEAT_S, "MODEL_LOAD", "1.0", "x").unwrap();
        let text = fs::read_to_string(h.path().join(FILE)).unwrap();
        let got: Vec<(i64, String)> = rows(&text).map(|e| (e.t, e.code)).collect();
        assert_eq!(got, [(0, "DOCTOR_DISK".into()), (0, "MODEL_LOAD".into()), (REPEAT_S, "MODEL_LOAD".into())]);
    }

    #[test]
    fn a_daemon_that_did_not_stop_cleanly_is_reported_once_it_starts_again() {
        let h = tempfile::tempdir().unwrap();
        daemon_started(h.path());
        daemon_stopped(h.path());
        daemon_started(h.path());
        assert!(!fs::read_to_string(h.path().join(FILE)).unwrap_or_default().contains("CRASH_RESTART"), "a clean stop");
        daemon_started(h.path());
        let rows: Vec<Event> = pending(h.path(), &(0, String::new()));
        assert_eq!(rows.iter().map(|e| e.code.as_str()).collect::<Vec<_>>(), ["CRASH_RESTART"]);
    }

    #[test]
    fn a_panic_report_keeps_the_message_and_goethe_frames_only() {
        let bt = "   0: std::backtrace::Backtrace::force_capture\n             at /rustc/abc/library/std/src/backtrace.rs:312:13\n   1: goethe_core::errcode::install_panic_hook::{{closure}}\n   2: goethe_core::snapshot::Collector::build::h0123456789abcdef\n             at /home/u/goethe/crates/core/src/snapshot.rs:10:5\n   3: goethed::main\n   4: core::ops::function::FnOnce::call_once\n";
        assert_eq!(panic_detail("index out of bounds", bt), "index out of bounds | at goethe_core::snapshot::Collector::build < goethed::main");
        assert_eq!(panic_detail("boom", ""), "boom");
    }
}
