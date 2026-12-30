// Error codes and ask's outcomes: stable labels (the install script writes the INSTALL_ ones itself; a test keeps both equal), the log at <home>/errors.log (scrubbed by the log scrubber), and the rows sent to Goethe: with the heartbeat on a linked node, to the public error endpoint on any other machine (GOETHE_NO_ERROR_REPORTS=1 turns that off).

use serde::Serialize;
use std::fs;
use std::io::Write;
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime};

const FILE: &str = "errors.log";
pub(crate) const MAX_BYTES: usize = 64 * 1024;
const REPEAT_S: i64 = 3_600;
const DOCTOR_REPEAT_S: i64 = 86_400;
const PANIC_FRAMES: usize = 12;
const SEND_MAX: usize = 20;
const SENT_KEY: &str = "errors_sent_t";
const RUNNING_MARK: &str = "goethed.running";
pub const REPORTS_OFF: &str = "GOETHE_NO_ERROR_REPORTS";
const REPORT_BACKOFF_BASE: Duration = Duration::from_secs(60);
const REPORT_BACKOFF_MAX: Duration = Duration::from_secs(600);

#[derive(Default)]
struct ReportState {
    seen_mtime: Option<SystemTime>,
    next_retry: Option<Instant>,
    failures: u32,
}

static REPORTED: Mutex<ReportState> = Mutex::new(ReportState { seen_mtime: None, next_retry: None, failures: 0 });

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
    InstallDowngrade = "INSTALL_DOWNGRADE",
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
    EngineTimeout = "ENGINE_TIMEOUT",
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
    DoctorCompletion = "DOCTOR_COMPLETION",
    DoctorCudaKernel = "DOCTOR_CUDA_KERNEL",
    UpstreamUrl = "UPSTREAM_URL",
    UpstreamDown = "UPSTREAM_DOWN",
    UpstreamKey = "UPSTREAM_KEY",
    UpstreamModels = "UPSTREAM_MODELS",
    UpstreamRoute = "UPSTREAM_ROUTE",
    UpstreamClash = "UPSTREAM_CLASH",
    DoctorAttached = "DOCTOR_ATTACHED",
    LaunchModel = "LAUNCH_MODEL",
    LaunchAgent = "LAUNCH_AGENT",
}

impl Code {
    pub fn meaning(self) -> (&'static str, &'static str) {
        // (what happened, what to do next): the pair docs/errors.md and `goethe doctor --explain` print. The error's own text names the specific cause; this is the general step.
        match self {
            Code::InstallArgs => ("The installer got an argument it does not know or a bad value (such as --version).", "Run install.sh with no arguments, or with a published version such as --version 0.3.23."),
            Code::InstallOs => ("This system is not supported: goethe runs on Linux, WSL2 and macOS 14 or newer.", "Install on Linux, WSL2 or macOS 14 (Sonoma) or newer."),
            Code::InstallArch => ("This CPU is not supported: goethe needs x86_64 or aarch64 (Apple Silicon on a Mac).", "Install on an x86_64 or aarch64 machine."),
            Code::InstallGlibc => ("The C library is not glibc, or its version is too old.", "Use a newer glibc distribution, or the container image."),
            Code::InstallTools => ("A tool the installer needs (such as curl, tar or openssl) is missing.", "Install the tools the error names with the package manager, then run the installer again."),
            Code::InstallUrl => ("GOETHE_PKG_URL is not https://, file:// or a loopback http address.", "Unset GOETHE_PKG_URL, or point it at an https:// or file:// package."),
            Code::InstallNoKey => ("This install.sh has no release key in it.", "Use the installer from https://goethe.sh/install."),
            Code::InstallDownload => ("A file of the package could not be downloaded.", "Check access to pkg.goethe.sh (proxy, firewall) and run the installer again."),
            Code::InstallSignature => ("The package list is not signed by a Goethe release key, or a file does not match it; nothing was installed.", "Do not run the files; install again from https://goethe.sh/install. Report it if it repeats."),
            Code::InstallNoBuild => ("This release has no goethe build for this platform.", "Install on a supported platform (Linux x86_64 or aarch64, macOS on Apple Silicon)."),
            Code::InstallBinary => ("The downloaded goethe did not start on this machine.", "Run the installer again; report it with the error text if it repeats."),
            Code::InstallDowngrade => ("The package host offers a goethe release older than the installed one (or one that cannot be ordered against it); nothing was installed.", "Run the installer again later; to install that release on purpose, pin it with --version VERSION or set GOETHE_ALLOW_DOWNGRADE=1."),
            Code::ModelDownload => ("A model file could not be downloaded or failed its checksum.", "Check access to Hugging Face and retry; a gated repo needs a token from an account that was granted access (--hf-token or HF_TOKEN)."),
            Code::ModelFiles => ("The model has no usable files: no config.json, no weights, or a format goethe does not serve.", "Check the model id and that its repo has config.json and .safetensors or .gguf weights."),
            Code::ModelFit => ("The model does not fit this machine's GPU memory or the requested context.", "Pick a smaller model or quantization, or lower --ctx; goethe models recommend lists what fits."),
            Code::ModelPack => ("No kernel pack or runtime serves this model on this GPU.", "Follow the error: another --engine, or a model with a pack for this GPU."),
            Code::ModelLoad => ("The engine did not load the model.", "Read the engine log the error names; lower --ctx or --max-conc if it ran out of memory."),
            Code::EnvDeps => ("A layer of goethe's Python environment could not be installed.", "Check disk space and access to pkg.goethe.sh, then run the install again."),
            Code::EnvFix => ("goethe doctor --fix could not apply a fix (driver, CUDA compatibility, compiler or ffmpeg).", "Run the command it printed by hand, then run goethe doctor again."),
            Code::CmdFailed => ("A command failed for a reason that has no code of its own.", "Read the error text."),
            Code::DoctorHardware => ("No GPU goethe can use was found.", "Check the GPU is visible (nvidia-smi on Linux); models can still run on CPU with llama.cpp."),
            Code::DoctorDriver | Code::DoctorNvidiaDriver => ("The NVIDIA driver is missing, not loaded, or older than 580.", "Run goethe doctor --fix, or install driver 580 or newer (on WSL, on Windows)."),
            Code::DoctorConsole => ("The console link has a problem: revoked, or the last heartbeat failed.", "Run goethe login again, or check access to goethe.sh."),
            Code::DoctorGlibc => ("The system glibc is too old for the engines.", "Use a newer distribution, or the container image."),
            Code::DoctorNginx => ("The gateway (nginx) is missing, failed its config test, or did not start.", "Read the error, then run goethe up; goethe logs gateway shows nginx's own messages."),
            Code::DoctorGoetheHome => ("The goethe folder is missing or cannot be written.", "Check the owner and permissions of ~/.goethe (or GOETHE_HOME)."),
            Code::DoctorDisk => ("Little disk space is left for models.", "Free space, or remove models with goethe remove."),
            Code::DoctorRam => ("Little host memory is free; engines need it while loading.", "Stop other programs or unload models."),
            Code::DoctorStateDb => ("goethe's state database is on a network filesystem, or its filesystem cannot be read.", "Set GOETHE_HOME to a folder on a local disk."),
            Code::DoctorEnvironment => ("How goethed is kept running here needs a look (container or no systemd).", "Follow the goethe doctor row, for example add goethed to the container's start command."),
            Code::DoctorCloud => ("A cloud provider was detected; its port mapping decides who reaches the gateway.", "Open or map the gateway port as the goethe doctor row says."),
            Code::DoctorPyEnv => ("goethe's Python environment is incomplete.", "Install a model again (goethe install MODEL); it restores the missing layer."),
            Code::DoctorPorts => ("A port goethe needs is taken by another program.", "Stop that program, or move goethe with GOETHE_MUX_PORT, GOETHE_PUBLIC_PORT or GOETHE_ENGINE_PORTS."),
            Code::DoctorGoethed => ("goethed is not running.", "Run goethe up."),
            Code::DoctorGateway => ("Nothing answers on the gateway port.", "Run goethe up; goethe logs gateway shows why it stopped."),
            Code::DoctorNetwork => ("The gateway follows a network interface that has no address now, or its clients are not on the allowlist.", "Reconnect the interface, or run goethe api expose again."),
            Code::DoctorTls => ("The gateway's certificate is missing, unreadable or expired.", "Run goethe up; goethe makes a new self-signed certificate when it is missing or its names changed."),
            Code::DoctorHuggingface => ("Hugging Face is not reachable from this machine.", "Check DNS, proxy and firewall access to huggingface.co (or HF_ENDPOINT)."),
            Code::DoctorRegistry => ("The signed model registry could not be fetched or verified.", "Check access to pkg.goethe.sh and retry."),
            Code::DoctorCompiler => ("No working C++ compiler for the engines' just-in-time kernels.", "Run goethe doctor --fix."),
            Code::DoctorFfmpeg => ("The ffmpeg libraries audio and video models need are missing.", "Run goethe doctor --fix."),
            Code::DoctorAskModel => ("The model goethe ask uses is missing or damaged.", "Run goethe update."),
            Code::DoctorLlamaCpp => ("The llama.cpp engine is missing or damaged.", "Install a GGUF model again (goethe install MODEL); it downloads llama.cpp."),
            Code::DoctorExposure => ("The gateway's exposure settings (allowlist) could not be read.", "Run goethe api expose to see the bind, port and allowlist; check the goethe folder's permissions."),
            Code::DoctorCuda => ("The CUDA versions of the driver, the Python engines and llama.cpp could not be read.", "Run goethe doctor --fix if the driver row fails; otherwise informational."),
            Code::DoctorCompletion => ("A loaded model did not answer a one-token request.", "Read the engine log (goethe logs), then unload and load the model again."),
            Code::RemoteActionUnknown => ("This goethe does not run that action from the console.", "Update goethe on the node."),
            Code::RemoteArgs => ("The node refused the command's arguments; something changed on the node itself.", "Reload the console and send it again."),
            Code::RemoteWrongNode => ("The command was signed for another node or workspace, or this node is not linked.", "Reload the console and send it again."),
            Code::RemoteSig => ("The command's signature did not verify on the node.", "Send it again from the console, signed by a key pinned on this node."),
            Code::RemoteKeyUnknown => ("The signer's key is not pinned on this node.", "Pin it: link the node from that person's console session, or use a pairing from the console."),
            Code::RemoteKeyCap => ("The signer's key is pinned with a lower capability than the action needs.", "Have a person with the right capability send it."),
            Code::RemotePolicy => ("Remote commands are off on this node.", "On the node, run goethe remote on."),
            Code::RemoteExpired => ("The command expired before it reached the node, or the clocks disagree.", "Check the clocks, then send it again."),
            Code::RemoteReplay => ("A command id was used again with a different body; it was refused.", "Send it again from the console (a new id)."),
            Code::RemoteBusy => ("The node is already running a command of this kind.", "Wait for it to finish."),
            Code::RemoteSeal => ("The node's sealing key could not be read or made, so sealed arguments and replies cannot be opened.", "Check the goethe folder's disk space and permissions on the node."),
            Code::RemoteResultDropped => ("The result was too large to send back in full.", "Ask for less, or run the command on the node."),
            Code::RemoteDbOpen => ("The node's state database could not be opened for a console command.", "Check disk space and permissions of the goethe folder, then send it again."),
            Code::RemoteStorage => ("The command's outcome could not be saved on the node.", "Check disk space and permissions of the goethe folder."),
            Code::RemoteInterrupted => ("goethed stopped before the command finished.", "Check goethe status on the node, then send it again."),
            Code::RemoteActionFailed => ("The action ran on the node and failed.", "Read the error text; run the same command on the node to see it in full."),
            Code::RemoteSnapshot => ("The node could not build its status for the console.", "Run goethe status on the node to see the error."),
            Code::AskRan => ("goethe ask ran the suggested command.", "None: a record."),
            Code::AskChanged => ("The goethe ask suggestion was edited before it ran.", "None: a record."),
            Code::AskDropped => ("The goethe ask suggestion was not run.", "None: a record."),
            Code::PrivateKeyUntrusted => ("The console offered a workspace encryption key not signed by a key pinned on this node, so private details are not sent.", "Nothing leaks. Link the node again from a workspace owner's or admin's console session."),
            Code::CrashPanic => ("goethe or goethed stopped on an internal error.", "Report it with goethe doctor --report."),
            Code::CrashRestart => ("goethed did not stop cleanly last time (killed, power loss, out of memory).", "Check the system log for what stopped it."),
            Code::EngineExit => ("An engine exited while serving.", "Read the engine log the error names; goethed restarts the model."),
            Code::EngineOom => ("An engine ran out of memory: killed by the system (host memory) or a CUDA out-of-memory error (GPU memory).", "Lower --ctx or --max-conc, or free host or GPU memory, then load the model again."),
            Code::EngineTimeout => ("goethe-engine did not answer a pack or index check within its time limit and was stopped.", "Run goethe doctor --deep to test the GPU and driver, then run the command again; report it with goethe doctor --report if it repeats."),
            Code::GatewayUpstream => ("The gateway could not reach a model's engine.", "Check goethe status; read the engine log if the model is not running."),
            Code::UpdateFailed => ("goethe update did not finish; the binaries it replaced were rolled back.", "Read the error, then run goethe update again (goethe update --check shows what would change)."),
            Code::ShareOpen => ("Public sharing could not be opened.", "Read the error: a free port, a non-admin key and allowed addresses are needed."),
            Code::UpstreamUrl => ("goethe attach got an address that is not plain http to this machine or a private network (loopback, 10/8, 172.16/12, 192.168/16, 100.64/10, fc00::/7).", "Use the engine's plain http address on this machine or a private network; https and public addresses are not supported."),
            Code::UpstreamDown => ("An attached engine did not answer.", "Start the engine again; goethe ps shows UP once it answers, with no new attach."),
            Code::UpstreamKey => ("An attached engine asks for an API key.", "Bind the engine to 127.0.0.1 without a key, or wait for upstream-key support."),
            Code::UpstreamModels => ("An engine did not list its models at /v1/models in the OpenAI shape, or listed none.", "Load a model in the engine, then run goethe attach again."),
            Code::UpstreamRoute => ("An attached engine does not answer this API route (or any of the gateway's).", "Use a route goethe attach listed for it, or serve the model with goethe install."),
            Code::UpstreamClash => ("The attach name, or a model id it would register, is already taken.", "Attach under another name, or goethe detach the old one first."),
            Code::DoctorAttached => ("An attached engine is down, or also listens on a network address without a key.", "Start it again; bind it to 127.0.0.1 so only goethe reaches it."),
            Code::DoctorCudaKernel => ("One small CUDA operation failed in the engines' Python environment (goethe doctor --deep).", "Run goethe doctor --fix if the driver row fails; otherwise install a model again (goethe install MODEL) to restore the engine layer."),
            Code::LaunchModel => ("goethe launch found no single loaded model to run on: none is loaded, several are, or the one named is not.", "Load one with goethe load MODEL, or name a loaded model: goethe launch AGENT MODEL."),
            Code::LaunchAgent => ("The agent or command goethe launch was asked to run is not on PATH or did not start.", "Install the agent yourself (goethe does not), then run goethe launch again."),
        }
    }

    pub fn for_check(name: &str) -> Option<Code> {
        // A doctor row's code is its fixed name in capitals; a per-model row (completion:MODEL) uses the part before the colon.
        let name = name.split(':').next().unwrap_or(name);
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
    record_with_wake(home, code, detail, crate::client::link::state_changed);
}

fn record_with_wake(home: &Path, code: Code, detail: &str, wake: impl FnOnce()) {
    // Delivery is woken only after a new row has been persisted.
    RECORDED.store(true, Ordering::Relaxed);
    let t = chrono::Utc::now().timestamp();
    if matches!(append(home, t, code.label(), env!("CARGO_PKG_VERSION"), &crate::scrub::scrub(detail)), Ok(true)) {
        wake();
    }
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

fn append(home: &Path, t: i64, code: &str, v: &str, detail: &str) -> std::io::Result<bool> {
    // The same failure (code and detail) once an hour (a doctor finding once a day), and one row per code and second, the key the console and the send cursor use; over the size cap the newest half stays.
    let path = home.join(FILE);
    let old = fs::read_to_string(&path).unwrap_or_default();
    let repeat = if code.starts_with("DOCTOR_") { DOCTOR_REPEAT_S } else { REPEAT_S };
    if rows(&old).any(|e| e.code == code && (e.t == t || (e.detail == detail && t - e.t < repeat))) {
        return Ok(false);
    }
    fs::create_dir_all(home)?;
    let mut line = format!("{t}\t{code}\t{v}\t{}\t{detail}\n", component_of(code));
    if old.len() + line.len() > MAX_BYTES {
        let keep = old.len() / 2;
        let from = old.as_bytes()[keep..].iter().position(|&b| b == b'\n').map_or(old.len(), |i| keep + i + 1);
        line = format!("{}{line}", &old[from..]);
        crate::paths::write_private(&path, line.as_bytes())?;
        return Ok(true);
    }
    fs::OpenOptions::new().create(true).append(true).mode(0o600).open(path)?.write_all(line.as_bytes())?;
    Ok(true)
}

fn rows(text: &str) -> impl Iterator<Item = Event> + '_ {
    // t, code, v, component, detail; a line with four fields (the install script, or a goethe before components) takes its code's component. Lines that do not parse (a half-written one) are skipped.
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

const ALLOWED_CLI_CMDS: &[&str] = &[
    "api", "ask", "attach", "completion", "config", "container", "detach", "doctor", "down", "goethe",
    "gpu", "install", "learn", "load", "login", "logout", "logs", "metrics", "models", "ps", "receipt",
    "remote", "remove", "run", "setup", "start", "status", "trace", "unload", "up", "update",
];

pub fn upload_detail(code: &str, detail: &str) -> String {
    // Uploads carry only allowlisted structured metadata; free-text diagnostics stay in local errors.log.
    match code {
        "CMD_FAILED" if ALLOWED_CLI_CMDS.contains(&detail.trim()) => detail.trim().to_string(),
        "CRASH_RESTART" => "goethed started again after an unclean stop".to_string(),
        "PRIVATE_KEY_UNTRUSTED" => detail
            .strip_prefix("workspace key version ")
            .and_then(|rest| rest.split_once(" refused"))
            .filter(|(ver, _)| !ver.is_empty() && ver.chars().all(|c| c.is_ascii_digit()))
            .map(|(ver, _)| format!("workspace key version {ver} refused"))
            .unwrap_or_default(),
        _ => String::new(),
    }
}

pub fn pending(home: &Path, after: &(i64, String)) -> Vec<Event> {
    // The oldest unsent rows, at most SEND_MAX per heartbeat, ordered by (time, code), with upload detail restricted to allowlisted structured metadata.
    let text = fs::read_to_string(home.join(FILE)).unwrap_or_default();
    let acknowledged = |code: &str| after.1.split(',').any(|sent| sent == code);
    let mut rows: Vec<Event> = rows(&text).filter(|e| e.t > after.0 || (e.t == after.0 && !acknowledged(&e.code))).collect();
    rows.sort_by(|a, b| (a.t, &a.code).cmp(&(b.t, &b.code)));
    rows.truncate(SEND_MAX);
    for r in &mut rows {
        r.detail = upload_detail(&r.code, &r.detail);
    }
    rows
}

pub fn sent_to(con: &rusqlite::Connection) -> (i64, String) {
    crate::db::setting(con, SENT_KEY).and_then(|v| v.split_once(' ').and_then(|(t, code)| Some((t.parse().ok()?, code.to_string())))).unwrap_or((0, String::new()))
}

pub fn mark_sent(home: &Path, batch: &[Event]) {
    // All acknowledged codes in the boundary second are retained, including late arrivals.
    let Some(last) = batch.last() else { return };
    let Ok(mut con) = crate::db::open(home) else { return };
    let Ok(tx) = con.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate) else { return };
    let (time, sent) = sent_to(&tx);
    if time > last.t {
        return;
    }
    let mut codes: std::collections::BTreeSet<&str> = batch.iter().filter(|e| e.t == last.t).map(|e| e.code.as_str()).collect();
    if time == last.t {
        codes.extend(sent.split(',').filter(|code| !code.is_empty()));
    }
    let value = format!("{} {}", last.t, codes.into_iter().collect::<Vec<_>>().join(","));
    if crate::db::set_setting(&tx, SENT_KEY, &value).is_ok() {
        let _ = tx.commit();
    }
}

fn reports_off_for(env_val: Option<&str>, env_file: &str) -> bool {
    // Any opt-out wins: env GOETHE_NO_ERROR_REPORTS=1 OR saved GOETHE_HOME/goethe.env opt-out disables uploads.
    if env_val.is_some_and(|v| v.trim() == "1") {
        return true;
    }
    crate::paths::parse_env_file(env_file)
        .remove(REPORTS_OFF)
        .is_some_and(|v| v.trim() == "1")
}

pub fn reports_off() -> bool {
    reports_off_in(&crate::paths::goethe_home())
}

pub fn reports_off_in(home: &Path) -> bool {
    reports_off_with_env(home, std::env::var(REPORTS_OFF).ok().as_deref())
}

pub(crate) fn reports_off_with_env(home: &Path, env_val: Option<&str>) -> bool {
    let file = fs::read_to_string(home.join("goethe.env")).unwrap_or_default();
    reports_off_for(env_val, &file)
}

fn retry_delay(failures: u32) -> Duration {
    let shift = failures.saturating_sub(1).min(4);
    REPORT_BACKOFF_BASE.saturating_mul(1u32 << shift).min(REPORT_BACKOFF_MAX)
}

fn deliver_unlinked_with(
    home: &Path,
    state: &mut ReportState,
    now: Instant,
    disabled: bool,
    send_fn: impl FnOnce(&serde_json::Value) -> bool,
) -> bool {
    if disabled || crate::client::login::is_linked(home) {
        return false;
    }
    let Ok(modified) = fs::metadata(home.join(FILE)).and_then(|m| m.modified()) else { return false };
    if state.seen_mtime == Some(modified) || state.next_retry.is_some_and(|t| now < t) {
        return false;
    }
    let Ok(con) = crate::db::open(home) else { return false };
    let rows = pending(home, &sent_to(&con));
    if rows.is_empty() {
        state.seen_mtime = Some(modified);
        return false;
    }
    if send_fn(&report_body(&rows)) {
        mark_sent(home, &rows);
        state.seen_mtime = None;
        state.next_retry = None;
        state.failures = 0;
        true
    } else {
        state.failures = state.failures.saturating_add(1);
        state.next_retry = Some(now + retry_delay(state.failures));
        false
    }
}

pub fn report_unlinked(home: &Path) {
    // A machine without a console login sends its unsent rows (code, version, component, scrubbed detail, OS and CPU arch; nothing that names it) to the platform's public error endpoint; a linked node sends them with its heartbeat. REPORTED keeps errors.log's modified time and exponential retry backoff, so empty queues make no network calls and failed sends retry with backoff. Never fatal, never prints.
    if cfg!(test) {
        return;
    }
    let Ok(mut state) = REPORTED.lock() else { return };
    let Ok(base) = crate::client::link::platform_url() else { return };
    let url = format!("{base}/api/errors");
    deliver_unlinked_with(home, &mut state, Instant::now(), reports_off_in(home), |body| send(&url, body));
}

fn report_body(rows: &[Event]) -> serde_json::Value {
    let os = match std::env::consts::OS {
        "linux" if crate::host::is_wsl(&crate::host::sysroot()) => "wsl",
        o => o,
    };
    serde_json::json!({ "os": os, "arch": std::env::consts::ARCH, "errors": rows })
}

fn send(url: &str, body: &serde_json::Value) -> bool {
    // One POST; a 307 or 308 to an https address (goethe.sh to www) is followed once, with the same body.
    let agent = crate::net::agent_builder().redirects(0).timeout(Duration::from_secs(5)).build();
    let text = body.to_string();
    let post = |to: &str| agent.post(to).set("Content-Type", "application/json").send_string(&text).ok().map(|r| (r.status(), r.header("Location").map(String::from)));
    match post(url) {
        Some((307..=308, Some(to))) if to.starts_with("https://") => post(&to).is_some_and(|(s, _)| (200..300).contains(&s)),
        Some((s, _)) => (200..300).contains(&s),
        None => false,
    }
}

#[cfg(test)]
fn docs_table() -> String {
    // docs/errors.md's body: one row per code, generated from Code::meaning so the table can never drift from the enum.
    let mut out = String::from("# Error codes\n\nGenerated from the errcode module; do not edit by hand. Regenerate with `cargo test -p goethe-core --lib errcode::tests::write_docs_errors_md -- --ignored` after changing a code, then commit the diff.\n\n| Code | Meaning | Next step |\n| --- | --- | --- |\n");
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
        mark_sent(h.path(), &first);
        let rest = pending(h.path(), &sent_to(&crate::db::open(h.path()).unwrap()));
        assert_eq!((first.len(), rest.len()), (SEND_MAX, 5));
    }

    #[test]
    fn late_error_in_the_boundary_second_is_acknowledged_once() {
        let h = tempfile::tempdir().unwrap();
        let con = crate::db::open(h.path()).unwrap();
        append(h.path(), 42, "MODEL_FIT", "1", "first").unwrap();
        let first = pending(h.path(), &sent_to(&con));
        append(h.path(), 42, "CMD_FAILED", "1", "second").unwrap();
        mark_sent(h.path(), &first);
        let late = pending(h.path(), &sent_to(&con));
        assert_eq!(late.len(), 1);
        assert_eq!(late[0].code, "CMD_FAILED");
        mark_sent(h.path(), &late);
        mark_sent(h.path(), &first);
        assert!(pending(h.path(), &sent_to(&con)).is_empty());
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
                ("INSTALL_DOWNLOAD".into(), "install".into(), String::new()),
                ("DOCTOR_DISK".into(), "doctor".into(), String::new()),
                ("MODEL_LOAD".into(), "cli".into(), String::new()),
            ],
            "free-text error details stay in local errors.log and are omitted from uploads"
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

    #[test]
    fn a_report_names_no_machine_and_follows_one_redirect_to_https_only() {
        use std::io::{BufRead, BufReader, Read};
        fn serve(reply: &'static str) -> (String, std::thread::JoinHandle<String>) {
            let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let url = format!("http://{}", l.local_addr().unwrap());
            let h = std::thread::spawn(move || {
                let (s, _) = l.accept().unwrap();
                let mut r = BufReader::new(s.try_clone().unwrap());
                let (mut head, mut line, mut len) = (String::new(), String::new(), 0);
                while r.read_line(&mut line).unwrap() > 2 {
                    if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                        len = v.trim().parse().unwrap();
                    }
                    head.push_str(&line);
                    line.clear();
                }
                let mut body = vec![0; len];
                r.read_exact(&mut body).unwrap();
                (&s).write_all(reply.as_bytes()).unwrap();
                head + &String::from_utf8(body).unwrap()
            });
            (url, h)
        }
        let rows = vec![Event { t: 1, code: "MODEL_PACK".into(), v: "1.0.0".into(), component: "cli".into(), detail: "no pack for <host>".into() }];
        let body = report_body(&rows);
        assert_eq!(body.as_object().unwrap().keys().collect::<Vec<_>>(), ["arch", "errors", "os"], "nothing else about the machine");
        let (ok, seen) = serve("HTTP/1.1 204 No Content\r\nConnection: close\r\n\r\n");
        assert!(send(&format!("{ok}/api/errors"), &body));
        let req = seen.join().unwrap();
        assert!(req.starts_with("POST /api/errors") && req.contains("MODEL_PACK") && !req.to_ascii_lowercase().contains("authorization"), "{req}");
        let (moved, _h) = serve("HTTP/1.1 308 Permanent Redirect\r\nLocation: http://127.0.0.1:1/api/errors\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
        assert!(!send(&format!("{moved}/api/errors"), &body), "a redirect to plain http is not followed");
    }

    #[test]
    fn unlinked_delivery_skips_empty_batches_backs_off_and_advances_cursor_only_on_ack() {
        let h = tempfile::tempdir().unwrap();
        let mut state = ReportState::default();
        let t0 = Instant::now();
        let mut calls = 0usize;
        assert!(!deliver_unlinked_with(h.path(), &mut state, t0, false, |_| { calls += 1; true }));
        assert_eq!(calls, 0);

        for i in 1..=25 {
            append(h.path(), i, &format!("C{i}"), "1.0", "d").unwrap();
        }
        assert!(!deliver_unlinked_with(h.path(), &mut state, t0, true, |_| { calls += 1; true }));
        assert_eq!(calls, 0);

        assert!(!deliver_unlinked_with(h.path(), &mut state, t0, false, |_| { calls += 1; false }));
        assert_eq!(calls, 1);
        assert_eq!(state.failures, 1);
        assert_eq!(sent_to(&crate::db::open(h.path()).unwrap()), (0, String::new()));

        assert!(!deliver_unlinked_with(h.path(), &mut state, t0 + Duration::from_secs(30), false, |_| { calls += 1; true }));
        assert_eq!(calls, 1);

        assert!(!deliver_unlinked_with(h.path(), &mut state, t0 + Duration::from_secs(60), false, |_| { calls += 1; false }));
        assert_eq!(calls, 2);
        assert_eq!(state.failures, 2);
        assert_eq!(retry_delay(2), Duration::from_secs(120));

        let mut sent_batches = Vec::new();
        assert!(deliver_unlinked_with(h.path(), &mut state, t0 + Duration::from_secs(180), false, |body| {
            calls += 1;
            sent_batches.push(body["errors"].as_array().unwrap().len());
            true
        }));
        assert_eq!(calls, 3);
        assert_eq!(state.failures, 0);
        assert_eq!(sent_batches, vec![SEND_MAX]);
        assert_eq!(sent_to(&crate::db::open(h.path()).unwrap()), (20, "C20".into()));

        assert!(deliver_unlinked_with(h.path(), &mut state, t0 + Duration::from_secs(181), false, |body| {
            calls += 1;
            sent_batches.push(body["errors"].as_array().unwrap().len());
            true
        }));
        assert_eq!(sent_batches, vec![SEND_MAX, 5]);
        assert_eq!(sent_to(&crate::db::open(h.path()).unwrap()), (25, "C25".into()));

        assert!(!deliver_unlinked_with(h.path(), &mut state, t0 + Duration::from_secs(182), false, |_| { calls += 1; true }));
        assert_eq!(calls, 4);
    }

    #[test]
    fn error_payload_and_doctor_report_redact_synthetic_secrets_and_prompts() {
        let h = tempfile::tempdir().unwrap();
        let secrets = [
            "goethe_sk_live_0123456789abcdef0123456789",
            "hf_syntheticSecretToken1234567890",
            "sk-ant-api03-syntheticSecretValue1234567890",
            "alice@private-corp.example",
            "10.42.99.7",
            "/var/data/private-project/secret.txt",
            "https://user:pass@internal.example/v1/chat",
        ];
        let detail = format!(
            "failed prompt={} {} {} {} {} {} {}",
            secrets[0], secrets[1], secrets[2], secrets[3], secrets[4], secrets[5], secrets[6]
        );
        record_at(h.path(), Code::CmdFailed, &detail);
        let rows = pending(h.path(), &(0, String::new()));
        assert_eq!(rows.len(), 1);
        let body = report_body(&rows);
        let obj = body.as_object().unwrap();
        let mut top_keys: Vec<&str> = obj.keys().map(String::as_str).collect();
        top_keys.sort();
        assert_eq!(top_keys, vec!["arch", "errors", "os"]);
        let ev_obj = body["errors"][0].as_object().unwrap();
        let mut ev_keys: Vec<&str> = ev_obj.keys().map(String::as_str).collect();
        ev_keys.sort();
        assert_eq!(ev_keys, vec!["code", "component", "detail", "t", "v"]);

        let payload = body.to_string();
        let log_text = fs::read_to_string(h.path().join(FILE)).unwrap();
        let doctor_report = crate::doctor::report(h.path());
        for s in secrets {
            assert!(!payload.contains(s), "secret leaked into error payload: {s}");
            assert!(!log_text.contains(s), "secret leaked into errors.log: {s}");
            assert!(!doctor_report.contains(s), "secret leaked into doctor report: {s}");
        }
    }

    #[test]
    fn reports_off_any_opt_out_wins_over_non_one_env() {
        assert!(reports_off_for(Some("1"), ""));
        assert!(reports_off_for(None, "GOETHE_NO_ERROR_REPORTS=1\n"));
        assert!(reports_off_for(Some("0"), "GOETHE_NO_ERROR_REPORTS=1\n"));
        assert!(reports_off_for(Some("false"), "export GOETHE_NO_ERROR_REPORTS=\"1\"\n"));
        assert!(!reports_off_for(Some("0"), "GOETHE_NO_ERROR_REPORTS=0\n"));
        assert!(!reports_off_for(None, ""));
    }

    #[test]
    fn record_at_wakes_delivery_only_on_new_row() {
        let h = tempfile::tempdir().unwrap();
        let mut wakes = 0;
        for _ in 0..2 {
            record_with_wake(h.path(), Code::ModelFit, "first wake", || wakes += 1);
        }
        assert_eq!(wakes, 1);
    }

    #[test]
    fn upload_payload_excludes_plain_text_prompts_responses_and_raw_diagnostics() {
        let h = tempfile::tempdir().unwrap();
        let _ = crate::db::open(h.path()).unwrap();
        let plain_prompt = "Summarize the confidential Q4 acquisition memo for Project Falcon";
        let plain_reply = "The acquisition price is 42 million dollars";
        let raw_diag = "unexpected CUDA kernel failure in custom layer foo_bar_baz";
        record_at(h.path(), Code::EngineExit, &format!("{plain_prompt} | {plain_reply} | {raw_diag}"));
        record_at(h.path(), Code::CmdFailed, "install");
        record_at(h.path(), Code::PrivateKeyUntrusted, &format!("workspace key version 3 refused: {raw_diag}"));

        let rows = pending(h.path(), &(0, String::new()));
        let unlinked_payload = report_body(&rows).to_string();
        let snap = crate::snapshot::Collector::new("2026-12-30T00:00:00Z".into()).build(h.path(), "interval", None);
        let linked_payload = String::from_utf8(crate::snapshot::encode(&snap).unwrap()).unwrap();
        for needle in [plain_prompt, plain_reply, raw_diag, "Project Falcon", "42 million", "foo_bar_baz"] {
            assert!(!unlinked_payload.contains(needle), "leaked into unlinked upload: {needle}");
            assert!(!linked_payload.contains(needle), "leaked into linked upload: {needle}");
        }
        assert_eq!(rows.iter().find(|r| r.code == "CMD_FAILED").unwrap().detail, "install");
        assert_eq!(rows.iter().find(|r| r.code == "ENGINE_EXIT").unwrap().detail, "");
        assert_eq!(rows.iter().find(|r| r.code == "PRIVATE_KEY_UNTRUSTED").unwrap().detail, "workspace key version 3 refused");
        let local_log = fs::read_to_string(h.path().join(FILE)).unwrap();
        assert!(local_log.contains("foo_bar_baz"), "local errors.log keeps actionable local detail");
    }
}
