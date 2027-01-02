// The goethe command tree as clap reads it: every command, subcommand and argument with its help, risk and value kind.

use crate::*;

pub(crate) const MAX_GPUS: u64 = 64;

#[derive(Parser)]
#[command(
    name = "goethe",
    disable_version_flag = true,
    about = "Goethe: serve models through OpenAI and Anthropic compatible gateways"
)]
pub(crate) struct Cli {
    #[arg(short = 'V', long = "version", help = "Print the version, and how to upgrade when a newer one is out (--build-info adds commit and build date).")]
    pub(crate) version: bool,
    #[arg(short = 'v', long, global = true, help = "Show the output of every underlying process (also GOETHE_VERBOSE=1); it is always kept in <home>/logs.")]
    pub(crate) verbose: bool,
    #[command(subcommand)]
    pub(crate) command: Commands,
}

#[derive(Subcommand)]
pub(crate) enum Commands {
    #[command(add = CmdMeta::change().terminal(), display_order = 0, about = "Quick setup: install a model, serve it and open the API, step by step (needs a terminal).")]
    Start,
    #[command(add = CmdMeta::change().gives(&[Daemon]).says(&["start", "boot", "launch"]), display_order = 1, about = "Start Goethe now and at every boot; models loaded last time come back.")]
    Up {
        #[arg(long = "no-boot", help = "Start now without turning on start at boot.")]
        no_boot: bool,
    },
    #[command(add = CmdMeta::destructive().undoes(&[Daemon]).says(&["shut down", "shutdown", "stop", "halt", "kill"]), display_order = 2, about = "Stop Goethe and its models, and stop starting at boot (models come back on the next up).")]
    Down {
        #[arg(long = "keep-engines", help = "Leave loaded engines serving; the next goethed adopts them.")]
        keep_engines: bool,
    },
    #[command(add = CmdMeta::read(), display_order = 3, about = "Whether Goethe runs, the API address, its keys and the models it serves.")]
    Status,
    #[command(add = CmdMeta::read(), display_order = 3, about = "Requests, tokens, speed and GPU use per model and API key over a chosen range, from the local usage log.")]
    Metrics,
    #[command(add = CmdMeta::read().shows(&[Loaded]), display_order = 4, about = "Running models in detail: GPUs, port, memory, requests and speed.")]
    Ps {
        #[arg(long, help = "JSON rows with instance_id, slot_key, status, restarts.")]
        json: bool,
    },
    #[command(add = CmdMeta::download().needs(&[Daemon]).gives(&[Installed]).says(&["download", "fetch", "pull"]),
        display_order = 5,
        about = "Download a model from Hugging Face or local path; --load serves it too.",
        after_help = "Extra engine flags go after --, and are stored as the model's defaults:\n\n\t→ goethe install org/name --load -- --chunked-prefill-size 4096"
    )]
    Install {
        #[arg(add = ArgMeta::of(spec::Value::Model), value_name = "MODEL", num_args = 1.., required = true, help = "Hugging Face id (org/name), a local folder, or words from a catalog model's name; a :QUANT suffix (org/name:Q8_0) picks that GGUF file or kernel pack variant.")]
        model: Vec<String>,
        #[arg(long, help = "Load the model once it is installed.")]
        load: bool,
        #[arg(add = ArgMeta::of(spec::Value::Gpu), long = "gpu", num_args = 1.., value_delimiter = ',', value_name = "GPU", value_parser = parse_gpu_name, help = "Default GPUs, as goethe gpu lists them: --gpu gpu2 gpu3.")]
        gpu: Vec<u32>,
        #[arg(long, value_parser = clap::value_parser!(u64).range(1..=CTX_MAX), help = "Default context length.")]
        ctx: Option<u64>,
        #[arg(long = "max-conc", value_parser = clap::value_parser!(u64).range(1..=MAX_CONC), help = "Default max concurrent requests (4).")]
        max_conc: Option<u64>,
        #[arg(long, help = "With --load, return once the engine starts instead of waiting until it answers.")]
        no_wait: bool,
        #[arg(long, help = "Download again (Hub), or replace an install of another kind, and rebuild the model's settings from defaults.")]
        force: bool,
        #[arg(long = "trust-remote-code", help = "Let SGLang run Python code shipped with the model (config.json auto_map).")]
        trust_remote_code: bool,
        #[arg(long, help = "Do not ask: download without confirming, and with --load use GPUs that are busy or hold processes goethe did not start.")]
        yes: bool,
        #[arg(long = "hf-token", help = "Ask for a Hugging Face token (gated or private models); it is used for this download only.")]
        hf_token: bool,
        #[arg(add = ArgMeta::of(spec::Value::Text), long, help = "Model id to register a local folder under.")]
        name: Option<String>,
        #[arg(long, help = "Copy a local folder instead of linking to it.")]
        copy: bool,
        #[arg(long, help = "Serve the model with its plain runtime (llama.cpp or SGLang) when its kernel pack cannot run here, even with GOETHE_ALLOW_FALLBACK=0 (the plain runtime takes over by default).")]
        fallback: bool,
        #[arg(long, value_name = "goethe-engine|sglang", value_parser = clap::builder::PossibleValuesParser::new(install::PINNED_ENGINES), help = "Serve with this engine instead of the automatic choice (a kernel pack when one runs here, else SGLang); refused when it cannot serve the weights. Installing again without it chooses again.")]
        engine: Option<String>,
        #[arg(
            long = "dry-run",
            help = "Run install preflight (pinned revision, runtime, disk and VRAM fit) without downloading weights."
        )]
        dry_run: bool,
        #[arg(last = true, help = "Extra engine flags, only after --.")]
        extra: Vec<String>,
    },
    #[command(add = CmdMeta::destructive().confirms().undoes(&[Installed]).says(&["delete", "erase", "purge", "wipe", "uninstall"]), display_order = 6, about = "Unload and delete an installed model (a folder of your own is only unregistered).")]
    Remove {
        #[arg(add = ArgMeta::of(spec::Value::InstalledModel), value_name = "MODEL", required = true, help = "Installed models to remove: ids, aliases or words from a name, one argument each.")]
        model: Vec<String>,
        #[arg(long, help = "Do not ask; also unloads the model if it is loaded.")]
        yes: bool,
        #[arg(long, help = "When unloading first, skip draining in-flight requests.")]
        force: bool,
        #[arg(long, value_name = "keep|delete", value_parser = ["keep", "delete"], help = "What happens to the traces recorded with the model (asked on a terminal; keep with --yes).")]
        traces: Option<String>,
    },
    #[command(add = CmdMeta::change().needs(&[Daemon, Installed]).gives(&[Loaded]).says(&["serve", "mount"]),
        display_order = 7,
        about = "Serve an installed model on the GPUs and wait until it answers.",
        after_help = "Extra engine flags go after --, for example:\n\n\t→ goethe load deepseek-ai/DeepSeek-V4.1-Flash-1017 --ctx 32768 -- --chunked-prefill-size 4096\n\n\
                      --save keeps --gpu, --ctx, --max-conc and the flags after -- as the model's defaults (a bare -- clears the stored flags).\n\
                      --dry-run shows where the model would go without loading it; with --save it only stores the defaults."
    )]
    Load {
        #[arg(add = ArgMeta::of(spec::Value::InstalledModel), value_name = "MODEL", num_args = 1.., required = true, help = "Installed model: id, alias or words from its name, such as qwen 27b.")]
        model: Vec<String>,
        #[arg(add = ArgMeta::of(spec::Value::Gpu), long = "gpu", num_args = 1.., value_delimiter = ',', value_name = "GPU", value_parser = parse_gpu_name, help = "GPUs to load on, as goethe gpu lists them: --gpu gpu3, or --gpu gpu2 gpu3 to split the model across both.")]
        gpu: Vec<u32>,
        #[arg(long, value_name = "N", conflicts_with = "gpu", value_parser = clap::value_parser!(u64).range(1..=MAX_GPUS), help = "Split the model across N GPUs that goethe picks (with --gpu, the number of GPUs given is used).")]
        tp: Option<u64>,
        #[arg(long, value_parser = clap::value_parser!(u64).range(1..=CTX_MAX), help = "Context length for this load, used exactly (without it: the largest that fits).")]
        ctx: Option<u64>,
        #[arg(long = "max-conc", value_parser = clap::value_parser!(u64).range(1..=MAX_CONC), help = "Max concurrent requests, used exactly (without it: the default, fewer when only that fits).")]
        max_conc: Option<u64>,
        #[arg(long, value_parser = clap::value_parser!(u64).range(1..=MAX_GPUS), help = "Expert parallel size (SGLang --ep-size).")]
        ep: Option<u64>,
        #[arg(long, value_name = "invariant|tolerance", value_parser = clap::builder::PossibleValuesParser::new(goethe_proto::Numerics::ALL.map(goethe_proto::Numerics::name)), help = "Kernel pack numerics, kept across restarts: invariant (the same output whatever else is batched; the pack's default) or tolerance (faster kernels within a bounded error where the pack has them). Only for models served with a kernel pack.")]
        numerics: Option<String>,
        #[arg(long = "mem-fraction", value_name = "F", help = "Share of the memory this load may use on each of its cards, above 0 and at most 1 (such as 0.9), kept when goethe restarts it. Without it the load fills the free memory.")]
        mem_fraction: Option<f64>,
        #[arg(long, help = "Keep --gpu, --ctx, --max-conc and the flags after -- as the model's defaults.")]
        save: bool,
        #[arg(long = "dry-run", help = "Show where the model would be placed now, and load nothing.")]
        dry_run: bool,
        #[arg(long, help = "Do not ask: use GPUs that are busy or hold processes goethe did not start.")]
        yes: bool,
        #[arg(long, help = "Start another instance even when the model is already loaded.")]
        replica: bool,
        #[arg(long, help = "Serve the model with its plain runtime (llama.cpp or SGLang) when its kernel pack fails to open, even with GOETHE_ALLOW_FALLBACK=0 (the plain runtime takes over by default).")]
        fallback: bool,
        #[arg(long, help = "Return once the engine starts instead of waiting until it answers.")]
        no_wait: bool,
        #[arg(long, help = "Print the instance as JSON instead of status lines.")]
        json: bool,
        #[arg(last = true, help = "Extra engine flags, only after --.")]
        extra: Vec<String>,
    },
    #[command(add = CmdMeta::change().undoes(&[Loaded]).says(&["stop", "evict", "free", "release", "eject"]), display_order = 8, about = "Stop serving a model.")]
    Unload {
        #[arg(add = ArgMeta::of(spec::Value::InstalledModel), value_name = "MODEL", conflicts_with = "all", required_unless_present = "all", help = "Models to unload (every instance): ids, aliases or words from a name, one argument each.")]
        model: Vec<String>,
        #[arg(long, help = "Unload every loaded model.")]
        all: bool,
        #[arg(long, help = "Skip connection draining and tear down immediately.")]
        force: bool,
    },
    #[command(add = CmdMeta::change(), display_order = 8, about = "Serve an engine goethe did not start (vLLM, SGLang, llama-server, Ollama) through the gateway, with goethe's keys, limits and metrics.", after_help = ATTACH_HELP)]
    Attach {
        #[arg(add = ArgMeta::of(spec::Value::Text), value_name = "NAME", help = "A name for the engine; its models are served as NAME/model.")]
        name: String,
        #[arg(add = ArgMeta::of(spec::Value::Text), long, value_name = "URL", help = "Its plain http address, on this machine or a private network: http://127.0.0.1:11434.")]
        url: String,
    },
    #[command(add = CmdMeta::change(), display_order = 8, about = "Take an attached engine off the gateway; the engine itself keeps running.")]
    Detach {
        #[arg(add = ArgMeta::of(spec::Value::Text), value_name = "NAME", help = "The name it was attached under, as goethe ps lists it.")]
        name: String,
    },
    #[command(add = CmdMeta::change().needs(&[Daemon, Installed]).terminal().says(&["try", "chat"]), display_order = 9, about = "Try a model by hand: a chat screen on a terminal without INPUT, else one reply, an embedding summary or an audio file's transcript. Loads an installed model that is not loaded and unloads it again.")]
    Run {
        #[arg(add = ArgMeta::of(spec::Value::ModelInput), value_name = "MODEL", num_args = 0..=2, help = "[MODEL] [INPUT]: without either, on a terminal, a list of the installed models opens to pick from; with INPUT alone, MODEL may be left out when one model is loaded.")]
        args: Vec<String>,
        #[arg(long, help = "Leave a model loaded that this command loaded (it is unloaded when run ends otherwise).")]
        keep: bool,
        #[arg(long, help = "No chat screen: the plain prompt, as when input or output is not a terminal.")]
        plain: bool,
        #[arg(long, help = "Show the model's reasoning (dimmed) with the answer.")]
        thinking: bool,
    },
    #[command(add = CmdMeta::change().needs(&[Daemon, Loaded]).terminal(), display_order = 9,
        about = "Run a coding agent (claude, codex or opencode), or any command after --, on a loaded model.",
        long_about = "Run a coding agent (claude, codex or opencode), or any command after --, on a loaded model.\n\n\
Each launch makes an API key of its own: valid for this one model, expiring after 24 hours, given only to the child process through its environment (never printed or stored), and deleted when the child exits, by Ctrl-C or by crashing. If goethe launch itself is killed with SIGKILL the key stays until it expires; goethe api keys lists it as launch-AGENT-PID.\n\n\
Settings go in environment variables and flags, never in your own agent config. Claude Code gets ANTHROPIC_BASE_URL, ANTHROPIC_AUTH_TOKEN, ANTHROPIC_MODEL, the haiku, sonnet, opus, small-fast and subagent model variables, CLAUDE_CODE_MAX_CONTEXT_TOKENS (the loaded context), CLAUDE_CODE_MAX_OUTPUT_TOKENS (a quarter of it, so a reply always fits) CLAUDE_CODE_ATTRIBUTION_HEADER=0 (keeps the prompt prefix cacheable) and, for a model without reasoning, CLAUDE_CODE_DISABLE_THINKING=1 (omits the thinking parameter, which SGLang refuses without a reasoning parser). Codex gets -c settings for a goethe provider on the Responses API plus GOETHE_API_KEY. OpenCode gets OPENCODE_CONFIG_CONTENT (an inline goethe provider) plus GOETHE_API_KEY. Telemetry, error reports, nonessential traffic and auto-update are turned off with each agent's own variables unless --keep-agent-traffic.\n\n\
The generic form, goethe launch [MODEL] -- COMMAND, sets OPENAI_BASE_URL, OPENAI_API_BASE, OPENAI_API_KEY, ANTHROPIC_BASE_URL, ANTHROPIC_AUTH_TOKEN, ANTHROPIC_API_KEY and GOETHE_MODEL, plus SSL_CERT_FILE and the like when the gateway uses TLS.\n\n\
Without MODEL: the one loaded model, a pick list on a terminal when several are loaded, else exit 2 naming them. The child's exit code is passed through. Agents are not installed by goethe. Models added with goethe attach cannot be used: launch runs only on models goethe loaded itself.")]
    Launch {
        #[arg(add = ArgMeta::of(spec::Value::InstalledModel), value_name = "[AGENT] [MODEL]", num_args = 0..=2, help = "claude, codex or opencode, then the loaded model (alias or id); leave AGENT out to run a command after --.")]
        words: Vec<String>,
        #[arg(long = "keep-agent-traffic", help = "Leave the agent's own telemetry, error reports and update checks on.")]
        keep_agent_traffic: bool,
        #[arg(last = true, help = "Arguments for the agent, or the command to run when no agent is named.")]
        rest: Vec<String>,
    },
    #[command(add = CmdMeta::change().needs(&[Daemon, Loaded]), display_order = 10,
        about = "Connect a coding harness (opencode, pi, grok, hermes) to Goethe's local API.",
        long_about = "Connect an existing coding harness (opencode, pi, grok or hermes) to Goethe's local API.\n\n\
Creates one scoped, revocable, non-admin API key for the approved serving models and adds dedicated Goethe-owned entries to the harness's config file without changing your existing providers, logins or default model. Re-running updates only Goethe-owned entries idempotently.\n\n\
Without HARNESS, lists detected harnesses and their connection status. Claude Code and Codex are session-only and use goethe launch.")]
    Connect {
        #[arg(
            add = ArgMeta::of(spec::Value::Text),
            value_name = "HARNESS",
            help = "Harness to connect: opencode, pi, grok or hermes. Omit to detect installed harnesses."
        )]
        harness: Option<String>,
        #[arg(
            add = ArgMeta::of(spec::Value::InstalledModel),
            long,
            value_delimiter = ',',
            value_name = "MODEL",
            help = "Approve these serving model ids (comma-separated). Omit to keep the current scope or initially select all loaded models."
        )]
        models: Vec<String>,
        #[arg(long, help = "Emit machine-readable JSON without secrets.")]
        json: bool,
    },
    #[command(add = CmdMeta::change(), display_order = 11,
        about = "Disconnect a coding harness from Goethe and revoke its scoped API key.",
        long_about = "Disconnect a connected coding harness (opencode, pi, grok or hermes) from Goethe.\n\n\
Revokes the harness's scoped API key, removes only Goethe-owned entries from the harness config file while preserving any later user edits, and deletes Goethe's stored credential for that harness.")]
    Disconnect {
        #[arg(
            add = ArgMeta::of(spec::Value::Text),
            value_name = "HARNESS",
            help = "Harness to disconnect: opencode, pi, grok or hermes."
        )]
        harness: String,
        #[arg(long, help = "Emit machine-readable JSON.")]
        json: bool,
    },
    #[command(add = CmdMeta::read().shows(&[Installed]), display_order = 10,
        about = "Installed and catalog models; also recommend, scan and alias.",
        visible_alias = "list",
        args_conflicts_with_subcommands = true
    )]
    Models {
        #[command(subcommand)]
        cmd: Option<ModelsCommands>,
        #[arg(long, help = "Emit JSON.")]
        json: bool,
        #[arg(long, help = "Only installed models.")]
        installed: bool,
        #[arg(long, help = "Only catalog models.")]
        available: bool,
        #[arg(long, help = "Every line; the default stops after 40.")]
        all: bool,
    },
    #[command(add = CmdMeta::read(), display_order = 11, about = "Logs of a model, of goethed or of the gateway.")]
    Logs {
        #[arg(add = ArgMeta::of(spec::Value::LogTarget), value_name = "TARGET", num_args = 1.., required = true, help = "A model (id, alias or words from its name), an instance id, goethed, or gateway.")]
        target: Vec<String>,
        #[arg(short = 'f', long, help = "Follow log output.")]
        follow: bool,
        #[arg(short = 'n', long, default_value = "100", help = "Number of lines to print.")]
        lines: usize,
    },
    #[command(add = CmdMeta::read().needs(&[Key, Loaded]), display_order = 12,
        about = "The API address and how to connect; also keys, expose, allow, domain and share.",
        args_conflicts_with_subcommands = true
    )]
    Api {
        #[arg(long, help = "JSON with api, goethed_running, keys and models.")]
        json: bool,
        #[command(subcommand)]
        cmd: Option<ApiCommands>,
    },
    #[command(add = CmdMeta::read(), display_order = 13, about = "Let sessions keep what context compaction would drop: on or off, for every model or for some.", after_help = LEARN_HELP)]
    Learn(LearnArgs),
    #[command(add = CmdMeta::change().says(&["record"]), display_order = 14, about = "Record requests and replies as training traces: on or off, per API key, and the size.", after_help = TRACE_HELP)]
    Trace(TraceArgs),
    #[command(add = CmdMeta::read().shows(&[Gpu]), args_conflicts_with_subcommands = true, display_order = 15, about = "GPUs with memory, processes and bandwidth, live; allow or deny one.")]
    Gpu {
        #[arg(long, help = "Emit JSON.")]
        json: bool,
        #[command(subcommand)]
        cmd: Option<GpuCommands>,
    },
    #[command(add = CmdMeta::read().says(&["diagnose", "diagnostics", "health"]), display_order = 16, about = "Check the machine and the setup, with a fix for each problem.")]
    Doctor {
        #[arg(add = ArgMeta::of(spec::Value::Text), value_name = "MODEL", help = "Print one block for this model: its kernel pack for this GPU, tier, and fit.")]
        model: Option<String>,
        #[arg(long, help = "Run one CUDA kernel in the engine's Python environment (skipped with no GPU or no engine layer).")]
        deep: bool,
        #[arg(long, help = "Also check that the API is reachable from the internet.")]
        public: bool,
        #[arg(long, help = "Print the hardware profile instead: GPUs and links, CPU, RAM, disk, OS, container and cloud.")]
        hardware: bool,
        #[arg(long, hide = true, help = "Print the heartbeat goethed would send the console now, without sending it.")]
        snapshot: bool,
        #[arg(long, help = "Fix what doctor finds on this machine (NVIDIA driver, CUDA forward compatibility, a C++ compiler), asking before each change.")]
        fix: bool,
        #[arg(long, requires = "fix", help = "With --fix, make every change without asking.")]
        yes: bool,
        #[arg(long, help = "Emit JSON.")]
        json: bool,
        #[arg(add = ArgMeta::of(spec::Value::Text), long, value_name = "CODE", help = "Print what an error code means and the next step, e.g. MODEL_FIT.")]
        explain: Option<String>,
        #[arg(long, help = "Print a redacted block to paste when asking for help: error codes, versions, GPU, the last 20 errors.")]
        report: bool,
        #[arg(
            long,
            conflicts_with_all = ["fix", "model", "report", "snapshot", "explain", "deep", "public", "hardware"],
            help = "Run read-only security checks (exposure, TLS, allowlist, key scope/expiry, reporting, credential permissions, daemon user, LD_LIBRARY_PATH, pack index)."
        )]
        security: bool,
    },
    #[command(args_conflicts_with_subcommands = true, add = CmdMeta::download().confirms(), display_order = 17, about = "Install a signed update of Goethe, its engines or kernel packs; rollback puts the previous kernel packs back.")]
    Update {
        #[command(flatten)]
        flags: UpdateFlags,
        #[command(subcommand)]
        cmd: Option<UpdateCommands>,
    },
    #[command(add = CmdMeta::destructive().confirms().says(&["remove", "delete", "purge", "wipe"]), display_order = 18, about = "Remove Goethe with its models, engines and kernel packs (folders of your own stay).")]
    Uninstall {
        #[arg(long, help = "Keep the installed models in GOETHE_HOME/models.")]
        keep_models: bool,
        #[arg(long, help = "Skip confirmation.")]
        yes: bool,
    },
    #[command(add = CmdMeta::change().says(&["log in", "sign in", "signin", "link", "connect"]), display_order = 19, about = "Link this node to the Goethe console (optional): a browser login, or --authkey for headless machines.")]
    Login {
        #[arg(add = ArgMeta::of(spec::Value::Url), long = "platform-url", value_name = "URL", help = "Platform to link to (default: the GOETHE_PLATFORM_URL setting, else https://goethe.sh).")]
        platform_url: Option<String>,
        #[arg(add = ArgMeta::of(spec::Value::AuthKey), long, value_name = "KEY", help = "Link without a browser using an auth key (msh_ak_...); - reads it from stdin.")]
        authkey: Option<String>,
        #[arg(add = ArgMeta::of(spec::Value::When), long, value_name = "WHEN", help = "How long the login lasts: never, or 12h, 30d, 4w; on a linked node it only changes that.")]
        lifetime: Option<String>,
    },
    #[command(add = CmdMeta::destructive().says(&["log out", "sign out", "signout", "unlink", "disconnect"]), display_order = 20, about = "Unlink this node from the Goethe console and remove its local credentials.")]
    Logout,
    #[command(hide = true, add = CmdMeta::read(), display_order = 20, args_conflicts_with_subcommands = true, about = "Whether this node runs signed console commands (on unless turned off), and the keys allowed to sign them.", after_help = REMOTE_HELP)]
    Remote {
        #[command(subcommand)]
        cmd: Option<RemoteCommands>,
    },
    #[command(hide = true, about = "Finish an install: run by install.sh once it verified this goethe; safe to run again to repair or upgrade.")]
    Setup {
        #[arg(long = "pkg-url", value_name = "URL", help = "The package host to keep using (default pkg.goethe.sh).")]
        pkg_url: Option<String>,
        #[arg(long, value_name = "URL", help = "Where this run downloads from, for example one release's folder.")]
        from: Option<String>,
        #[arg(long = "keep-file-url", help = "Keep a file:// package host for later updates.")]
        keep_file_url: bool,
        #[arg(long = "platform-url", value_name = "URL", help = "Console URL to log in to.")]
        platform_url: Option<String>,
        #[arg(long = "no-link", help = "Do not link goethe and goethed onto PATH.")]
        no_link: bool,
        #[arg(long = "allow-downgrade", help = "Install the release even if older than the installed goethe (install.sh passes it for a pinned --version).")]
        allow_downgrade: bool,
    },
    #[command(hide = true, about = "Start of the container image: prepares /workspace, applies GOETHE_API_KEY, GOETHE_AUTHKEY and GOETHE_SETUP, and runs goethed.")]
    Container {
        #[arg(long, help = "Exit 0 when goethed runs (the image's health check).")]
        check: bool,
    },
    #[command(add = CmdMeta::read(), display_order = 20, about = "The goethe.toml settings file: effective API port with its source; print its path, or edit it.", args_conflicts_with_subcommands = true)]
    Config {
        #[command(subcommand)]
        cmd: Option<ConfigCommands>,
        #[arg(long, help = "Emit JSON.")]
        json: bool,
    },
    #[command(add = CmdMeta::read(), display_order = 22, about = "Check a response receipt offline against the signed kernel pack index.")]
    Receipt {
        #[command(subcommand)]
        cmd: Option<ReceiptCommands>,
    },
    #[command(add = CmdMeta::read(), display_order = 21, about = "Tab completion for bash, zsh and fish: models, keys, GPUs and interfaces complete too.")]
    Completion {
        #[arg(long, global = true, value_parser = ["bash", "zsh", "fish"], help = "The shell (default: yours, from $SHELL).")]
        shell: Option<String>,
        #[command(subcommand)]
        cmd: Option<CompletionCommands>,
    },
}

#[derive(Subcommand)]
pub(crate) enum ApiCommands {
    #[command(add = CmdMeta::read().shows(&[Key]), about = "List API keys, create or revoke one; on a terminal without arguments, a menu.", after_help = KEY_HELP)]
    Keys(KeyArgs),
    #[command(add = CmdMeta::network(), about = "Who can reach the API: local, vpn, public, or one address or interface.", after_help = EXPOSE_HELP)]
    Expose(ExposeArgs),
    #[command(add = CmdMeta::read(), about = "The client addresses allowed to reach the API; add or remove some.")]
    Allow(AllowArgs),
    #[command(add = CmdMeta::read(), about = "How to reach the API by a domain name; check DOMAIN tests that it works.")]
    Domain(DomainArgs),
    #[command(add = CmdMeta::network().says(&["open"]), about = "Open the API on a public address for a while, for chosen API keys; stop closes it.", after_help = SHARE_HELP)]
    Share(ShareArgs),
}

#[derive(Subcommand)]
pub(crate) enum ReceiptCommands {
    #[command(add = CmdMeta::read(), about = "Check the pack, signer, tier, engine and arch of a receipt (the x_goethe_receipt of a response) against the signed pack index; exits 1 when any does not hold.")]
    Verify {
        #[arg(add = ArgMeta::of(spec::Value::Folder), value_name = "FILE", help = "A JSON file holding the receipt, or a response with x_goethe_receipt.")]
        file: std::path::PathBuf,
        #[arg(add = ArgMeta::of(spec::Value::Folder), long, requires = "sig", value_name = "FILE", help = "The pack index to check against (default: the one goethe last fetched, packs/index.json).")]
        index: Option<std::path::PathBuf>,
        #[arg(add = ArgMeta::of(spec::Value::Folder), long, requires = "index", value_name = "FILE", help = "The signature of --index.")]
        sig: Option<std::path::PathBuf>,
    },
}

#[derive(Subcommand)]
pub(crate) enum ConfigCommands {
    #[command(add = CmdMeta::read(), about = "Print the path to goethe.toml (it need not exist yet).")]
    Path,
    #[command(add = CmdMeta::read(), about = "Effective API port, from env, the file or Goethe's default.")]
    Status,
    #[command(add = CmdMeta::change(), about = "Open goethe.toml in $EDITOR, creating a commented template first if it does not exist yet.")]
    Edit,
}

#[derive(Subcommand)]
pub(crate) enum ModelsCommands {
    #[command(add = CmdMeta::read(), about = "Catalog models that fit the free VRAM of the allowed GPUs.")]
    Recommend {
        #[arg(long, help = "Emit JSON instead of a table.")]
        json: bool,
    },
    #[command(add = CmdMeta::change().says(&["register"]), about = "Register model folders you downloaded yourself and moved into GOETHE_HOME/models.")]
    Scan {
        #[arg(add = ArgMeta::of(spec::Value::Folder), value_name = "FOLDER", help = "One folder inside GOETHE_HOME/models (default: all of them).")]
        dir: Option<String>,
        #[arg(long, help = "Add every supported model without asking.")]
        yes: bool,
        #[arg(long, help = "Emit JSON rows (dir, model_id, status, reason, notes).")]
        json: bool,
    },
    #[command(add = CmdMeta::read(), about = "Short model names for clients: list them, set one, or remove some.")]
    Alias(AliasArgs),
}

#[derive(Subcommand)]
pub(crate) enum GpuCommands {
    #[command(add = CmdMeta::change().gives(&[Gpu]), about = "Let new models use these GPUs again.")]
    Allow {
        #[arg(add = ArgMeta::of(spec::Value::Gpu), value_name = "GPU", required = true, value_parser = parse_gpu_name, help = "GPUs as goethe gpu lists them, for example gpu0 gpu1.")]
        gpus: Vec<u32>,
    },
    #[command(add = CmdMeta::change().undoes(&[Gpu]).says(&["exclude", "block", "forbid", "off"]), about = "Keep new models off these GPUs; running ones stay.")]
    Deny {
        #[arg(add = ArgMeta::of(spec::Value::Gpu), value_name = "GPU", required = true, value_parser = parse_gpu_name, help = "GPUs as goethe gpu lists them, for example gpu0 gpu1.")]
        gpus: Vec<u32>,
    },
}

#[derive(clap::Args)]
pub(crate) struct UpdateFlags {
    #[arg(long, help = "Print available versions only.")]
    pub(crate) check: bool,
    #[arg(long, help = "Skip confirmation.")]
    pub(crate) yes: bool,
    #[arg(long = "allow-downgrade", help = "Install a published release older than what is installed: goethe and goethed, nginx, the ask model and SGLang (otherwise each older one is kept and named).")]
    pub(crate) allow_downgrade: bool,
}

#[derive(Subcommand)]
pub(crate) enum UpdateCommands {
    #[command(add = CmdMeta::download().confirms(), about = "Update the installed engines only.")]
    Engine {
        #[arg(long, help = "Print available versions only.")]
        check: bool,
        #[arg(long, help = "Skip confirmation.")]
        yes: bool,
    },
    #[command(add = CmdMeta::change().says(&["roll back", "revert", "undo"]), about = "Put back the previous kernel pack of every model that has one.")]
    Rollback,
}

#[derive(Subcommand)]
pub(crate) enum RemoteCommands {
    #[command(add = CmdMeta::network().says(&["enable", "accept", "permit"]), about = "Run signed console commands again (the default).")]
    On,
    #[command(add = CmdMeta::change().says(&["disable", "refuse", "block"]), about = "Refuse every console command; the pinned keys stay.")]
    Off,
    #[command(add = CmdMeta::read(), about = "Whether remote commands are on, and the pinned keys.")]
    Status,
    #[command(add = CmdMeta::read(), about = "The passkeys this node trusts: list, add one from a pairing string, or remove one.")]
    Trust(TrustArgs),
    #[command(add = CmdMeta::change().says(&["offboard"]), about = "Preview removing a member's console access on this node; --apply removes it.")]
    Offboard {
        #[arg(value_name = "USER_ID", help = "The member's user id, as goethe remote status shows it.")]
        user_id: String,
        #[arg(long = "revoke", value_name = "KEY_ID", help = "Also revoke this recorded key of the member, from the preview; repeat for several keys. Other keys are kept.")]
        revoke: Vec<String>,
        #[arg(long, help = "Apply the offboarding. Without this flag, only show the preview.")]
        apply: bool,
    },
    #[command(add = CmdMeta::change(), about = "Replace the key that seals console results to this node, on demand (it also rotates on goethe update).")]
    Reseal,
}

#[derive(clap::Args)]
pub(crate) struct TrustArgs {
    #[command(subcommand)]
    pub(crate) cmd: Option<TrustCommands>,
}

#[derive(Subcommand)]
pub(crate) enum TrustCommands {
    #[command(add = CmdMeta::read(), about = "The pinned keys: key id, kind, user, cap and fingerprint.")]
    List,
    #[command(add = CmdMeta::network().says(&["pin", "pair"]), about = "Pin a passkey from the pairing string the console shows; its signature is checked first.")]
    Add {
        #[arg(add = ArgMeta::of(spec::Value::Text), value_name = "PAIRING", help = "The pairing string from the console.")]
        pairing: String,
    },
    #[command(add = CmdMeta::change().says(&["unpin", "delete", "revoke"]), about = "Stop trusting a pinned key.")]
    Remove {
        #[arg(add = ArgMeta::of(spec::Value::TrustKey), value_name = "KEY_ID", help = "The key id, as goethe remote trust list shows it.")]
        key_id: String,
    },
}

#[derive(Subcommand)]
pub(crate) enum CompletionCommands {
    #[command(add = CmdMeta::change(), about = "Install tab completion for your shell.")]
    Install,
    #[command(add = CmdMeta::change().says(&["delete", "uninstall"]), about = "Remove tab completion from your shell.")]
    Remove,
    #[command(add = CmdMeta::read(), about = "Whether tab completion is on, for each shell.")]
    Status,
}

#[derive(clap::Args)]
pub(crate) struct DomainArgs {
    #[command(subcommand)]
    pub(crate) cmd: Option<DomainCommands>,
}

#[derive(Subcommand)]
pub(crate) enum DomainCommands {
    #[command(add = CmdMeta::read(), about = "Whether the domain points at the API and the gateway answers there.")]
    Check {
        #[arg(add = ArgMeta::of(spec::Value::Domain), value_name = "DOMAIN", help = "The domain name to check, such as api.example.com.")]
        domain: String,
    },
}

#[derive(clap::Args)]
pub(crate) struct AllowArgs {
    #[command(subcommand)]
    pub(crate) cmd: Option<AllowCommands>,
}

#[derive(Subcommand)]
pub(crate) enum AllowCommands {
    #[command(add = CmdMeta::network().says(&["allow"]), about = "Allow client addresses or ranges.")]
    Add {
        #[arg(add = ArgMeta::of(spec::Value::Cidr), value_name = "CIDR", required = true, help = "Client addresses or ranges, such as 203.0.113.7/32.")]
        cidrs: Vec<String>,
        #[arg(add = ArgMeta::of(spec::Value::Text), long, value_name = "TEXT", help = "A note stored with the new entries.")]
        note: Option<String>,
    },
    #[command(add = CmdMeta::network().says(&["delete", "revoke", "drop"]), about = "Stop allowing client addresses or ranges.")]
    Remove {
        #[arg(add = ArgMeta::of(spec::Value::Cidr), value_name = "CIDR", required = true, help = "Client addresses or ranges, such as 203.0.113.7/32.")]
        cidrs: Vec<String>,
    },
}

#[derive(clap::Args)]
#[command(args_conflicts_with_subcommands = true)]
pub(crate) struct KeyArgs {
    #[arg(long, help = "List as JSON.")]
    pub(crate) json: bool,
    #[command(subcommand)]
    pub(crate) cmd: Option<KeyCommands>,
}

#[derive(Subcommand)]
pub(crate) enum KeyCommands {
    #[command(add = CmdMeta::change().gives(&[Key]).says(&["make", "new", "generate"]), about = "Create an API key.")]
    Create {
        #[arg(add = ArgMeta::of(spec::Value::KeyName), value_name = "KEY_NAME", help = "A name for the key, such as my-app.")]
        name: String,
        #[arg(add = ArgMeta::of(spec::Value::When), long, value_name = "WHEN", help = "Expiry, days from now like 30d, or a date like 2026-12-31.")]
        expires: Option<String>,
        #[arg(long, value_name = "N", value_parser = clap::value_parser!(i64).range(0..), help = "Requests per minute (default 120, 0 = unlimited).")]
        rpm: Option<i64>,
        #[arg(add = ArgMeta::of(spec::Value::InstalledModel), long, value_name = "IDS", help = "Only these models, comma-separated.")]
        models: Option<String>,
        #[arg(long, help = "An admin key, for health endpoints and every model.")]
        admin: bool,
        #[arg(long, help = "Print only the key, for scripts.")]
        raw: bool,
    },
    #[command(add = CmdMeta::change(), about = "Rotate an API key: a new secret, and the old one stops working.")]
    Rotate {
        #[arg(add = ArgMeta::of(spec::Value::KeyId), value_name = "KEY_ID", help = "The key's id, as goethe api keys lists it.")]
        id: String,
        #[arg(long, help = "Print only the new key, for scripts.")]
        raw: bool,
        #[arg(long, value_name = "SECONDS", value_parser = clap::value_parser!(i64).range(1..=3600), help = "Keep the old secret working for this many seconds (1 to 3600), never past the key's expiry. Without it, the old secret stops at once.")]
        overlap: Option<i64>,
    },
    #[command(add = CmdMeta::change().says(&["end overlap", "cancel overlap"]), about = "End a rotation overlap now: the old secret stops working and the new one keeps working.")]
    EndOverlap {
        #[arg(add = ArgMeta::of(spec::Value::KeyId), value_name = "KEY_ID", required = true, help = "Key ids, as goethe api keys lists them.")]
        ids: Vec<String>,
    },
    #[command(add = CmdMeta::read(), about = "Export the local credential audit trail to a new private JSON file.")]
    Audit {
        #[arg(add = ArgMeta::of(spec::Value::Folder), long, value_name = "FILE", help = "A new file for the JSON export, created with mode 0600; an existing file is never replaced.")]
        output: std::path::PathBuf,
    },
    #[command(add = CmdMeta::destructive().says(&["delete", "disable", "invalidate"]), about = "Revoke an API key, or several, by id.")]
    Revoke {
        #[arg(add = ArgMeta::of(spec::Value::KeyId), value_name = "KEY_ID", required = true, help = "Key ids, as goethe api keys lists them.")]
        ids: Vec<String>,
    },
}

#[derive(clap::Args)]
pub(crate) struct AliasArgs {
    #[command(subcommand)]
    pub(crate) cmd: Option<AliasCommands>,
}

#[derive(Subcommand)]
pub(crate) enum AliasCommands {
    #[command(add = CmdMeta::change().says(&["point", "alias"]), about = "Give an installed model a short name for clients.")]
    Set {
        #[arg(add = ArgMeta::of(spec::Value::NewAlias), value_name = "ALIAS", help = "The short name, such as fast.")]
        alias: String,
        #[arg(add = ArgMeta::of(spec::Value::InstalledModel), value_name = "MODEL", help = "Installed model: id, alias or words from its name.")]
        model: String,
    },
    #[command(add = CmdMeta::destructive().says(&["delete", "drop"]), about = "Remove short model names.")]
    Remove {
        #[arg(add = ArgMeta::of(spec::Value::Alias), value_name = "ALIAS", required = true, help = "Short names to remove, as goethe models alias lists them.")]
        aliases: Vec<String>,
    },
}

#[derive(clap::Args)]
#[command(args_conflicts_with_subcommands = true)]
pub(crate) struct LearnArgs {
    #[arg(long, hide = true, value_name = "SESSION")]
    pub(crate) print: Option<String>,
    #[arg(long, global = true, help = "Emit JSON.")]
    pub(crate) json: bool,
    #[command(subcommand)]
    pub(crate) cmd: Option<LearnCommands>,
}

#[derive(clap::Args)]
pub(crate) struct LearnScope {
    #[arg(add = ArgMeta::of(spec::Value::ModelOrAll), long, num_args = 1.., value_name = "MODEL", help = "Only these models (id or alias); all, or leaving it out, means every model.")]
    pub(crate) model: Vec<String>,
}

#[derive(Subcommand)]
pub(crate) enum LearnCommands {
    #[command(add = CmdMeta::change(), about = "Let sessions keep what compaction would drop.")]
    On(LearnScope),
    #[command(add = CmdMeta::change().says(&["disable", "stop"]), about = "Stop keeping what compaction would drop.")]
    Off(LearnScope),
    #[command(add = CmdMeta::read(), about = "Which models keep what compaction would drop.")]
    Status,
}

#[derive(clap::Args)]
pub(crate) struct TraceArgs {
    #[arg(add = ArgMeta::of(spec::Value::Folder), long, global = true, value_name = "PATH", help = "Folder for the traces (default ~/.goethe/traces).")]
    pub(crate) dir: Option<String>,
    #[arg(long = "max-gb", global = true, value_name = "GB", help = "Size limit: recording turns off when the folder reaches it (default 20).")]
    pub(crate) max_gb: Option<f64>,
    #[arg(long, global = true, help = "Emit JSON.")]
    pub(crate) json: bool,
    #[command(subcommand)]
    pub(crate) cmd: Option<TraceCommands>,
}

#[derive(Subcommand)]
pub(crate) enum TraceCommands {
    #[command(add = CmdMeta::change().says(&["record"]), about = "Record requests and replies as training traces.")]
    On {
        #[arg(add = ArgMeta::of(spec::Value::Key), long, num_args = 1.., value_name = "KEY", help = "Add these API keys (name or id).")]
        key: Vec<String>,
        #[arg(long = "all-keys", conflicts_with = "key", help = "Record every API key, clearing the chosen keys and exceptions.")]
        all_keys: bool,
    },
    #[command(add = CmdMeta::change().says(&["disable", "stop"]), about = "Stop recording; with --key, leave those keys out and keep recording the others.")]
    Off {
        #[arg(add = ArgMeta::of(spec::Value::Key), long, num_args = 1.., value_name = "KEY", help = "Leave these API keys (name or id) out, and keep recording the others.")]
        key: Vec<String>,
    },
    #[command(add = CmdMeta::read(), about = "What is recorded and how much space it takes.")]
    Status,
}

#[derive(clap::Args)]
#[command(args_conflicts_with_subcommands = true)]
pub(crate) struct ExposeArgs {
    #[arg(add = ArgMeta::of(spec::Value::ExposeTarget), value_name = "WHERE", help = "An address (127.0.0.1, an IP of this host) or an interface such as wg0 to listen on.")]
    pub(crate) target: Option<String>,
    #[arg(long, help = "With no WHERE: the status as JSON.")]
    pub(crate) json: bool,
    #[command(subcommand)]
    pub(crate) cmd: Option<ExposeCommands>,
}

#[derive(Subcommand)]
pub(crate) enum ExposeCommands {
    #[command(add = CmdMeta::network().confirms().says(&["locally", "private"]), about = "This machine only.")]
    Local {
        #[arg(long, help = "Apply without questions.")]
        yes: bool,
    },
    #[command(add = CmdMeta::network().confirms(), about = "A VPN or private network.")]
    Vpn {
        #[arg(add = ArgMeta::of(spec::Value::Interface), long, value_name = "NAME", conflicts_with = "ip", help = "The network interface to serve, e.g. wg0; the gateway follows its address.")]
        interface: Option<String>,
        #[arg(long, value_name = "IP", hide = true, help = "Advanced: a fixed address of this machine to listen on, instead of following an interface.")]
        ip: Option<std::net::IpAddr>,
        #[arg(add = ArgMeta::of(spec::Value::Cidr), long, value_name = "CIDR", num_args = 1.., value_delimiter = ',', help = "Client ranges to allow (default: the ranges the network reaches).")]
        allow: Vec<String>,
        #[arg(long, help = "Apply without questions.")]
        yes: bool,
    },
    #[command(add = CmdMeta::network().confirms().says(&["publicly"]), about = "A public network, for allowlisted clients only.")]
    Public {
        #[arg(add = ArgMeta::of(spec::Value::Cidr).asked(), long, value_name = "CIDR", num_args = 1.., value_delimiter = ',', help = "Client ranges to allow: their public addresses, such as 203.0.113.7/32.")]
        allow: Vec<String>,
        #[arg(long, help = "Apply without questions; needs --allow <their-ip>/32.")]
        yes: bool,
        #[arg(add = spec::Widens, long, hide = true, help = "Advanced: allow every client address (0.0.0.0/0). Needs --yes. Not with --allow.")]
        dangerously_allow_all_inbound: bool,
    },
}

#[derive(clap::Args)]
#[command(args_conflicts_with_subcommands = true)]
pub(crate) struct ShareArgs {
    #[arg(add = ArgMeta::of(spec::Value::Duration), value_name = "DURATION", help = "How long to stay open (30m, 5h, 1d; at most 7d), or nothing for the status.")]
    pub(crate) duration: Option<String>,
    #[arg(add = ArgMeta::of(spec::Value::Key).asked_with("duration"), long, value_name = "NAME_OR_ID", num_args = 1.., value_delimiter = ',', help = "API keys to share (not admin keys), each until DURATION.")]
    pub(crate) key: Vec<String>,
    #[arg(add = ArgMeta::of(spec::Value::Cidr).asked_with("duration"), long, value_name = "CIDR", num_args = 1.., value_delimiter = ',', help = "Who may connect (required to open a share): their addresses or ranges, such as --allow 203.0.113.7 198.51.100.0/24; reopening the same keys keeps their last ones.")]
    pub(crate) allow: Vec<String>,
    #[arg(add = spec::Widens, long, help = "Open the public gateway to every address (0.0.0.0/0) on purpose, instead of --allow. Rate limits still apply.")]
    pub(crate) dangerously_allow_all_inbound: bool,
    #[arg(long, help = "The public port (default 8444, or the last one used).")]
    pub(crate) port: Option<u16>,
    #[command(subcommand)]
    pub(crate) cmd: Option<ShareCommands>,
}

#[derive(Subcommand)]
pub(crate) enum ShareCommands {
    #[command(add = CmdMeta::network().says(&["end", "cancel", "revoke"]), aliases = ["shutdown", "close", "off"], about = "Close the public address now, or stop sharing some keys.")]
    Stop {
        #[arg(add = ArgMeta::of(spec::Value::Key), long, value_name = "NAME_OR_ID", num_args = 1.., value_delimiter = ',', help = "Stop sharing only these API keys; the others stay shared.")]
        key: Vec<String>,
    },
}
