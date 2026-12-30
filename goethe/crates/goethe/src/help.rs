// Help texts longer than one line: the examples under a command and the sections of goethe --help.

pub(crate) const KEY_HELP: &str = "On a terminal, goethe api keys alone opens a menu to add, scope, show or delete keys.

Create a key (goethe api lists it again later):

\t→ goethe api keys create my-app

With an expiry (days like 30d, or a date like 2026-12-31), a rate limit and admin rights:

\t→ goethe api keys create ops --expires 90d --rpm 300 --admin

Only some models, or just the key for a script:

\t→ goethe api keys create bot --models deepseek-ai/DeepSeek-V4.1-Flash-1017
\t→ API_KEY=$(goethe api keys create ci --raw)

Goethe keeps only a hash of each key, so a key is shown once. A lost one gets a new secret (same id, name and limits; the old secret stops working):

\t→ goethe api keys rotate <key-id>

Revoke one:

\t→ goethe api keys revoke <key-id>";

pub(crate) const ATTACH_HELP: &str = "Put an engine you run yourself behind the gateway:

\t→ goethe attach ollama --url http://127.0.0.1:11434
\t→ goethe attach vllm --url http://127.0.0.1:8000

Each model it lists at /v1/models is served as NAME/model (ollama/qwen3:1.7b); an alias can shorten it. Only the API routes it answers are served. The engine must answer plain http without an API key, on this machine or a private network; bind it to 127.0.0.1 so clients reach it only through goethe. goethe ps shows whether it is up; goethe detach NAME takes it off again. The model list is read at attach: a model the engine serves later needs goethe detach NAME and goethe attach again.";

pub(crate) const LEARN_HELP: &str = "A session keeps what compaction would drop: the user's rules and corrections, facts from chat, the goal, decisions and mistakes. A small note goes into the prompt after each compaction. Sessions are told apart by the client's X-Session-Id header.

Every model:
\t→ goethe learn on
\t→ goethe learn off

One model:
\t→ goethe learn on --model my-model
\t→ goethe learn off --model my-model

goethe learn alone shows the current scope. Changes apply to the next request. Details are in docs/learn.md.";

pub(crate) const TRACE_HELP: &str = "Record every generation request and reply, grouped into sessions, as a corpus for training later:

\t→ goethe trace on

Only some API keys (by name or id), every key but one, or back to every key:

\t→ goethe trace on --key my-app
\t→ goethe trace off --key ci
\t→ goethe trace on --all-keys

goethe trace off stops recording and keeps the keys chosen; goethe trace on resumes with them.

Another folder, or a size limit (default 20 GB) at which recording turns itself off:

\t→ goethe trace on --dir /data/traces --max-gb 200
\t→ goethe trace --max-gb 100

goethe trace alone shows what is recorded and how much space it takes. The folder format is in docs/traces.md.";

pub(crate) const EXPOSE_HELP: &str = "Who can reach the API:

\t→ goethe api expose local            (this machine only)
\t→ goethe api expose vpn --interface wg0
\t→ goethe api expose public --allow 203.0.113.7/32 --yes

Public always needs --allow <their-ip>/32 and a confirm (--yes, or y on a terminal). It never opens on a leftover allowlist alone.

goethe api expose alone shows where the API listens and who may connect.";

pub(crate) const REMOTE_HELP: &str = "Console commands are signed with a person's passkey or browser key and checked here. This node runs one when remote commands are on (the default) and the key is pinned with a cap that covers it:

\t→ goethe remote off
\t→ goethe remote on
\t→ goethe remote trust add <pairing>
\t→ goethe remote trust remove <key-id>

goethe remote alone shows whether remote commands are on and the pinned keys.";

pub(crate) const SHARE_HELP: &str = "Examples:

\t→ goethe api share 5h --key my-app --allow <their-ip>/32
\t→ goethe api share 5h --key my-app --dangerously-allow-all-inbound
\t→ goethe api share             (status)
\t→ goethe api share stop

--allow is who may connect (their public IP: ask them, or https://ifconfig.me on their device). This machine's IP is only the URL goethe prints. Reopening the same keys keeps their last addresses. --dangerously-allow-all-inbound opens to every address (rate limits still apply). Closes when the last key ends.";

pub(crate) const HELP_SECTIONS: &[(&str, &[(&str, &str)])] = &[
    (
        "Start and stop",
        &[
            (
                "goethe",
                "the menu: quick setup, install models, API keys and gateway, status",
            ),
            (
                "goethe start",
                "quick setup: install a model, serve it and open the API",
            ),
            ("goethe up", "start Goethe now and at every boot"),
            (
                "goethe down",
                "stop Goethe; loaded models come back on the next up",
            ),
            (
                "goethe status",
                "running or not, the API address, keys and served models",
            ),
            (
                "goethe metrics",
                "requests, tokens, speed and GPU use per model and key over time",
            ),
            (
                "goethe ps",
                "running models in detail: GPUs, memory, requests, speed",
            ),
        ],
    ),
    (
        "Models",
        &[
            (
                "goethe install MODEL --load",
                "download from Hugging Face (or add a folder) and serve it",
            ),
            (
                "goethe load MODEL --gpu gpu2 gpu3",
                "serve an installed model on these GPUs",
            ),
            (
                "goethe load MODEL --ctx 32768 --save",
                "the same, and keep the settings as its defaults",
            ),
            (
                "goethe load MODEL --dry-run",
                "show where it would go, load nothing",
            ),
            (
                "goethe unload MODEL",
                "stop serving it (--all stops every model)",
            ),
            ("goethe remove MODEL", "unload and delete it"),
            (
                "goethe run MODEL",
                "try it by hand: chat, one reply, embedding or transcript",
            ),
            (
                "goethe launch claude MODEL",
                "run a coding agent (or any command after --) on a loaded model",
            ),
            (
                "goethe connect opencode",
                "connect opencode, pi, grok or hermes to Goethe's local API",
            ),
            (
                "goethe disconnect opencode",
                "disconnect a coding harness and revoke its scoped API key",
            ),
            ("goethe models", "installed and catalog models"),
            (
                "goethe models recommend",
                "catalog models that fit your GPUs",
            ),
            (
                "goethe models scan FOLDER",
                "register a folder you put in GOETHE_HOME/models",
            ),
            (
                "goethe models alias set fast MODEL",
                "a short name clients can use (remove fast drops it)",
            ),
            (
                "goethe logs MODEL -f",
                "follow a model's log (also goethed or gateway)",
            ),
            (
                "goethe attach ollama --url http://127.0.0.1:11434",
                "serve an engine you started through the gateway",
            ),
            (
                "goethe detach ollama",
                "take an attached engine off the gateway",
            ),
        ],
    ),
    (
        "API and access",
        &[
            (
                "goethe api",
                "the address, the keys and a curl command to try it",
            ),
            ("goethe api keys", "list the keys (a menu on a terminal)"),
            (
                "goethe api keys create my-app",
                "a new key (also --expires 30d --rpm 300 --models ID --admin)",
            ),
            ("goethe api keys revoke KEY_ID", "revoke a key"),
            (
                "goethe api expose",
                "where the API listens and who may connect",
            ),
            (
                "goethe api expose vpn --interface wg0",
                "serve a VPN or private network (also local or public)",
            ),
            (
                "goethe api allow add 203.0.113.7/32",
                "let a client address in (remove takes it out)",
            ),
            (
                "goethe api domain check DOMAIN",
                "check that a domain reaches the API",
            ),
            (
                "goethe api share 5h --key my-app --allow <their-ip>/32",
                "open a public address for a while (share stop closes it)",
            ),
        ],
    ),
    (
        "Learning and traces",
        &[
            (
                "goethe learn on",
                "sessions keep what compaction drops (--model M for one model)",
            ),
            (
                "goethe trace on",
                "record requests and replies for training (--key K for one key)",
            ),
        ],
    ),
    (
        "Machine",
        &[
            ("goethe gpu", "GPUs live: memory, processes and bandwidth"),
            (
                "goethe gpu deny gpu2",
                "keep new models off a GPU (allow gpu2 undoes it)",
            ),
            (
                "goethe doctor",
                "check the machine and the setup, with a fix for each problem",
            ),
            (
                "goethe doctor --hardware",
                "the hardware profile: GPUs and links, CPU, RAM, disk, OS",
            ),
            (
                "goethe receipt verify FILE",
                "check a response receipt offline against the signed pack index",
            ),
            (
                "goethe config status",
                "effective API port and where it comes from",
            ),
            (
                "goethe config edit",
                "edit goethe.toml ($EDITOR), creating a commented template first",
            ),
            (
                "goethe update",
                "signed update of Goethe, its engines and kernel packs",
            ),
            (
                "goethe uninstall",
                "remove Goethe and the models it installed",
            ),
            (
                "goethe login",
                "link this node to the Goethe console (optional)",
            ),
            (
                "goethe logout",
                "unlink it and remove its local credentials",
            ),
            ("goethe completion install", "tab completion for your shell"),
        ],
    ),
];

#[cfg(test)]
pub(crate) fn is_ask(cmd: &str) -> bool {
    matches!(cmd.split_whitespace().nth(1), Some("ask" | "?"))
}

pub(crate) fn top_help(model: &str) -> String {
    // goethe help: one example line per command, grouped, with what it does; goethe help COMMAND has the details.
    use goethe_core::term::{paint, Color};
    let width = HELP_SECTIONS
        .iter()
        .flat_map(|(_, rows)| rows.iter())
        .map(|(c, _)| c.chars().count())
        .max()
        .unwrap_or(0)
        + 2;
    let mut out =
        String::from("Goethe: serve models through OpenAI and Anthropic compatible gateways\n");
    for (title, rows) in HELP_SECTIONS {
        out.push_str(&format!("\n{}\n", paint(title, Color::Bold)));
        for (cmd, what) in rows.iter() {
            out.push_str(&format!("  {cmd:<width$}{}\n", paint(what, Color::Gray)));
        }
    }
    out.push_str(&format!(
        "\nMODEL is a Hugging Face id, an installed id, an alias or words from a name, for example:\n\n\t→ goethe install {model} --load\n"
    ));
    out
}
