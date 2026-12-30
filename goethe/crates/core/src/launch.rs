// goethe launch: run a coding agent against a loaded model with a key of its own; the AGENTS table is the one place that knows each agent (values take @root@, @v1@, @key@, @model@, @ctx@, @out@).

use crate::errcode::{coded, Code};
use crate::security::EphemeralKey;
use std::path::Path;
use std::sync::atomic::{AtomicI32, Ordering};

pub struct Agent {
    pub name: &'static str,
    pub bin: &'static str,
    pub api: &'static str,
    pub tested: &'static str,
    env: &'static [(&'static str, &'static str)],
    unset: &'static [&'static str],
    quiet_env: &'static [(&'static str, &'static str)],
    plain_env: &'static [(&'static str, &'static str)],
    args: &'static [&'static str],
    quiet_args: &'static [&'static str],
}

const OPENCODE_CONFIG: &str = r#"{"autoupdate":false,"share":"disabled","model":"goethe/@model@","provider":{"goethe":{"npm":"@ai-sdk/openai-compatible","name":"goethe","options":{"baseURL":"@v1@","apiKey":"{env:GOETHE_API_KEY}"},"models":{"@model@":{"name":"@model@","limit":{"context":@ctx@,"output":@out@}}}}}}"#;

pub const AGENTS: &[Agent] = &[
    Agent {
        name: "claude",
        bin: "claude",
        api: "Anthropic Messages (/v1/messages)",
        tested: "2.1.326",
        env: &[
            ("ANTHROPIC_BASE_URL", "@root@"),
            ("ANTHROPIC_AUTH_TOKEN", "@key@"),
            ("ANTHROPIC_MODEL", "@model@"),
            ("ANTHROPIC_DEFAULT_OPUS_MODEL", "@model@"),
            ("ANTHROPIC_DEFAULT_SONNET_MODEL", "@model@"),
            ("ANTHROPIC_DEFAULT_HAIKU_MODEL", "@model@"),
            ("ANTHROPIC_SMALL_FAST_MODEL", "@model@"),
            ("CLAUDE_CODE_SUBAGENT_MODEL", "@model@"),
            ("CLAUDE_CODE_MAX_CONTEXT_TOKENS", "@ctx@"),
            ("CLAUDE_CODE_MAX_OUTPUT_TOKENS", "@out@"),
            ("CLAUDE_CODE_ATTRIBUTION_HEADER", "0"),
        ],
        unset: &["ANTHROPIC_API_KEY"],
        plain_env: &[("CLAUDE_CODE_DISABLE_THINKING", "1")],
        quiet_env: &[("DISABLE_TELEMETRY", "1"), ("DISABLE_ERROR_REPORTING", "1"), ("DISABLE_AUTOUPDATER", "1"), ("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1")],
        args: &[],
        quiet_args: &[],
    },
    Agent {
        name: "codex",
        bin: "codex",
        api: "OpenAI Responses (/v1/responses)",
        tested: "0.164.0",
        env: &[("GOETHE_API_KEY", "@key@")],
        unset: &[],
        quiet_env: &[],
        plain_env: &[],
        args: &[
            "-c", "model_provider=\"goethe\"",
            "-c", "model_providers.goethe={name=\"goethe\",base_url=\"@v1@\",env_key=\"GOETHE_API_KEY\",wire_api=\"responses\"}",
            "-c", "model=\"@model@\"",
            "-c", "model_context_window=@ctx@",
        ],
        quiet_args: &["-c", "analytics.enabled=false", "-c", "check_for_update_on_startup=false"],
    },
    Agent {
        name: "opencode",
        bin: "opencode",
        api: "OpenAI Chat Completions (/v1/chat/completions)",
        tested: "1.19.6",
        env: &[("GOETHE_API_KEY", "@key@"), ("OPENCODE_CONFIG_CONTENT", OPENCODE_CONFIG)],
        unset: &[],
        quiet_env: &[("OPENCODE_DISABLE_AUTOUPDATE", "1"), ("OPENCODE_DISABLE_MODELS_FETCH", "1")],
        plain_env: &[],
        args: &[],
        quiet_args: &[],
    },
];

pub const GENERIC: Agent = Agent {
    name: "command",
    bin: "",
    api: "OpenAI and Anthropic clients",
    tested: "",
    env: &[
        ("OPENAI_BASE_URL", "@v1@"),
        ("OPENAI_API_BASE", "@v1@"),
        ("OPENAI_API_KEY", "@key@"),
        ("ANTHROPIC_BASE_URL", "@root@"),
        ("ANTHROPIC_AUTH_TOKEN", "@key@"),
        ("ANTHROPIC_API_KEY", "@key@"),
        ("GOETHE_MODEL", "@model@"),
    ],
    unset: &[],
    quiet_env: &[],
    plain_env: &[],
    args: &[],
    quiet_args: &[],
};

pub fn agent(name: &str) -> Option<&'static Agent> {
    AGENTS.iter().find(|a| a.name == name)
}

pub struct Gateway<'a> {
    pub root: &'a str,
    pub cert: Option<&'a str>,
}

#[derive(Clone, Debug)]
pub struct Served {
    pub model: String,
    pub ctx: u64,
    pub reasoning: bool,
}

pub struct Plan {
    pub args: Vec<String>,
    pub env: Vec<(String, String)>,
    pub unset: Vec<&'static str>,
}

const CERT_ENV: [&str; 4] = [
    "SSL_CERT_FILE",
    "NODE_EXTRA_CA_CERTS",
    "REQUESTS_CA_BUNDLE",
    "CURL_CA_BUNDLE",
];

pub fn plan(a: &Agent, gw: &Gateway, key: &str, m: &Served, keep_traffic: bool) -> Plan {
    let (model, ctx) = (m.model.as_str(), m.ctx);
    let out = (ctx / 4).clamp(256, 32768);
    let fill = |s: &str| {
        s.replace("@root@", gw.root)
            .replace("@v1@", &format!("{}/v1", gw.root))
            .replace("@key@", key)
            .replace("@model@", model)
            .replace("@ctx@", &ctx.to_string())
            .replace("@out@", &out.to_string())
    };
    let quiet = !keep_traffic;
    let env = a
        .env
        .iter()
        .chain(a.quiet_env.iter().filter(|_| quiet))
        .chain(a.plain_env.iter().filter(|_| !m.reasoning))
        .map(|(k, v)| (k.to_string(), fill(v)));
    let certs = gw
        .cert
        .into_iter()
        .flat_map(|c| CERT_ENV.iter().map(move |k| (k.to_string(), c.to_string())));
    let args = a
        .args
        .iter()
        .chain(a.quiet_args.iter().filter(|_| quiet))
        .map(|s| fill(s));
    Plan {
        args: args.collect(),
        env: env.chain(certs).collect(),
        unset: a.unset.to_vec(),
    }
}

pub fn loaded(home: &Path) -> Vec<Served> {
    // Serving models with the context their fit settled on and whether their card says reasoning, by id.
    let Ok(con) = crate::db::open(home) else {
        return Vec::new();
    };
    let rows: Vec<(String, i64, Option<String>)> = con
        .prepare("SELECT model_id, MAX(ctx_len), (SELECT local_path FROM installed_models i WHERE i.model_id = l.model_id) FROM loaded_instances l WHERE status = 'RUNNING' GROUP BY model_id ORDER BY model_id")
        .and_then(|mut s| s.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?.collect())
        .unwrap_or_default();
    rows.into_iter()
        .map(|(model, ctx, path)| {
            let card = path
                .and_then(|p| {
                    std::fs::read_to_string(home.join(p).join(crate::install::CARD_FILE)).ok()
                })
                .and_then(|t| toml::from_str::<toml::Value>(&t).ok());
            Served {
                model,
                ctx: ctx.max(0) as u64,
                reasoning: card.is_some_and(|c| crate::chooser::card_reasoning(&c)),
            }
        })
        .collect()
}

pub fn pick(loaded: &[Served], asked: Option<&str>, who: &str) -> Result<Served, String> {
    // The model to run on: the one asked for if it serves, the only one that serves, else a refusal that says what to type.
    match (asked, loaded) {
        (Some(m), _) => loaded
            .iter()
            .find(|s| s.model == m)
            .cloned()
            .ok_or(format!("{m} is not loaded: run goethe load {m}")),
        (None, []) => {
            Err("no model is loaded: run goethe load MODEL (goethe models lists them)".to_string())
        }
        (None, [one]) => Ok(one.clone()),
        (None, many) => Err(format!(
            "several models are loaded ({}): name one: goethe launch {who}",
            many.iter()
                .map(|s| s.model.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        )),
    }
}

static CHILD: AtomicI32 = AtomicI32::new(0);

extern "C" fn forward(sig: libc::c_int) {
    // Async-signal-safe: pass a terminate or hangup on to the child; an interrupt reaches it from the terminal on its own.
    let pid = CHILD.load(Ordering::SeqCst);
    if pid > 0 && sig != libc::SIGINT {
        unsafe { libc::kill(pid, sig) };
    }
}

fn on_path(bin: &str) -> bool {
    // A name with a slash is a path; any other is looked up in PATH, as the shell would.
    let runnable = |p: &Path| std::fs::metadata(p).is_ok_and(|m| m.is_file());
    bin.contains('/') && runnable(Path::new(bin))
        || !bin.contains('/')
            && std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default())
                .any(|d| runnable(&d.join(bin)))
}

pub fn run(
    home: &Path,
    a: &Agent,
    command: &[String],
    gw: &Gateway,
    m: &Served,
    keep_traffic: bool,
) -> Result<i32, String> {
    // Mints the run's key, runs the child with it in its environment only, and revokes the key when the child is gone (the key outlives a SIGKILLed launch until its 24 h expiry).
    let (model, ctx) = (m.model.as_str(), m.ctx);
    let bin = if a.bin.is_empty() {
        command.first().cloned().unwrap_or_default()
    } else {
        a.bin.to_string()
    };
    let rest = if a.bin.is_empty() {
        command.get(1..).unwrap_or_default()
    } else {
        command
    };
    if !on_path(&bin) {
        return Err(coded(
            Code::LaunchAgent,
            format!(
                "{bin} is not on PATH: install it and run again (goethe does not install agents)"
            ),
        ));
    }
    let key = EphemeralKey::create(
        home,
        &format!("launch-{}-{}", a.name, std::process::id()),
        model,
        24,
    )?;
    let p = plan(a, gw, &key.token, m, keep_traffic);
    eprintln!(
        "launch: {} on {model}, context {ctx} (key launch-{}-{}, removed when it exits)",
        if a.bin.is_empty() {
            bin.as_str()
        } else {
            a.name
        },
        a.name,
        std::process::id()
    );
    let mut cmd = std::process::Command::new(&bin);
    cmd.args(&p.args)
        .args(rest)
        .envs(p.env)
        .stdin(std::process::Stdio::inherit());
    p.unset.iter().for_each(|k| {
        cmd.env_remove(k);
    });
    let handler = forward as extern "C" fn(libc::c_int) as libc::sighandler_t;
    for sig in [libc::SIGINT, libc::SIGTERM, libc::SIGHUP] {
        unsafe { libc::signal(sig, handler) };
    }
    let mut child = cmd
        .spawn()
        .map_err(|e| coded(Code::LaunchAgent, format!("{bin} did not start: {e}")))?;
    CHILD.store(child.id() as i32, Ordering::SeqCst);
    let status = child
        .wait()
        .map_err(|e| format!("waiting for {bin}: {e}"))?;
    CHILD.store(0, Ordering::SeqCst);
    drop(key);
    use std::os::unix::process::ExitStatusExt;
    Ok(status
        .code()
        .unwrap_or_else(|| 128 + status.signal().unwrap_or(0)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn served(model: &str, ctx: u64, reasoning: bool) -> Served {
        Served {
            model: model.into(),
            ctx,
            reasoning,
        }
    }

    fn env_of(p: &Plan, k: &str) -> Option<String> {
        p.env.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone())
    }

    #[test]
    fn each_agent_gets_its_wiring_and_the_quiet_settings_unless_kept() {
        // One golden table: per agent, what the child sees with and without --keep-agent-traffic.
        let gw = Gateway {
            root: "http://127.0.0.1:8443",
            cert: None,
        };
        type Case<'a> = (
            &'a str,
            &'a [(&'a str, &'a str)],
            &'a [&'a str],
            &'a [&'a str],
        );
        let cases: [Case; 3] = [
            (
                "claude",
                &[
                    ("ANTHROPIC_BASE_URL", "http://127.0.0.1:8443"),
                    ("ANTHROPIC_AUTH_TOKEN", "k"),
                    ("ANTHROPIC_MODEL", "org/m"),
                    ("CLAUDE_CODE_MAX_CONTEXT_TOKENS", "40000"),
                    ("CLAUDE_CODE_MAX_OUTPUT_TOKENS", "10000"),
                ],
                &[],
                &[
                    "DISABLE_TELEMETRY",
                    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC",
                    "DISABLE_AUTOUPDATER",
                ],
            ),
            (
                "codex",
                &[("GOETHE_API_KEY", "k")],
                &[
                    "model=\"org/m\"",
                    "model_context_window=40000",
                    "check_for_update_on_startup=false",
                ],
                &[],
            ),
            (
                "opencode",
                &[("GOETHE_API_KEY", "k")],
                &[],
                &["OPENCODE_DISABLE_AUTOUPDATE"],
            ),
        ];
        for (name, env, args, quiet_names) in cases {
            let a = agent(name).unwrap();
            let p = plan(a, &gw, "k", &served("org/m", 40000, true), false);
            env.iter()
                .for_each(|(k, v)| assert_eq!(env_of(&p, k).as_deref(), Some(*v), "{name} {k}"));
            args.iter()
                .for_each(|w| assert!(p.args.iter().any(|x| x.contains(w)), "{name} {w}"));
            quiet_names
                .iter()
                .for_each(|k| assert!(env_of(&p, k).is_some(), "{name} {k}"));
            let kept = plan(a, &gw, "k", &served("org/m", 40000, true), true);
            quiet_names
                .iter()
                .for_each(|k| assert!(env_of(&kept, k).is_none(), "{name} {k} kept"));
            assert!(
                !kept
                    .args
                    .iter()
                    .any(|x| x.contains("analytics") || x.contains("check_for_update")),
                "{name}"
            );
            assert!(
                p.args
                    .iter()
                    .chain(kept.args.iter())
                    .all(|x| !x.contains('@')),
                "{name} unfilled placeholder"
            );
        }
        let p = plan(
            agent("opencode").unwrap(),
            &gw,
            "k",
            &served("org/m", 40000, true),
            false,
        );
        let cfg: serde_json::Value =
            serde_json::from_str(&env_of(&p, "OPENCODE_CONFIG_CONTENT").unwrap()).unwrap();
        assert_eq!(
            cfg["provider"]["goethe"]["options"]["baseURL"],
            "http://127.0.0.1:8443/v1"
        );
        assert_eq!(
            cfg["provider"]["goethe"]["models"]["org/m"]["limit"]["context"],
            40000
        );
        assert!(
            !env_of(&p, "OPENCODE_CONFIG_CONTENT")
                .unwrap()
                .contains("\"k\""),
            "the key stays out of the config"
        );
    }

    #[test]
    fn claude_code_omits_thinking_only_for_a_model_without_reasoning() {
        let gw = Gateway {
            root: "http://127.0.0.1:8443",
            cert: None,
        };
        let claude = agent("claude").unwrap();
        for (reasoning, keep, want) in [
            (true, false, None),
            (false, false, Some("1")),
            (false, true, Some("1")),
            (true, true, None),
        ] {
            let p = plan(claude, &gw, "k", &served("org/m", 40000, reasoning), keep);
            assert_eq!(
                env_of(&p, "CLAUDE_CODE_DISABLE_THINKING").as_deref(),
                want,
                "reasoning {reasoning} keep {keep}"
            );
        }
    }

    #[test]
    fn the_generic_form_sets_the_standard_client_variables_and_trusts_a_tls_gateway() {
        let gw = Gateway {
            root: "https://10.0.0.2:8443",
            cert: Some("/c.crt"),
        };
        let p = plan(&GENERIC, &gw, "k", &served("org/m", 8192, true), false);
        for (k, v) in [
            ("OPENAI_BASE_URL", "https://10.0.0.2:8443/v1"),
            ("OPENAI_API_KEY", "k"),
            ("ANTHROPIC_BASE_URL", "https://10.0.0.2:8443"),
            ("ANTHROPIC_AUTH_TOKEN", "k"),
            ("SSL_CERT_FILE", "/c.crt"),
        ] {
            assert_eq!(env_of(&p, k).as_deref(), Some(v), "{k}");
        }
    }

    #[test]
    fn the_model_is_the_asked_one_the_only_one_or_a_refusal_with_the_next_step() {
        let one = vec![served("a/x", 4096, false)];
        let two = vec![served("a/x", 4096, false), served("b/y", 8192, false)];
        assert_eq!(pick(&one, None, "claude MODEL").unwrap().ctx, 4096);
        assert_eq!(pick(&two, Some("b/y"), "claude MODEL").unwrap().ctx, 8192);
        assert!(pick(&[], None, "claude MODEL")
            .unwrap_err()
            .contains("goethe load"));
        assert!(pick(&one, Some("b/y"), "claude MODEL")
            .unwrap_err()
            .contains("goethe load b/y"));
        let e = pick(&two, None, "codex MODEL").unwrap_err();
        assert!(
            e.contains("a/x") && e.contains("b/y") && e.contains("goethe launch codex MODEL"),
            "{e}"
        );
    }

    #[test]
    fn a_served_model_is_reasoning_as_its_card_says() {
        let home = tempfile::tempdir().unwrap();
        let con = crate::db::open(home.path()).unwrap();
        for (i, (id, card)) in [
            ("a/think", "reasoning = true"),
            ("b/plain", "reasoning = false"),
            (
                "c/flag",
                "extra_sglang_args = [\"--reasoning-parser\", \"qwen3\"]",
            ),
        ]
        .into_iter()
        .enumerate()
        {
            let dir = home.path().join(format!("models/m{i}"));
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join(crate::install::CARD_FILE), card).unwrap();
            con.execute("INSERT INTO installed_models (model_id, local_path, architecture, static_vram_gb, kv_bytes_per_token, default_ctx, default_max_conc, default_tp) VALUES (?1, ?2, 'x', 1, 1, 1, 1, 1)", rusqlite::params![id, format!("models/m{i}")]).unwrap();
            con.execute("INSERT INTO loaded_instances (instance_id, model_id, pid, pgid, internal_port, gpu_indices, allocated_vram_gb_per_gpu, mem_fraction_static, ctx_len, max_conc, status) VALUES (?1, ?2, 1, 1, ?3, '0', 1, 1, 4096, 1, 'RUNNING')", rusqlite::params![format!("i{i}"), id, 30000 + i as i64]).unwrap();
        }
        let got: Vec<(String, bool)> = loaded(home.path())
            .into_iter()
            .map(|s| (s.model, s.reasoning))
            .collect();
        assert_eq!(
            got,
            [
                ("a/think".into(), true),
                ("b/plain".into(), false),
                ("c/flag".into(), true)
            ]
        );
    }

    #[test]
    fn a_command_is_found_on_path_or_by_path() {
        assert!(
            on_path("sh")
                && on_path("/bin/sh")
                && !on_path("goethe-no-such-agent")
                && !on_path("/no/such/agent")
        );
    }

    #[test]
    fn a_launch_key_is_scoped_expiring_and_gone_after_the_run() {
        let home = tempfile::tempdir().unwrap();
        let rows = |h: &Path| -> Vec<(String, String)> {
            let con = crate::db::open(h).unwrap();
            let mut st = con
                .prepare("SELECT model_scope, expires_at FROM api_keys")
                .unwrap();
            let v = st
                .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
                .unwrap()
                .map(Result::unwrap)
                .collect();
            v
        };
        let k = EphemeralKey::create(home.path(), "launch-x-1", "a/x", 24).unwrap();
        let now = rows(home.path());
        assert_eq!(now.len(), 1);
        assert_eq!(now[0].0, "a/x");
        let left = chrono::DateTime::parse_from_rfc3339(&now[0].1)
            .unwrap()
            .signed_duration_since(chrono::Utc::now());
        assert!(
            left.num_minutes() > 23 * 60 && left.num_minutes() <= 24 * 60,
            "{left}"
        );
        drop(k);
        assert!(rows(home.path()).is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn fake_claude_and_codex_launch_preserves_exit_code_cleans_key_and_touches_no_user_config() {
        use std::os::unix::fs::PermissionsExt;
        let home = tempfile::tempdir().unwrap();
        let bin_dir = tempfile::tempdir().unwrap();
        let user_cfg = bin_dir.path().join("user-claude-settings.json");
        std::fs::write(&user_cfg, "{\"theme\":\"dark\"}\n").unwrap();

        let fake_bin = bin_dir.path().join("fake-harness");
        std::fs::write(&fake_bin, "#!/bin/sh\ntest -n \"$ANTHROPIC_AUTH_TOKEN\" && test \"$ANTHROPIC_BASE_URL\" = \"http://127.0.0.1:4242\" && exit 7\nexit 1\n").unwrap();
        std::fs::set_permissions(&fake_bin, std::fs::Permissions::from_mode(0o755)).unwrap();

        let gw = Gateway {
            root: "http://127.0.0.1:4242",
            cert: None,
        };
        let m = served("qwen/qwen3-coder-30b", 32768, true);
        let code = run(
            home.path(),
            &GENERIC,
            &[fake_bin.display().to_string()],
            &gw,
            &m,
            false,
        )
        .unwrap();
        assert_eq!(code, 7, "child exit code must be preserved");

        let con = crate::db::open(home.path()).unwrap();
        let key_count: i64 = con
            .query_row("SELECT COUNT(*) FROM api_keys", [], |r| r.get(0))
            .unwrap();
        assert_eq!(key_count, 0, "ephemeral launch key must be removed on exit");
        assert_eq!(
            std::fs::read_to_string(&user_cfg).unwrap(),
            "{\"theme\":\"dark\"}\n"
        );

        let missing = Agent {
            name: "missing-agent",
            bin: "/nonexistent/goethe-missing-bin",
            ..*agent("codex").unwrap()
        };
        let err = run(home.path(), &missing, &[], &gw, &m, false).unwrap_err();
        assert!(
            err.contains("not on PATH") && err.contains("does not install"),
            "missing executable must fail cleanly: {err}"
        );
    }
}
