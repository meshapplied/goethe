// Persistent harness connection and adapter tests.

use super::connection::connect_with;
use super::state::save_state;
use super::*;
use crate::{launch::Served, security};
use std::collections::BTreeMap;
use std::fs;
use tempfile::TempDir;

fn connect(
    goethe_home: &Path,
    user_home: &Path,
    h: Harness,
    requested: Option<&[String]>,
    version: Option<String>,
    endpoint: Option<String>,
    served: Option<Vec<Served>>,
) -> Result<ConnectOutcome, String> {
    connect_with(
        goethe_home,
        user_home,
        h,
        requested,
        version.unwrap(),
        endpoint.unwrap(),
        served.unwrap(),
        false,
    )
}

fn sample_models() -> Vec<Served> {
    vec![
        Served {
            model: "qwen/qwen3-coder-30b".to_string(),
            ctx: 32768,
            reasoning: true,
        },
        Served {
            model: "meta/llama-3.1-8b".to_string(),
            ctx: 16384,
            reasoning: false,
        },
    ]
}

#[test]
fn opencode_jsonc_preserves_comments_idempotent_and_disconnects_cleanly() {
    let ghome = TempDir::new().unwrap();
    let uhome = TempDir::new().unwrap();
    let cfg_dir = uhome.path().join(".config/opencode");
    fs::create_dir_all(&cfg_dir).unwrap();
    let cfg_path = cfg_dir.join("opencode.jsonc");
    let before = "// user top comment\n{\n  \"model\": \"anthropic/claude-sonnet-4\",\n  // existing providers\n  \"provider\": {\n    \"anthropic\": { \"name\": \"Anthropic\" }\n  }\n}\n";
    fs::write(&cfg_path, before).unwrap();

    let out1 = connect(
        ghome.path(),
        uhome.path(),
        Harness::OpenCode,
        None,
        Some("1.19.6".into()),
        Some("http://127.0.0.1:4242".into()),
        Some(sample_models()),
    )
    .unwrap();
    assert!(!out1.reused_key);
    let after1 = fs::read_to_string(&cfg_path).unwrap();
    assert!(after1.contains("// user top comment"));
    assert!(after1.contains("// existing providers"));
    assert!(after1.contains("\"anthropic\""));
    assert!(after1.contains("\"goethe\""));
    assert!(after1.contains("{file:"));
    assert!(
        !after1.contains("goethe_sk_"),
        "no raw secret in opencode.jsonc"
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = fs::metadata(&out1.cred_path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);
    }

    let out2 = connect(
        ghome.path(),
        uhome.path(),
        Harness::OpenCode,
        None,
        Some("1.19.6".into()),
        Some("http://127.0.0.1:4242".into()),
        Some(sample_models()),
    )
    .unwrap();
    assert!(out2.reused_key);
    assert_eq!(out2.key_id, out1.key_id);
    assert_eq!(fs::read_to_string(&cfg_path).unwrap(), after1);

    let edited = after1.replace("\"Anthropic\"", "\"Anthropic-Custom\"");
    fs::write(&cfg_path, &edited).unwrap();
    let disc = disconnect(ghome.path(), uhome.path(), Harness::OpenCode).unwrap();
    assert!(disc.key_revoked);
    assert_eq!(disc.removed_entries, vec!["provider.goethe"]);
    let final_cfg = fs::read_to_string(&cfg_path).unwrap();
    assert!(!final_cfg.contains("\"goethe\""));
    assert!(final_cfg.contains("Anthropic-Custom"));
    assert!(final_cfg.contains("// user top comment"));
    assert!(!Path::new(&out1.cred_path).exists());
}

#[test]
fn pi_connect_scope_update_and_disconnect_preserve_other_providers() {
    let ghome = TempDir::new().unwrap();
    let uhome = TempDir::new().unwrap();
    let cfg_path = uhome.path().join(".pi/agent/models.json");
    fs::create_dir_all(cfg_path.parent().unwrap()).unwrap();
    fs::write(&cfg_path, "{\n  \"providers\": {\n    \"openai\": { \"baseUrl\": \"https://api.openai.com/v1\" }\n  }\n}\n").unwrap();

    let only_one = vec!["qwen/qwen3-coder-30b".to_string()];
    let out1 = connect(
        ghome.path(),
        uhome.path(),
        Harness::Pi,
        Some(&only_one),
        Some("0.60.0".into()),
        Some("http://127.0.0.1:4242".into()),
        Some(sample_models()),
    )
    .unwrap();
    let after1 = fs::read_to_string(&cfg_path).unwrap();
    assert!(after1.contains("\"openai\""));
    let auth_path = ghome.path().join("harnesses/pi.key");
    assert!(after1.contains(&format!("\"apiKey\": \"!cat '{}'\"", auth_path.display())));
    assert!(fs::read_to_string(&auth_path)
        .unwrap()
        .starts_with("goethe_sk_"));
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(
            fs::metadata(&auth_path).unwrap().permissions().mode() & 0o777,
            0o600
        );
    }
    assert!(!after1.contains("goethe_sk_"));
    assert!(!after1.contains("meta/llama-3.1-8b"));

    let unchanged = connect(
        ghome.path(),
        uhome.path(),
        Harness::Pi,
        None,
        Some("0.60.0".into()),
        Some("http://127.0.0.1:4242".into()),
        Some(sample_models()),
    )
    .unwrap();
    assert!(unchanged.reused_key);
    assert_eq!(unchanged.models, only_one);
    let all: Vec<_> = sample_models().into_iter().map(|m| m.model).collect();
    let out2 = connect(
        ghome.path(),
        uhome.path(),
        Harness::Pi,
        Some(&all),
        Some("0.60.0".into()),
        Some("http://127.0.0.1:4242".into()),
        Some(sample_models()),
    )
    .unwrap();
    assert!(!out2.reused_key);
    assert_ne!(out2.key_id, out1.key_id);
    let after2 = fs::read_to_string(&cfg_path).unwrap();
    assert!(after2.contains("meta/llama-3.1-8b"));

    let disc = disconnect(ghome.path(), uhome.path(), Harness::Pi).unwrap();
    assert!(disc.key_revoked);
    let final_cfg = fs::read_to_string(&cfg_path).unwrap();
    assert!(!final_cfg.contains("\"goethe\""));
    assert!(final_cfg.contains("\"openai\""));
    assert!(!auth_path.exists());
}

#[test]
fn grok_build_preserves_toml_comments_default_and_user_models() {
    let ghome = TempDir::new().unwrap();
    let uhome = TempDir::new().unwrap();
    let cfg_path = uhome.path().join(".grok/config.toml");
    fs::create_dir_all(cfg_path.parent().unwrap()).unwrap();
    let before = "# user grok config\n[models]\ndefault = \"grok-code-fast-1\"\n\n[model.my-custom]\nmodel = \"custom\"\nbase_url = \"http://localhost:9999/v1\"\n";
    fs::write(&cfg_path, before).unwrap();

    let out1 = connect(
        ghome.path(),
        uhome.path(),
        Harness::GrokBuild,
        None,
        Some("0.5.0".into()),
        Some("http://127.0.0.1:4242".into()),
        Some(sample_models()),
    )
    .unwrap();
    let after1 = fs::read_to_string(&cfg_path).unwrap();
    assert!(after1.contains("# user grok config"));
    assert!(after1.contains("default = \"grok-code-fast-1\""));
    assert!(after1.contains("[model.my-custom]"));
    assert!(after1.contains("[model.goethe-qwen-qwen3-coder-30b]"));
    assert!(after1.contains("[auth_provider.goethe]"));
    assert!(after1.contains("auth_provider = \"goethe\""));
    assert!(out1.cred_path.ends_with("harnesses/grok.key"));
    assert!(!after1.contains("goethe_sk_"));

    let disc = disconnect(ghome.path(), uhome.path(), Harness::GrokBuild).unwrap();
    assert!(disc.key_revoked);
    let final_cfg = fs::read_to_string(&cfg_path).unwrap();
    assert!(final_cfg.contains("# user grok config"));
    assert!(final_cfg.contains("default = \"grok-code-fast-1\""));
    assert!(final_cfg.contains("[model.my-custom]"));
    assert!(!final_cfg.contains("[model.goethe-"));
    assert!(!final_cfg.contains("[auth_provider.goethe]"));
    assert!(!Path::new(&out1.cred_path).exists());
}

fn hermes_models() -> Vec<Served> {
    vec![
        Served {
            model: "qwen/qwen3-coder-30b".to_string(),
            ctx: 131_072,
            reasoning: true,
        },
        Served {
            model: "meta/llama-3.1-8b".to_string(),
            ctx: HERMES_MIN_CONTEXT,
            reasoning: false,
        },
    ]
}

#[test]
fn hermes_preserves_yaml_comments_default_and_other_env_vars() {
    let ghome = TempDir::new().unwrap();
    let uhome = TempDir::new().unwrap();
    let hermes_dir = uhome.path().join(".hermes");
    fs::create_dir_all(&hermes_dir).unwrap();
    let cfg_path = hermes_dir.join("config.yaml");
    let env_path = hermes_dir.join(".env");
    fs::write(&cfg_path, "# hermes user config\nmodel:\n  default: \"anthropic/claude-sonnet-4\"\nproviders:\n  work:\n    api: https://work.example/v1\n    key_env: WORK_KEY\n").unwrap();
    fs::write(&env_path, "WORK_KEY=secret_work_123\n").unwrap();

    let out1 = connect(
        ghome.path(),
        uhome.path(),
        Harness::Hermes,
        None,
        Some("0.8.0".into()),
        Some("http://127.0.0.1:4242".into()),
        Some(hermes_models()),
    )
    .unwrap();
    assert!(out1.skipped_models.is_empty());
    let after_cfg = fs::read_to_string(&cfg_path).unwrap();
    let after_env = fs::read_to_string(&env_path).unwrap();
    assert!(after_cfg.contains("# hermes user config"));
    assert!(after_cfg.contains("default: \"anthropic/claude-sonnet-4\""));
    assert!(after_cfg.contains("  work:"));
    assert!(after_cfg.contains("  goethe:"));
    assert!(after_cfg.contains("key_env: GOETHE_HERMES_API_KEY"));
    assert!(!after_cfg.contains("goethe_sk_"));
    assert!(after_env.contains("WORK_KEY=secret_work_123"));
    assert!(after_env.contains("GOETHE_HERMES_API_KEY=goethe_sk_"));
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = fs::metadata(&env_path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);
    }

    let out2 = connect(
        ghome.path(),
        uhome.path(),
        Harness::Hermes,
        None,
        Some("0.8.0".into()),
        Some("http://127.0.0.1:4242".into()),
        Some(hermes_models()),
    )
    .unwrap();
    assert!(out2.reused_key);
    assert_eq!(out2.key_id, out1.key_id);
    assert_eq!(fs::read_to_string(&cfg_path).unwrap(), after_cfg);

    let disc = disconnect(ghome.path(), uhome.path(), Harness::Hermes).unwrap();
    assert!(disc.key_revoked);
    let final_cfg = fs::read_to_string(&cfg_path).unwrap();
    let final_env = fs::read_to_string(&env_path).unwrap();
    assert!(!final_cfg.contains("  goethe:"));
    assert!(final_cfg.contains("  work:"));
    assert!(final_cfg.contains("# hermes user config"));
    assert!(final_env.contains("WORK_KEY=secret_work_123"));
    assert!(!final_env.contains("GOETHE_HERMES_API_KEY"));
}

#[test]
fn hermes_context_filter_handles_mixed_all_below_and_all_above() {
    let ghome_all_below = TempDir::new().unwrap();
    let uhome_all_below = TempDir::new().unwrap();
    let err = connect(
        ghome_all_below.path(),
        uhome_all_below.path(),
        Harness::Hermes,
        None,
        Some("0.8.0".into()),
        Some("http://127.0.0.1:4242".into()),
        Some(sample_models()),
    )
    .unwrap_err();
    assert!(
        err.contains("qwen/qwen3-coder-30b") && err.contains("32768"),
        "{err}"
    );
    assert!(
        err.contains("meta/llama-3.1-8b") && err.contains("16384"),
        "{err}"
    );
    assert!(err.contains(&HERMES_MIN_CONTEXT.to_string()), "{err}");
    let con = db::open(ghome_all_below.path()).unwrap();
    let key_count: i64 = con
        .query_row("SELECT COUNT(*) FROM api_keys", [], |r| r.get(0))
        .unwrap();
    assert_eq!(key_count, 0);
    assert!(!uhome_all_below.path().join(".hermes/config.yaml").exists());
    assert!(!uhome_all_below.path().join(".hermes/.env").exists());

    let ghome_mixed = TempDir::new().unwrap();
    let uhome_mixed = TempDir::new().unwrap();
    let mixed = vec![
        Served {
            model: "org/small".to_string(),
            ctx: 32_768,
            reasoning: false,
        },
        Served {
            model: "org/big".to_string(),
            ctx: 131_072,
            reasoning: true,
        },
    ];
    let out_mixed = connect(
        ghome_mixed.path(),
        uhome_mixed.path(),
        Harness::Hermes,
        None,
        Some("0.8.0".into()),
        Some("http://127.0.0.1:4242".into()),
        Some(mixed),
    )
    .unwrap();
    assert_eq!(out_mixed.models, vec!["org/big".to_string()]);
    assert_eq!(
        out_mixed.skipped_models,
        vec![SkippedModel {
            model: "org/small".to_string(),
            context: 32_768,
            min_context: HERMES_MIN_CONTEXT,
        }]
    );
    let cfg = fs::read_to_string(uhome_mixed.path().join(".hermes/config.yaml")).unwrap();
    assert!(
        cfg.contains("org/big") && !cfg.contains("org/small"),
        "{cfg}"
    );
    let json_val = serde_json::to_value(&out_mixed).unwrap();
    assert_eq!(json_val["skipped_models"][0]["model"], "org/small");
    assert_eq!(json_val["skipped_models"][0]["context"], 32_768);
    assert_eq!(
        json_val["skipped_models"][0]["min_context"],
        HERMES_MIN_CONTEXT
    );

    let ghome_above = TempDir::new().unwrap();
    let uhome_above = TempDir::new().unwrap();
    let out_above = connect(
        ghome_above.path(),
        uhome_above.path(),
        Harness::Hermes,
        None,
        Some("0.8.0".into()),
        Some("http://127.0.0.1:4242".into()),
        Some(hermes_models()),
    )
    .unwrap();
    assert_eq!(out_above.models.len(), 2);
    assert!(out_above.skipped_models.is_empty());
}

#[test]
fn validation_failures_create_no_key_and_touch_no_files() {
    let ghome = TempDir::new().unwrap();
    let uhome = TempDir::new().unwrap();

    let err = connect(
        ghome.path(),
        uhome.path(),
        Harness::OpenCode,
        None,
        Some("0.9.0".into()),
        Some("http://127.0.0.1:4242".into()),
        Some(sample_models()),
    )
    .unwrap_err();
    assert!(err.contains("below minimum supported version"));

    let err = connect(
        ghome.path(),
        uhome.path(),
        Harness::Pi,
        None,
        Some("0.5.0".into()),
        Some("".into()),
        Some(sample_models()),
    )
    .unwrap_err();
    assert!(err.contains("unavailable"));

    let err = connect(
        ghome.path(),
        uhome.path(),
        Harness::Hermes,
        None,
        Some("0.5.0".into()),
        Some("http://127.0.0.1:4242".into()),
        Some(vec![]),
    )
    .unwrap_err();
    assert!(err.contains("no models are currently loaded"));

    assert!(Harness::parse("claude")
        .unwrap_err()
        .contains("goethe launch claude"));
    assert!(Harness::parse("codex")
        .unwrap_err()
        .contains("goethe launch codex"));

    let con = db::open(ghome.path()).unwrap();
    let count: i64 = con
        .query_row("SELECT COUNT(*) FROM api_keys", [], |r| r.get(0))
        .unwrap();
    assert_eq!(count, 0);
    assert!(!uhome.path().join(".config/opencode/opencode.json").exists());
    assert!(!uhome.path().join(".pi/agent/models.json").exists());
    assert!(!uhome.path().join(".hermes/config.yaml").exists());
}

#[test]
fn interrupted_pending_state_recovers_cleanly_without_orphan_keys() {
    let ghome = TempDir::new().unwrap();
    let uhome = TempDir::new().unwrap();
    let (stale_id, _) = security::create_key(
        ghome.path(),
        "harness-pi",
        None,
        None,
        Some("qwen/qwen3-coder-30b"),
        false,
    )
    .unwrap();
    let mut st = BTreeMap::new();
    st.insert(
        "pi".to_string(),
        ConnectionRecord {
            harness: "pi".to_string(),
            version: "0.60.0".to_string(),
            key_id: stale_id.clone(),
            endpoint: "http://127.0.0.1:4242".to_string(),
            models: vec!["qwen/qwen3-coder-30b".to_string()],
            config_path: uhome
                .path()
                .join(".pi/agent/models.json")
                .display()
                .to_string(),
            cred_path: ghome.path().join("harnesses/pi.key").display().to_string(),
            owned_keys: vec!["providers.goethe".to_string()],
            status: "pending".to_string(),
            entries: BTreeMap::new(),
            credential_hash: None,
            created_config_hash: None,
            created_credential: false,
            previous: None,
        },
    );
    save_state(&db::open(ghome.path()).unwrap(), &st).unwrap();

    let out = connect(
        ghome.path(),
        uhome.path(),
        Harness::Pi,
        None,
        Some("0.60.0".into()),
        Some("http://127.0.0.1:4242".into()),
        Some(sample_models()),
    )
    .unwrap();
    assert!(!out.reused_key);
    assert_ne!(out.key_id, stale_id);
    let con = db::open(ghome.path()).unwrap();
    let count: i64 = con
        .query_row("SELECT COUNT(*) FROM api_keys", [], |r| r.get(0))
        .unwrap();
    assert_eq!(
        count, 1,
        "stale pending key must be revoked before creating replacement"
    );
}

#[test]
fn opencode_respects_xdg_config_home_override() {
    let ghome = TempDir::new().unwrap();
    let uhome = TempDir::new().unwrap();
    let xdg = TempDir::new().unwrap();
    let cfg_dir = xdg.path().join("opencode");
    fs::create_dir_all(&cfg_dir).unwrap();
    let cfg_path = cfg_dir.join("opencode.jsonc");
    fs::write(&cfg_path, "{}\n").unwrap();

    let xdg_os = xdg.path().as_os_str().to_os_string();
    let out = super::connection::connect_with_env(
        ghome.path(),
        uhome.path(),
        Harness::OpenCode,
        None,
        "1.19.6".into(),
        "http://127.0.0.1:4242".into(),
        sample_models(),
        false,
        &move |name| (name == "XDG_CONFIG_HOME").then(|| xdg_os.clone()),
    )
    .unwrap();
    assert_eq!(Path::new(&out.config_path), cfg_path);
    assert!(fs::read_to_string(&cfg_path).unwrap().contains("\"goethe\""));
}
