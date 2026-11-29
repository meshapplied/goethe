// goethe connect against an isolated HOME and GOETHE_HOME: codex config merge, claude launcher, dry-run, --remove, and per-harness keys on this node.

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::process::Command;

fn setup(home: &std::path::Path, user_home: &std::path::Path) {
    // One installed and loaded model so goethe connect has something to pick from.
    let con = goethe_core::db::open(home).unwrap();
    con.execute(
        "INSERT INTO installed_models (model_id, local_path, architecture, static_vram_gb, kv_bytes_per_token, default_ctx, default_max_conc, default_tp) VALUES ('org/big', 'models/org__big', 'dense', 1.0, 1, 4096, 1, 1)",
        [],
    )
    .unwrap();
    con.execute(
        "INSERT INTO loaded_instances (instance_id, model_id, pid, pgid, internal_port, gpu_indices, allocated_vram_gb_per_gpu, mem_fraction_static, ctx_len, max_conc, status, engine_key) VALUES ('inst-1', 'org/big', 1, 1, 9, '0', 1.0, 0.5, 4096, 1, 'RUNNING', 'k')",
        [],
    )
    .unwrap();
    fs::create_dir_all(user_home.join(".codex")).unwrap();
    fs::create_dir_all(user_home.join(".claude")).unwrap();
    fs::write(user_home.join(".codex/config.toml"), "model = \"gpt-5\"\n\n[model_providers.openai]\nname = \"OpenAI\"\n").unwrap();
}

fn connect(home: &std::path::Path, user_home: &std::path::Path, args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_goethe"))
        .args(["connect"])
        .args(args)
        .arg("--node-url")
        .arg("https://node.example")
        .arg("--key")
        .arg("goethe_sk_test")
        .arg("--model")
        .arg("org/big")
        .env("GOETHE_HOME", home)
        .env("HOME", user_home)
        .output()
        .unwrap()
}

#[test]
fn codex_gets_a_goethe_profile_without_touching_the_users_default() {
    let (home, user_home) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    setup(home.path(), user_home.path());
    let out = connect(home.path(), user_home.path(), &["codex"]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert_eq!(String::from_utf8_lossy(&out.stdout), "codex: connected\n");
    let config = fs::read_to_string(user_home.path().join(".codex/config.toml")).unwrap();
    assert!(config.contains("model = \"gpt-5\""), "{config}");
    assert!(config.contains("[model_providers.openai]"), "{config}");
    assert!(config.contains("[model_providers.goethe]"), "{config}");
    assert!(config.contains("base_url = \"https://node.example/v1\""), "{config}");
    assert!(config.contains("[profiles.goethe]"), "{config}");
    assert!(config.contains("model = \"org/big\""), "{config}");
    assert!(user_home.path().join(".codex/config.toml.goethe.bak").exists());
    let launcher = fs::read_to_string(home.path().join("bin/codex-goethe")).unwrap();
    assert!(launcher.contains("exec codex --profile goethe") && !launcher.contains("CODEX_CA_CERTIFICATE"), "another node's certificate is not ours: {launcher}");
}

#[test]
fn rerunning_codex_connect_is_idempotent() {
    let (home, user_home) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    setup(home.path(), user_home.path());
    assert!(connect(home.path(), user_home.path(), &["codex"]).status.success());
    let once = fs::read_to_string(user_home.path().join(".codex/config.toml")).unwrap();
    assert!(connect(home.path(), user_home.path(), &["codex"]).status.success());
    let twice = fs::read_to_string(user_home.path().join(".codex/config.toml")).unwrap();
    assert_eq!(once, twice);
}

#[test]
fn claude_gets_a_launcher_with_session_only_env_and_never_touches_settings_json() {
    let (home, user_home) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    setup(home.path(), user_home.path());
    fs::create_dir_all(user_home.path().join(".claude")).unwrap();
    fs::write(user_home.path().join(".claude/settings.json"), "{\"auth\": \"untouched\"}").unwrap();
    let out = connect(home.path(), user_home.path(), &["claude"]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let launcher = home.path().join("bin/claude-goethe");
    let script = fs::read_to_string(&launcher).unwrap();
    assert!(script.contains("ANTHROPIC_BASE_URL='https://node.example'"), "{script}");
    assert!(script.contains("ANTHROPIC_AUTH_TOKEN='goethe_sk_test'"), "{script}");
    assert!(script.contains("exec claude"), "{script}");
    let mode = fs::metadata(&launcher).unwrap().permissions().mode();
    assert_eq!(mode & 0o777, 0o700);
    let settings = fs::read_to_string(user_home.path().join(".claude/settings.json")).unwrap();
    assert_eq!(settings, "{\"auth\": \"untouched\"}");
}

#[test]
fn dry_run_writes_nothing() {
    let (home, user_home) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    setup(home.path(), user_home.path());
    let before = fs::read_to_string(user_home.path().join(".codex/config.toml")).unwrap();
    let out = connect(home.path(), user_home.path(), &["codex", "--dry-run"]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let after = fs::read_to_string(user_home.path().join(".codex/config.toml")).unwrap();
    assert_eq!(before, after);
    assert!(!home.path().join("bin/claude-goethe").exists());
}

#[test]
fn remove_reverses_exactly_what_connect_added() {
    let (home, user_home) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    setup(home.path(), user_home.path());
    assert!(connect(home.path(), user_home.path(), &["codex"]).status.success());
    assert!(connect(home.path(), user_home.path(), &["claude"]).status.success());
    assert!(connect(home.path(), user_home.path(), &["codex", "--remove"]).status.success());
    let config = fs::read_to_string(user_home.path().join(".codex/config.toml")).unwrap();
    assert!(!config.contains("goethe"), "{config}");
    assert!(!home.path().join("bin/codex-goethe").exists());
    assert!(config.contains("model = \"gpt-5\""), "{config}");
    assert!(connect(home.path(), user_home.path(), &["claude", "--remove"]).status.success());
    assert!(!home.path().join("bin/claude-goethe").exists());
}

fn connect_local(home: &std::path::Path, user_home: &std::path::Path, args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_goethe")).arg("connect").args(args).env("GOETHE_HOME", home).env("HOME", user_home).output().unwrap()
}

fn connect_keys(home: &std::path::Path) -> Vec<(String, Option<String>, String)> {
    let con = goethe_core::db::open(home).unwrap();
    let mut stmt = con.prepare("SELECT name, model_scope, key_id FROM api_keys WHERE name LIKE 'connect-%'").unwrap();
    stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?))).unwrap().flatten().collect()
}

#[test]
fn on_this_node_each_harness_gets_one_scoped_key_that_reruns_replace_and_remove_revokes() {
    let (home, user_home) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    setup(home.path(), user_home.path());
    for _ in 0..2 {
        let out = connect_local(home.path(), user_home.path(), &["codex"]);
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    }
    let keys = connect_keys(home.path());
    assert_eq!(keys.len(), 1, "{keys:?}");
    assert_eq!(keys[0].0, "connect-codex");
    assert!(keys[0].1.as_deref().is_some_and(|s| s.contains("org/big")), "{keys:?}");
    assert!(!connect_local(home.path(), user_home.path(), &["codex", "--expires", "soon"]).status.success());
    assert_eq!(connect_keys(home.path()), keys, "a failed rerun keeps the working key");
    let config = user_home.path().join(".codex/config.toml");
    let good = fs::read_to_string(&config).unwrap();
    fs::write(&config, "not = [toml").unwrap();
    let out = connect_local(home.path(), user_home.path(), &["codex"]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(!out.status.success() && stdout.starts_with("codex: failed: ") && stdout.contains("config.toml"), "{stdout}");
    assert!(out.stderr.is_empty(), "the failure is said once: {}", String::from_utf8_lossy(&out.stderr));
    assert_eq!(connect_keys(home.path()), keys, "a harness that could not be written keeps its working key");
    fs::write(&config, good).unwrap();
    assert!(connect_local(home.path(), user_home.path(), &["codex", "--remove"]).status.success());
    assert!(connect_keys(home.path()).is_empty());
}

#[test]
fn another_node_needs_its_own_key_and_model() {
    let (home, user_home) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let out = connect_local(home.path(), user_home.path(), &["codex", "--node-url", "https://other"]);
    assert_eq!(out.status.code(), Some(2), "{}", String::from_utf8_lossy(&out.stderr));
}

#[test]
fn a_harness_that_is_not_installed_fails_and_nothing_is_made_for_it() {
    let (home, user_home) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    setup(home.path(), user_home.path());
    fs::remove_dir_all(user_home.path().join(".codex")).unwrap();
    let out = connect(home.path(), user_home.path(), &["--all"]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(!out.status.success());
    assert!(stdout.starts_with("claude code: connected\ncodex: failed: ") && stdout.contains(".codex not found; is Codex installed?"), "{stdout}");
    assert!(!user_home.path().join(".codex").exists() && !home.path().join("bin/codex-goethe").exists());
    let other = tempfile::tempdir().unwrap();
    fs::create_dir_all(other.path().join("conf")).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_goethe"))
        .args(["connect", "codex", "--node-url", "https://node.example", "--key", "goethe_sk_test", "--model", "org/big"])
        .env("GOETHE_HOME", home.path())
        .env("HOME", user_home.path())
        .env("CODEX_HOME", other.path().join("conf"))
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stdout));
    assert!(fs::read_to_string(other.path().join("conf/config.toml")).unwrap().contains("[profiles.goethe]"), "CODEX_HOME is where Codex lives");
}
