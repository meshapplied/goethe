// End-to-end CLI test for `goethe doctor --security --json`: real binary, real paths, strictly read-only.

use std::collections::BTreeMap;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::SystemTime;

fn snapshot_tree(root: &Path) -> BTreeMap<PathBuf, (u64, SystemTime)> {
    let mut out = BTreeMap::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(d) = stack.pop() {
        for entry in std::fs::read_dir(&d).unwrap() {
            let e = entry.unwrap();
            let p = e.path();
            let m = e.metadata().unwrap();
            if m.is_dir() {
                stack.push(p);
            } else {
                out.insert(p, (m.len(), m.modified().unwrap()));
            }
        }
    }
    out
}

#[test]
fn doctor_security_cli_is_readonly_and_checks_real_paths() {
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path().join("home");
    let user_home = dir.path().join("user");
    std::fs::create_dir_all(&home).unwrap();
    std::fs::create_dir_all(&user_home).unwrap();
    {
        let con = goethe_core::db::open(&home).unwrap();
        goethe_core::db::set_setting(&con, "public_bind", "0.0.0.0").unwrap();
    }
    let cert = goethe_core::nginx::tls_cert_path(&home);
    let key = goethe_core::nginx::tls_key_path(&home);
    std::fs::create_dir_all(cert.parent().unwrap()).unwrap();
    std::fs::write(&cert, b"cert").unwrap();
    std::fs::write(&key, b"key").unwrap();
    std::fs::set_permissions(&key, std::fs::Permissions::from_mode(0o600)).unwrap();
    let creds = goethe_core::client::link::credentials_path(&home);
    std::fs::create_dir_all(creds.parent().unwrap()).unwrap();
    std::fs::write(&creds, b"{}").unwrap();
    std::fs::set_permissions(&creds, std::fs::Permissions::from_mode(0o644)).unwrap();

    let before = snapshot_tree(&home);

    let out = Command::new(env!("CARGO_BIN_EXE_goethe"))
        .args(["doctor", "--security", "--json"])
        .env("GOETHE_HOME", &home)
        .env("HOME", &user_home)
        .env("GOETHE_NO_ERROR_REPORTS", "1")
        .env("GOETHE_NO_AUTOSTART", "1")
        .output()
        .unwrap();
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let checks: Vec<serde_json::Value> = serde_json::from_slice(&out.stdout).unwrap();
    let status = |name: &str| checks.iter().find(|c| c["name"] == name).unwrap()["status"].as_str().unwrap().to_string();
    assert_eq!(status("tls"), "OK");
    assert_eq!(status("credentials"), "WARN");
    assert_eq!(status("allowlist"), "FAIL");

    let after = snapshot_tree(&home);
    assert_eq!(before, after, "doctor --security must not create or modify any file in GOETHE_HOME");

    let con = goethe_core::db::open(&home).unwrap();
    assert!(goethe_core::features::pending(&con).is_empty(), "doctor --security must not write feature_counts");
}

#[test]
fn security_diagnostics_refuse_conflicting_modes() {
    let dir = tempfile::tempdir().unwrap();
    for mode in ["--fix", "--report", "--snapshot", "--public", "--hardware", "--deep", "example/model"] {
        let output = Command::new(env!("CARGO_BIN_EXE_goethe"))
            .args(["doctor", "--security", mode])
            .env("GOETHE_HOME", dir.path())
            .env("GOETHE_NO_ERROR_REPORTS", "1")
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(2), "{mode}");
    }
}

fn run_doctor_security(home: &Path, user_home: &Path, json: bool) -> std::process::Output {
    let mut args = vec!["doctor", "--security"];
    if json {
        args.push("--json");
    }
    Command::new(env!("CARGO_BIN_EXE_goethe"))
        .args(args)
        .env("GOETHE_HOME", home)
        .env("HOME", user_home)
        .env("GOETHE_NO_ERROR_REPORTS", "1")
        .env("GOETHE_NO_AUTOSTART", "1")
        .output()
        .unwrap()
}

fn parse_text_checks(stdout: &[u8]) -> Vec<(String, String, String)> {
    String::from_utf8_lossy(stdout)
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|line| {
            let mut parts = line.split_whitespace();
            let name = parts.next().unwrap().to_string();
            let status = parts.next().unwrap().to_string();
            let rest = line.split_once(&status).unwrap().1.trim().to_string();
            (name, status, rest)
        })
        .collect()
}

#[test]
fn doctor_security_reports_trace_and_learning_states_and_redacts_sentinels() {
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path().join("home");
    let user_home = dir.path().join("user");
    let custom_dir = dir.path().join("private_custom_traces_sentinel");
    std::fs::create_dir_all(&home).unwrap();
    std::fs::create_dir_all(&user_home).unwrap();

    let prompt_sentinel = "SENTINEL_PROMPT_BODY_9911";
    let key_label_sentinel = "secret_team_key_label_7722";
    let secret_sentinel = "goethe_sk_abcdef0123456789abcdef0123456789";

    let fresh_json = run_doctor_security(&home, &user_home, true);
    let fresh_text = run_doctor_security(&home, &user_home, false);
    assert!(fresh_json.status.success());
    assert!(fresh_text.status.success());
    let checks: Vec<serde_json::Value> = serde_json::from_slice(&fresh_json.stdout).unwrap();
    let from_json: Vec<(String, String, String)> = checks
        .iter()
        .map(|c| (c["name"].as_str().unwrap().into(), c["status"].as_str().unwrap().into(), c["hint"].as_str().unwrap().into()))
        .collect();
    assert_eq!(parse_text_checks(&fresh_text.stdout), from_json);
    let traces = checks.iter().find(|c| c["name"] == "traces").expect("traces check present");
    let learning = checks.iter().find(|c| c["name"] == "learning").expect("learning check present");
    assert_eq!(traces["status"], "OK");
    assert!(traces["hint"].as_str().unwrap().contains("disabled"));
    assert!(traces["hint"].as_str().unwrap().contains("new recording inactive"));
    assert!(traces["hint"].as_str().unwrap().contains("prior data none"));
    assert_eq!(learning["status"], "OK");
    assert!(learning["hint"].as_str().unwrap().contains("disabled"));
    assert!(!home.join("state.db").exists());

    let key_id = {
        let con = goethe_core::db::open(&home).unwrap();
        let (id, _) = goethe_core::security::create_key(&home, key_label_sentinel, None, Some("30d"), None, false).unwrap();
        drop(con);
        id
    };

    goethe_core::trace::set(&home, Some(true), std::slice::from_ref(&key_id), false, Some(custom_dir.to_str().unwrap()), None).unwrap();
    let model_dir = custom_dir.join("org--model");
    std::fs::create_dir_all(&model_dir).unwrap();
    std::fs::write(model_dir.join("s1.jsonl.gz"), format!("{prompt_sentinel} {secret_sentinel}")).unwrap();
    std::fs::create_dir_all(home.join("learn/sessions")).unwrap();
    std::fs::write(home.join("learn/sessions/abc.json"), prompt_sentinel).unwrap();
    {
        let con = goethe_core::db::open(&home).unwrap();
        goethe_core::db::set_setting(&con, "learn", r#"{"all":false,"models":["org/model-secret"]}"#).unwrap();
    }

    let before_on = snapshot_tree(&home);
    let on_json = run_doctor_security(&home, &user_home, true);
    let on_text = run_doctor_security(&home, &user_home, false);
    assert!(on_json.status.success());
    assert!(on_text.status.success());
    assert_eq!(before_on, snapshot_tree(&home));

    let combined = format!("{}{}", String::from_utf8_lossy(&on_json.stdout), String::from_utf8_lossy(&on_text.stdout));
    for forbidden in [prompt_sentinel, key_label_sentinel, secret_sentinel, &key_id, "private_custom_traces_sentinel", "org/model-secret"] {
        assert!(!combined.contains(forbidden), "leaked sentinel {forbidden} in output: {combined}");
    }
    let checks_on: Vec<serde_json::Value> = serde_json::from_slice(&on_json.stdout).unwrap();
    let from_json_on: Vec<(String, String, String)> = checks_on
        .iter()
        .map(|c| (c["name"].as_str().unwrap().into(), c["status"].as_str().unwrap().into(), c["hint"].as_str().unwrap().into()))
        .collect();
    assert_eq!(parse_text_checks(&on_text.stdout), from_json_on);
    let traces_on = checks_on.iter().find(|c| c["name"] == "traces").unwrap();
    assert!(traces_on["hint"].as_str().unwrap().contains("enabled"));
    assert!(traces_on["hint"].as_str().unwrap().contains("1 selected key"));
    assert!(traces_on["hint"].as_str().unwrap().contains("new recording active"));
    assert!(traces_on["hint"].as_str().unwrap().contains("prior data present"));
    let learning_on = checks_on.iter().find(|c| c["name"] == "learning").unwrap();
    assert!(learning_on["hint"].as_str().unwrap().contains("enabled"));
    assert!(learning_on["hint"].as_str().unwrap().contains("1 selected model"));
    assert!(learning_on["hint"].as_str().unwrap().contains("prior data present"));

    goethe_core::trace::set(&home, Some(false), &[], false, None, None).unwrap();
    let off_json = run_doctor_security(&home, &user_home, true);
    assert!(off_json.status.success());
    let checks_off: Vec<serde_json::Value> = serde_json::from_slice(&off_json.stdout).unwrap();
    let traces_off = checks_off.iter().find(|c| c["name"] == "traces").unwrap();
    assert!(traces_off["hint"].as_str().unwrap().contains("disabled"));
    assert!(traces_off["hint"].as_str().unwrap().contains("new recording inactive"));
    assert!(traces_off["hint"].as_str().unwrap().contains("prior data may remain"));

    {
        let con = goethe_core::db::open(&home).unwrap();
        goethe_core::db::set_setting(&con, "trace", "{not valid json").unwrap();
        goethe_core::db::set_setting(&con, "learn", "{not valid json").unwrap();
    }
    let bad_json = run_doctor_security(&home, &user_home, true);
    assert!(bad_json.status.success());
    let checks_bad: Vec<serde_json::Value> = serde_json::from_slice(&bad_json.stdout).unwrap();
    let traces_bad = checks_bad.iter().find(|c| c["name"] == "traces").unwrap();
    let learning_bad = checks_bad.iter().find(|c| c["name"] == "learning").unwrap();
    assert_eq!(traces_bad["status"], "FAIL");
    assert!(traces_bad["hint"].as_str().unwrap().contains("unknown"));
    assert_eq!(learning_bad["status"], "FAIL");
    assert!(learning_bad["hint"].as_str().unwrap().contains("unknown"));
}
