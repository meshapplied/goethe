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
