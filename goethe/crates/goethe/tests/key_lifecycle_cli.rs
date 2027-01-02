// Offline CLI flows for upgraded keys, rotation overlap, audit export and member offboarding.

use goethe_core::{client::remote, db, gateway_cache, security};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

struct Cli {
    user: PathBuf,
    binary: PathBuf,
    home: Option<PathBuf>,
}

impl Cli {
    fn call(&self, args: &[&str]) -> Output {
        let mut c = Command::new(&self.binary);
        c.args(args)
            .env("HOME", &self.user)
            .env("GOETHE_NO_ERROR_REPORTS", "1")
            .env("GOETHE_NO_AUTOSTART", "1")
            .env("HTTPS_PROXY", "http://127.0.0.1:1")
            .env("HTTP_PROXY", "http://127.0.0.1:1");
        match &self.home {
            Some(h) => c.env("GOETHE_HOME", h),
            None => c.env_remove("GOETHE_HOME"),
        };
        c.output().unwrap()
    }

    fn ok(&self, args: &[&str]) -> String {
        let out = self.call(args);
        assert!(
            out.status.success(),
            "{args:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8(out.stdout).unwrap()
    }

    fn fail(&self, args: &[&str]) {
        let out = self.call(args);
        assert!(!out.status.success(), "{args:?} unexpectedly succeeded");
    }
}

fn valid(home: &Path, token: &str) -> bool {
    gateway_cache::load(home).has_key_hash(&security::token_hash(token))
}

fn pin(home: &Path, id: &str, user: &str) {
    let entry = serde_json::from_value(serde_json::json!({
        "key_id": id, "public_key": "test-public-key", "user_id": user,
        "cap": "trust", "added_by": "local", "added_ms": 1
    }))
    .unwrap();
    remote::pin(home, entry, remote::LOCAL).unwrap();
}

fn exercise(mode: u8) {
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path().join("installed");
    let other = dir.path().join("other");
    let user = dir.path().join("user");
    for p in [&home, &other, &user] {
        std::fs::create_dir_all(p).unwrap();
    }
    let (id, old) =
        security::create_key(&home, "legacy-private-name", Some(7), Some("90d"), Some("org/a"), false).unwrap();
    let (second, second_secret) = security::create_key(&home, "second", None, None, None, false).unwrap();
    let (third, third_secret) = security::create_key(&home, "third", None, None, None, false).unwrap();
    let (_, other_secret) = security::create_key(&other, "other", None, None, None, false).unwrap();
    let con = db::open(&home).unwrap();
    db::set_setting(&con, "public_bind", "127.0.0.1").unwrap();
    goethe_core::key_usage::add_usage(&con, &id, 3, 10, 5).unwrap();
    let before: (String, i64, Option<String>, String) = con
        .query_row(
            "SELECT token_hash, rpm_limit, expires_at, model_scope FROM api_keys WHERE key_id=?1",
            [&id],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
        )
        .unwrap();
    let version: i64 = con.query_row("PRAGMA user_version", [], |r| r.get(0)).unwrap();
    con.execute_batch("DROP TABLE credential_audit; DROP TABLE api_key_overlaps;")
        .unwrap();
    for trigger in ["create", "rotate", "delete", "scope", "limits"] {
        con.execute_batch(&format!("DROP TRIGGER IF EXISTS credential_audit_{trigger};"))
            .unwrap();
    }

    let mut cli = Cli {
        user,
        binary: env!("CARGO_BIN_EXE_goethe").into(),
        home: Some(home.clone()),
    };
    if mode > 0 {
        std::fs::create_dir_all(home.join("bin")).unwrap();
        std::fs::write(home.join(goethe_core::paths::HOME_MARKER), "").unwrap();
        cli.binary = home.join("bin").join("goethe");
        if std::fs::hard_link(env!("CARGO_BIN_EXE_goethe"), &cli.binary).is_err() {
            std::fs::copy(env!("CARGO_BIN_EXE_goethe"), &cli.binary).unwrap();
        }
        cli.home = if mode == 1 { None } else { Some(other.clone()) };
    }
    let config = "GOETHE_NO_ERROR_REPORTS=1\n";
    std::fs::write(home.join("goethe.env"), config).unwrap();

    if mode == 2 {
        let isolated = dir.path().join("isolated.json");
        let text = {
            cli.ok(&["api", "keys", "audit", "--output", isolated.to_str().unwrap()]);
            std::fs::read_to_string(isolated).unwrap()
        };
        assert!(text.contains("api_key"));
        cli.fail(&["api", "keys", "rotate", &id, "--overlap", "60", "--raw"]);
        cli.home = Some(home.clone());
    }

    let initial = dir.path().join("initial.json");
    cli.ok(&["api", "keys", "audit", "--output", initial.to_str().unwrap()]);
    let initial: serde_json::Value = serde_json::from_slice(&std::fs::read(initial).unwrap()).unwrap();
    assert!(!initial["events"].as_array().unwrap().iter().any(|e| e["result"] == "success"));
    let after: (String, i64, Option<String>, String) = con
        .query_row(
            "SELECT token_hash, rpm_limit, expires_at, model_scope FROM api_keys WHERE key_id=?1",
            [&id],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
        )
        .unwrap();
    assert_eq!(before, after);
    assert_eq!(
        con.query_row("PRAGMA user_version", [], |r| r.get::<_, i64>(0)).unwrap(),
        version
    );
    assert!(valid(&home, &old));
    assert_eq!(goethe_core::key_usage::totals_for_key(&con, &id).unwrap().3, 3);

    for bad in ["0", "3601", "-1", "forever"] {
        cli.fail(&["api", "keys", "rotate", &id, &format!("--overlap={bad}"), "--raw"]);
        assert!(valid(&home, &old));
    }
    let new = cli
        .ok(&["api", "keys", "rotate", &id, "--overlap", "3600", "--raw"])
        .trim()
        .to_string();
    assert!(new.starts_with("goethe_sk_") && !new.contains(' '));
    assert!(valid(&home, &old) && valid(&home, &new));
    cli.fail(&["api", "keys", "rotate", &id, "--overlap", "10", "--raw"]);
    cli.ok(&["api", "keys", "end-overlap", &id]);
    cli.ok(&["api", "keys", "end-overlap", &id]);
    assert!(!valid(&home, &old) && valid(&home, &new));

    let readable = cli.ok(&["api", "keys", "rotate", &id, "--overlap", "60"]);
    assert!(readable.contains("The old secret works until"));
    assert!(!readable.contains("The old secret no longer works."));
    let immediate = cli.ok(&["api", "keys", "rotate", &id, "--raw"]).trim().to_string();
    assert!(!valid(&home, &new) && valid(&home, &immediate));

    let second_new = cli
        .ok(&["api", "keys", "rotate", &second, "--overlap", "60", "--raw"])
        .trim()
        .to_string();
    cli.ok(&["api", "keys", "revoke", &second, &third]);
    for token in [&second_secret, &second_new, &third_secret] {
        assert!(!valid(&home, token));
    }

    let export = dir.path().join("audit.json");
    cli.ok(&["api", "keys", "audit", "--output", export.to_str().unwrap()]);
    assert_eq!(std::fs::metadata(&export).unwrap().permissions().mode() & 0o777, 0o600);
    let text = std::fs::read_to_string(&export).unwrap();
    for secret in [&old, &new, &immediate, &security::token_hash(&immediate)] {
        assert!(!text.contains(secret.as_str()));
    }
    assert!(!text.contains("legacy-private-name"));
    let events: serde_json::Value = serde_json::from_str(&text).unwrap();
    let uid = format!("local:uid:{}", unsafe { libc::geteuid() });
    assert!(events["events"]
        .as_array()
        .unwrap()
        .iter()
        .any(|e| e["key_id"] == id.as_str() && e["action"] == "rotate_overlap" && e["actor"] == uid.as_str()));
    cli.fail(&["api", "keys", "audit", "--output", export.to_str().unwrap()]);
    cli.fail(&["api", "keys", "audit"]);
    assert_eq!(std::fs::read_to_string(&export).unwrap(), text);

    pin(&home, "alice-passkey", "alice");
    pin(&home, "bob-passkey", "bob");
    let trust = std::fs::read(remote::path(&home)).unwrap();
    let preview: serde_json::Value = serde_json::from_str(&cli.ok(&["remote", "offboard", "alice"])).unwrap();
    assert_eq!(preview["applied"], false);
    assert_eq!(preview["trust"][0]["user_id"], "alice");
    assert!(preview["unattributed_local_keys"]
        .as_array()
        .unwrap()
        .iter()
        .any(|k| k == id.as_str()));
    assert!(preview["other_nodes"].as_str().unwrap().contains("not confirmed"));
    assert_eq!(std::fs::read(remote::path(&home)).unwrap(), trust);
    cli.fail(&["remote", "offboard", "alice", "--revoke", &id, "--apply"]);
    assert_eq!(std::fs::read(remote::path(&home)).unwrap(), trust);

    con.execute("INSERT INTO credential_audit (at, credential, key_id, action, result, actor) VALUES (strftime('%s','now'), 'api_key', ?1, 'create', 'success', 'user:alice')", [&id]).unwrap();
    let selected: serde_json::Value =
        serde_json::from_str(&cli.ok(&["remote", "offboard", "alice", "--revoke", &id])).unwrap();
    assert_eq!(selected["credentials"][0]["action"], "revoke");
    assert!(valid(&home, &immediate));
    cli.ok(&["remote", "offboard", "alice", "--revoke", &id, "--apply"]);
    cli.ok(&["remote", "offboard", "alice", "--revoke", &id, "--apply"]);
    assert!(!valid(&home, &immediate));
    let remaining = remote::load(&home).unwrap().trust;
    assert_eq!(
        remaining.iter().map(|t| t.user_id.as_str()).collect::<Vec<_>>(),
        ["bob"]
    );
    assert!(valid(&other, &other_secret));
    assert_eq!(std::fs::read_to_string(home.join("goethe.env")).unwrap(), config);
}

#[test]
fn upgraded_keys_work_with_an_explicit_goethe_home() {
    exercise(0);
}

#[test]
fn upgraded_keys_work_with_an_installed_binary_home() {
    exercise(1);
}

#[test]
fn explicit_goethe_home_overrides_the_installed_binary_home() {
    exercise(2);
}
