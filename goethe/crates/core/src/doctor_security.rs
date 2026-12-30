// Read-only security checks for `goethe doctor --security`: no writes, no network probes, no uploads, secrets redacted.

use crate::doctor::Check;
use rusqlite::{Connection, OpenFlags};
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

const PACK_EXPIRY_WARN_DAYS: i64 = 14;

pub struct SecurityProbe {
    pub now_unix: i64,
    pub daemon_uid: Option<u32>,
    pub ld_library_path_set: bool,
    pub credential_files: Vec<(String, PathBuf)>,
}

impl SecurityProbe {
    pub fn live(home: &Path) -> SecurityProbe {
        let mut credential_files = vec![
            ("platform/credentials.json".into(), home.join("platform/credentials.json")),
            ("certs/server.key".into(), home.join("certs/server.key")),
            ("goethe.env".into(), home.join("goethe.env")),
        ];
        if let Some(user_home) = std::env::var_os("HOME").map(PathBuf::from) {
            for (label, rel) in [
                ("opencode config", ".config/opencode/opencode.json"),
                ("claude settings", ".claude/settings.json"),
                ("codex config", ".codex/config.toml"),
                ("codex auth", ".codex/auth.json"),
            ] {
                credential_files.push((label.into(), user_home.join(rel)));
            }
        }
        SecurityProbe {
            now_unix: crate::sys::unix_secs(),
            daemon_uid: read_daemon_uid(home),
            ld_library_path_set: std::env::var_os("LD_LIBRARY_PATH").is_some_and(|v| !v.is_empty()),
            credential_files,
        }
    }
}

pub fn run(home: &Path, json: bool) -> Result<(), String> {
    let checks = security_checks(home, &SecurityProbe::live(home));
    if json {
        println!("{}", serde_json::to_string_pretty(&checks).unwrap_or_else(|_| "[]".into()));
    } else {
        for c in &checks {
            println!("{:<18} {:<5} {}", c.name, c.status, c.hint);
        }
    }
    Ok(())
}

pub fn security_checks(home: &Path, probe: &SecurityProbe) -> Vec<Check> {
    let con = open_readonly_db(home);
    let bind = con.as_ref().and_then(|c| crate::db::setting(c, "public_bind")).map(|v| v.trim().to_string()).filter(|v| !v.is_empty()).unwrap_or_else(|| "127.0.0.1".to_string());
    let is_loopback = bind.parse::<std::net::IpAddr>().is_ok_and(|ip| ip.is_loopback());
    let sharing = crate::public_share::active(home).is_some_and(|s| s.until > probe.now_unix);
    let exposed = !is_loopback || sharing;
    vec![
        check_listener(&bind, crate::nginx::public_port_u16(home), is_loopback, sharing),
        check_tls(home, exposed),
        check_allowlist(con.as_ref(), exposed),
        check_api_keys(con.as_ref(), probe.now_unix),
        check_reporting(home),
        check_credential_perms(&probe.credential_files),
        check_daemon_privilege(probe.daemon_uid),
        check_ld_library_path(probe.ld_library_path_set),
        check_pack_index(home, probe.now_unix),
    ]
}

fn item(name: &str, status: &str, hint: impl Into<String>) -> Check {
    Check { name: name.into(), status: status.into(), hint: crate::scrub::scrub(&hint.into()) }
}

fn open_readonly_db(home: &Path) -> Option<Connection> {
    let path = home.join("state.db");
    if !path.is_file() {
        return None;
    }
    Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX).ok()
}

fn read_daemon_uid(home: &Path) -> Option<u32> {
    let pid: u32 = fs::read_to_string(home.join("goethed.running")).ok()?.trim().parse().ok()?;
    let status = fs::read_to_string(format!("/proc/{pid}/status")).ok()?;
    status
        .lines()
        .find_map(|l| l.strip_prefix("Uid:"))?
        .split_whitespace()
        .next()?
        .parse()
        .ok()
}

fn check_listener(bind: &str, port: u16, is_loopback: bool, sharing: bool) -> Check {
    if !is_loopback {
        item(
            "listener",
            "WARN",
            format!("gateway binds {bind}:{port} (non-loopback); keep an IP allowlist tight or run goethe api expose --local"),
        )
    } else if sharing {
        item("listener", "WARN", format!("loopback bind {bind}:{port} with temporary public sharing active; run goethe api expose --local to close"))
    } else {
        item("listener", "OK", format!("loopback only ({bind}:{port}), public sharing closed"))
    }
}

fn check_tls(home: &Path, exposed: bool) -> Check {
    let cert = home.join("certs/server.crt");
    let key = home.join("certs/server.key");
    if !exposed {
        return item("tls", "OK", "loopback listener (TLS not required for 127.0.0.1)");
    }
    if !cert.is_file() || !key.is_file() {
        return item("tls", "FAIL", "exposed listener is missing certs/server.crt or certs/server.key; regenerate gateway TLS certificates");
    }
    let mode = fs::metadata(&key).map(|m| m.permissions().mode() & 0o777).unwrap_or(0o777);
    if mode & 0o077 != 0 {
        return item("tls", "WARN", format!("certs/server.key permissions are {mode:04o}; tighten with chmod 600"));
    }
    item("tls", "OK", "gateway TLS certificate and private key present with restricted permissions")
}

fn check_allowlist(con: Option<&Connection>, exposed: bool) -> Check {
    let cidrs: Vec<String> = con
        .and_then(|c| {
            let mut stmt = c.prepare("SELECT cidr FROM ip_allowlist").ok()?;
            let rows = stmt.query_map([], |r| r.get(0)).ok()?.collect::<Result<Vec<String>, _>>().ok();
            rows
        })
        .unwrap_or_default();
    if !exposed {
        return item("allowlist", "OK", format!("loopback only ({} allowlist entries stored)", cidrs.len()));
    }
    if cidrs.is_empty() {
        return item("allowlist", "FAIL", "exposed listener has an empty IP allowlist; add CIDRs with goethe api allow add CIDR");
    }
    if cidrs.iter().any(|c| c == "0.0.0.0/0" || c == "::/0") {
        return item("allowlist", "WARN", "IP allowlist contains a wildcard (0.0.0.0/0 or ::/0); replace with specific CIDRs");
    }
    item("allowlist", "OK", format!("{} explicit CIDR allowlist entries", cidrs.len()))
}

fn check_api_keys(con: Option<&Connection>, now_unix: i64) -> Check {
    let Some(con) = con else {
        return item("api_keys", "OK", "no local state database yet");
    };
    let rows: Vec<(Option<String>, Option<String>, i64)> = con
        .prepare("SELECT expires_at, model_scope, is_admin FROM api_keys")
        .ok()
        .and_then(|mut s| s.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?))).ok()?.collect::<Result<Vec<_>, _>>().ok())
        .unwrap_or_default();
    if rows.is_empty() {
        return item("api_keys", "OK", "no API keys configured");
    }
    let mut no_expiry = 0usize;
    let mut unscoped = 0usize;
    let mut expired = 0usize;
    for (exp, scope, is_admin) in &rows {
        let is_expired = exp
            .as_deref()
            .and_then(|s| chrono::DateTime::parse_from_rfc3339(s).ok())
            .is_some_and(|dt| dt.timestamp() <= now_unix);
        if is_expired {
            expired += 1;
            continue;
        }
        if exp.as_deref().map(str::trim).unwrap_or("").is_empty() {
            no_expiry += 1;
        }
        let s = scope.as_deref().map(str::trim).unwrap_or("");
        if *is_admin == 0 && (s.is_empty() || s == "*") {
            unscoped += 1;
        }
    }
    if no_expiry > 0 || unscoped > 0 || expired > 0 {
        return item(
            "api_keys",
            "WARN",
            format!(
                "{} total keys ({no_expiry} without expiry, {unscoped} unscoped, {expired} expired); rotate or scope keys with goethe api key",
                rows.len()
            ),
        );
    }
    item("api_keys", "OK", format!("{} keys, all scoped with active expiry", rows.len()))
}

fn check_reporting(home: &Path) -> Check {
    let off = crate::errcode::reports_off_in(home);
    let linked = crate::client::login::is_linked(home);
    let mode = if off { "error uploads disabled (GOETHE_NO_ERROR_REPORTS=1)" } else { "error uploads enabled (codes + scrubbed metadata; set GOETHE_NO_ERROR_REPORTS=1 to disable)" };
    let link = if linked { "linked to console" } else { "unlinked" };
    item("reporting", "OK", format!("{mode}; node {link}"))
}

fn check_credential_perms(files: &[(String, PathBuf)]) -> Check {
    let mut loose = Vec::new();
    let mut checked = 0usize;
    for (label, path) in files {
        let Ok(meta) = fs::metadata(path) else { continue };
        if !meta.is_file() {
            continue;
        }
        checked += 1;
        let mode = meta.permissions().mode() & 0o777;
        if mode & 0o077 != 0 {
            loose.push(format!("{label} ({mode:04o})"));
        }
    }
    if !loose.is_empty() {
        return item("credentials", "WARN", format!("group/world-accessible credential files: {}; tighten with chmod 600", loose.join(", ")));
    }
    item("credentials", "OK", format!("{checked} local credential files checked, all owner-only"))
}

fn check_daemon_privilege(uid: Option<u32>) -> Check {
    match uid {
        Some(0) => item("daemon_user", "WARN", "goethed is running as root (uid 0); run goethed under a dedicated non-root user"),
        Some(u) => item("daemon_user", "OK", format!("goethed running as non-root uid {u}")),
        None => item("daemon_user", "OK", "goethed process uid unavailable (daemon not running)"),
    }
}

fn check_ld_library_path(set: bool) -> Check {
    if set {
        item("ld_library_path", "WARN", "LD_LIBRARY_PATH is set in this environment and may be inherited by engines; unset it before starting goethed")
    } else {
        item("ld_library_path", "OK", "LD_LIBRARY_PATH is unset")
    }
}

fn check_pack_index(home: &Path, now_unix: i64) -> Check {
    let serial = fs::read_to_string(home.join("packs/serial")).ok().and_then(|s| s.trim().parse::<u64>().ok());
    let cached = fs::read_to_string(home.join("packs/catalog/index.json")).ok();
    let parsed = cached.as_deref().and_then(|s| serde_json::from_str::<serde_json::Value>(s).ok());
    let idx_serial = parsed.as_ref().and_then(|v| v.get("serial").and_then(|x| x.as_u64())).or(serial);
    let expires_str = parsed.as_ref().and_then(|v| v.get("expires_at").or_else(|| v.get("expires")).and_then(|x| x.as_str()));
    let Some(exp_s) = expires_str else {
        let note = idx_serial.map_or_else(|| "no local pack index metadata cached".into(), |s| format!("local pack serial {s}; index expiry unavailable locally"));
        return item("pack_index", "OK", note);
    };
    let Some(exp_ts) = chrono::DateTime::parse_from_rfc3339(exp_s).ok().map(|d| d.timestamp()) else {
        return item("pack_index", "WARN", "cached pack index has an unreadable expires_at timestamp");
    };
    let days = (exp_ts - now_unix) / 86_400;
    let serial_note = idx_serial.map_or_else(String::new, |s| format!("serial {s}, "));
    if exp_ts <= now_unix {
        item("pack_index", "WARN", format!("{serial_note}cached pack index expired; refresh with goethe update --check"))
    } else if days <= PACK_EXPIRY_WARN_DAYS {
        item("pack_index", "WARN", format!("{serial_note}cached pack index expires in {days}d; refresh with goethe update --check"))
    } else {
        item("pack_index", "OK", format!("{serial_note}cached pack index valid for {days}d"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    fn write_mode(path: &Path, bytes: &[u8], mode: u32) {
        if let Some(p) = path.parent() {
            fs::create_dir_all(p).unwrap();
        }
        fs::write(path, bytes).unwrap();
        fs::set_permissions(path, fs::Permissions::from_mode(mode)).unwrap();
    }

    #[test]
    fn secure_fixture_passes_readonly_and_redacts_secrets() {
        let h = tempfile::tempdir().unwrap();
        let now = 1_800_000_000i64;
        write_mode(&h.path().join("goethe.env"), b"GOETHE_NO_ERROR_REPORTS=1\n", 0o600);
        write_mode(&h.path().join("packs/serial"), b"42\n", 0o600);
        let future = chrono::DateTime::from_timestamp(now + 60 * 86_400, 0).unwrap().to_rfc3339();
        write_mode(&h.path().join("packs/catalog/index.json"), format!(r#"{{"serial":42,"expires_at":"{future}"}}"#).as_bytes(), 0o600);
        {
            let con = crate::db::open(h.path()).unwrap();
            con.execute(
                "INSERT INTO api_keys (key_id, name, token_hash, raw_prefix, expires_at, model_scope, is_admin, token) VALUES ('k1', 'ci', 'hash1', 'goethe_sk_', ?1, 'qwen', 0, 'goethe_sk_live_secret_value_999')",
                [&future],
            ).unwrap();
        }
        let cred = h.path().join("harness.json");
        write_mode(&cred, b"{\"api_key\":\"sk-ant-secret-123\"}", 0o600);
        let probe = SecurityProbe {
            now_unix: now,
            daemon_uid: Some(1000),
            ld_library_path_set: false,
            credential_files: vec![("harness".into(), cred), ("goethe.env".into(), h.path().join("goethe.env"))],
        };
        let checks = security_checks(h.path(), &probe);
        assert!(checks.iter().all(|c| c.status == "OK"), "{checks:?}");
        let json = serde_json::to_string(&checks).unwrap();
        assert!(!json.contains("goethe_sk_live_secret_value_999"));
        assert!(!json.contains("sk-ant-secret-123"));
        assert!(!h.path().join("errors.log").exists(), "security check must never write errors.log");
    }

    #[test]
    fn insecure_fixture_flags_findings_without_leaking_secrets_or_creating_files() {
        let h = tempfile::tempdir().unwrap();
        let now = 1_800_000_000i64;

        let past = chrono::DateTime::from_timestamp(now - 86_400, 0).unwrap().to_rfc3339();
        write_mode(&h.path().join("packs/catalog/index.json"), format!(r#"{{"serial":7,"expires_at":"{past}"}}"#).as_bytes(), 0o644);
        {
            let con = crate::db::open(h.path()).unwrap();
            crate::db::set_setting(&con, "public_bind", "0.0.0.0").unwrap();
            con.execute(
                "INSERT INTO api_keys (key_id, name, token_hash, raw_prefix, expires_at, model_scope, is_admin, token) VALUES ('k1', 'open', 'hash1', 'goethe_sk_', NULL, NULL, 0, 'goethe_sk_leaked_token_abc')",
                [],
            ).unwrap();
        }
        let loose = h.path().join("opencode.json");
        write_mode(&loose, b"secret", 0o644);
        let probe = SecurityProbe {
            now_unix: now,
            daemon_uid: Some(0),
            ld_library_path_set: true,
            credential_files: vec![("opencode config".into(), loose)],
        };
        let checks = security_checks(h.path(), &probe);
        let by = |name: &str| checks.iter().find(|c| c.name == name).unwrap();
        assert_eq!(by("listener").status, "WARN");
        assert_eq!(by("tls").status, "FAIL");
        assert_eq!(by("allowlist").status, "FAIL");
        assert_eq!(by("api_keys").status, "WARN");
        assert_eq!(by("credentials").status, "WARN");
        assert_eq!(by("daemon_user").status, "WARN");
        assert_eq!(by("ld_library_path").status, "WARN");
        assert_eq!(by("pack_index").status, "WARN");
        let json = serde_json::to_string(&checks).unwrap();
        assert!(!json.contains("goethe_sk_leaked_token_abc"));
        assert!(!h.path().join("errors.log").exists());
    }
}
