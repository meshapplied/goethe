// Read-only security checks for `goethe doctor --security`: no writes, no network probes, no uploads, secrets redacted.

use crate::doctor::Check;
use rusqlite::{Connection, OpenFlags};
use std::fs;
use std::net::Ipv4Addr;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

const PACK_EXPIRY_WARN_DAYS: i64 = 14;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifiedPackIndex {
    pub serial: u64,
    pub expires: String,
}

pub enum PackIndexState {
    Verified(VerifiedPackIndex),
    Unverified(String),
    Unavailable,
}

pub struct SecurityProbe {
    pub now_unix: i64,
    pub daemon_uid: Option<u32>,
    pub ld_library_path_set: Option<bool>,
    pub credential_files: Vec<(String, PathBuf)>,
    pub interface_ip: fn(&str) -> Option<Ipv4Addr>,
    pub pack_index: Box<dyn Fn(&Path) -> PackIndexState>,
}

impl SecurityProbe {
    pub fn live(home: &Path) -> SecurityProbe {
        let mut credential_files = vec![
            ("platform/credentials".into(), crate::client::link::credentials_path(home)),
            ("nginx/certs/server.key".into(), crate::nginx::tls_key_path(home)),
            ("goethe.env".into(), home.join("goethe.env")),
        ];
        if let Some(user_home) = std::env::var_os("HOME").map(PathBuf::from) {
            for &h in crate::harness::Harness::ALL {
                credential_files.push((format!("{} credentials", h.id()), h.cred_path(home, &user_home)));
            }
            for (label, rel) in [
                ("opencode config", ".config/opencode/opencode.json"),
                ("claude settings", ".claude/settings.json"),
                ("codex config", ".codex/config.toml"),
                ("codex auth", ".codex/auth.json"),
            ] {
                credential_files.push((label.into(), user_home.join(rel)));
            }
        }
        let daemon = daemon_proc(home);
        SecurityProbe {
            now_unix: crate::sys::unix_secs(),
            daemon_uid: daemon.as_deref().and_then(read_daemon_uid),
            ld_library_path_set: daemon.as_deref().and_then(daemon_library_path),
            credential_files,
            interface_ip: crate::nginx::interface_ipv4,
            pack_index: Box::new(verify_local_pack_index),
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

enum DbState {
    Missing,
    Open(Connection),
    Error,
}

pub fn security_checks(home: &Path, probe: &SecurityProbe) -> Vec<Check> {
    let db = open_readonly_db(home);
    let (listener_check, exposed) = check_listener(home, &db, probe);
    vec![
        listener_check,
        check_tls(home, exposed),
        check_allowlist(&db, exposed),
        check_api_keys(&db, probe.now_unix),
        check_reporting(home),
        check_traces(home, &db),
        check_learning(home, &db),
        check_credential_perms(&probe.credential_files),
        check_daemon_privilege(probe.daemon_uid),
        check_ld_library_path(probe.ld_library_path_set),
        check_pack_index(&(probe.pack_index)(home), probe.now_unix),
    ]
}

fn item(name: &str, status: &str, hint: impl Into<String>) -> Check {
    Check { name: name.into(), status: status.into(), hint: crate::scrub::scrub(&hint.into()) }
}

fn open_readonly_db(home: &Path) -> DbState {
    let path = home.join("state.db");
    if !path.exists() {
        return DbState::Missing;
    }
    let has_wal = home.join("state.db-wal").exists();
    let opened = if has_wal {
        Connection::open_with_flags(&path, OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX)
    } else {
        let uri = format!("file:{}?mode=ro&immutable=1", path.to_string_lossy());
        Connection::open_with_flags(uri, OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_URI | OpenFlags::SQLITE_OPEN_NO_MUTEX)
    };
    match opened {
        Ok(con) => match con.query_row("SELECT 1 FROM sqlite_master LIMIT 1", [], |r| r.get::<_, i64>(0)) {
            Ok(_) | Err(rusqlite::Error::QueryReturnedNoRows) => DbState::Open(con),
            Err(_) => DbState::Error,
        },
        Err(_) => DbState::Error,
    }
}

fn daemon_proc(home: &Path) -> Option<PathBuf> {
    // A stale PID marker is ignored when the process is no longer goethed.
    let pid: u32 = fs::read_to_string(home.join("goethed.running")).ok()?.trim().parse().ok()?;
    let dir = PathBuf::from(format!("/proc/{pid}"));
    (fs::read_to_string(dir.join("comm")).ok()?.trim() == "goethed").then_some(dir)
}

fn daemon_library_path(dir: &Path) -> Option<bool> {
    // Only the presence of the daemon's startup setting is reported.
    let env = fs::read(dir.join("environ")).ok()?;
    Some(env.split(|&b| b == 0).any(|line| line.strip_prefix(b"LD_LIBRARY_PATH=").is_some_and(|v| !v.is_empty())))
}

fn read_daemon_uid(dir: &Path) -> Option<u32> {
    let status = fs::read_to_string(dir.join("status")).ok()?;
    status
        .lines()
        .find_map(|l| l.strip_prefix("Uid:"))?
        .split_whitespace()
        .next()?
        .parse()
        .ok()
}

fn verify_local_pack_index(home: &Path) -> PackIndexState {
    let work = home.join("packs");
    let (ix, sg) = (work.join("index.json"), work.join("index.sig"));
    if !ix.is_file() || !sg.is_file() {
        if work.join("catalog").join("index.json").is_file() {
            return PackIndexState::Unverified("only unverified catalog index present; verified pack-index metadata unavailable".into());
        }
        return PackIndexState::Unavailable;
    }
    let python = home.join("py-env/bin/python");
    if !python.is_file() {
        return PackIndexState::Unverified("signed pack index present but local verifier (goethe-engine) is unavailable".into());
    }
    let Ok(last) = crate::packs::last_serial(home) else {
        return PackIndexState::Unverified("local pack index serial is unreadable".into());
    };
    let out = crate::sys::output_within(
        std::process::Command::new(python).args([
            "-I",
            "-B",
            "-m",
            "goethe_engine",
            "index",
            "verify",
            "--index",
            &ix.to_string_lossy(),
            "--sig",
            &sg.to_string_lossy(),
            "--last-serial",
            &last.to_string(),
        ]), std::time::Duration::from_secs(15));
    let Ok(out) = out else {
        return PackIndexState::Unverified("could not execute pack index verifier".into());
    };
    if !out.status.success() {
        if String::from_utf8_lossy(&out.stderr).contains("index expired") {
            return PackIndexState::Unverified("local pack index expired; refresh the signed index".into());
        }
        return PackIndexState::Unverified("local pack index signature or rollback check failed".into());
    }
    let Ok(v) = serde_json::from_slice::<serde_json::Value>(&out.stdout) else {
        return PackIndexState::Unverified("pack index verifier returned unreadable output".into());
    };
    match (v["serial"].as_u64(), v["expires"].as_str()) {
        (Some(serial), Some(expires)) => PackIndexState::Verified(VerifiedPackIndex { serial, expires: expires.to_string() }),
        _ => PackIndexState::Unverified("pack index verifier output missing serial or expires".into()),
    }
}

fn check_listener(home: &Path, db: &DbState, probe: &SecurityProbe) -> (Check, bool) {
    let port = crate::nginx::public_port_u16(home);
    let sharing = crate::public_share::active(home).is_some_and(|s| s.until > probe.now_unix);
    let con = match db {
        DbState::Error => return (item("listener", "FAIL", "state.db is unreadable; cannot determine gateway bind exposure"), true),
        DbState::Missing => None,
        DbState::Open(c) => Some(c),
    };
    if let Some(iface) = con
        .and_then(|c| crate::db::setting(c, "public_bind_interface"))
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
    {
        return match (probe.interface_ip)(&iface) {
            Some(ip) if ip.is_loopback() && !sharing => (item("listener", "OK", format!("loopback interface {iface} ({ip}:{port}), public sharing closed")), false),
            Some(ip) => (
                item("listener", "WARN", format!("gateway follows non-loopback interface {iface} ({ip}:{port}); keep IP allowlist tight or run goethe api expose local")),
                true,
            ),
            None => (
                item("listener", "WARN", format!("gateway follows interface {iface} (waiting for IPv4; will expose on port {port} when up); keep IP allowlist tight or run goethe api expose local")),
                true,
            ),
        };
    }
    let bind = con
        .and_then(|c| crate::db::setting(c, "public_bind"))
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| "127.0.0.1".to_string());
    let is_loopback = bind.parse::<std::net::IpAddr>().is_ok_and(|ip| ip.is_loopback());
    if !is_loopback {
        (
            item("listener", "WARN", format!("gateway binds {bind}:{port} (non-loopback); keep an IP allowlist tight or run goethe api expose local")),
            true,
        )
    } else if sharing {
        (
            item("listener", "WARN", format!("loopback bind {bind}:{port} with temporary public sharing active; run goethe api expose local to close")),
            true,
        )
    } else {
        (item("listener", "OK", format!("loopback only ({bind}:{port}), public sharing closed")), false)
    }
}

fn check_tls(home: &Path, exposed: bool) -> Check {
    let cert = crate::nginx::tls_cert_path(home);
    let key = crate::nginx::tls_key_path(home);
    if !exposed {
        return item("tls", "OK", "loopback listener (TLS not required for 127.0.0.1)");
    }
    if !cert.is_file() || !key.is_file() {
        return item("tls", "FAIL", "exposed listener is missing nginx/certs/server.crt or nginx/certs/server.key; regenerate gateway TLS certificates");
    }
    let mode = fs::metadata(&key).map(|m| m.permissions().mode() & 0o777).unwrap_or(0o777);
    if mode & 0o077 != 0 {
        return item("tls", "WARN", format!("nginx/certs/server.key permissions are {mode:04o}; tighten with chmod 600"));
    }
    item("tls", "OK", "gateway TLS certificate and private key present with restricted permissions")
}

fn check_allowlist(db: &DbState, exposed: bool) -> Check {
    let cidrs = match db {
        DbState::Error => return item("allowlist", "FAIL", "state.db is unreadable; cannot verify IP allowlist"),
        DbState::Missing => Vec::new(),
        DbState::Open(con) => {
            let mut stmt = match con.prepare("SELECT cidr FROM ip_allowlist") {
                Ok(s) => s,
                Err(_) => return item("allowlist", "FAIL", "ip_allowlist table is unreadable in state.db"),
            };
            let rows = stmt.query_map([], |r| r.get(0)).and_then(|it| it.collect::<Result<Vec<String>, _>>());
            match rows {
                Ok(v) => v,
                Err(_) => return item("allowlist", "FAIL", "failed to read ip_allowlist rows from state.db"),
            }
        }
    };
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

fn check_api_keys(db: &DbState, now_unix: i64) -> Check {
    let con = match db {
        DbState::Error => return item("api_keys", "FAIL", "state.db is unreadable; cannot audit API keys"),
        DbState::Missing => return item("api_keys", "OK", "no local state database yet"),
        DbState::Open(c) => c,
    };
    let mut stmt = match con.prepare("SELECT expires_at, model_scope, is_admin FROM api_keys") {
        Ok(s) => s,
        Err(_) => return item("api_keys", "FAIL", "api_keys table is unreadable in state.db"),
    };
    let rows = match stmt
        .query_map([], |r| Ok((r.get::<_, Option<String>>(0)?, r.get::<_, Option<String>>(1)?, r.get::<_, i64>(2)?)))
        .and_then(|it| it.collect::<Result<Vec<_>, _>>())
    {
        Ok(v) => v,
        Err(_) => return item("api_keys", "FAIL", "failed to read api_keys rows from state.db"),
    };
    if rows.is_empty() {
        return item("api_keys", "OK", "no API keys configured");
    }
    let mut no_expiry = 0usize;
    let mut unscoped = 0usize;
    let mut expired = 0usize;
    for (exp, scope, is_admin) in &rows {
        if crate::security::key_expired_at(exp, now_unix) {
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
                "{} total keys ({no_expiry} without expiry, {unscoped} unscoped, {expired} expired); rotate or scope keys with goethe api keys",
                rows.len()
            ),
        );
    }
    item("api_keys", "OK", format!("{} keys, all scoped with active expiry", rows.len()))
}

fn check_reporting(home: &Path) -> Check {
    let off = crate::errcode::reports_off_in(home);
    let linked = crate::client::login::is_linked(home);
    let mode = if off {
        "error uploads disabled (GOETHE_NO_ERROR_REPORTS=1)"
    } else {
        "error uploads enabled (codes + allowlisted metadata; set GOETHE_NO_ERROR_REPORTS=1 to disable)"
    };
    let link = if linked { "linked to console" } else { "unlinked" };
    item("reporting", "OK", format!("{mode}; node {link}"))
}

enum SettingState<T> {
    Missing,
    Value(T),
    Unknown(&'static str),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PriorData {
    None,
    Present,
    Unknown,
}

fn read_setting_json<T: serde::de::DeserializeOwned>(db: &DbState, key: &str) -> SettingState<T> {
    let con = match db {
        DbState::Missing => return SettingState::Missing,
        DbState::Error => return SettingState::Unknown("state.db is unreadable"),
        DbState::Open(c) => c,
    };
    match crate::db::setting_result(con, key) {
        Ok(None) => SettingState::Missing,
        Ok(Some(raw)) => match serde_json::from_str::<T>(&raw) {
            Ok(v) => SettingState::Value(v),
            Err(_) => SettingState::Unknown("setting JSON is unreadable"),
        },
        Err(_) => SettingState::Unknown("goethe_settings table is unreadable"),
    }
}

fn dir_has_suffix(dir: &Path, suffix: &str, max_depth: usize) -> PriorData {
    let mut stack = vec![(dir.to_path_buf(), 0usize)];
    let mut saw_error = false;
    while let Some((path, depth)) = stack.pop() {
        let entries = match fs::read_dir(&path) {
            Ok(it) => it,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(_) => {
                saw_error = true;
                continue;
            }
        };
        for entry in entries {
            let Ok(entry) = entry else {
                saw_error = true;
                continue;
            };
            let Ok(ft) = entry.file_type() else {
                saw_error = true;
                continue;
            };
            if ft.is_symlink() {
                continue;
            }
            if ft.is_file() {
                if entry.file_name().to_string_lossy().ends_with(suffix) {
                    return PriorData::Present;
                }
            } else if ft.is_dir() && depth < max_depth {
                stack.push((entry.path(), depth + 1));
            }
        }
    }
    if saw_error { PriorData::Unknown } else { PriorData::None }
}

fn prior_label(active: bool, prior: PriorData) -> (&'static str, &'static str) {
    match prior {
        PriorData::None => ("OK", "prior data none"),
        PriorData::Present if active => ("OK", "prior data present"),
        PriorData::Present => ("OK", "prior data may remain"),
        PriorData::Unknown => ("WARN", "prior data unknown (folder unreadable)"),
    }
}

fn check_traces(home: &Path, db: &DbState) -> Check {
    let cfg = match read_setting_json::<crate::trace::TraceConfig>(db, "trace") {
        SettingState::Missing => crate::trace::TraceConfig::default(),
        SettingState::Value(c) => c,
        SettingState::Unknown(why) => {
            return item("traces", "FAIL", format!("unknown ({why}); new recording unknown; prior data unknown"));
        }
    };
    let dir = cfg.dir(home);
    let prior = dir_has_suffix(&dir, ".jsonl.gz", 3);
    let (status, prior_text) = prior_label(cfg.on(), prior);
    if !cfg.on() {
        let detail = if cfg.stopped.is_some() {
            "disabled (stopped at size limit); new recording inactive"
        } else {
            "disabled; new recording inactive"
        };
        return item("traces", status, format!("{detail}; {prior_text}"));
    }
    let scope = if cfg.all_keys && cfg.except.is_empty() {
        "all keys".to_string()
    } else if cfg.all_keys {
        format!("all keys except {} excluded", cfg.except.len())
    } else {
        format!("{} selected key(s)", cfg.keys.len())
    };
    let location = if cfg.dir.is_some() { "custom folder" } else { "default folder" };
    item("traces", status, format!("enabled (scope: {scope}, {location}); new recording active; {prior_text}"))
}

fn check_learning(home: &Path, db: &DbState) -> Check {
    let cfg = match read_setting_json::<crate::learn::LearnConfig>(db, "learn") {
        SettingState::Missing => crate::learn::LearnConfig::default(),
        SettingState::Value(c) => c,
        SettingState::Unknown(why) => {
            return item("learning", "FAIL", format!("unknown ({why}); new recording unknown; prior data unknown"));
        }
    };
    let prior = dir_has_suffix(&home.join("learn").join("sessions"), ".json", 1);
    let (status, prior_text) = prior_label(cfg.on(), prior);
    if !cfg.on() {
        return item("learning", status, format!("disabled; new recording inactive; {prior_text}"));
    }
    let scope = if cfg.all && cfg.except.is_empty() {
        "all models".to_string()
    } else if cfg.all {
        format!("all models except {} excluded", cfg.except.len())
    } else {
        format!("{} selected model(s)", cfg.models.len())
    };
    item("learning", status, format!("enabled (scope: {scope}); new recording active; {prior_text}"))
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

fn check_ld_library_path(set: Option<bool>) -> Check {
    match set {
        Some(true) => item("ld_library_path", "WARN", "goethed started with LD_LIBRARY_PATH set; review engine inheritance"),
        Some(false) => item("ld_library_path", "OK", "goethed started without LD_LIBRARY_PATH"),
        None => item("ld_library_path", "WARN", "goethed startup environment unavailable"),
    }
}

fn check_pack_index(state: &PackIndexState, now_unix: i64) -> Check {
    match state {
        PackIndexState::Unavailable => item("pack_index", "OK", "verified pack-index metadata unavailable locally"),
        PackIndexState::Unverified(why) => item("pack_index", "WARN", why.clone()),
        PackIndexState::Verified(v) => {
            let Some(exp_ts) = chrono::DateTime::parse_from_rfc3339(&v.expires).ok().map(|d| d.timestamp()) else {
                return item("pack_index", "WARN", format!("verified pack index serial {} has unreadable expiry", v.serial));
            };
            let days = (exp_ts - now_unix) / 86_400;
            if exp_ts <= now_unix {
                item("pack_index", "WARN", format!("verified pack index serial {} expired; refresh with goethe update --check", v.serial))
            } else if days <= PACK_EXPIRY_WARN_DAYS {
                item("pack_index", "WARN", format!("verified pack index serial {} expires in {days}d; refresh with goethe update --check", v.serial))
            } else {
                item("pack_index", "OK", format!("verified pack index serial {}, valid for {days}d", v.serial))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_mode(path: &Path, bytes: &[u8], mode: u32) {
        if let Some(p) = path.parent() {
            fs::create_dir_all(p).unwrap();
        }
        fs::write(path, bytes).unwrap();
        fs::set_permissions(path, fs::Permissions::from_mode(mode)).unwrap();
    }

    #[test]
    fn pack_check_invokes_the_offline_index_subcommand() {
        let home = tempfile::tempdir().unwrap();
        let dir = home.path();
        for path in ["packs/index.json", "packs/index.sig"] {
            write_mode(&dir.join(path), b"fixture", 0o600);
        }
        let python = dir.join("py-env/bin/python");
        let script = br#"#!/bin/sh
[ "$1 $2 $3 $4 $5 $6" = "-I -B -m goethe_engine index verify" ] || exit 2
echo '{"serial":16,"expires":"2027-02-27T00:00:00Z"}'
"#;
        write_mode(&python, script, 0o700);
        assert!(matches!(verify_local_pack_index(dir), PackIndexState::Verified(VerifiedPackIndex { serial: 16, .. })));
        write_mode(&python, b"#!/bin/sh\necho 'index expired' >&2\nexit 1\n", 0o700);
        assert!(matches!(verify_local_pack_index(dir), PackIndexState::Unverified(reason) if reason.contains("expired")));
    }

    #[test]
    fn library_path_is_checked_only_in_the_daemon_environment() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(daemon_library_path(dir.path()), None);
        let path = dir.path().join("environ");
        fs::write(&path, b"OTHER=LD_LIBRARY_PATH=example\0LD_LIBRARY_PATH=\0").unwrap();
        assert_eq!(daemon_library_path(dir.path()), Some(false));
        fs::write(&path, b"OTHER=x\0LD_LIBRARY_PATH=/private/example\0").unwrap();
        assert_eq!(daemon_library_path(dir.path()), Some(true));
    }

    #[test]
    fn secure_fixture_passes_readonly_and_redacts_secrets() {
        let h = tempfile::tempdir().unwrap();
        let now = 1_800_000_000i64;
        write_mode(&h.path().join("goethe.env"), b"GOETHE_NO_ERROR_REPORTS=1\n", 0o600);
        write_mode(&crate::client::link::credentials_path(h.path()), b"{\"token\":\"mesh_node_secret\"}", 0o600);
        write_mode(&crate::nginx::tls_cert_path(h.path()), b"cert", 0o644);
        write_mode(&crate::nginx::tls_key_path(h.path()), b"key", 0o600);
        let future_date = chrono::DateTime::from_timestamp(now + 60 * 86_400, 0).unwrap().format("%Y-%m-%d").to_string();
        let future_rfc = chrono::DateTime::from_timestamp(now + 60 * 86_400, 0).unwrap().to_rfc3339();
        {
            let con = crate::db::open(h.path()).unwrap();
            con.execute(
                "INSERT INTO api_keys (key_id, name, token_hash, raw_prefix, expires_at, model_scope, is_admin, token) VALUES ('k1', 'ci', 'hash1', 'goethe_sk_', ?1, 'qwen', 0, 'goethe_sk_live_secret_value_999')",
                [&future_date],
            ).unwrap();
        }
        let probe = SecurityProbe {
            now_unix: now,
            daemon_uid: Some(1000),
            ld_library_path_set: Some(false),
            credential_files: vec![
                ("platform/credentials".into(), crate::client::link::credentials_path(h.path())),
                ("nginx/certs/server.key".into(), crate::nginx::tls_key_path(h.path())),
                ("goethe.env".into(), h.path().join("goethe.env")),
            ],
            interface_ip: |_| None,
            pack_index: Box::new(move |_| PackIndexState::Verified(VerifiedPackIndex { serial: 42, expires: future_rfc.clone() })),
        };
        let checks = security_checks(h.path(), &probe);
        assert!(checks.iter().all(|c| c.status == "OK"), "{checks:?}");
        let json = serde_json::to_string(&checks).unwrap();
        assert!(!json.contains("goethe_sk_live_secret_value_999"));
        assert!(!json.contains("mesh_node_secret"));
        assert!(!h.path().join("errors.log").exists());
    }

    #[test]
    fn insecure_fixture_flags_interface_bind_date_expiry_loose_creds_and_expired_pack() {
        let h = tempfile::tempdir().unwrap();
        let now = 1_800_000_000i64;
        let past_date = chrono::DateTime::from_timestamp(now - 2 * 86_400, 0).unwrap().format("%Y-%m-%d").to_string();
        let past_rfc = chrono::DateTime::from_timestamp(now - 86_400, 0).unwrap().to_rfc3339();
        {
            let con = crate::db::open(h.path()).unwrap();
            crate::db::set_setting(&con, "public_bind_interface", "eth0").unwrap();
            con.execute(
                "INSERT INTO api_keys (key_id, name, token_hash, raw_prefix, expires_at, model_scope, is_admin, token) VALUES ('k1', 'expired-day', 'hash1', 'goethe_sk_', ?1, 'qwen', 0, 'goethe_sk_leaked_token_abc')",
                [&past_date],
            ).unwrap();
        }
        write_mode(&crate::client::link::credentials_path(h.path()), b"secret", 0o644);
        let probe = SecurityProbe {
            now_unix: now,
            daemon_uid: Some(0),
            ld_library_path_set: Some(true),
            credential_files: vec![("platform/credentials".into(), crate::client::link::credentials_path(h.path()))],
            interface_ip: |_| Some(Ipv4Addr::new(10, 0, 0, 5)),
            pack_index: Box::new(move |_| PackIndexState::Verified(VerifiedPackIndex { serial: 7, expires: past_rfc.clone() })),
        };
        let checks = security_checks(h.path(), &probe);
        let by = |name: &str| checks.iter().find(|c| c.name == name).unwrap();
        assert_eq!(by("listener").status, "WARN");
        assert_eq!(by("tls").status, "FAIL");
        assert_eq!(by("allowlist").status, "FAIL");
        assert_eq!(by("api_keys").status, "WARN");
        assert!(by("api_keys").hint.contains("1 expired"), "{}", by("api_keys").hint);
        assert_eq!(by("credentials").status, "WARN");
        assert_eq!(by("daemon_user").status, "WARN");
        assert_eq!(by("ld_library_path").status, "WARN");
        assert_eq!(by("pack_index").status, "WARN");
        let json = serde_json::to_string(&checks).unwrap();
        assert!(!json.contains("goethe_sk_leaked_token_abc"));
        assert!(!h.path().join("errors.log").exists());
    }

    #[test]
    fn corrupt_db_fails_closed_and_unverified_pack_catalog_is_flagged() {
        let h = tempfile::tempdir().unwrap();
        fs::write(h.path().join("state.db"), b"not a sqlite database").unwrap();
        write_mode(&h.path().join("packs/catalog/index.json"), b"{\"serial\":99}", 0o600);
        let probe = SecurityProbe {
            now_unix: 1_800_000_000,
            daemon_uid: None,
            ld_library_path_set: Some(false),
            credential_files: Vec::new(),
            interface_ip: |_| None,
            pack_index: Box::new(verify_local_pack_index),
        };
        let checks = security_checks(h.path(), &probe);
        let by = |name: &str| checks.iter().find(|c| c.name == name).unwrap();
        assert_eq!(by("listener").status, "FAIL");
        assert_eq!(by("allowlist").status, "FAIL");
        assert_eq!(by("api_keys").status, "FAIL");
        assert_eq!(by("traces").status, "FAIL");
        assert!(by("traces").hint.contains("unknown"), "{}", by("traces").hint);
        assert_eq!(by("learning").status, "FAIL");
        assert!(by("learning").hint.contains("unknown"), "{}", by("learning").hint);
        assert_eq!(by("pack_index").status, "WARN");
        assert!(by("pack_index").hint.contains("unverified"), "{}", by("pack_index").hint);
    }

    #[test]
    fn traces_and_learning_cover_all_scopes_stopped_upgrade_and_unreadable_dir() {
        let h = tempfile::tempdir().unwrap();
        let con = crate::db::open(h.path()).unwrap();
        let probe = SecurityProbe {
            now_unix: 1_800_000_000,
            daemon_uid: Some(1000),
            ld_library_path_set: Some(false),
            credential_files: Vec::new(),
            interface_ip: |_| None,
            pack_index: Box::new(|_| PackIndexState::Unavailable),
        };
        let get = |name: &str| {
            security_checks(h.path(), &probe).into_iter().find(|c| c.name == name).unwrap()
        };

        assert_eq!(get("traces").status, "OK");
        assert!(get("traces").hint.contains("disabled; new recording inactive; prior data none"));
        assert_eq!(get("learning").status, "OK");
        assert!(get("learning").hint.contains("disabled; new recording inactive; prior data none"));

        crate::db::set_setting(&con, "trace", r#"{"enabled":true,"all_keys":true,"except":["k1","k2"]}"#).unwrap();
        crate::db::set_setting(&con, "learn", r#"{"all":true,"except":["org/m1"]}"#).unwrap();
        let t = get("traces");
        assert!(t.hint.contains("all keys except 2 excluded") && !t.hint.contains("k1"), "{}", t.hint);
        let l = get("learning");
        assert!(l.hint.contains("all models except 1 excluded") && !l.hint.contains("org/m1"), "{}", l.hint);

        crate::db::set_setting(&con, "trace", r#"{"enabled":false,"all_keys":true,"stopped":"limit reached"}"#).unwrap();
        assert!(get("traces").hint.contains("stopped at size limit"));

        let locked = h.path().join("traces");
        fs::create_dir_all(&locked).unwrap();
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o000)).unwrap();
        let t_locked = get("traces");
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o700)).unwrap();
        assert_eq!(t_locked.status, "WARN", "{}", t_locked.hint);
        assert!(t_locked.hint.contains("prior data unknown"), "{}", t_locked.hint);
    }
}
