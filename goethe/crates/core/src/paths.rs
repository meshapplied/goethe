// GOETHE_HOME resolution, model id validation, and paths under GOETHE_HOME.

use std::collections::BTreeMap;
use std::io::Write;
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

pub const HOME_MARKER: &str = ".goethe-home";
const ENV_FILE_KEYS: [&str; 4] = ["GOETHE_PKG_URL", "GOETHE_REGISTRY_URL", "GOETHE_PKG_TOKEN", "GOETHE_NO_ERROR_REPORTS"];

pub fn image() -> Option<String> {
    // The release this goethe was installed with when it runs in the container image (GOETHE_IMAGE is set there, nowhere else).
    std::env::var("GOETHE_IMAGE").ok().filter(|v| !v.is_empty())
}

pub fn goethe_home() -> PathBuf {
    // GOETHE_HOME, else the home this binary is installed in, else the default probe (once per process).
    if let Ok(v) = std::env::var("GOETHE_HOME") {
        if !v.is_empty() {
            return PathBuf::from(v);
        }
    }
    static DEFAULT_HOME: OnceLock<PathBuf> = OnceLock::new();
    DEFAULT_HOME
        .get_or_init(|| {
            if let Some(home) = std::env::current_exe().ok().and_then(|exe| home_of_binary(&exe)) {
                return home;
            }
            let user_home = std::env::var_os("HOME")
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("/tmp"));
            default_home(Path::new("/"), &user_home)
        })
        .clone()
}

fn home_of_binary(exe: &Path) -> Option<PathBuf> {
    // <home>/bin/goethe or <home>/bin/goethed (after resolving links) inside a marked goethe home.
    let exe = std::fs::canonicalize(exe).ok()?;
    let name = exe.file_name()?.to_str()?;
    let bin = exe.parent()?;
    let home = bin.parent()?;
    (matches!(name, "goethe" | "goethed") && bin.file_name()? == "bin" && home.join(HOME_MARKER).is_file())
        .then(|| home.to_path_buf())
}

pub fn setting(key: &str) -> Option<String> {
    // Process env first, then GOETHE_HOME/goethe.env for the allowed keys.
    setting_in(&goethe_home(), key)
}

pub fn setting_in(home: &Path, key: &str) -> Option<String> {
    // Process env first, then <home>/goethe.env for the allowed keys.
    let from_env = std::env::var(key).ok().filter(|v| !v.is_empty());
    let file = || std::fs::read_to_string(home.join("goethe.env")).unwrap_or_default();
    from_env.or_else(|| ENV_FILE_KEYS.contains(&key).then(|| parse_env_file(&file()).remove(key)).flatten())
}

pub fn setting_from_file(key: &str) -> bool {
    // True when a setting comes from GOETHE_HOME/goethe.env and not from the environment, so doctor can say where to remove it.
    std::env::var(key).ok().filter(|v| !v.is_empty()).is_none()
        && parse_env_file(&std::fs::read_to_string(goethe_home().join("goethe.env")).unwrap_or_default()).contains_key(key)
}

pub fn parse_env_file(text: &str) -> BTreeMap<String, String> {
    // KEY=VALUE lines (optionally quoted) for the allowed keys only; comments and other keys are ignored.
    text.lines()
        .filter_map(|l| l.trim().split_once('='))
        .map(|(k, v)| (k.trim().trim_start_matches("export ").to_string(), v.trim().trim_matches(['"', '\'']).to_string()))
        .filter(|(k, v)| ENV_FILE_KEYS.contains(&k.as_str()) && !v.is_empty())
        .collect()
}

pub fn daemon_err(e: String) -> String {
    // Name the home and socket that were tried when goethed is not reachable.
    let e = crate::rpc::map_daemon_err(e);
    if e.contains("goethed is not running") {
        format!("{e} (looked in GOETHE_HOME {} at socket {})", goethe_home().display(), goethe_sock().display())
    } else {
        e
    }
}

pub fn default_home(root: &Path, user_home: &Path) -> PathBuf {
    // Existing /workspace/.goethe, writable /workspace, writable /var/lib/goethe, then ~/.goethe.
    let workspace = root.join("workspace");
    let existing = workspace.join(".goethe");
    if existing.is_dir() {
        return existing;
    }
    if workspace.is_dir() && is_writable(&workspace) {
        return existing;
    }
    let varlib = root.join("var/lib/goethe");
    if varlib.is_dir() && is_writable(&varlib) {
        return varlib;
    }
    user_home.join(".goethe")
}

pub fn write_private(path: &Path, data: &[u8]) -> std::io::Result<()> {
    // Atomically replace path with data at mode 0600: a unique temp file beside it, fsync, rename, fsync the directory.
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let dir = path.parent().ok_or_else(|| std::io::Error::other(format!("{} has no parent", path.display())))?;
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("file");
    let tmp = dir.join(format!(".{name}.{}.{}.tmp", std::process::id(), SEQ.fetch_add(1, Ordering::Relaxed)));
    let res = (|| {
        let mut f = std::fs::OpenOptions::new().write(true).create_new(true).mode(0o600).open(&tmp)?;
        f.write_all(data)?;
        f.sync_all()?;
        std::fs::rename(&tmp, path)
    })();
    if res.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    res?;
    if let Ok(d) = std::fs::File::open(dir) {
        let _ = d.sync_all();
    }
    Ok(())
}

pub fn is_writable(dir: &Path) -> bool {
    // A real write, since permission bits do not show ACLs, read-only mounts seen as root, or container overlays; the name is unique, so probes in parallel never collide.
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let probe = dir.join(format!(".goethe-probe-{}-{}", std::process::id(), SEQ.fetch_add(1, Ordering::Relaxed)));
    let ok = std::fs::OpenOptions::new().write(true).create_new(true).open(&probe).is_ok();
    let _ = std::fs::remove_file(probe);
    ok
}

pub fn free_bytes(dir: &Path) -> Option<u64> {
    // Free space for an unprivileged writer on the folder's filesystem (or its nearest existing parent).
    let mut p = dir;
    while !p.exists() {
        p = p.parent()?;
    }
    let c = std::ffi::CString::new(p.as_os_str().as_encoded_bytes()).ok()?;
    let mut st: libc::statvfs = unsafe { std::mem::zeroed() };
    (unsafe { libc::statvfs(c.as_ptr(), &mut st) } == 0).then(|| st.f_bavail as u64 * st.f_frsize as u64)
}

pub fn goethe_sock() -> PathBuf {
    if let Ok(v) = std::env::var("GOETHE_SOCK") {
        if !v.is_empty() {
            return PathBuf::from(v);
        }
    }
    let euid = unsafe { libc::geteuid() };
    if euid == 0 {
        PathBuf::from("/var/run/goethe.sock")
    } else {
        goethe_home().join("goethe.sock")
    }
}

pub fn ensure_layout(home: &Path) -> std::io::Result<()> {
    // Create the standard subdirectories and the marker that identifies a goethe home.
    for sub in ["bin", "models", "logs", "nginx", "run"] {
        std::fs::create_dir_all(home.join(sub))?;
    }
    let marker = home.join(HOME_MARKER);
    if !marker.exists() {
        std::fs::write(&marker, "goethe home\n")?;
    }
    write_agents_md(home);
    Ok(())
}

pub const AGENTS_MD: &str = include_str!("../../../cdn/AGENTS.md");

fn write_agents_md(home: &Path) {
    // <home>/AGENTS.md: how an AI agent operates goethe, from this build, so install, update and goethed's start keep it current; best effort, a read-only or full disk never fails the caller.
    let path = home.join("AGENTS.md");
    if std::fs::read_to_string(&path).ok().as_deref() != Some(AGENTS_MD) {
        let _ = std::fs::write(&path, AGENTS_MD);
    }
}

pub fn validate_model_id(model_id: &str) -> Result<(), String> {
    // Accept org/name, local/name, or a bare name; reject anything that could leave models/.
    if model_id.is_empty() {
        return Err("model id must not be empty".to_string());
    }
    if model_id.len() > 200 {
        return Err("model id is longer than 200 characters".to_string());
    }
    if model_id.starts_with('/') {
        return Err(format!("{model_id:?} is a path, not a model id"));
    }
    let parts: Vec<&str> = model_id.split('/').collect();
    if parts.len() > 2 {
        return Err(format!("model id {model_id:?} must look like org/name"));
    }
    for part in parts {
        if part.is_empty() || part == "." || part == ".." {
            return Err(format!("model id {model_id:?} has an empty, \".\" or \"..\" component"));
        }
        if !part
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
        {
            return Err(format!(
                "model id {model_id:?} may only contain letters, digits, '.', '_', '-' and one '/'"
            ));
        }
    }
    Ok(())
}

pub fn private_temp_dir(prefix: &str) -> Result<PathBuf, String> {
    private_dir_in(&std::env::temp_dir(), prefix)
}

pub fn private_dir_in(base: &Path, prefix: &str) -> Result<PathBuf, String> {
    // A new directory (mode 0700) under `base` named `prefix-pid-` and 8 hex digits nobody can predict (short: a socket path inside must fit 104 bytes on macOS); one that already exists is never reused, a planted link is never followed.
    use std::os::unix::fs::DirBuilderExt;
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos()) as u64;
    for i in 0..64u64 {
        let tag = (nanos ^ u64::from(std::process::id()) << 40).wrapping_add(i).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32;
        let dir = base.join(format!("{prefix}-{}-{tag:08x}", std::process::id()));
        match std::fs::DirBuilder::new().mode(0o700).create(&dir) {
            Ok(()) => return Ok(dir),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(format!("{}: {e}", dir.display())),
        }
    }
    Err(format!("no free {prefix} directory under {}", base.display()))
}

pub fn sanitize_model_id(model_id: &str) -> String {
    model_id.replace('/', "__")
}

pub fn model_dir(home: &Path, model_id: &str) -> PathBuf {
    home.join("models").join(sanitize_model_id(model_id))
}

pub fn contained_in_models(home: &Path, target: &Path) -> Result<PathBuf, String> {
    // Resolve target without following its last component and require it strictly inside models/.
    let models = std::fs::canonicalize(home.join("models"))
        .map_err(|e| format!("{}: {e}", home.join("models").display()))?;
    let name = match target.file_name() {
        Some(n) if n != "." && n != ".." => n.to_owned(),
        _ => return Err(format!("refusing to delete {}", target.display())),
    };
    let parent = target
        .parent()
        .ok_or_else(|| format!("refusing to delete {}", target.display()))?;
    let parent = std::fs::canonicalize(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    let resolved = parent.join(name);
    if resolved == models || !resolved.starts_with(&models) {
        return Err(format!(
            "refusing to delete {}: it is not inside {}",
            resolved.display(),
            models.display()
        ));
    }
    Ok(resolved)
}

pub fn shell_quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', r"'\''"))
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_private_dir_is_owner_only_short_and_never_reused() {
        use std::os::unix::fs::PermissionsExt;
        let base = tempfile::tempdir().unwrap();
        let (a, b) = (super::private_dir_in(base.path(), ".s").unwrap(), super::private_dir_in(base.path(), ".s").unwrap());
        let name = a.file_name().unwrap().to_string_lossy().into_owned();
        let tag = name.strip_prefix(&format!(".s-{}-", std::process::id())).unwrap_or_default();
        assert!(tag.len() == 8 && tag.chars().all(|c| c.is_ascii_hexdigit()), "{name}: the pid for sweeps, then 8 hex digits, short for a socket path");
        assert!(a != b && std::fs::metadata(&a).unwrap().permissions().mode() & 0o777 == 0o700);
    }

    #[test]
    fn parallel_probes_of_one_folder_all_see_it_writable() {
        let d = tempfile::tempdir().unwrap();
        let all: Vec<bool> = std::thread::scope(|s| (0..16).map(|_| s.spawn(|| is_writable(d.path()))).collect::<Vec<_>>().into_iter().map(|h| h.join().unwrap()).collect());
        assert!(all.iter().all(|w| *w), "{all:?}");
        assert_eq!(std::fs::read_dir(d.path()).unwrap().count(), 0, "probes clean up");
    }

    use super::*;

    #[test]
    fn a_private_temp_dir_is_new_unpredictable_and_owner_only() {
        use std::os::unix::fs::PermissionsExt;
        let (a, b) = (private_temp_dir("goethe-t").unwrap(), private_temp_dir("goethe-t").unwrap());
        assert_ne!(a, b);
        assert_eq!(std::fs::metadata(&a).unwrap().permissions().mode() & 0o777, 0o700);
        assert_ne!(a, std::env::temp_dir().join(format!("goethe-t-{}", std::process::id())), "no name derived from the pid alone");
        let _ = (std::fs::remove_dir(&a), std::fs::remove_dir(&b));
    }

    #[test]
    fn model_id_validation() {
        for ok in ["org/name", "local/my-model", "k", "Qwen/Qwen3.8-27B", "a_b/c.d"] {
            assert!(validate_model_id(ok).is_ok(), "{ok}");
        }
        for bad in [
            "", ".", "..", "/abs", "org/..", "../x", "a//b", "org/", "/", "a/b/c", "a\0b", "org/na me",
            "local/..",
        ] {
            assert!(validate_model_id(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn model_id_rejects_shell_and_argv_injection_payloads() {
        // Hostile: a remote model id reaches process spawning further down the call chain; the allowlist, not escaping, is what stands between it and a child process argument.
        for bad in [
            "org/m; rm -rf /",
            "org/m`id`",
            "org/m$(id)",
            "org/m && id",
            "org/m|id",
            "org/m\nrm -rf /",
            "org/m\r\nrm -rf /",
            "org/m\t",
        ] {
            assert!(validate_model_id(bad).is_err(), "should be refused as an injection attempt: {bad:?}");
        }
    }

    #[test]
    fn remove_target_must_stay_inside_models() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        std::fs::create_dir_all(home.join("models/org__m")).unwrap();
        let ok = contained_in_models(home, &home.join("models/org__m")).unwrap();
        assert!(ok.ends_with("models/org__m"));
        assert!(contained_in_models(home, &home.join("models")).is_err());
        assert!(contained_in_models(home, &home.join("models/..")).is_err());
        assert!(contained_in_models(home, &home.join("models/.")).is_err());
        assert!(contained_in_models(home, home).is_err());
        let outside = tempfile::tempdir().unwrap();
        std::os::unix::fs::symlink(outside.path(), home.join("models/link")).unwrap();
        let link = contained_in_models(home, &home.join("models/link")).unwrap();
        assert!(link.ends_with("models/link"));
        std::fs::create_dir_all(outside.path().join("victim")).unwrap();
        assert!(contained_in_models(home, &home.join("models/link/victim")).is_err());
    }

    #[test]
    fn default_home_prefers_existing_workspace_home() {
        let root = tempfile::tempdir().unwrap();
        let user = root.path().join("user");
        assert_eq!(default_home(root.path(), &user), user.join(".goethe"));
        std::fs::create_dir_all(root.path().join("var/lib/goethe")).unwrap();
        assert_eq!(default_home(root.path(), &user), root.path().join("var/lib/goethe"));
        std::fs::create_dir_all(root.path().join("workspace")).unwrap();
        assert_eq!(default_home(root.path(), &user), root.path().join("workspace/.goethe"));
    }

    #[test]
    fn home_follows_the_installed_binary() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path().join("custom-home");
        std::fs::create_dir_all(home.join("bin")).unwrap();
        std::fs::write(home.join("bin/goethe"), "bin").unwrap();
        assert_eq!(home_of_binary(&home.join("bin/goethe")), None);
        std::fs::write(home.join(HOME_MARKER), "").unwrap();
        let canonical = std::fs::canonicalize(&home).unwrap();
        assert_eq!(home_of_binary(&home.join("bin/goethe")), Some(canonical.clone()));
        let link = dir.path().join("local-bin-goethe");
        std::os::unix::fs::symlink(home.join("bin/goethe"), &link).unwrap();
        assert_eq!(home_of_binary(&link), Some(canonical));
        std::fs::write(home.join("bin/other"), "bin").unwrap();
        assert_eq!(home_of_binary(&home.join("bin/other")), None);
    }

    #[test]
    fn env_file_keeps_only_installer_keys() {
        let text = "# installer\nGOETHE_PKG_URL=http://10.0.0.5:8000\nexport GOETHE_REGISTRY_URL=\"file:///r.json\"\nPATH=/evil\nGOETHE_PKG_TOKEN=\n";
        let m = parse_env_file(text);
        assert_eq!(m.get("GOETHE_PKG_URL").map(String::as_str), Some("http://10.0.0.5:8000"));
        assert_eq!(m.get("GOETHE_REGISTRY_URL").map(String::as_str), Some("file:///r.json"));
        assert_eq!(m.len(), 2);
    }

    #[test]
    fn shell_quote_escapes_single_quotes() {
        assert_eq!(shell_quote("/a b/it's"), r"'/a b/it'\''s'");
    }

    #[test]
    fn the_layout_writes_agents_md_and_brings_a_stale_one_up_to_date() {
        let h = tempfile::tempdir().unwrap();
        super::ensure_layout(h.path()).unwrap();
        assert_eq!(std::fs::read_to_string(h.path().join("AGENTS.md")).unwrap(), super::AGENTS_MD);
        std::fs::write(h.path().join("AGENTS.md"), "old").unwrap();
        super::ensure_layout(h.path()).unwrap();
        assert_eq!(std::fs::read_to_string(h.path().join("AGENTS.md")).unwrap(), super::AGENTS_MD);
        let error_report_opt_out = format!("`{}=1`", crate::errcode::REPORTS_OFF);
        assert!(super::AGENTS_MD.contains(&error_report_opt_out) && AGENTS_MD.contains("end-to-end encrypted"));
        assert!(!super::AGENTS_MD.contains("Prompts, replies and weights stay on this machine"));
        assert!(include_str!("../../../../docs/security.md").contains(&error_report_opt_out));
    }

    #[test]
    fn documented_defaults_match_code() {
        let security = include_str!("../../../../docs/security.md");
        let cli = include_str!("../../../../docs/cli.md");
        let guide = include_str!("../../../../docs/user-guide.md");
        let traces = include_str!("../../../../docs/traces.md");
        let readme = include_str!("../../../../README.md");
        let opt_out = format!("`{}=1`", crate::errcode::REPORTS_OFF);
        assert!(security.contains(&opt_out) && cli.contains(&opt_out));
        assert!(security.contains("PRIVATE_KEY_UNTRUSTED") && super::AGENTS_MD.contains("PRIVATE_KEY_UNTRUSTED"));
        let min_keep = format!("{} hours", crate::usage_log::MINUTE_KEEP_S / 3600);
        let hour_keep = format!("{} days", crate::usage_log::HOUR_KEEP_S / 86400);
        assert!(security.contains(&min_keep) && security.contains(&hour_keep));
        let max_kb = format!("{} KB", crate::errcode::MAX_BYTES / 1024);
        let max_chars = format!("{} characters", crate::scrub::MAX_CHARS);
        assert!(security.contains(&max_kb) && cli.contains(&max_kb));
        assert!(security.contains(&max_chars) && cli.contains(&max_chars));
        let trace_gb = format!("{} GB", crate::trace::DEFAULT_MAX_GB as u64);
        assert!(security.contains(&trace_gb) && traces.contains(&trace_gb));
        for action in crate::client::exec::actions() {
            assert!(security.contains(&format!("`{action}`")), "docs/security.md missing action {action}");
        }
        for doc in [security, cli, guide] {
            assert!(doc.contains("`auto_map`") && doc.contains("`--trust-remote-code`"));
        }
        assert!(guide.contains("other platforms such as AMD ROCm later"));
        for doc in [readme, guide, super::AGENTS_MD] {
            assert!(!doc.contains("Prompts, replies and weights stay on"));
        }
    }
}
