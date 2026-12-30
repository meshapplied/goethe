// Persistent harness connections (OpenCode, Pi, Grok Build, Hermes) with scoped revocable keys and owned-entry cleanup.

use crate::db;
use crate::launch::{self, Served};
use crate::nginx;
use crate::security;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const STATE_KEY: &str = "harness_connections";
pub const HERMES_MIN_CONTEXT: u64 = 64_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Harness {
    OpenCode,
    Pi,
    GrokBuild,
    Hermes,
}

impl Harness {
    pub const ALL: &'static [Harness] = &[
        Harness::OpenCode,
        Harness::Pi,
        Harness::GrokBuild,
        Harness::Hermes,
    ];

    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "opencode" => Ok(Self::OpenCode),
            "pi" => Ok(Self::Pi),
            "grok" | "grok-build" | "grok_build" => Ok(Self::GrokBuild),
            "hermes" | "hermes-agent" => Ok(Self::Hermes),
            "claude" | "claude-code" => Err("Claude Code is session-only; use: goethe launch claude".to_string()),
            "codex" => Err("Codex is session-only; use: goethe launch codex".to_string()),
            other => Err(format!("unknown harness '{other}' (supported: opencode, pi, grok, hermes; session-only via goethe launch: claude, codex)")),
        }
    }

    pub fn id(self) -> &'static str {
        match self {
            Self::OpenCode => "opencode",
            Self::Pi => "pi",
            Self::GrokBuild => "grok",
            Self::Hermes => "hermes",
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            Self::OpenCode => "OpenCode",
            Self::Pi => "Pi",
            Self::GrokBuild => "Grok Build",
            Self::Hermes => "Hermes",
        }
    }

    pub fn bin(self) -> &'static str {
        match self {
            Self::OpenCode => "opencode",
            Self::Pi => "pi",
            Self::GrokBuild => "grok",
            Self::Hermes => "hermes",
        }
    }

    pub fn min_context(self) -> Option<u64> {
        match self {
            Self::Hermes => Some(HERMES_MIN_CONTEXT),
            Self::OpenCode | Self::Pi | Self::GrokBuild => None,
        }
    }

    pub fn min_version(self) -> (u64, u64, u64) {
        match self {
            Self::OpenCode => (1, 0, 0),
            Self::Pi => (0, 1, 0),
            Self::GrokBuild => (0, 1, 0),
            Self::Hermes => (0, 1, 0),
        }
    }

    pub fn env_var(self) -> &'static str {
        match self {
            Self::Hermes => "GOETHE_HERMES_API_KEY",
            _ => "",
        }
    }

    pub fn config_path(self, user_home: &Path) -> PathBuf {
        match self {
            Self::OpenCode => {
                let dir = user_home.join(".config").join("opencode");
                let jsonc = dir.join("opencode.jsonc");
                if jsonc.exists() {
                    jsonc
                } else {
                    dir.join("opencode.json")
                }
            }
            Self::Pi => user_home.join(".pi").join("agent").join("models.json"),
            Self::GrokBuild => user_home.join(".grok").join("config.toml"),
            Self::Hermes => user_home.join(".hermes").join("config.yaml"),
        }
    }

    pub fn cred_path(self, goethe_home: &Path, user_home: &Path) -> PathBuf {
        match self {
            Self::OpenCode => goethe_home.join("harnesses").join("opencode.key"),
            Self::Pi => goethe_home.join("harnesses").join("pi.key"),
            Self::GrokBuild => goethe_home.join("harnesses").join("grok.key"),
            Self::Hermes => user_home.join(".hermes").join(".env"),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct ConnectionRecord {
    pub harness: String,
    pub version: String,
    pub key_id: String,
    pub endpoint: String,
    pub models: Vec<String>,
    pub config_path: String,
    pub cred_path: String,
    pub owned_keys: Vec<String>,
    pub status: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct DetectedHarness {
    pub harness: String,
    pub name: String,
    pub version: Option<String>,
    pub supported: bool,
    pub connected: bool,
    pub detail: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct SkippedModel {
    pub model: String,
    pub context: u64,
    pub min_context: u64,
}

#[derive(Clone, Debug, Serialize)]
pub struct ConnectOutcome {
    pub harness: String,
    pub version: String,
    pub endpoint: String,
    pub key_id: String,
    pub models: Vec<String>,
    pub skipped_models: Vec<SkippedModel>,
    pub config_path: String,
    pub cred_path: String,
    pub reused_key: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct DisconnectOutcome {
    pub harness: String,
    pub key_id: String,
    pub key_revoked: bool,
    pub config_path: String,
    pub removed_entries: Vec<String>,
}

pub fn parse_semver(text: &str) -> Option<(u64, u64, u64)> {
    // Extract the first major.minor[.patch] version triple from a CLI --version string.
    for token in text.split(|c: char| !(c.is_ascii_alphanumeric() || c == '.' || c == '-')) {
        let trimmed = token.trim_start_matches(['v', 'V']);
        let core = trimmed.split('-').next().unwrap_or("");
        let parts: Vec<&str> = core.split('.').collect();
        if parts.len() >= 2
            && parts
                .iter()
                .take(3)
                .all(|p| !p.is_empty() && p.chars().all(|c| c.is_ascii_digit()))
        {
            let maj = parts[0].parse().ok()?;
            let min = parts[1].parse().ok()?;
            let pat = parts.get(2).and_then(|s| s.parse().ok()).unwrap_or(0);
            return Some((maj, min, pat));
        }
    }
    None
}

pub fn probe_version(h: Harness) -> Result<String, String> {
    let out = Command::new(h.bin())
        .arg("--version")
        .output()
        .map_err(|_| {
            format!(
                "{} ({}) is not installed or not on PATH",
                h.display_name(),
                h.bin()
            )
        })?;
    if !out.status.success() {
        return Err(format!(
            "{} --version failed with status {}",
            h.bin(),
            out.status
        ));
    }
    let raw = format!(
        "{} {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let ver = parse_semver(&raw).ok_or_else(|| {
        format!(
            "could not parse {} version from: {}",
            h.display_name(),
            raw.trim()
        )
    })?;
    let min = h.min_version();
    if ver < min {
        return Err(format!(
            "{} {}.{}.{} is below minimum supported version {}.{}.{}",
            h.display_name(),
            ver.0,
            ver.1,
            ver.2,
            min.0,
            min.1,
            min.2
        ));
    }
    Ok(format!("{}.{}.{}", ver.0, ver.1, ver.2))
}

pub fn detect_all(goethe_home: &Path) -> Vec<DetectedHarness> {
    let state = load_state(goethe_home).unwrap_or_default();
    Harness::ALL
        .iter()
        .map(|&h| {
            let connected = state.get(h.id()).is_some_and(|r| r.status == "active");
            match probe_version(h) {
                Ok(v) => DetectedHarness {
                    harness: h.id().to_string(),
                    name: h.display_name().to_string(),
                    version: Some(v.clone()),
                    supported: true,
                    connected,
                    detail: if connected {
                        format!("v{v} (connected)")
                    } else {
                        format!("v{v}")
                    },
                },
                Err(e) => DetectedHarness {
                    harness: h.id().to_string(),
                    name: h.display_name().to_string(),
                    version: None,
                    supported: false,
                    connected,
                    detail: e,
                },
            }
        })
        .collect()
}

pub fn local_endpoint(goethe_home: &Path) -> Result<String, String> {
    let port = nginx::public_port_u16(goethe_home);
    if port == 0 {
        return Err("local API endpoint is unavailable (no gateway port configured)".to_string());
    }
    let scheme = nginx::gateway_scheme(goethe_home);
    Ok(format!("{scheme}://127.0.0.1:{port}"))
}

pub fn load_state(goethe_home: &Path) -> Result<BTreeMap<String, ConnectionRecord>, String> {
    let con = db::open(goethe_home).map_err(|e| e.to_string())?;
    let raw: Option<String> = con
        .query_row(
            "SELECT value FROM goethe_settings WHERE key = ?1",
            [STATE_KEY],
            |r| r.get(0),
        )
        .ok();
    match raw {
        Some(s) if !s.trim().is_empty() => {
            serde_json::from_str(&s).map_err(|e| format!("corrupt harness state: {e}"))
        }
        _ => Ok(BTreeMap::new()),
    }
}

pub fn save_state(
    goethe_home: &Path,
    state: &BTreeMap<String, ConnectionRecord>,
) -> Result<(), String> {
    let con = db::open(goethe_home).map_err(|e| e.to_string())?;
    let json = serde_json::to_string(state).map_err(|e| e.to_string())?;
    con.execute(
        "INSERT INTO goethe_settings (key, value) VALUES (?1, ?2) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        rusqlite::params![STATE_KEY, json],
    )
    .map_err(|e| e.to_string())?;
    Ok(())
}

pub fn connect(
    goethe_home: &Path,
    user_home: &Path,
    h: Harness,
    requested_models: Option<&[String]>,
    version_override: Option<String>,
    endpoint_override: Option<String>,
    served_override: Option<Vec<Served>>,
) -> Result<ConnectOutcome, String> {
    let version = match version_override {
        Some(v) => {
            let parsed = parse_semver(&v)
                .ok_or_else(|| format!("invalid {} version '{v}'", h.display_name()))?;
            let min = h.min_version();
            if parsed < min {
                return Err(format!(
                    "{} {}.{}.{} is below minimum supported version {}.{}.{}",
                    h.display_name(),
                    parsed.0,
                    parsed.1,
                    parsed.2,
                    min.0,
                    min.1,
                    min.2
                ));
            }
            format!("{}.{}.{}", parsed.0, parsed.1, parsed.2)
        }
        None => probe_version(h)?,
    };

    let endpoint = match endpoint_override {
        Some(e) if !e.trim().is_empty() => e.trim_end_matches('/').to_string(),
        Some(_) => return Err("local API endpoint is unavailable".to_string()),
        None => local_endpoint(goethe_home)?,
    };

    let served = served_override.unwrap_or_else(|| launch::loaded(goethe_home));
    if served.is_empty() {
        return Err("no models are currently loaded: run goethe load <model> first".to_string());
    }

    let chosen: Vec<Served> = match requested_models {
        Some(req) if !req.is_empty() => {
            let mut out = Vec::new();
            for id in req {
                let found = served.iter().find(|s| s.model == *id).ok_or_else(|| {
                    format!(
                        "model '{id}' is not loaded; loaded models: {}",
                        served
                            .iter()
                            .map(|s| s.model.as_str())
                            .collect::<Vec<_>>()
                            .join(", ")
                    )
                })?;
                if !out.iter().any(|x: &Served| x.model == found.model) {
                    out.push(found.clone());
                }
            }
            out
        }
        _ => served,
    };
    let mut skipped_models = Vec::new();
    let chosen = if let Some(min_ctx) = h.min_context() {
        let mut ok = Vec::new();
        for s in chosen {
            if s.ctx < min_ctx {
                skipped_models.push(SkippedModel {
                    model: s.model,
                    context: s.ctx,
                    min_context: min_ctx,
                });
            } else {
                ok.push(s);
            }
        }
        if ok.is_empty() {
            let detail = skipped_models
                .iter()
                .map(|s| {
                    format!(
                        "{} (context {} < minimum {})",
                        s.model, s.context, s.min_context
                    )
                })
                .collect::<Vec<_>>()
                .join(", ");
            return Err(format!(
                "no loaded model meets {} minimum context of {} tokens; skipped: {}",
                h.display_name(),
                min_ctx,
                detail
            ));
        }
        ok
    } else {
        chosen
    };
    let model_ids: Vec<String> = chosen.iter().map(|s| s.model.clone()).collect();
    let scope_csv = model_ids.join(",");

    let config_path = h.config_path(user_home);
    let cred_path = h.cred_path(goethe_home, user_home);
    let existing_cfg = read_optional(&config_path)?;
    validate_existing_config(h, existing_cfg.as_deref(), &config_path)?;

    let mut state = load_state(goethe_home)?;
    let prev = state.get(h.id()).cloned();
    let owned_keys = compute_owned_keys(h, &chosen);

    let (key_id, raw_token_opt, reused_key) = match prev.as_ref() {
        Some(rec)
            if rec.status == "active"
                && key_exists_and_active(goethe_home, &rec.key_id)
                && cred_has_value(h, &cred_path) =>
        {
            if rec.models != model_ids {
                security::set_key_models(goethe_home, &rec.key_id, Some(&scope_csv))?;
            }
            (rec.key_id.clone(), None, true)
        }
        Some(rec) => {
            let _ = security::revoke_key(goethe_home, &rec.key_id);
            let name = format!("harness-{}", h.id());
            let (id, tok) =
                security::create_key(goethe_home, &name, None, None, Some(&scope_csv), false)?;
            (id, Some(tok), false)
        }
        None => {
            let name = format!("harness-{}", h.id());
            let (id, tok) =
                security::create_key(goethe_home, &name, None, None, Some(&scope_csv), false)?;
            (id, Some(tok), false)
        }
    };

    let mut merged_owned = prev
        .as_ref()
        .map(|r| r.owned_keys.clone())
        .unwrap_or_default();
    for k in &owned_keys {
        if !merged_owned.contains(k) {
            merged_owned.push(k.clone());
        }
    }

    state.insert(
        h.id().to_string(),
        ConnectionRecord {
            harness: h.id().to_string(),
            version: version.clone(),
            key_id: key_id.clone(),
            endpoint: endpoint.clone(),
            models: model_ids.clone(),
            config_path: config_path.display().to_string(),
            cred_path: cred_path.display().to_string(),
            owned_keys: merged_owned.clone(),
            status: "pending".to_string(),
        },
    );
    save_state(goethe_home, &state)?;

    if let Some(tok) = raw_token_opt.as_deref() {
        write_credential(h, &cred_path, tok)?;
    } else {
        restrict_credential(&cred_path)?;
    }

    let prev_owned = prev
        .as_ref()
        .map(|r| r.owned_keys.as_slice())
        .unwrap_or(&[]);
    let updated_cfg = render_connect_config(
        h,
        existing_cfg.as_deref(),
        &endpoint,
        &cred_path,
        &chosen,
        prev_owned,
    )?;
    atomic_write(&config_path, &updated_cfg, existing_mode(&config_path))?;

    state.insert(
        h.id().to_string(),
        ConnectionRecord {
            harness: h.id().to_string(),
            version: version.clone(),
            key_id: key_id.clone(),
            endpoint: endpoint.clone(),
            models: model_ids.clone(),
            config_path: config_path.display().to_string(),
            cred_path: cred_path.display().to_string(),
            owned_keys,
            status: "active".to_string(),
        },
    );
    save_state(goethe_home, &state)?;

    Ok(ConnectOutcome {
        harness: h.id().to_string(),
        version,
        endpoint,
        key_id,
        models: model_ids,
        skipped_models,
        config_path: config_path.display().to_string(),
        cred_path: cred_path.display().to_string(),
        reused_key,
    })
}

pub fn disconnect(
    goethe_home: &Path,
    user_home: &Path,
    h: Harness,
) -> Result<DisconnectOutcome, String> {
    let mut state = load_state(goethe_home)?;
    let rec = state
        .get(h.id())
        .cloned()
        .ok_or_else(|| format!("{} is not connected", h.display_name()))?;

    let key_revoked = security::revoke_key(goethe_home, &rec.key_id).is_ok();

    let cfg_path = PathBuf::from(&rec.config_path);
    let mut removed_entries = Vec::new();
    if let Some(existing) = read_optional(&cfg_path)? {
        let (cleaned, removed) = render_disconnect_config(h, &existing, &rec.owned_keys)?;
        removed_entries = removed;
        atomic_write(&cfg_path, &cleaned, existing_mode(&cfg_path))?;
    }

    let cred_path = if rec.cred_path.is_empty() {
        h.cred_path(goethe_home, user_home)
    } else {
        PathBuf::from(&rec.cred_path)
    };
    remove_credential(h, &cred_path)?;

    state.remove(h.id());
    save_state(goethe_home, &state)?;

    Ok(DisconnectOutcome {
        harness: h.id().to_string(),
        key_id: rec.key_id,
        key_revoked,
        config_path: cfg_path.display().to_string(),
        removed_entries,
    })
}

fn key_exists_and_active(goethe_home: &Path, key_id: &str) -> bool {
    let Ok(con) = db::open(goethe_home) else {
        return false;
    };
    con.query_row("SELECT 1 FROM api_keys WHERE key_id = ?1", [key_id], |_| {
        Ok(1i64)
    })
    .is_ok()
}

fn cred_has_value(h: Harness, cred_path: &Path) -> bool {
    let Ok(text) = fs::read_to_string(cred_path) else {
        return false;
    };
    match h {
        Harness::OpenCode | Harness::Pi | Harness::GrokBuild => !text.trim().is_empty(),
        Harness::Hermes => {
            let prefix = format!("{}=", h.env_var());
            text.lines().any(|l| {
                let s = l.trim().strip_prefix("export ").unwrap_or(l.trim());
                s.starts_with(&prefix) && s.len() > prefix.len()
            })
        }
    }
}

fn compute_owned_keys(h: Harness, models: &[Served]) -> Vec<String> {
    match h {
        Harness::OpenCode => vec!["provider.goethe".to_string()],
        Harness::Pi => vec!["providers.goethe".to_string()],
        Harness::Hermes => vec!["providers.goethe".to_string()],
        Harness::GrokBuild => std::iter::once("auth_provider.goethe".to_string())
            .chain(
                models
                    .iter()
                    .map(|m| format!("model.{}", grok_slug(&m.model))),
            )
            .collect(),
    }
}

pub fn grok_slug(model_id: &str) -> String {
    let mut slug = String::from("goethe-");
    let mut prev_dash = false;
    for ch in model_id.chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash {
            slug.push('-');
            prev_dash = true;
        }
    }
    slug.trim_end_matches('-').to_string()
}

fn read_optional(path: &Path) -> Result<Option<String>, String> {
    match fs::read_to_string(path) {
        Ok(s) => Ok(Some(s)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(format!("read {}: {e}", path.display())),
    }
}

fn existing_mode(path: &Path) -> u32 {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Ok(meta) = fs::metadata(path) {
            return meta.permissions().mode() & 0o777;
        }
    }
    0o600
}

fn atomic_write(path: &Path, content: &str, mode: u32) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
    }
    let tmp = path.with_extension(format!("goethe-tmp-{}", std::process::id()));
    fs::write(&tmp, content).map_err(|e| format!("write {}: {e}", tmp.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&tmp, fs::Permissions::from_mode(mode))
            .map_err(|e| format!("chmod {}: {e}", tmp.display()))?;
    }
    fs::rename(&tmp, path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("rename {} -> {}: {e}", tmp.display(), path.display())
    })
}

fn write_credential(h: Harness, cred_path: &Path, token: &str) -> Result<(), String> {
    match h {
        Harness::OpenCode | Harness::Pi | Harness::GrokBuild => {
            atomic_write(cred_path, &format!("{token}\n"), 0o600)
        }
        Harness::Hermes => {
            let existing = read_optional(cred_path)?.unwrap_or_default();
            let updated = upsert_env_line(&existing, h.env_var(), token);
            atomic_write(cred_path, &updated, 0o600)
        }
    }
}

fn restrict_credential(path: &Path) -> Result<(), String> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(path, fs::Permissions::from_mode(0o600))
            .map_err(|e| format!("chmod {}: {e}", path.display()))?;
    }
    Ok(())
}

fn remove_credential(h: Harness, cred_path: &Path) -> Result<(), String> {
    match h {
        Harness::OpenCode | Harness::Pi | Harness::GrokBuild => match fs::remove_file(cred_path) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(format!("remove {}: {e}", cred_path.display())),
        },
        Harness::Hermes => {
            if let Some(existing) = read_optional(cred_path)? {
                let cleaned = remove_env_line(&existing, h.env_var());
                atomic_write(cred_path, &cleaned, 0o600)?;
            }
            Ok(())
        }
    }
}

fn upsert_env_line(content: &str, key: &str, val: &str) -> String {
    let prefix = format!("{key}=");
    let mut lines: Vec<String> = content.lines().map(String::from).collect();
    let mut replaced = false;
    for line in &mut lines {
        let trimmed = line.trim();
        let bare = trimmed.strip_prefix("export ").unwrap_or(trimmed);
        if bare.starts_with(&prefix) {
            line.clear();
            line.push_str(&format!("{key}={val}"));
            replaced = true;
        }
    }
    if !replaced {
        lines.push(format!("{key}={val}"));
    }
    let mut out = lines.join("\n");
    if !out.is_empty() {
        out.push('\n');
    }
    out
}

fn remove_env_line(content: &str, key: &str) -> String {
    let prefix = format!("{key}=");
    let kept: Vec<&str> = content
        .lines()
        .filter(|l| {
            let t = l.trim();
            let bare = t.strip_prefix("export ").unwrap_or(t);
            !bare.starts_with(&prefix)
        })
        .collect();
    if kept.is_empty() {
        String::new()
    } else {
        format!("{}\n", kept.join("\n"))
    }
}

fn validate_existing_config(h: Harness, existing: Option<&str>, path: &Path) -> Result<(), String> {
    let Some(text) = existing else { return Ok(()) };
    if text.trim().is_empty() {
        return Ok(());
    }
    match h {
        Harness::OpenCode => {
            let stripped = strip_jsonc(text);
            let v: serde_json::Value = serde_json::from_str(&stripped)
                .map_err(|e| format!("invalid JSON/JSONC in {}: {e}", path.display()))?;
            if !v.is_object() {
                return Err(format!("{} must contain a JSON object", path.display()));
            }
            Ok(())
        }
        Harness::Pi => {
            let v: serde_json::Value = serde_json::from_str(text)
                .map_err(|e| format!("invalid JSON in {}: {e}", path.display()))?;
            if !v.is_object() {
                return Err(format!("{} must contain a JSON object", path.display()));
            }
            Ok(())
        }
        Harness::GrokBuild => {
            let _: toml::Value = toml::from_str(text)
                .map_err(|e| format!("invalid TOML in {}: {e}", path.display()))?;
            Ok(())
        }
        Harness::Hermes => Ok(()),
    }
}

fn render_connect_config(
    h: Harness,
    existing: Option<&str>,
    endpoint: &str,
    cred_path: &Path,
    models: &[Served],
    prev_owned: &[String],
) -> Result<String, String> {
    let v1 = format!("{endpoint}/v1");
    match h {
        Harness::OpenCode => render_opencode_connect(existing, &v1, cred_path, models),
        Harness::Pi => render_pi_connect(existing, &v1, cred_path, models),
        Harness::GrokBuild => render_grok_connect(existing, &v1, cred_path, models, prev_owned),
        Harness::Hermes => render_hermes_connect(existing, &v1, models),
    }
}

fn render_disconnect_config(
    h: Harness,
    existing: &str,
    owned_keys: &[String],
) -> Result<(String, Vec<String>), String> {
    match h {
        Harness::OpenCode => render_opencode_disconnect(existing),
        Harness::Pi => render_pi_disconnect(existing),
        Harness::GrokBuild => render_grok_disconnect(existing, owned_keys),
        Harness::Hermes => render_hermes_disconnect(existing),
    }
}

fn out_limit(ctx: u64) -> u64 {
    (ctx / 4).clamp(256, 32768)
}

fn opencode_provider_json(v1: &str, cred_path: &Path, models: &[Served]) -> serde_json::Value {
    let mut model_map = serde_json::Map::new();
    for m in models {
        let mut entry = serde_json::Map::new();
        entry.insert("name".to_string(), serde_json::json!(m.model));
        entry.insert("reasoning".to_string(), serde_json::json!(m.reasoning));
        entry.insert(
            "limit".to_string(),
            serde_json::json!({ "context": m.ctx, "output": out_limit(m.ctx) }),
        );
        model_map.insert(m.model.clone(), serde_json::Value::Object(entry));
    }
    serde_json::json!({
        "npm": "@ai-sdk/openai-compatible",
        "name": "Goethe",
        "options": {
            "baseURL": v1,
            "apiKey": format!("{{file:{}}}", cred_path.display()),
        },
        "models": model_map,
    })
}

fn render_opencode_connect(
    existing: Option<&str>,
    v1: &str,
    cred_path: &Path,
    models: &[Served],
) -> Result<String, String> {
    let goethe_val = opencode_provider_json(v1, cred_path, models);
    let Some(raw) = existing.filter(|s| !s.trim().is_empty()) else {
        let doc = serde_json::json!({
            "$schema": "https://opencode.ai/config.json",
            "provider": { "goethe": goethe_val }
        });
        return Ok(format!(
            "{}\n",
            serde_json::to_string_pretty(&doc).map_err(|e| e.to_string())?
        ));
    };
    if !has_jsonc_comments(raw) {
        let mut doc: serde_json::Value =
            serde_json::from_str(&strip_jsonc(raw)).map_err(|e| e.to_string())?;
        let root = doc
            .as_object_mut()
            .ok_or("opencode config must be a JSON object")?;
        let providers = root
            .entry("provider")
            .or_insert_with(|| serde_json::Value::Object(serde_json::Map::new()))
            .as_object_mut()
            .ok_or("opencode config 'provider' must be a JSON object")?;
        providers.insert("goethe".to_string(), goethe_val);
        return Ok(format!(
            "{}\n",
            serde_json::to_string_pretty(&doc).map_err(|e| e.to_string())?
        ));
    }
    upsert_jsonc_goethe_provider(raw, &goethe_val)
}

fn render_opencode_disconnect(existing: &str) -> Result<(String, Vec<String>), String> {
    if !has_jsonc_comments(existing) {
        let mut doc: serde_json::Value =
            serde_json::from_str(&strip_jsonc(existing)).map_err(|e| e.to_string())?;
        let mut removed = Vec::new();
        if let Some(provs) = doc.get_mut("provider").and_then(|v| v.as_object_mut()) {
            if provs.remove("goethe").is_some() {
                removed.push("provider.goethe".to_string());
            }
        }
        return Ok((
            format!(
                "{}\n",
                serde_json::to_string_pretty(&doc).map_err(|e| e.to_string())?
            ),
            removed,
        ));
    }
    remove_jsonc_goethe_provider(existing)
}

fn has_jsonc_comments(s: &str) -> bool {
    let mut in_str = false;
    let mut esc = false;
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        if b == b'"' {
            in_str = true;
            i += 1;
            continue;
        }
        if b == b'/' && i + 1 < bytes.len() && (bytes[i + 1] == b'/' || bytes[i + 1] == b'*') {
            return true;
        }
        i += 1;
    }
    false
}

pub fn strip_jsonc(input: &str) -> String {
    // Strip line/block comments and trailing commas outside strings so standard JSON parser can validate JSONC.
    let bytes = input.as_bytes();
    let mut no_comments = String::with_capacity(input.len());
    let mut i = 0;
    let mut in_str = false;
    let mut esc = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            no_comments.push(b as char);
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        if b == b'"' {
            in_str = true;
            no_comments.push('"');
            i += 1;
            continue;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            continue;
        }
        no_comments.push(b as char);
        i += 1;
    }
    let nb = no_comments.as_bytes();
    let mut out = String::with_capacity(no_comments.len());
    in_str = false;
    esc = false;
    i = 0;
    while i < nb.len() {
        let b = nb[i];
        if in_str {
            out.push(b as char);
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        if b == b'"' {
            in_str = true;
            out.push('"');
            i += 1;
            continue;
        }
        if b == b',' {
            let mut j = i + 1;
            while j < nb.len() && nb[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < nb.len() && (nb[j] == b'}' || nb[j] == b']') {
                i += 1;
                continue;
            }
        }
        out.push(b as char);
        i += 1;
    }
    out
}

fn find_jsonc_property_span(
    src: &str,
    obj_open: usize,
    obj_close: usize,
    key: &str,
) -> Option<(usize, usize, usize, usize)> {
    // Returns (key_start, val_start, val_end, entry_end_incl_comma) for a direct child property of the object at obj_open..=obj_close.
    let bytes = src.as_bytes();
    let mut i = obj_open + 1;
    let mut depth = 0usize;
    while i < obj_close {
        i = skip_ws_and_comments(bytes, i, obj_close);
        if i >= obj_close {
            break;
        }
        if depth == 0 && bytes[i] == b'"' {
            let key_start = i;
            let (parsed_key, after_key) = read_json_string(src, i)?;
            let mut j = skip_ws_and_comments(bytes, after_key, obj_close);
            if j < obj_close && bytes[j] == b':' {
                j = skip_ws_and_comments(bytes, j + 1, obj_close);
                let val_start = j;
                let val_end = skip_jsonc_value(bytes, val_start, obj_close)?;
                let mut entry_end = val_end;
                let after_ws = skip_ws_and_comments(bytes, val_end, obj_close);
                if after_ws < obj_close && bytes[after_ws] == b',' {
                    entry_end = after_ws + 1;
                }
                if parsed_key == key {
                    return Some((key_start, val_start, val_end, entry_end));
                }
                i = entry_end;
                continue;
            }
        }
        match bytes[i] {
            b'{' | b'[' => depth += 1,
            b'}' | b']' => depth = depth.saturating_sub(1),
            b'"' => {
                if let Some((_, next)) = read_json_string(src, i) {
                    i = next;
                    continue;
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

fn skip_ws_and_comments(bytes: &[u8], mut i: usize, limit: usize) -> usize {
    while i < limit {
        if bytes[i].is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if bytes[i] == b'/' && i + 1 < limit && bytes[i + 1] == b'/' {
            i += 2;
            while i < limit && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if bytes[i] == b'/' && i + 1 < limit && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < limit && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(limit);
            continue;
        }
        break;
    }
    i
}

fn read_json_string(src: &str, start: usize) -> Option<(String, usize)> {
    let bytes = src.as_bytes();
    if bytes.get(start) != Some(&b'"') {
        return None;
    }
    let mut i = start + 1;
    let mut esc = false;
    while i < bytes.len() {
        let b = bytes[i];
        if esc {
            esc = false;
        } else if b == b'\\' {
            esc = true;
        } else if b == b'"' {
            let s: String = serde_json::from_str(&src[start..=i]).ok()?;
            return Some((s, i + 1));
        }
        i += 1;
    }
    None
}

fn skip_jsonc_value(bytes: &[u8], start: usize, limit: usize) -> Option<usize> {
    if start >= limit {
        return None;
    }
    match bytes[start] {
        b'{' | b'[' => {
            let mut i = start;
            let mut depth = 0usize;
            while i < limit {
                if bytes[i] == b'"' {
                    i += 1;
                    let mut esc = false;
                    while i < limit {
                        if esc {
                            esc = false;
                        } else if bytes[i] == b'\\' {
                            esc = true;
                        } else if bytes[i] == b'"' {
                            i += 1;
                            break;
                        }
                        i += 1;
                    }
                    continue;
                }
                if bytes[i] == b'/'
                    && i + 1 < limit
                    && (bytes[i + 1] == b'/' || bytes[i + 1] == b'*')
                {
                    i = skip_ws_and_comments(bytes, i, limit);
                    continue;
                }
                if bytes[i] == b'{' || bytes[i] == b'[' {
                    depth += 1;
                } else if bytes[i] == b'}' || bytes[i] == b']' {
                    depth -= 1;
                    if depth == 0 {
                        return Some(i + 1);
                    }
                }
                i += 1;
            }
            None
        }
        b'"' => {
            let mut i = start + 1;
            let mut esc = false;
            while i < limit {
                if esc {
                    esc = false;
                } else if bytes[i] == b'\\' {
                    esc = true;
                } else if bytes[i] == b'"' {
                    return Some(i + 1);
                }
                i += 1;
            }
            None
        }
        _ => {
            let mut i = start;
            while i < limit
                && !matches!(
                    bytes[i],
                    b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n' | b'/'
                )
            {
                i += 1;
            }
            Some(i)
        }
    }
}

fn indent_block(s: &str, spaces: usize) -> String {
    let pad = " ".repeat(spaces);
    s.lines()
        .enumerate()
        .map(|(idx, line)| {
            if idx == 0 {
                line.to_string()
            } else {
                format!("{pad}{line}")
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn upsert_jsonc_goethe_provider(
    raw: &str,
    goethe_val: &serde_json::Value,
) -> Result<String, String> {
    let root_open = raw.find('{').ok_or("opencode config missing '{'")?;
    let root_close = raw.rfind('}').ok_or("opencode config missing '}'")?;
    let pretty_val = serde_json::to_string_pretty(goethe_val).map_err(|e| e.to_string())?;

    if let Some((_, prov_start, prov_end, _)) =
        find_jsonc_property_span(raw, root_open, root_close, "provider")
    {
        let prov_close = prov_end - 1;
        let indented = indent_block(&pretty_val, 4);
        if let Some((_, val_start, val_end, _)) =
            find_jsonc_property_span(raw, prov_start, prov_close, "goethe")
        {
            let mut out = String::with_capacity(raw.len() + indented.len());
            out.push_str(&raw[..val_start]);
            out.push_str(&indented);
            out.push_str(&raw[val_end..]);
            return Ok(out);
        }
        let before = raw[..prov_close].trim_end();
        let needs_comma = !before.ends_with('{') && !before.ends_with(',');
        let mut out = String::with_capacity(raw.len() + indented.len() + 32);
        out.push_str(before);
        if needs_comma {
            out.push(',');
        }
        out.push_str(&format!("\n    \"goethe\": {indented}\n  "));
        out.push_str(&raw[prov_close..]);
        return Ok(out);
    }

    let indented = indent_block(&pretty_val, 4);
    let before = raw[..root_close].trim_end();
    let needs_comma = !before.ends_with('{') && !before.ends_with(',');
    let mut out = String::with_capacity(raw.len() + indented.len() + 64);
    out.push_str(before);
    if needs_comma {
        out.push(',');
    }
    out.push_str(&format!(
        "\n  \"provider\": {{\n    \"goethe\": {indented}\n  }}\n"
    ));
    out.push_str(&raw[root_close..]);
    Ok(out)
}

fn remove_jsonc_goethe_provider(raw: &str) -> Result<(String, Vec<String>), String> {
    let root_open = raw.find('{').ok_or("opencode config missing '{'")?;
    let root_close = raw.rfind('}').ok_or("opencode config missing '}'")?;
    let Some((_, prov_start, prov_end, _)) =
        find_jsonc_property_span(raw, root_open, root_close, "provider")
    else {
        return Ok((raw.to_string(), Vec::new()));
    };
    let prov_close = prov_end - 1;
    let Some((key_start, _, _, entry_end)) =
        find_jsonc_property_span(raw, prov_start, prov_close, "goethe")
    else {
        return Ok((raw.to_string(), Vec::new()));
    };
    let line_start = raw[..key_start]
        .rfind('\n')
        .map(|p| p + 1)
        .unwrap_or(key_start);
    let mut end = entry_end;
    if raw.as_bytes().get(end) == Some(&b'\n') {
        end += 1;
    }
    let mut out = String::with_capacity(raw.len());
    out.push_str(&raw[..line_start]);
    out.push_str(&raw[end..]);

    let stripped = strip_jsonc(&out);
    let _: serde_json::Value = serde_json::from_str(&stripped)
        .map_err(|e| format!("disconnect produced invalid JSONC: {e}"))?;
    Ok((out, vec!["provider.goethe".to_string()]))
}

fn render_pi_connect(
    existing: Option<&str>,
    v1: &str,
    cred_path: &Path,
    models: &[Served],
) -> Result<String, String> {
    let mut doc: serde_json::Value = match existing.filter(|s| !s.trim().is_empty()) {
        Some(raw) => serde_json::from_str(raw).map_err(|e| e.to_string())?,
        None => serde_json::json!({}),
    };
    let root = doc
        .as_object_mut()
        .ok_or("pi models.json must be a JSON object")?;
    let providers = root
        .entry("providers")
        .or_insert_with(|| serde_json::Value::Object(serde_json::Map::new()))
        .as_object_mut()
        .ok_or("pi models.json 'providers' must be a JSON object")?;
    let model_list: Vec<serde_json::Value> = models
        .iter()
        .map(|m| {
            serde_json::json!({
                "id": m.model,
                "name": format!("Goethe: {}", m.model),
                "reasoning": m.reasoning,
                "input": ["text"],
                "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 },
                "contextWindow": m.ctx,
                "maxTokens": out_limit(m.ctx),
            })
        })
        .collect();
    providers.insert(
        "goethe".to_string(),
        serde_json::json!({
            "baseUrl": v1,
            "api": "openai-completions",
            "apiKey": format!("!cat {}", shell_quote(&cred_path.display().to_string())),
            "authHeader": true,
            "models": model_list,
        }),
    );
    Ok(format!(
        "{}\n",
        serde_json::to_string_pretty(&doc).map_err(|e| e.to_string())?
    ))
}

fn render_pi_disconnect(existing: &str) -> Result<(String, Vec<String>), String> {
    let mut doc: serde_json::Value = serde_json::from_str(existing).map_err(|e| e.to_string())?;
    let mut removed = Vec::new();
    if let Some(provs) = doc.get_mut("providers").and_then(|v| v.as_object_mut()) {
        if provs.remove("goethe").is_some() {
            removed.push("providers.goethe".to_string());
        }
    }
    Ok((
        format!(
            "{}\n",
            serde_json::to_string_pretty(&doc).map_err(|e| e.to_string())?
        ),
        removed,
    ))
}

fn shell_quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', "'\\''"))
}

fn grok_table_block(slug: &str, m: &Served, v1: &str) -> String {
    format!(
        "[model.{slug}]\nmodel = {}\nbase_url = {}\nname = {}\nauth_provider = \"goethe\"\napi_backend = \"chat_completions\"\ncontext_window = {}\nmax_completion_tokens = {}\n",
        toml_str(&m.model),
        toml_str(v1),
        toml_str(&format!("Goethe: {}", m.model)),
        m.ctx,
        out_limit(m.ctx),
    )
}

fn toml_str(s: &str) -> String {
    serde_json::to_string(s).unwrap_or_else(|_| format!("\"{s}\""))
}

fn strip_toml_sections(existing: &str, table_names: &[String]) -> (String, Vec<String>) {
    let mut out = Vec::new();
    let mut removed = Vec::new();
    let mut skipping = false;
    for line in existing.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with('[') && !trimmed.starts_with("[[") {
            if let Some(end) = trimmed.find(']') {
                let name = trimmed[1..end].trim();
                if table_names.iter().any(|t| t == name) {
                    skipping = true;
                    if !removed.iter().any(|r| r == name) {
                        removed.push(name.to_string());
                    }
                    continue;
                }
                skipping = false;
            }
        } else if trimmed.starts_with("[[") {
            skipping = false;
        }
        if !skipping {
            out.push(line);
        }
    }
    while out.last().is_some_and(|l| l.trim().is_empty()) {
        out.pop();
    }
    let text = if out.is_empty() {
        String::new()
    } else {
        format!("{}\n", out.join("\n"))
    };
    (text, removed)
}

fn render_grok_connect(
    existing: Option<&str>,
    v1: &str,
    cred_path: &Path,
    models: &[Served],
    prev_owned: &[String],
) -> Result<String, String> {
    let mut to_strip: Vec<String> = prev_owned.to_vec();
    for m in models {
        let key = format!("model.{}", grok_slug(&m.model));
        if !to_strip.contains(&key) {
            to_strip.push(key);
        }
    }
    if !to_strip.iter().any(|k| k == "auth_provider.goethe") {
        to_strip.push("auth_provider.goethe".to_string());
    }
    let (mut base, _) = strip_toml_sections(existing.unwrap_or(""), &to_strip);
    if !base.is_empty() && !base.ends_with("\n\n") {
        if !base.ends_with('\n') {
            base.push('\n');
        }
        base.push('\n');
    }
    base.push_str(&format!(
        "[auth_provider.goethe]\ncommand = {}\n",
        toml_str(&format!(
            "cat {}",
            shell_quote(&cred_path.display().to_string())
        ))
    ));
    for m in models {
        if !base.is_empty() && !base.ends_with("\n\n") {
            if !base.ends_with('\n') {
                base.push('\n');
            }
            base.push('\n');
        }
        base.push_str(&grok_table_block(&grok_slug(&m.model), m, v1));
    }
    let _: toml::Value =
        toml::from_str(&base).map_err(|e| format!("generated invalid TOML: {e}"))?;
    Ok(base)
}

fn render_grok_disconnect(
    existing: &str,
    owned_keys: &[String],
) -> Result<(String, Vec<String>), String> {
    let (cleaned, removed) = strip_toml_sections(existing, owned_keys);
    if !cleaned.trim().is_empty() {
        let _: toml::Value = toml::from_str(&cleaned)
            .map_err(|e| format!("disconnect produced invalid TOML: {e}"))?;
    }
    Ok((cleaned, removed))
}

fn hermes_provider_lines(v1: &str, models: &[Served]) -> Vec<String> {
    let mut lines = vec![
        "  goethe:".to_string(),
        format!("    api: {}", toml_str(v1)),
        "    key_env: GOETHE_HERMES_API_KEY".to_string(),
        "    transport: chat_completions".to_string(),
        "    models:".to_string(),
    ];
    for m in models {
        lines.push(format!("      {}:", toml_str(&m.model)));
        lines.push(format!("        context_length: {}", m.ctx));
    }
    lines
}

fn leading_spaces(line: &str) -> usize {
    line.bytes().take_while(|&b| b == b' ').count()
}

fn render_hermes_connect(
    existing: Option<&str>,
    v1: &str,
    models: &[Served],
) -> Result<String, String> {
    let block = hermes_provider_lines(v1, models);
    let raw = existing.unwrap_or("");
    if raw.trim().is_empty() {
        let mut out = vec!["providers:".to_string()];
        out.extend(block);
        return Ok(format!("{}\n", out.join("\n")));
    }

    let (without_old, _) = strip_hermes_goethe(raw);
    let mut lines: Vec<String> = without_old.lines().map(String::from).collect();

    if let Some(prov_idx) = lines
        .iter()
        .position(|l| l.trim() == "providers:" && leading_spaces(l) == 0)
    {
        let mut insert_at = prov_idx + 1;
        while insert_at < lines.len() {
            let l = &lines[insert_at];
            if l.trim().is_empty() || l.trim_start().starts_with('#') || leading_spaces(l) > 0 {
                insert_at += 1;
            } else {
                break;
            }
        }
        while insert_at > prov_idx + 1 && lines[insert_at - 1].trim().is_empty() {
            insert_at -= 1;
        }
        lines.splice(insert_at..insert_at, block);
    } else {
        if !lines.is_empty() && !lines.last().is_some_and(|l| l.trim().is_empty()) {
            lines.push(String::new());
        }
        lines.push("providers:".to_string());
        lines.extend(block);
    }
    Ok(format!("{}\n", lines.join("\n")))
}

fn strip_hermes_goethe(raw: &str) -> (String, bool) {
    let lines: Vec<&str> = raw.lines().collect();
    let mut out = Vec::with_capacity(lines.len());
    let mut in_providers = false;
    let mut skipping_goethe = false;
    let mut goethe_indent = 0usize;
    let mut removed = false;

    for line in lines {
        let trimmed = line.trim();
        let indent = leading_spaces(line);
        if skipping_goethe {
            if trimmed.is_empty() || indent > goethe_indent {
                continue;
            }
            skipping_goethe = false;
        }
        if indent == 0 && !trimmed.is_empty() && !trimmed.starts_with('#') {
            in_providers = trimmed == "providers:";
        }
        if in_providers && indent > 0 && trimmed == "goethe:" {
            skipping_goethe = true;
            goethe_indent = indent;
            removed = true;
            continue;
        }
        out.push(line);
    }
    while out.last().is_some_and(|l| l.trim().is_empty()) {
        out.pop();
    }
    let text = if out.is_empty() {
        String::new()
    } else {
        format!("{}\n", out.join("\n"))
    };
    (text, removed)
}

fn render_hermes_disconnect(existing: &str) -> Result<(String, Vec<String>), String> {
    let (cleaned, removed) = strip_hermes_goethe(existing);
    let list = if removed {
        vec!["providers.goethe".to_string()]
    } else {
        Vec::new()
    };
    Ok((cleaned, list))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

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

        let out2 = connect(
            ghome.path(),
            uhome.path(),
            Harness::Pi,
            None,
            Some("0.60.0".into()),
            Some("http://127.0.0.1:4242".into()),
            Some(sample_models()),
        )
        .unwrap();
        assert!(out2.reused_key);
        assert_eq!(out2.key_id, out1.key_id);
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
            },
        );
        save_state(ghome.path(), &st).unwrap();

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
}
