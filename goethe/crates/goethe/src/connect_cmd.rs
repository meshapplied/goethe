// goethe connect: wires each coding harness (Codex, Claude, Gemini, Cursor) to this node, next to its own vendor auth.

use goethe_core::connect::{self, ConnectDefaults, Harness, ModelSize};
use goethe_core::settings::Settings;
use std::os::unix::fs::OpenOptionsExt;
use goethe_core::paths::{goethe_home, write_private};
use goethe_core::{nginx, security};
use serde_json::Value;
use std::io::Write;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

pub struct ConnectOpts {
    pub targets: Vec<Harness>,
    pub node_url: Option<String>,
    pub key: Option<String>,
    pub model: Option<String>,
    pub fast_model: Option<String>,
    pub remove: bool,
    pub dry_run: bool,
}

pub fn run(opts: ConnectOpts) -> Result<(), String> {
    // One pass per harness; a dry run reports what would change without touching any file.
    let home = goethe_home();
    let node_url = opts
        .node_url
        .clone()
        .or_else(|| Settings::load(&home).ok().and_then(|s| s.connect_node_url.value))
        .unwrap_or_else(|| format!("https://{}", nginx::gateway_connect_addr(&home)));
    for harness in &opts.targets {
        if opts.remove {
            remove_harness(*harness, &home)?;
            continue;
        }
        apply_harness(*harness, &home, &node_url, &opts)?;
    }
    Ok(())
}

fn key_for(opts: &ConnectOpts) -> Result<String, String> {
    // A goethe_sk_... key: --key, else a fresh one scoped to models, created only for a real run.
    if let Some(k) = &opts.key {
        return Ok(k.clone());
    }
    if opts.dry_run {
        return Ok("goethe_sk_<created on run>".to_string());
    }
    security::key_create("connect", true, None, None, None, false)
}

fn models_for_key(node_url: &str, key: &str) -> Vec<ModelSize> {
    // GET <node>/v1/models with the key, sized from local state when the node is this machine; falls back to loaded instances alone.
    let ids = remote_model_ids(node_url, key).unwrap_or_else(local_loaded_ids);
    let sizes = goethe_core::models::disk_gb_by_model(&goethe_core::db::open(&goethe_home()).map_err(|e| e.to_string()).unwrap_or_else(|_| panic!("state.db")));
    ids.into_iter()
        .map(|id| {
            let bytes = sizes.get(&id).map(|gb| (gb * 1e9) as u64).unwrap_or(0);
            ModelSize { id, bytes }
        })
        .collect()
}

fn remote_model_ids(node_url: &str, key: &str) -> Option<Vec<String>> {
    // The node's own answer to /v1/models, when it is reachable with this key.
    let url = format!("{}/v1/models", node_url.trim_end_matches('/'));
    let resp = goethe_core::net::agent().get(&url).set("Authorization", &format!("Bearer {key}")).call().ok()?;
    let text = resp.into_string().ok()?;
    let body: Value = serde_json::from_str(&text).ok()?;
    let data = body.get("data")?.as_array()?;
    Some(data.iter().filter_map(|m| m.get("id").and_then(Value::as_str).map(String::from)).collect())
}

fn local_loaded_ids() -> Vec<String> {
    // Falls back to whatever is currently loaded, read straight from state.db.
    let home = goethe_home();
    let Ok(con) = goethe_core::db::open(&home) else { return Vec::new() };
    let mut stmt = match con.prepare("SELECT DISTINCT model_id FROM loaded_instances") {
        Ok(s) => s,
        Err(_) => return Vec::new(),
    };
    stmt.query_map([], |r| r.get::<_, String>(0)).map(|rows| rows.flatten().collect()).unwrap_or_default()
}

fn defaults(home: &Path) -> ConnectDefaults {
    match Settings::load(home) {
        Ok(s) => ConnectDefaults { model: s.models_default.value, fast_model: s.models_fast.value },
        Err(_) => ConnectDefaults { model: None, fast_model: None },
    }
}

fn resolve_models(opts: &ConnectOpts, node_url: &str, key: &str) -> Result<(String, String), String> {
    let avail = models_for_key(node_url, key);
    connect::pick_models(&avail, opts.model.as_deref(), opts.fast_model.as_deref(), &defaults(&goethe_home()))
}

fn bin_dir(home: &Path) -> PathBuf {
    home.join("bin")
}

fn backup_once(path: &Path) -> Result<(), String> {
    // One-time backup before the first edit; later runs leave it alone so --remove can still restore it by hand.
    let bak = path.with_extension(format!("{}.goethe.bak", path.extension().and_then(|e| e.to_str()).unwrap_or("")));
    if bak.exists() || !path.exists() {
        return Ok(());
    }
    std::fs::copy(path, &bak).map_err(|e| format!("{}: {e}", bak.display()))?;
    Ok(())
}

fn apply_harness(h: Harness, home: &Path, node_url: &str, opts: &ConnectOpts) -> Result<(), String> {
    let key = key_for(opts)?;
    match h {
        Harness::Codex => apply_codex(home, node_url, &key, opts),
        Harness::Claude => apply_claude(home, node_url, &key, opts),
        Harness::Gemini => apply_gemini(home, node_url, &key, opts),
        Harness::Cursor => apply_cursor(node_url, &key, opts),
    }
}

fn apply_codex(home: &Path, node_url: &str, key: &str, opts: &ConnectOpts) -> Result<(), String> {
    let path = dirs_home().join(".codex/config.toml");
    let existing = std::fs::read_to_string(&path).unwrap_or_default();
    let merged = connect::codex_merge(&existing, node_url, key)?;
    let (model, _) = resolve_models(opts, node_url, key)?;
    let merged = connect::codex_set_model(&merged, &model)?;
    if opts.dry_run {
        println!("codex: would write {} (profile 'goethe', model {model})", path.display());
        return Ok(());
    }
    backup_once(&path)?;
    atomic_write_text(&path, &merged)?;
    println!("codex: added profile 'goethe' to {} (model {model}); run codex --profile goethe; the file now holds your goethe key and is mode 0600", path.display());
    let _ = home;
    Ok(())
}

fn apply_claude(home: &Path, node_url: &str, key: &str, opts: &ConnectOpts) -> Result<(), String> {
    let (model, fast) = resolve_models(opts, node_url, key)?;
    let script = connect::claude_launcher(node_url, key, &model, &fast);
    let dest = bin_dir(home).join("claude-goethe");
    if opts.dry_run {
        println!("claude: would write launcher {} (model {model}, fast {fast})", dest.display());
        return Ok(());
    }
    write_launcher(&dest, &script)?;
    println!(
        "claude: wrote {} (contains your goethe key; keep it private). Add {} to PATH, then run claude-goethe instead of claude for this node.",
        dest.display(),
        dest.parent().unwrap().display()
    );
    Ok(())
}

fn apply_gemini(home: &Path, node_url: &str, key: &str, opts: &ConnectOpts) -> Result<(), String> {
    let (model, _) = resolve_models(opts, node_url, key)?;
    let script = connect::gemini_launcher(node_url, key, &model);
    let dest = bin_dir(home).join("gemini-goethe");
    if opts.dry_run {
        println!("gemini: would write launcher {} (model {model})", dest.display());
        return Ok(());
    }
    write_launcher(&dest, &script)?;
    println!(
        "gemini: wrote {} (contains your goethe key; keep it private). Add {} to PATH, then run gemini-goethe instead of gemini for this node.",
        dest.display(),
        dest.parent().unwrap().display()
    );
    Ok(())
}

fn apply_cursor(node_url: &str, key: &str, opts: &ConnectOpts) -> Result<(), String> {
    let (model, fast) = resolve_models(opts, node_url, key)?;
    println!("{}", connect::cursor_instructions(node_url, key, &model, &fast));
    Ok(())
}

fn write_launcher(dest: &Path, script: &str) -> Result<(), String> {
    // 0700, atomic; the launcher embeds the key so it must never be world- or group-readable.
    if let Some(dir) = dest.parent() {
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    write_private(dest, script.as_bytes()).map_err(|e| format!("{}: {e}", dest.display()))?;
    let mut perm = std::fs::metadata(dest).map_err(|e| e.to_string())?.permissions();
    perm.set_mode(0o700);
    std::fs::set_permissions(dest, perm).map_err(|e| e.to_string())
}

fn atomic_write_text(dest: &Path, text: &str) -> Result<(), String> {
    if let Some(dir) = dest.parent() {
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    let tmp = dest.with_extension("goethe.tmp");
    let mut f = std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0o600)
        .open(&tmp)
        .map_err(|e| format!("{}: {e}", tmp.display()))?;
    f.write_all(text.as_bytes()).map_err(|e| e.to_string())?;
    f.sync_all().map_err(|e| e.to_string())?;
    std::fs::rename(&tmp, dest).map_err(|e| format!("{}: {e}", dest.display()))
}

fn dirs_home() -> PathBuf {
    std::env::var_os("HOME").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("/"))
}

fn remove_harness(h: Harness, home: &Path) -> Result<(), String> {
    match h {
        Harness::Codex => {
            let path = dirs_home().join(".codex/config.toml");
            let Ok(existing) = std::fs::read_to_string(&path) else {
                println!("codex: nothing to remove ({} not found)", path.display());
                return Ok(());
            };
            let cleaned = connect::codex_remove(&existing)?;
            atomic_write_text(&path, &cleaned)?;
            println!("codex: removed the goethe profile and provider from {}", path.display());
        }
        Harness::Claude => remove_launcher(&bin_dir(home).join("claude-goethe"), "claude"),
        Harness::Gemini => remove_launcher(&bin_dir(home).join("gemini-goethe"), "gemini"),
        Harness::Cursor => println!("cursor: nothing was written locally; remove the custom model from Cursor's settings"),
    }
    Ok(())
}

fn remove_launcher(path: &Path, name: &str) {
    match std::fs::remove_file(path) {
        Ok(()) => println!("{name}: removed {}", path.display()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => println!("{name}: nothing to remove ({} not found)", path.display()),
        Err(e) => println!("{name}: could not remove {}: {e}", path.display()),
    }
}
