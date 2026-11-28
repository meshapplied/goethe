// goethe connect: wires Codex or Claude Code to a goethe node, next to the harness's own vendor login.

use goethe_core::connect::{self, ConnectDefaults, ModelSize};
use goethe_core::paths::{goethe_home, write_private};
use goethe_core::settings::Settings;
use goethe_core::{nginx, security};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum Harness {
    Claude,
    Codex,
}

impl Harness {
    pub const ALL: [Harness; 2] = [Harness::Claude, Harness::Codex];

    fn name(self) -> &'static str {
        match self {
            Harness::Claude => "claude",
            Harness::Codex => "codex",
        }
    }

    fn key_name(self) -> String {
        format!("connect-{}", self.name())
    }
}

pub struct ConnectOpts {
    pub targets: Vec<Harness>,
    pub node_url: Option<String>,
    pub key: Option<String>,
    pub model: Option<String>,
    pub fast_model: Option<String>,
    pub expires: Option<String>,
    pub remove: bool,
    pub dry_run: bool,
}

struct Target {
    node_url: String,
    key: String,
    model: String,
    fast: String,
    ctx: Option<u64>,
    ca: Option<String>,
}

pub fn run(opts: ConnectOpts) -> Result<(), String> {
    // A remote node needs --key and --model, since only that node knows its models; this node gets a fresh key per harness, scoped to the models loaded now.
    let home = goethe_home();
    if opts.remove {
        for h in &opts.targets {
            remove_harness(*h, &home)?;
        }
        return Ok(());
    }
    let remote = opts.node_url.clone().or_else(|| Settings::load(&home).ok().and_then(|s| s.connect_node_url.value));
    for h in &opts.targets {
        let target = match &remote {
            Some(url) => remote_target(url, &opts)?,
            None => local_target(*h, &home, &opts)?,
        };
        apply_harness(*h, &home, &target, opts.dry_run)?;
    }
    if remote.is_none() && !opts.dry_run {
        println!("A model loaded later reaches these harnesses after goethe connect runs again.");
    }
    Ok(())
}

fn remote_target(node_url: &str, opts: &ConnectOpts) -> Result<Target, String> {
    let key = opts.key.clone().ok_or("a remote node needs --key <goethe_sk_...> made on that node")?;
    let model = opts.model.clone().ok_or("a remote node needs --model <id>; this machine cannot see its models")?;
    let fast = opts.fast_model.clone().unwrap_or_else(|| model.clone());
    Ok(Target { node_url: node_url.trim_end_matches('/').to_string(), key, model, fast, ctx: None, ca: None })
}

fn local_target(h: Harness, home: &Path, opts: &ConnectOpts) -> Result<Target, String> {
    // Every loaded model goes into the key's scope (and so the harness's picker); the main and fast models are the defaults; the node's own TLS certificate is trusted by the launchers.
    let loaded = local_models(home);
    let (model, fast) = connect::pick_models(&loaded, opts.model.as_deref(), opts.fast_model.as_deref(), &defaults(home))?;
    let models: Vec<String> = loaded.iter().map(|m| m.id.clone()).collect();
    let ctx = loaded.iter().filter(|m| m.id == model || m.id == fast).map(|m| m.ctx).filter(|c| *c > 0).min();
    let key = match (&opts.key, opts.dry_run) {
        (Some(k), _) => k.clone(),
        (None, true) => "goethe_sk_<created on run>".to_string(),
        (None, false) => fresh_key(h, home, &models, opts.expires.as_deref())?,
    };
    let ca = Some(home.join("nginx/certs/server.crt")).filter(|c| c.is_file()).map(|c| c.display().to_string());
    Ok(Target { node_url: format!("https://{}", nginx::gateway_connect_addr(home)), key, model, fast, ctx, ca })
}

fn fresh_key(h: Harness, home: &Path, models: &[String], expires: Option<&str>) -> Result<String, String> {
    // Makes the new key first, then revokes this harness's older ones, so a failed create leaves the old key working.
    let (key_id, token) = security::create_key(home, &h.key_name(), None, expires, Some(&models.join(",")), false)?;
    revoke_connect_keys(h, home, Some(&key_id))?;
    Ok(token)
}

fn revoke_connect_keys(h: Harness, home: &Path, keep: Option<&str>) -> Result<usize, String> {
    let mut n = 0;
    for k in security::key_list_detailed()? {
        if k["name"].as_str() == Some(h.key_name().as_str()) {
            if let Some(id) = k["id"].as_str().filter(|id| Some(*id) != keep) {
                security::revoke_key(home, id)?;
                n += 1;
            }
        }
    }
    Ok(n)
}

fn local_models(home: &Path) -> Vec<ModelSize> {
    // Loaded model ids from state.db with their size on disk and smallest loaded context; aliases are not models, so they never appear here.
    let Ok(con) = goethe_core::db::open(home) else { return Vec::new() };
    let sizes = goethe_core::models::disk_gb_by_model(&con);
    let rows: Vec<(String, i64)> = con
        .prepare("SELECT model_id, MIN(ctx_len) FROM loaded_instances GROUP BY model_id ORDER BY model_id")
        .and_then(|mut s| s.query_map([], |r| Ok((r.get(0)?, r.get::<_, Option<i64>>(1)?.unwrap_or(0)))).map(|rows| rows.flatten().collect()))
        .unwrap_or_default();
    rows.into_iter()
        .map(|(id, ctx)| ModelSize { bytes: sizes.get(&id).map(|gb| (gb * 1e9) as u64).unwrap_or(0), ctx: u64::try_from(ctx).unwrap_or(0), id })
        .collect()
}

fn defaults(home: &Path) -> ConnectDefaults {
    let s = Settings::load(home).ok();
    ConnectDefaults {
        model: s.as_ref().and_then(|s| s.models_default.value.clone()),
        fast_model: s.and_then(|s| s.models_fast.value),
    }
}

fn apply_harness(h: Harness, home: &Path, t: &Target, dry_run: bool) -> Result<(), String> {
    match h {
        Harness::Codex => apply_codex(home, t, dry_run),
        Harness::Claude => apply_claude(home, t, dry_run),
    }
}

fn apply_codex(home: &Path, t: &Target, dry_run: bool) -> Result<(), String> {
    let path = user_home().join(".codex/config.toml");
    let existing = std::fs::read_to_string(&path).unwrap_or_default();
    let merged = connect::codex_merge(&existing, &t.node_url, &t.key, &t.model)?;
    if dry_run {
        println!("codex: would write {} (profile 'goethe', model {})", path.display(), t.model);
        return Ok(());
    }
    backup_once(&path)?;
    write_file(&path, merged.as_bytes())?;
    let launcher = write_launcher(&home.join("bin/codex-goethe"), &connect::codex_launcher(t.ca.as_deref()))?;
    println!("codex: added profile 'goethe' to {} (model {}; the file holds your goethe key and is mode 0600) and wrote {launcher}. codex-goethe sends that session to goethe and its /model lists this node's models; plain codex is unchanged.", path.display(), t.model);
    Ok(())
}

fn apply_claude(home: &Path, t: &Target, dry_run: bool) -> Result<(), String> {
    let dest = home.join("bin/claude-goethe");
    if dry_run {
        println!("claude: would write launcher {} (model {}, fast {})", dest.display(), t.model, t.fast);
        return Ok(());
    }
    let launcher = write_launcher(&dest, &connect::claude_launcher(&t.node_url, &t.key, &t.model, &t.fast, t.ctx, t.ca.as_deref()))?;
    println!("claude: wrote {launcher}; it holds your goethe key, mode 0700. claude-goethe sends that session to goethe and its /model lists this node's models; plain claude is unchanged.");
    Ok(())
}

fn write_launcher(dest: &Path, script: &str) -> Result<String, String> {
    // Mode 0700 (a launcher may hold the key); the text names the directory to put on PATH.
    write_file(dest, script.as_bytes())?;
    std::fs::set_permissions(dest, std::fs::Permissions::from_mode(0o700)).map_err(|e| e.to_string())?;
    Ok(format!("{} (add {} to PATH)", dest.display(), dest.parent().map(|d| d.display().to_string()).unwrap_or_default()))
}

fn backup_once(path: &Path) -> Result<(), String> {
    // A copy of the file as it was before goethe first edited it, for restoring by hand; later runs leave it alone.
    let bak = path.with_extension("toml.goethe.bak");
    if bak.exists() || !path.exists() {
        return Ok(());
    }
    std::fs::copy(path, &bak).map(|_| ()).map_err(|e| format!("{}: {e}", bak.display()))
}

fn write_file(dest: &Path, data: &[u8]) -> Result<(), String> {
    if let Some(dir) = dest.parent() {
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    write_private(dest, data).map_err(|e| format!("{}: {e}", dest.display()))
}

fn user_home() -> PathBuf {
    std::env::var_os("HOME").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("/"))
}

fn remove_harness(h: Harness, home: &Path) -> Result<(), String> {
    // Undoes the file change and revokes the key goethe connect made for this harness.
    match h {
        Harness::Codex => {
            let path = user_home().join(".codex/config.toml");
            match std::fs::read_to_string(&path) {
                Ok(existing) => {
                    write_file(&path, connect::codex_remove(&existing)?.as_bytes())?;
                    println!("codex: removed the goethe profile and provider from {}", path.display());
                }
                Err(_) => println!("codex: nothing to remove ({} not found)", path.display()),
            }
        }
        Harness::Claude => {}
    }
    let path = home.join(format!("bin/{}-goethe", h.name()));
    match std::fs::remove_file(&path) {
        Ok(()) => println!("{}: removed {}", h.name(), path.display()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(format!("{}: {e}", path.display())),
    }
    if revoke_connect_keys(h, home, None)? > 0 {
        println!("{}: revoked key {}", h.name(), h.key_name());
    }
    Ok(())
}
