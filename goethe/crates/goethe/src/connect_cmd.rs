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

    fn label(self) -> &'static str {
        match self {
            Harness::Claude => "claude code",
            Harness::Codex => "codex",
        }
    }

    fn dir(self) -> Result<PathBuf, String> {
        // The harness's own config directory, where it already lives: CLAUDE_CONFIG_DIR or ~/.claude, CODEX_HOME or ~/.codex; never made here.
        let (var, under_home) = match self {
            Harness::Claude => ("CLAUDE_CONFIG_DIR", ".claude"),
            Harness::Codex => ("CODEX_HOME", ".codex"),
        };
        let dir = match std::env::var_os(var).filter(|v| !v.is_empty()) {
            Some(d) => PathBuf::from(d),
            None => PathBuf::from(std::env::var_os("HOME").filter(|v| !v.is_empty()).ok_or("HOME is not set")?).join(under_home),
        };
        if !dir.is_dir() {
            return Err(format!("{} not found; is {} installed?", dir.display(), if self == Harness::Claude { "Claude Code" } else { "Codex" }));
        }
        Ok(dir)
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
    scope: Vec<String>,
}

pub fn run(opts: ConnectOpts) -> Result<bool, String> {
    // One line per harness, connected or failed; true when every harness was.
    let home = goethe_home();
    let remote = opts.node_url.clone().or_else(|| Settings::load(&home).ok().and_then(|s| s.connect_node_url.value));
    let mut all = true;
    for h in &opts.targets {
        let done = match opts.remove {
            true => remove_harness(*h, &home).map(|()| "removed"),
            false => connect_one(*h, &home, remote.as_deref(), &opts).map(|()| if opts.dry_run { "would connect" } else { "connected" }),
        };
        match done {
            Ok(word) => println!("{}: {word}", h.label()),
            Err(e) => {
                println!("{}: failed: {e}", h.label());
                all = false;
            }
        }
    }
    Ok(all)
}

fn connect_one(h: Harness, home: &Path, remote: Option<&str>, opts: &ConnectOpts) -> Result<(), String> {
    // A remote node needs --key and --model, since only that node knows its models; on this node a fresh key per harness, scoped to the models loaded now, replaces the old one only once the harness is written.
    let dir = h.dir()?;
    let mut t = match remote {
        Some(url) => remote_target(url, opts)?,
        None => local_target(home, opts)?,
    };
    if opts.dry_run {
        return Ok(());
    }
    let new = match (remote, &opts.key) {
        (None, None) => Some(security::create_key(home, &h.key_name(), None, opts.expires.as_deref(), Some(&t.scope.join(",")), false)?),
        _ => None,
    };
    if let Some((_, token)) = &new {
        t.key = token.clone();
    }
    let written = apply_harness(h, &dir, home, &t);
    match (&new, written) {
        (Some((id, _)), Ok(())) => revoke_connect_keys(h, home, Some(id)),
        (Some((id, _)), Err(e)) => {
            let _ = security::revoke_key(home, id);
            Err(e)
        }
        (None, r) => r,
    }
}

fn remote_target(node_url: &str, opts: &ConnectOpts) -> Result<Target, String> {
    let key = opts.key.clone().ok_or("a remote node needs --key <goethe_sk_...> made on that node")?;
    let model = opts.model.clone().ok_or("a remote node needs --model <id>; this machine cannot see its models")?;
    let fast = opts.fast_model.clone().unwrap_or_else(|| model.clone());
    Ok(Target { node_url: node_url.trim_end_matches('/').to_string(), key, model, fast, ctx: None, ca: None, scope: Vec::new() })
}

fn local_target(home: &Path, opts: &ConnectOpts) -> Result<Target, String> {
    // Every loaded model is in scope (and so in the harness's picker); the main and fast models are the defaults; the launchers trust the node's own TLS certificate.
    let loaded = local_models(home);
    let (model, fast) = connect::pick_models(&loaded, opts.model.as_deref(), opts.fast_model.as_deref(), &defaults(home))?;
    let ctx = loaded.iter().filter(|m| m.id == model || m.id == fast).map(|m| m.ctx).filter(|c| *c > 0).min();
    let ca = Some(home.join("nginx/certs/server.crt")).filter(|c| c.is_file()).map(|c| c.display().to_string());
    let scope = loaded.into_iter().map(|m| m.id).collect();
    Ok(Target { node_url: format!("https://{}", nginx::gateway_connect_addr(home)), key: opts.key.clone().unwrap_or_default(), model, fast, ctx, ca, scope })
}

fn revoke_connect_keys(h: Harness, home: &Path, keep: Option<&str>) -> Result<(), String> {
    for k in security::key_list_detailed()? {
        if let Some(id) = k["id"].as_str().filter(|id| k["name"].as_str() == Some(h.key_name().as_str()) && Some(*id) != keep) {
            security::revoke_key(home, id)?;
        }
    }
    Ok(())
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

fn apply_harness(h: Harness, dir: &Path, home: &Path, t: &Target) -> Result<(), String> {
    // Codex's goethe profile and provider, then the launcher, in GOETHE_HOME/bin beside goethe, so it is on PATH wherever goethe is.
    if h == Harness::Codex {
        let path = dir.join("config.toml");
        let existing = std::fs::read_to_string(&path).unwrap_or_default();
        let merged = connect::codex_merge(&existing, &t.node_url, &t.key, &t.model).map_err(|e| format!("{}: {e}", path.display()))?;
        backup_once(&path)?;
        write_file(&path, merged.as_bytes())?;
    }
    let script = match h {
        Harness::Codex => connect::codex_launcher(t.ca.as_deref()),
        Harness::Claude => connect::claude_launcher(&t.node_url, &t.key, &t.model, &t.fast, t.ctx, t.ca.as_deref()),
    };
    let dest = home.join(format!("bin/{}-goethe", h.name()));
    write_file(&dest, script.as_bytes())?;
    std::fs::set_permissions(&dest, std::fs::Permissions::from_mode(0o700)).map_err(|e| format!("{}: {e}", dest.display()))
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

fn remove_harness(h: Harness, home: &Path) -> Result<(), String> {
    // Undoes what connect added (Codex's goethe profile and provider, the launcher) and revokes the harness's connect key; a harness that is not installed has nothing of ours to undo.
    if let (Harness::Codex, Ok(dir)) = (h, h.dir()) {
        let path = dir.join("config.toml");
        if let Ok(existing) = std::fs::read_to_string(&path) {
            write_file(&path, connect::codex_remove(&existing).map_err(|e| format!("{}: {e}", path.display()))?.as_bytes())?;
        }
    }
    let path = home.join(format!("bin/{}-goethe", h.name()));
    match std::fs::remove_file(&path) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(format!("{}: {e}", path.display())),
        _ => {}
    }
    revoke_connect_keys(h, home, None)
}
