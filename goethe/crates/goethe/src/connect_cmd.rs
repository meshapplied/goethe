// goethe connect: wires Codex, Claude Code or Cursor to a goethe node, next to the harness's own vendor login.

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
    Cursor,
}

impl Harness {
    pub const ALL: [Harness; 3] = [Harness::Claude, Harness::Codex, Harness::Cursor];

    fn name(self) -> &'static str {
        match self {
            Harness::Claude => "claude",
            Harness::Codex => "codex",
            Harness::Cursor => "cursor",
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
}

pub fn run(opts: ConnectOpts) -> Result<(), String> {
    // A remote node needs --key and --model, since only that node knows its models; this node gets a fresh key per harness, scoped to the chosen models.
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
    Ok(())
}

fn remote_target(node_url: &str, opts: &ConnectOpts) -> Result<Target, String> {
    let key = opts.key.clone().ok_or("a remote node needs --key <goethe_sk_...> made on that node")?;
    let model = opts.model.clone().ok_or("a remote node needs --model <id>; this machine cannot see its models")?;
    let fast = opts.fast_model.clone().unwrap_or_else(|| model.clone());
    Ok(Target { node_url: node_url.trim_end_matches('/').to_string(), key, model, fast })
}

fn local_target(h: Harness, home: &Path, opts: &ConnectOpts) -> Result<Target, String> {
    let (model, fast) = connect::pick_models(&local_models(home), opts.model.as_deref(), opts.fast_model.as_deref(), &defaults(home))?;
    let key = match (&opts.key, opts.dry_run) {
        (Some(k), _) => k.clone(),
        (None, true) => "goethe_sk_<created on run>".to_string(),
        (None, false) => fresh_key(h, home, &model, &fast, opts.expires.as_deref())?,
    };
    Ok(Target { node_url: format!("https://{}", nginx::gateway_connect_addr(home)), key, model, fast })
}

fn fresh_key(h: Harness, home: &Path, model: &str, fast: &str, expires: Option<&str>) -> Result<String, String> {
    // Makes the new key first, then revokes this harness's older ones, so a failed create leaves the old key working.
    let scope = if model == fast { model.to_string() } else { format!("{model},{fast}") };
    let (key_id, token) = security::create_key(home, &h.key_name(), None, expires, Some(&scope), false)?;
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
    // Loaded model ids from state.db with their size on disk; aliases are not models, so they never appear here.
    let Ok(con) = goethe_core::db::open(home) else { return Vec::new() };
    let sizes = goethe_core::models::disk_gb_by_model(&con);
    let ids: Vec<String> = con
        .prepare("SELECT DISTINCT model_id FROM loaded_instances")
        .and_then(|mut s| s.query_map([], |r| r.get::<_, String>(0)).map(|rows| rows.flatten().collect()))
        .unwrap_or_default();
    ids.into_iter().map(|id| ModelSize { bytes: sizes.get(&id).map(|gb| (gb * 1e9) as u64).unwrap_or(0), id }).collect()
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
        Harness::Codex => apply_codex(t, dry_run),
        Harness::Claude => apply_claude(home, t, dry_run),
        Harness::Cursor => {
            println!("{}", connect::cursor_instructions(&t.node_url, &t.key, &t.model, &t.fast));
            Ok(())
        }
    }
}

fn apply_codex(t: &Target, dry_run: bool) -> Result<(), String> {
    let path = user_home().join(".codex/config.toml");
    let existing = std::fs::read_to_string(&path).unwrap_or_default();
    let merged = connect::codex_merge(&existing, &t.node_url, &t.key, &t.model)?;
    if dry_run {
        println!("codex: would write {} (profile 'goethe', model {})", path.display(), t.model);
        return Ok(());
    }
    backup_once(&path)?;
    write_file(&path, merged.as_bytes())?;
    println!("codex: added profile 'goethe' to {} (model {}); codex --profile goethe sends that session to goethe. The file holds your goethe key and is mode 0600.", path.display(), t.model);
    Ok(())
}

fn apply_claude(home: &Path, t: &Target, dry_run: bool) -> Result<(), String> {
    let dest = home.join("bin/claude-goethe");
    if dry_run {
        println!("claude: would write launcher {} (model {}, fast {})", dest.display(), t.model, t.fast);
        return Ok(());
    }
    write_file(&dest, connect::claude_launcher(&t.node_url, &t.key, &t.model, &t.fast).as_bytes())?;
    std::fs::set_permissions(&dest, std::fs::Permissions::from_mode(0o700)).map_err(|e| e.to_string())?;
    println!(
        "claude: wrote {} (holds your goethe key; mode 0700). Add {} to PATH; claude-goethe sends that session to goethe, plain claude is unchanged.",
        dest.display(),
        dest.parent().map(Path::display).map(|d| d.to_string()).unwrap_or_default()
    );
    Ok(())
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
        Harness::Claude => {
            let path = home.join("bin/claude-goethe");
            match std::fs::remove_file(&path) {
                Ok(()) => println!("claude: removed {}", path.display()),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => println!("claude: nothing to remove ({} not found)", path.display()),
                Err(e) => return Err(format!("{}: {e}", path.display())),
            }
        }
        Harness::Cursor => println!("cursor: nothing was written locally; remove the custom model from Cursor's settings"),
    }
    if revoke_connect_keys(h, home, None)? > 0 {
        println!("{}: revoked key {}", h.name(), h.key_name());
    }
    Ok(())
}
