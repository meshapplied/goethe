// In-memory gateway view of state.db (keys, routes, aliases, models, trace and learn settings), reloaded when PRAGMA data_version moves.

use crate::db;
use crate::key_usage;
use crate::learn::{self, LearnConfig};
use crate::security::{token_hash, ResolvedKey};
use crate::trace::{self, TraceConfig};
use rusqlite::{Connection, Transaction, TransactionBehavior};
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::Duration;
use tokio::sync::watch;

pub const RECHECK: Duration = Duration::from_millis(100);
const BUSY_RETRY: Duration = Duration::from_millis(50);
const READ_BUSY_TIMEOUT: Duration = Duration::from_millis(200);
const DEFAULT_CONTEXT: u64 = 32_768;

#[derive(Clone, Debug, PartialEq)]
pub struct Route {
    pub instance_id: String,
    pub base: String,
    pub engine_key: Option<String>,
    pub draining: bool,
    pub max_conc: Option<usize>,
    pub upstream: Option<Arc<crate::attach::Upstream>>,
}

impl Route {
    pub fn model<'a>(&'a self, id: &'a str) -> &'a str {
        // The name the engine knows the model by: an attached engine's own, else goethe's id (engines goethe starts serve it).
        self.upstream.as_ref().map_or(id, |u| &u.model)
    }
}

#[derive(Default)]
pub struct Snapshot {
    keys: HashMap<String, Arc<ResolvedKey>>,
    elsewhere: HashSet<String>,
    routes: HashMap<String, Vec<Route>>,
    aliases: HashMap<String, String>,
    pattern_aliases: Vec<(String, String)>,
    models: HashMap<String, i64>,
    trace: Arc<TraceConfig>,
    learn: Arc<LearnConfig>,
    contexts: HashMap<String, u64>,
    engines: HashMap<String, &'static crate::engines::Engine>,
    tasks: HashMap<String, String>,
    variants: HashMap<String, String>,
    public_share: Option<crate::public_share::Share>,
    overlaps: HashMap<String, i64>,
    #[cfg(any(test, feature = "test-clock"))]
    clock_home: std::path::PathBuf,
}

impl Snapshot {
    pub fn trace(&self) -> &TraceConfig {
        &self.trace
    }

    pub fn learn(&self) -> &LearnConfig {
        &self.learn
    }

    pub fn context_length(&self, model_id: &str) -> u64 {
        self.contexts.get(model_id).copied().unwrap_or(DEFAULT_CONTEXT)
    }

    pub fn engine(&self, model_id: &str) -> Option<&'static crate::engines::Engine> {
        self.engines.get(model_id).copied()
    }

    pub fn variant(&self, model_id: &str) -> &str {
        self.variants.get(model_id).map_or("", String::as_str)
    }

    pub fn task(&self, model_id: &str) -> Option<&str> {
        // The card's task (embed, transcribe), so a request a model cannot answer gets a plain error instead of the engine's.
        self.tasks.get(model_id).map(String::as_str)
    }

    pub fn has_key(&self, key: &ResolvedKey) -> bool {
        self.has_key_hash(&key.token_hash)
    }

    fn lookup(&self, token_hash: &str) -> Option<&Arc<ResolvedKey>> {
        if let Some(until) = self.overlaps.get(token_hash) {
            let now = self.overlap_now();
            if now >= *until {
                return None;
            }
        }
        self.keys.get(token_hash)
    }

    fn overlap_now(&self) -> i64 {
        #[cfg(any(test, feature = "test-clock"))]
        {
            crate::key_lifecycle::now(&self.clock_home)
        }
        #[cfg(not(any(test, feature = "test-clock")))]
        crate::sys::unix_secs()
    }

    pub fn has_key_hash(&self, token_hash: &str) -> bool {
        self.lookup(token_hash)
            .is_some_and(|k| !self.expired(k))
    }

    pub fn expired(&self, key: &ResolvedKey) -> bool {
        #[cfg(any(test, feature = "test-clock"))]
        {
            crate::security::key_expired_at(&key.expires_at, self.overlap_now())
        }
        #[cfg(not(any(test, feature = "test-clock")))]
        crate::security::key_expired(&key.expires_at)
    }

    pub fn public_share(&self) -> Option<&crate::public_share::Share> {
        self.public_share.as_ref()
    }

    pub fn resolve_model<'a>(&'a self, name: &'a str) -> &'a str {
        // A real model id always wins, then an exact alias, then the matching pattern with the longest prefix.
        if self.is_known(name) {
            return name;
        }
        if let Some(id) = self.aliases.get(name) {
            return id;
        }
        crate::alias::best_pattern(self.pattern_aliases.iter().map(|(p, m)| (p.as_str(), m.as_str())), name).unwrap_or(name)
    }

    pub fn routes(&self, model_id: &str) -> &[Route] {
        self.routes.get(model_id).map(Vec::as_slice).unwrap_or(&[])
    }

    pub fn is_known(&self, model_id: &str) -> bool {
        self.models.contains_key(model_id) || self.routes.contains_key(model_id)
    }

    pub fn created(&self, model_id: &str) -> i64 {
        self.models.get(model_id).copied().unwrap_or(0)
    }

    pub fn alias_pairs(&self) -> Vec<(&str, &str)> {
        // Every alias, exact and pattern, with its target model id.
        self.aliases
            .iter()
            .map(|(a, m)| (a.as_str(), m.as_str()))
            .chain(self.pattern_aliases.iter().map(|(a, m)| (a.as_str(), m.as_str())))
            .collect()
    }

    pub fn serving_models(&self) -> Vec<&str> {
        // Models with at least one non-draining instance, sorted for stable listings.
        let mut ids: Vec<&str> = self
            .routes
            .iter()
            .filter(|(_, rs)| rs.iter().any(|r| !r.draining))
            .map(|(id, _)| id.as_str())
            .collect();
        ids.sort_unstable();
        ids
    }
}

fn variant_of(dir: &Path, card: &toml::Value) -> String {
    // The weights' quantization or precision as a short tag for the usage log: the config's quant method and algorithm, ModelOpt's algorithm, gguf, or the dtype; the files are the model's own, so only [a-z0-9._-] is kept.
    let json = |f: &str| {
        std::fs::read_to_string(dir.join(f))
            .ok()
            .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
    };
    let text =
        |v: Option<&serde_json::Value>| v.and_then(|x| x.as_str()).map(str::to_ascii_lowercase);
    let cfg = json("config.json");
    let tag = cfg
        .as_ref()
        .and_then(|c| c.get("quantization_config"))
        .and_then(|q| {
            let method = text(q.get("quant_method"))?;
            Some(text(q.get("quant_algo")).map_or(method.clone(), |a| format!("{method}-{a}")))
        })
        .or_else(|| {
            json("hf_quant_config.json").and_then(|v| {
                text(
                    v.pointer("/quantization/quant_algo")
                        .or_else(|| v.get("quant_algo")),
                )
            })
        })
        .or_else(|| {
            (card
                .get("model")
                .and_then(|m| m.get("format"))
                .and_then(|f| f.as_str())
                == Some("gguf"))
            .then(|| "gguf".to_string())
        })
        .or_else(|| text(cfg.as_ref().and_then(|c| c.get("torch_dtype"))))
        .unwrap_or_default();
    tag.chars().filter(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-')).take(64).collect()
}

struct DbState {
    con: Connection,
    version: Option<i64>,
    share_stamp: Option<(std::time::SystemTime, u64, u64)>,
    next_share_expiry: Option<i64>,
    next_overlap_expiry: Option<i64>,
}

fn next_share_expiry(share: Option<&crate::public_share::Share>, now: i64) -> Option<i64> {
    let s = share.filter(|s| s.active_at(now))?;
    std::iter::once(s.until)
        .chain(s.grants.iter().map(|g| g.until))
        .filter(|&t| t > now)
        .min()
}

struct UsageRow {
    key_id: String,
    prompt: i64,
    completion: i64,
}

pub struct GatewayCache {
    snap: watch::Receiver<(u64, Arc<Snapshot>)>,
    asked: Arc<AtomicU64>,
    kick: mpsc::Sender<()>,
    usage_tx: mpsc::Sender<UsageRow>,
}

impl GatewayCache {
    pub fn open(home: &Path) -> GatewayCache {
        // Cache over home/state.db: one thread owns the reads and publishes snapshots, one group-commits key usage; requests never touch the database.
        let db = Arc::new(Mutex::new(None));
        let (usage_tx, usage_rx) = mpsc::channel();
        let (writer_db, writer_home) = (Arc::clone(&db), home.to_path_buf());
        let _ = std::thread::Builder::new()
            .name("goethe-usage".into())
            .spawn(move || usage_writer(&writer_home, &writer_db, usage_rx));
        let (tx, snap) = watch::channel((0, Arc::new(Snapshot::default())));
        let asked = Arc::new(AtomicU64::new(0));
        let (kick, wake) = mpsc::channel();
        let (reader_asked, reader_home) = (Arc::clone(&asked), home.to_path_buf());
        let _ = std::thread::Builder::new()
            .name("goethe-cache".into())
            .spawn(move || reloader(&reader_home, &db, &reader_asked, &wake, &tx));
        GatewayCache { snap, asked, kick, usage_tx }
    }

    pub fn current(&self) -> Arc<Snapshot> {
        // The last published snapshot, at most RECHECK old; no I/O.
        Arc::clone(&self.snap.borrow().1)
    }

    pub fn subscribe(&self) -> watch::Receiver<(u64, Arc<Snapshot>)> {
        self.snap.clone()
    }

    pub async fn exact(&self) -> Arc<Snapshot> {
        // A snapshot from a database check that began after this call; concurrent callers share one check.
        let ticket = self.asked.fetch_add(1, Ordering::SeqCst) + 1;
        let _ = self.kick.send(());
        let mut rx = self.snap.clone();
        let fresh = rx.wait_for(|(served, _)| *served >= ticket).await.map(|r| Arc::clone(&r.1));
        fresh.unwrap_or_else(|_| self.current())
    }

    pub async fn elsewhere(&self, token: &str) -> bool {
        // A held, unexpired workspace key for another cluster: valid in the workspace, not on this node.
        self.exact().await.elsewhere.contains(&token_hash(token))
    }

    pub async fn resolve_token(&self, token: &str) -> Option<Arc<ResolvedKey>> {
        // A miss rechecks the database so a key created a moment ago works on its first request.
        let hash = token_hash(token);
        let current = self.current();
        if let Some(k) = current.lookup(&hash) {
            return Some(Arc::clone(k));
        }
        if current.overlaps.contains_key(&hash) {
            return None;
        }
        self.exact().await.lookup(&hash).cloned()
    }

    pub fn record_usage(&self, key_id: &str, prompt: i64, completion: i64) {
        let row = UsageRow {
            key_id: key_id.to_string(),
            prompt,
            completion,
        };
        let _ = self.usage_tx.send(row);
    }
}

pub fn load(home: &Path) -> Arc<Snapshot> {
    // One read of the gateway view without a cache, for a command that looks once; empty when state.db cannot be read.
    let snap = db::open(home).map_err(|e| e.to_string()).and_then(|con| load_snapshot(&con, home).map_err(|e| e.to_string()));
    Arc::new(snap.unwrap_or_else(|e| {
        eprintln!("goethe: state.db read failed: {e}");
        Snapshot::default()
    }))
}

fn reloader(home: &Path, db: &Mutex<Option<DbState>>, asked: &AtomicU64, wake: &mpsc::Receiver<()>, tx: &watch::Sender<(u64, Arc<Snapshot>)>) {
    // Every RECHECK or when asked: note the newest ticket, check data_version, reload on a change, publish; ends when the cache is dropped.
    loop {
        let ticket = asked.load(Ordering::SeqCst);
        let fresh = check(home, db);
        tx.send_modify(|state| {
            state.0 = ticket;
            if let Some(s) = fresh {
                state.1 = Arc::new(s);
            }
        });
        match wake.recv_timeout(RECHECK) {
            Err(mpsc::RecvTimeoutError::Disconnected) => return,
            _ => while wake.try_recv().is_ok() {},
        }
    }
}

fn check(home: &Path, db: &Mutex<Option<DbState>>) -> Option<Snapshot> {
    // A new snapshot when another connection committed since the last one, else None.
    let mut guard = db.lock().unwrap_or_else(|e| e.into_inner());
    open_if_needed(&mut guard, home);
    let state = guard.as_mut()?;
    let version = match state.con.query_row("PRAGMA data_version", [], |r| r.get::<_, i64>(0)) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("goethe mux: state.db version check failed: {e}");
            guard.take();
            return None;
        }
    };
    let now = crate::sys::unix_secs();
    let share_stamp = crate::public_share::stamp_of(home);
    let share_expired = state.next_share_expiry.is_some_and(|t| now >= t);
    let key_now = crate::key_lifecycle::now(home);
    let overlap_expired = state.next_overlap_expiry.is_some_and(|t| key_now >= t);
    if state.version == Some(version) && state.share_stamp == share_stamp && !share_expired && !overlap_expired {
        return None;
    }
    if let Err(e) = crate::key_lifecycle::expire_overlaps(&state.con, home) {
        eprintln!("goethe mux: could not remove expired key overlap: {e}");
    }
    match load_snapshot(&state.con, home) {
        Ok(snap) => {
            state.version = Some(version);
            state.share_stamp = share_stamp;
            state.next_share_expiry = next_share_expiry(snap.public_share.as_ref(), now);
            state.next_overlap_expiry = snap.overlaps.values().copied().filter(|t| *t > key_now).min();
            Some(snap)
        }
        Err(e) => {
            eprintln!("goethe mux: state.db reload failed: {e}");
            None
        }
    }
}

fn open_if_needed(slot: &mut Option<DbState>, home: &Path) {
    // Open the shared connection lazily; a short busy timeout keeps request threads from stalling on writers.
    if slot.is_some() {
        return;
    }
    match db::open(home) {
        Ok(con) => {
            let _ = con.busy_timeout(READ_BUSY_TIMEOUT);
            slot.replace(DbState {
                con,
                version: None,
                share_stamp: None,
                next_share_expiry: None,
                next_overlap_expiry: None,
            });
        }
        Err(e) => eprintln!("goethe mux: open state.db failed: {e}"),
    }
}

fn load_snapshot(con: &Connection, home: &Path) -> rusqlite::Result<Snapshot> {
    // Read node keys and the workspace keys usable here, RUNNING/DRAINING instances, aliases, installed and attached models in one read transaction; served models' engines from their cards. An installed id wins over an attached one, as over an alias.
    let tx = con.unchecked_transaction()?;
    let mut snap = Snapshot::default();
    let mut stmt = tx.prepare(
        "SELECT token_hash, key_id, rpm_limit, expires_at, model_scope, is_admin FROM api_keys",
    )?;
    let rows = stmt.query_map([], |r| {
        Ok((
            r.get::<_, String>(0)?,
            ResolvedKey {
                token_hash: r.get(0)?,
                key_id: r.get(1)?,
                rpm_limit: r.get::<_, Option<i64>>(2)?.unwrap_or(120),
                expires_at: r.get(3)?,
                model_scope: r.get(4)?,
                is_admin: r.get::<_, i64>(5)? != 0,
                workspace_cluster: None,
            },
        ))
    })?;
    for row in rows {
        let (hash, key) = row?;
        snap.keys.insert(hash, Arc::new(key));
    }
    #[cfg(any(test, feature = "test-clock"))]
    {
        snap.clock_home = home.to_path_buf();
    }
    let key_now = crate::key_lifecycle::now(home);
    let mut stmt = tx.prepare(
        "SELECT o.token_hash, k.token_hash, o.until FROM api_key_overlaps o JOIN api_keys k ON k.key_id = o.key_id WHERE o.until > ?1",
    )?;
    let overlaps: Vec<(String, String, i64)> = stmt
        .query_map([key_now], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?
        .collect::<rusqlite::Result<_>>()?;
    for (old, current, until) in overlaps {
        if snap.keys.contains_key(&old) {
            continue;
        }
        if let Some(k) = snap.keys.get(&current).cloned() {
            let mut previous = (*k).clone();
            previous.token_hash = old.clone();
            snap.keys.insert(old.clone(), Arc::new(previous));
            snap.overlaps.insert(old, until);
        }
    }
    for k in crate::client::wskeys::held(&tx)? {
        let key = ResolvedKey {
            token_hash: k.key_hash.clone(),
            rpm_limit: k.rpm.map_or(0, |r| i64::try_from(r).unwrap_or(i64::MAX)),
            expires_at: k.expires.and_then(|e| chrono::DateTime::from_timestamp(e, 0)).map(|d| d.to_rfc3339_opts(chrono::SecondsFormat::Secs, true)),
            model_scope: (!k.models.is_empty()).then(|| k.models.join(",")),
            is_admin: false,
            workspace_cluster: Some(k.cluster().to_string()),
            key_id: k.key_id,
        };
        snap.keys.entry(k.key_hash).or_insert_with(|| Arc::new(key));
    }
    snap.elsewhere = crate::client::wskeys::elsewhere(&tx)?;
    let mut stmt = tx.prepare(
        "SELECT instance_id, model_id, internal_port, status, engine_key, max_conc FROM loaded_instances
         WHERE status IN ('RUNNING', 'DRAINING') ORDER BY instance_id",
    )?;
    let rows = stmt.query_map([], |r| {
        Ok((
            r.get::<_, String>(0)?,
            r.get::<_, String>(1)?,
            r.get::<_, i64>(2)?,
            r.get::<_, String>(3)?,
            r.get::<_, Option<String>>(4)?,
            r.get::<_, Option<i64>>(5)?,
        ))
    })?;
    for row in rows {
        let (instance_id, model_id, port, status, engine_key, max_conc) = row?;
        let Ok(port) = u16::try_from(port) else {
            continue;
        };
        let max_conc = max_conc
            .and_then(|n| usize::try_from(n).ok())
            .filter(|&n| n > 0);
        snap.routes.entry(model_id).or_default().push(Route {
            instance_id,
            base: format!("http://127.0.0.1:{port}"),
            engine_key: engine_key.filter(|k| !k.is_empty()),
            draining: status == "DRAINING",
            max_conc,
            upstream: None,
        });
    }
    snap.public_share = crate::public_share::load(home);
    let mut stmt = tx.prepare("SELECT alias, model_id FROM model_aliases")?;
    let rows = stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))?;
    for row in rows {
        let (alias, model_id) = row?;
        if crate::alias::is_pattern(&alias) {
            snap.pattern_aliases.push((alias, model_id));
        } else {
            snap.aliases.insert(alias, model_id);
        }
    }
    let mut stmt = tx.prepare(
        "SELECT model_id, COALESCE(CAST(strftime('%s', installed_at) AS INTEGER), 0), COALESCE(default_ctx, 0), local_path FROM installed_models",
    )?;
    let rows = stmt.query_map([], |r| {
        Ok((
            r.get::<_, String>(0)?,
            r.get::<_, i64>(1)?,
            r.get::<_, i64>(2)?,
            r.get::<_, String>(3)?,
        ))
    })?;
    for row in rows {
        let (model_id, created, ctx, local) = row?;
        let card = || {
            toml::from_str::<toml::Value>(
                &std::fs::read_to_string(home.join(&local).join("goethe_card.toml")).ok()?,
            )
            .ok()
        };
        if let Some(c) = snap.routes.contains_key(&model_id).then(card).flatten() {
            if let Ok(e) = crate::engines::of_card(&c) {
                snap.engines.insert(model_id.clone(), e);
            }
            if let Some(t) = c.get("task").and_then(|v| v.as_str()) {
                snap.tasks.insert(model_id.clone(), t.to_string());
            }
            snap.variants.insert(model_id.clone(), variant_of(&home.join(&local), &c));
        }
        if let Some(ctx) = u64::try_from(ctx).ok().filter(|c| *c > 0) {
            snap.contexts.insert(model_id.clone(), ctx);
        }
        snap.models.insert(model_id, created);
    }
    for a in crate::attach::rows(&tx)? {
        if !snap.models.contains_key(&a.model_id) {
            snap.models.insert(a.model_id.clone(), a.attached_at);
            snap.routes.entry(a.model_id).or_default().push(a.route);
        }
    }
    let mut stmt = tx.prepare("SELECT model_id, MIN(ctx_len) FROM loaded_instances WHERE ctx_len > 0 GROUP BY model_id")?;
    let rows = stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?)))?;
    for row in rows {
        let (model_id, ctx) = row?;
        if let Ok(ctx) = u64::try_from(ctx) {
            snap.contexts.insert(model_id, ctx);
        }
    }
    snap.trace = Arc::new(trace::load_config(&tx));
    snap.learn = Arc::new(learn::load_config(&tx));
    Ok(snap)
}

fn usage_writer(home: &Path, db: &Mutex<Option<DbState>>, rx: mpsc::Receiver<UsageRow>) {
    // Group commit: drain everything queued, write it in one transaction, repeat; busy databases are retried.
    let mut pending: HashMap<String, (i64, i64, i64)> = HashMap::new();
    while let Ok(first) = rx.recv() {
        for row in std::iter::once(first).chain(rx.try_iter()) {
            let e = pending.entry(row.key_id).or_insert((0, 0, 0));
            e.0 += 1;
            e.1 += row.prompt;
            e.2 += row.completion;
        }
        loop {
            match write_usage(home, db, &pending) {
                Ok(()) => {
                    pending.clear();
                    break;
                }
                Err(e) if e.contains("locked") || e.contains("busy") => {
                    std::thread::sleep(BUSY_RETRY)
                }
                Err(e) => {
                    eprintln!("goethe mux: key usage write failed, dropping {} key(s): {e}", pending.len());
                    pending.clear();
                    break;
                }
            }
        }
    }
}

fn write_usage(home: &Path, db: &Mutex<Option<DbState>>, pending: &HashMap<String, (i64, i64, i64)>) -> Result<(), String> {
    // Take the write lock without waiting so request threads never queue behind another process's writer.
    let mut guard = db.lock().unwrap_or_else(|e| e.into_inner());
    open_if_needed(&mut guard, home);
    let state = guard.as_mut().ok_or("state.db unavailable")?;
    let _ = state.con.busy_timeout(Duration::ZERO);
    let begun = Transaction::new_unchecked(&state.con, TransactionBehavior::Immediate);
    let _ = state.con.busy_timeout(READ_BUSY_TIMEOUT);
    let tx = begun.map_err(|e| e.to_string())?;
    for (key_id, (requests, prompt, completion)) in pending {
        key_usage::add_usage(&tx, key_id, *requests, *prompt, *completion)?;
    }
    tx.commit().map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn the_variant_is_the_quantization_else_the_dtype_and_only_tag_characters() {
        let d = tempfile::tempdir().unwrap();
        let card: toml::Value = toml::from_str("[model]\nformat = \"safetensors\"").unwrap();
        std::fs::write(d.path().join("config.json"), r#"{"torch_dtype":"bfloat16"}"#).unwrap();
        assert_eq!(variant_of(d.path(), &card), "bfloat16");
        std::fs::write(d.path().join("config.json"), r#"{"quantization_config":{"quant_method":"ModelOpt","quant_algo":"NVFP4\u001b[2J x"}}"#).unwrap();
        assert_eq!(variant_of(d.path(), &card), "modelopt-nvfp42jx");
        std::fs::remove_file(d.path().join("config.json")).unwrap();
        let gguf: toml::Value = toml::from_str("[model]\nformat = \"gguf\"").unwrap();
        assert_eq!(variant_of(d.path(), &gguf), "gguf");
    }

    fn insert_key(con: &Connection, key_id: &str, token: &str) {
        con.execute(
            "INSERT INTO api_keys (key_id, name, token_hash, raw_prefix, rpm_limit) VALUES (?1, 'n', ?2, 'p', 5)",
            rusqlite::params![key_id, token_hash(token)],
        )
        .unwrap();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_burst_of_unknown_keys_shares_checks_and_still_sees_a_new_key() {
        let dir = tempfile::tempdir().unwrap();
        let con = db::open(dir.path()).unwrap();
        let cache = Arc::new(GatewayCache::open(dir.path()));
        let start = Instant::now();
        let misses: Vec<_> = (0..500)
            .map(|i| {
                let c = Arc::clone(&cache);
                tokio::spawn(async move { c.resolve_token(&format!("goethe_sk_unknown{i}")).await.is_none() })
            })
            .collect();
        insert_key(&con, "k1", "goethe_sk_new");
        assert_eq!(cache.resolve_token("goethe_sk_new").await.unwrap().key_id, "k1", "a key made during the burst works on its first request");
        for m in misses {
            assert!(m.await.unwrap());
        }
        assert!(start.elapsed() < Duration::from_secs(5), "misses wait for shared checks, not one each");
    }

    fn insert_instance(con: &Connection, id: &str, model: &str, port: i64, status: &str, key: Option<&str>) {
        con.execute(
            "INSERT INTO loaded_instances (instance_id, model_id, pid, pgid, internal_port, gpu_indices,
             allocated_vram_gb_per_gpu, mem_fraction_static, ctx_len, max_conc, status, engine_key)
             VALUES (?1, ?2, 1, 1, ?3, '0', 1.0, 0.5, 512, 2, ?4, ?5)",
            rusqlite::params![id, model, port, status, key],
        )
        .unwrap();
    }

    #[tokio::test]
    async fn a_held_workspace_key_resolves_with_its_limits_and_only_where_it_applies() {
        let dir = tempfile::tempdir().unwrap();
        let pk = goethe_proto::testkit::Passkey::new("k1");
        crate::client::remote::pin(
            dir.path(),
            pk.trust("u1", goethe_proto::Kind::Trust),
            "login",
        )
        .unwrap();
        let rec = |id: &str, secret: &str, cluster: Option<&str>, expires: Option<i64>| {
            crate::client::wskeys::tests::record(
                &pk,
                "w1",
                id,
                secret,
                cluster,
                &["org/m"],
                expires,
            )
        };
        let list = serde_json::json!([
            rec("ck-a", "goethe_ck_aaaaaaaaaaaaaaaa", None, Some(4_000_000_000)),
            rec("ck-b", "goethe_ck_bbbbbbbbbbbbbbbb", Some("c2"), None),
            rec("ck-old", "goethe_ck_oooooooooooooooo", None, Some(1)),
        ]);
        crate::client::wskeys::receive(dir.path(), "w1", &list).unwrap();
        crate::client::wskeys::set_cluster(dir.path(), Some("c1")).unwrap();
        let cache = GatewayCache::open(dir.path());
        let k = cache.resolve_token("goethe_ck_aaaaaaaaaaaaaaaa").await.expect("held and usable here");
        assert_eq!((k.key_id.as_str(), k.rpm_limit, k.model_scope.as_deref(), k.is_admin), ("ck-a", 60, Some("org/m"), false));
        assert!(!crate::security::key_expired(&k.expires_at) && crate::security::key_expired(&Some("2001-01-01T00:00:00Z".into())));
        assert!(cache.resolve_token("goethe_ck_bbbbbbbbbbbbbbbb").await.is_none(), "another cluster's key");
        assert!(cache.resolve_token("goethe_ck_oooooooooooooooo").await.is_none(), "an expired key");
        crate::client::wskeys::receive(dir.path(), "w1", &serde_json::json!([])).unwrap();
        assert!(!cache.exact().await.keys.contains_key(&token_hash("goethe_ck_aaaaaaaaaaaaaaaa")), "a revoked key stops at once");
    }

    #[tokio::test]
    async fn revocation_invalidates_the_cache() {
        let dir = tempfile::tempdir().unwrap();
        let other = db::open(dir.path()).unwrap();
        insert_key(&other, "k1", "goethe_sk_one");
        let cache = GatewayCache::open(dir.path());
        assert_eq!(cache.resolve_token("goethe_sk_one").await.unwrap().key_id, "k1");
        assert!(cache.resolve_token("goethe_sk_two").await.is_none());
        insert_key(&other, "k2", "goethe_sk_two");
        assert_eq!(cache.resolve_token("goethe_sk_two").await.unwrap().rpm_limit, 5, "a miss rechecks at once");
        other.execute("DELETE FROM api_keys WHERE key_id = 'k1'", []).unwrap();
        let deadline = Instant::now() + RECHECK * 8;
        while cache.resolve_token("goethe_sk_one").await.is_some() {
            assert!(Instant::now() < deadline, "revoked key must be refused after the background recheck");
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let two = cache.resolve_token("goethe_sk_two").await.unwrap();
        assert!(cache.exact().await.has_key(&two));
        other.execute("DELETE FROM api_keys WHERE key_id = 'k2'", []).unwrap();
        assert!(!cache.exact().await.has_key(&two), "an exact snapshot sees a revocation at once");
    }

    #[tokio::test]
    async fn routes_track_status_and_engine_keys() {
        let dir = tempfile::tempdir().unwrap();
        let other = db::open(dir.path()).unwrap();
        insert_instance(&other, "inst-a", "org/m", 30001, "RUNNING", Some("ek1"));
        insert_instance(&other, "inst-b", "org/m", 30002, "RUNNING", None);
        insert_instance(&other, "inst-c", "other", 30003, "STARTING", None);
        other
            .execute("INSERT INTO model_aliases (alias, model_id) VALUES ('chat', 'org/m')", [])
            .unwrap();
        let cache = GatewayCache::open(dir.path());
        let snap = cache.exact().await;
        assert_eq!(snap.resolve_model("chat"), "org/m");
        assert_eq!(snap.routes("org/m").len(), 2);
        assert_eq!(snap.routes("org/m")[0].engine_key.as_deref(), Some("ek1"));
        assert_eq!(snap.routes("org/m")[1].engine_key, None);
        assert!(snap.routes("other").is_empty(), "STARTING instances are not routable");
        assert_eq!(snap.serving_models(), vec!["org/m"]);
        assert!(snap.engine("org/m").is_none(), "no card: the engine checks its own parameters");
        std::fs::create_dir_all(dir.path().join("models/m")).unwrap();
        std::fs::write(dir.path().join("models/m/goethe_card.toml"), "runtime = \"llama.cpp\"\ntask = \"embed\"").unwrap();
        other
            .execute("INSERT INTO installed_models (model_id, local_path, architecture, static_vram_gb, kv_bytes_per_token, default_ctx,
                      default_max_conc, default_tp) VALUES ('org/m', 'models/m', 'dense', 1.0, 1, 512, 1, 1)", [])
            .unwrap();
        assert_eq!(cache.exact().await.engine("org/m").map(|e| e.id), Some("llama.cpp"));
        assert_eq!(cache.exact().await.task("org/m"), Some("embed"), "the card's task, for requests the model cannot answer");
        other
            .execute("UPDATE loaded_instances SET status = 'DRAINING' WHERE model_id = 'org/m'", [])
            .unwrap();
        let snap = cache.exact().await;
        assert!(snap.routes("org/m").iter().all(|r| r.draining));
        assert!(snap.serving_models().is_empty());
    }

    #[tokio::test]
    async fn a_missing_or_broken_card_never_fails_the_snapshot() {
        let dir = tempfile::tempdir().unwrap();
        let other = db::open(dir.path()).unwrap();
        let cache = GatewayCache::open(dir.path());
        std::fs::create_dir_all(dir.path().join("models/m")).unwrap();
        std::fs::write(dir.path().join("models/m/goethe_card.toml"), "runtime = \"llama.cpp\"").unwrap();
        insert_instance(&other, "inst-d", "org/abs", 30004, "RUNNING", None);
        insert_instance(&other, "inst-e", "org/gone", 30005, "RUNNING", None);
        insert_instance(&other, "inst-f", "org/bad", 30006, "RUNNING", None);
        std::fs::create_dir_all(dir.path().join("models/bad")).unwrap();
        std::fs::write(dir.path().join("models/bad/goethe_card.toml"), "runtime = [").unwrap();
        let abs = dir.path().join("models/m").to_string_lossy().into_owned();
        for (id, path) in [("org/abs", abs.as_str()), ("org/gone", "models/gone"), ("org/bad", "models/bad")] {
            other
                .execute("INSERT INTO installed_models (model_id, local_path, architecture, static_vram_gb, kv_bytes_per_token, default_ctx,
                          default_max_conc, default_tp) VALUES (?1, ?2, 'dense', 1.0, 1, 512, 1, 1)", [id, path])
                .unwrap();
        }
        let snap = cache.exact().await;
        assert_eq!(snap.engine("org/abs").map(|e| e.id), Some("llama.cpp"), "an absolute local_path");
        assert!(snap.engine("org/gone").is_none() && snap.engine("org/bad").is_none(), "a missing or broken card only drops the check");
        assert_eq!(snap.routes("org/gone").len(), 1, "the snapshot still loads");
    }

    #[tokio::test]
    async fn attached_models_route_to_their_engine_and_an_installed_id_wins() {
        let dir = tempfile::tempdir().unwrap();
        let other = db::open(dir.path()).unwrap();
        for id in ["ol/a", "ol/b"] {
            other.execute("INSERT INTO attached (model_id, name, url, upstream, routes) VALUES (?1, 'ol', 'http://127.0.0.1:11434', ?2, '/chat/completions')", [id, &id[3..]]).unwrap();
        }
        let cache = GatewayCache::open(dir.path());
        let snap = cache.exact().await;
        assert_eq!(snap.serving_models(), ["ol/a", "ol/b"]);
        let r = &snap.routes("ol/b")[0];
        assert_eq!((r.instance_id.as_str(), r.base.as_str(), r.model("ol/b")), ("ol", "http://127.0.0.1:11434", "b"));
        assert!(snap.created("ol/a") > 0 && snap.engine("ol/a").is_none(), "no card: parameters pass through");
        other.execute("INSERT INTO installed_models (model_id, local_path, architecture, static_vram_gb, kv_bytes_per_token, default_ctx, default_max_conc, default_tp) VALUES ('ol/a', 'models/a', 'dense', 1.0, 1, 512, 1, 1)", []).unwrap();
        assert!(cache.exact().await.routes("ol/a").is_empty(), "an installed model of the same id takes the name, as from an alias");
    }

    #[tokio::test]
    async fn model_ids_win_over_aliases_with_the_same_name() {
        let dir = tempfile::tempdir().unwrap();
        let other = db::open(dir.path()).unwrap();
        insert_instance(&other, "inst-a", "org/big", 30001, "RUNNING", None);
        insert_instance(&other, "inst-b", "org/small", 30002, "RUNNING", None);
        other
            .execute("INSERT INTO model_aliases (alias, model_id) VALUES ('org/small', 'org/big')", [])
            .unwrap();
        let snap = GatewayCache::open(dir.path()).exact().await;
        assert_eq!(snap.resolve_model("org/small"), "org/small");
        assert_eq!(snap.resolve_model("org/big"), "org/big");
    }

    #[tokio::test]
    async fn pattern_alias_resolves_by_longest_literal_prefix() {
        let dir = tempfile::tempdir().unwrap();
        let other = db::open(dir.path()).unwrap();
        insert_instance(&other, "inst-a", "org/general", 30003, "RUNNING", None);
        insert_instance(&other, "inst-b", "org/haiku", 30004, "RUNNING", None);
        other
            .execute(
                "INSERT INTO model_aliases (alias, model_id) VALUES ('claude-*', 'org/general'), ('claude-haiku-*', 'org/haiku')",
                [],
            )
            .unwrap();
        let snap = GatewayCache::open(dir.path()).exact().await;
        assert_eq!(snap.resolve_model("claude-haiku-4.5"), "org/haiku");
        assert_eq!(snap.resolve_model("claude-opus-4.5"), "org/general");
        assert_eq!(snap.resolve_model("gpt-4"), "gpt-4");
    }

    #[tokio::test]
    async fn alias_pairs_includes_exact_and_pattern_entries() {
        let dir = tempfile::tempdir().unwrap();
        let other = db::open(dir.path()).unwrap();
        insert_instance(&other, "inst-a", "org/haiku", 30005, "RUNNING", None);
        other
            .execute(
                "INSERT INTO model_aliases (alias, model_id) VALUES ('fast', 'org/haiku'), ('claude-haiku-*', 'org/haiku')",
                [],
            )
            .unwrap();
        let snap = GatewayCache::open(dir.path()).exact().await;
        let mut pairs = snap.alias_pairs();
        pairs.sort_unstable();
        assert_eq!(pairs, vec![("claude-haiku-*", "org/haiku"), ("fast", "org/haiku")]);
    }

    #[tokio::test]
    async fn usage_writes_are_batched_and_do_not_invalidate() {
        let dir = tempfile::tempdir().unwrap();
        let cache = GatewayCache::open(dir.path());
        let before = cache.exact().await;
        for _ in 0..5 {
            cache.record_usage("k9", 2, 3);
        }
        let other = db::open(dir.path()).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let (req, pt, ct, ..) = key_usage::totals_for_key(&other, "k9").unwrap();
            if req == 5 {
                assert_eq!((pt, ct), (10, 15));
                break;
            }
            assert!(Instant::now() < deadline, "usage never flushed");
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(Arc::ptr_eq(&before, &cache.exact().await), "own usage writes must not force a reload");
    }
}

#[cfg(test)]
mod harness_scope_tests {
    use super::*;
    use crate::security;
    use tempfile::TempDir;

    #[test]
    fn scoped_key_alias_attached_model_and_revocation() {
        let dir = TempDir::new().unwrap();
        let home = dir.path();
        let con = db::open(home).unwrap();
        con.execute(
            "INSERT INTO loaded_instances (instance_id, model_id, pid, pgid, internal_port, gpu_indices, allocated_vram_gb_per_gpu, mem_fraction_static, ctx_len, max_conc, status) VALUES ('i1', 'org/approved', 1001, 1001, 8001, '0', 8.0, 0.8, 32768, 4, 'RUNNING')",
            [],
        ).unwrap();
        con.execute(
            "INSERT INTO loaded_instances (instance_id, model_id, pid, pgid, internal_port, gpu_indices, allocated_vram_gb_per_gpu, mem_fraction_static, ctx_len, max_conc, status) VALUES ('i2', 'org/unapproved', 1002, 1002, 8002, '0', 8.0, 0.8, 32768, 4, 'RUNNING')",
            [],
        ).unwrap();
        con.execute(
            "INSERT INTO loaded_instances (instance_id, model_id, pid, pgid, internal_port, gpu_indices, allocated_vram_gb_per_gpu, mem_fraction_static, ctx_len, max_conc, status) VALUES ('i3', 'attached/secret', 1003, 1003, 8003, '0', 8.0, 0.8, 32768, 4, 'RUNNING')",
            [],
        ).unwrap();
        con.execute(
            "INSERT INTO model_aliases (alias, model_id) VALUES ('ok-alias', 'org/approved')",
            [],
        )
        .unwrap();
        con.execute(
            "INSERT INTO model_aliases (alias, model_id) VALUES ('bad-local', 'org/unapproved')",
            [],
        )
        .unwrap();
        con.execute("INSERT INTO model_aliases (alias, model_id) VALUES ('bad-attached', 'attached/secret')", []).unwrap();
        drop(con);

        let (key_id, token) = security::create_key(
            home,
            "harness-test",
            None,
            None,
            Some("org/approved"),
            false,
        )
        .unwrap();
        let snap = super::load(home);
        let rk = snap
            .keys
            .get(&token_hash(&token))
            .expect("key should resolve")
            .clone();
        assert!(snap.has_key(&rk));

        let serving: Vec<&str> = snap
            .serving_models()
            .into_iter()
            .filter(|id| security::model_allowed(&rk.model_scope, id))
            .collect();
        assert_eq!(serving, vec!["org/approved"]);

        assert!(security::model_allowed(
            &rk.model_scope,
            snap.resolve_model("ok-alias")
        ));
        assert!(!security::model_allowed(
            &rk.model_scope,
            snap.resolve_model("bad-local")
        ));
        assert!(!security::model_allowed(
            &rk.model_scope,
            snap.resolve_model("bad-attached")
        ));

        security::revoke_key(home, &key_id).unwrap();
        let snap_after = super::load(home);
        assert!(!snap_after.keys.contains_key(&token_hash(&token)));
        assert!(!snap_after.has_key(&rk));
    }
}
