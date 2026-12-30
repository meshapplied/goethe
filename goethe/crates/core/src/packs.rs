// Kernel-pack pull, for every machine (a logged-in node sends its token so the console counts its downloads); goethe does the network, goethe-engine decides trust (signature, rollback, identity, arch).

use crate::engines::{goethe_engine::{PACK_FILE, PACK_VERIFY}, resolve_python};
use crate::messages::{NOTHING_DOWNLOADED, ONLY_PACK};
use serde_json::Value;
use std::cell::RefCell;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

pub trait Broker {
    fn index(&self) -> Result<Vec<u8>, String>;
    fn index_sig(&self) -> Result<Vec<u8>, String>;
    fn range(&self, file: &str, off: u64, len: u64) -> Result<Vec<u8>, String>;
}

pub struct HttpBroker {
    store: String,
    token: Option<String>,
    link: RefCell<Option<(String, String, Instant)>>,
}

pub struct Source {
    pub platform_url: String,
    pub(crate) token: Option<String>,
}

impl Source {
    pub fn of(home: &Path) -> Result<Source, String> {
        // Where packs come from: the platform this machine is linked to, with its node token, else the configured platform without one.
        match crate::client::link::load_credentials(home) {
            Ok(Some(c)) => Ok(Source { platform_url: c.platform_url, token: Some(c.token.expose().to_string()) }),
            _ => Ok(Source { platform_url: crate::client::link::platform_url()?, token: None }),
        }
    }

    pub fn broker(&self) -> HttpBroker {
        HttpBroker::new(&self.platform_url, self.token.clone())
    }
}

const LINK_REUSE: Duration = Duration::from_secs(240);
const MAX_HEADER: u64 = 64 << 20;
const MAX_MANIFEST: u64 = 16 << 20;
const MAX_INDEX: u64 = 64 << 20;
const MERGE_GAP: u64 = 1 << 20;

impl HttpBroker {
    pub fn new(store: &str, token: Option<String>) -> HttpBroker {
        HttpBroker { store: store.trim_end_matches('/').to_string(), token, link: RefCell::new(None) }
    }

    fn agent() -> ureq::Agent {
        crate::net::agent_builder().redirects(0).timeout_read(Duration::from_secs(120)).build()
    }

    fn platform(&self, path: &str) -> Result<ureq::Response, String> {
        // One request to the platform, with the node's token when there is one; a redirect comes back to the caller, which follows it without the token.
        let mut req = Self::agent().get(&format!("{}{path}", self.store));
        if let Some(token) = &self.token {
            req = req.set("Authorization", &format!("Bearer {token}"));
        }
        match req.call() {
            Ok(r) => Ok(r),
            Err(ureq::Error::Status(403, _)) => Err("the console refused the kernel pack".into()),
            Err(ureq::Error::Status(404, _)) => Err(format!("{path}: not in the pack store")),
            Err(ureq::Error::Status(429, _)) => Err("the console is rate limiting pack downloads; try again in a minute".into()),
            Err(ureq::Error::Status(c, _)) => Err(format!("{path}: HTTP {c}")),
            Err(e) => Err(format!("{path}: {e}")),
        }
    }

    fn location(r: &ureq::Response, path: &str) -> Result<String, String> {
        let to = r.header("Location").ok_or(format!("{path}: redirect without Location"))?;
        if !to.starts_with("https://") && !to.starts_with("http://") {
            return Err(format!("{path}: redirect to a relative URL"));
        }
        Ok(to.to_string())
    }

    fn bytes(&self, path: &str) -> Result<Vec<u8>, String> {
        let r = self.platform(path)?;
        if (300..400).contains(&r.status()) {
            let to = Self::location(&r, path)?;
            return Self::agent().get(&to).call().map_err(|e| format!("{path}: {e}")).and_then(|r| read_all(r.into_reader()));
        }
        read_all(r.into_reader())
    }

    fn link(&self, file: &str, fresh: bool) -> Result<String, String> {
        // The short-lived download link of a pack, reused for a few minutes so a partial download asks the platform once.
        if let Some((f, url, at)) = self.link.borrow().as_ref() {
            if !fresh && f == file && at.elapsed() < LINK_REUSE {
                return Ok(url.clone());
            }
        }
        let path = format!("/packs/v2/pack/{file}");
        let r = self.platform(&path)?;
        if !(300..400).contains(&r.status()) {
            return Err(format!("{path}: expected a download link, got HTTP {}", r.status()));
        }
        let url = Self::location(&r, &path)?;
        self.link.replace(Some((file.to_string(), url.clone(), Instant::now())));
        Ok(url)
    }
}

impl Broker for HttpBroker {
    fn index(&self) -> Result<Vec<u8>, String> {
        self.bytes("/packs/v2/index.json")
    }
    fn index_sig(&self) -> Result<Vec<u8>, String> {
        self.bytes("/packs/v2/index.sig")
    }
    fn range(&self, file: &str, off: u64, len: u64) -> Result<Vec<u8>, String> {
        if len == 0 {
            return Ok(Vec::new());
        }
        retry(&RETRY_DELAYS, &|d| std::thread::sleep(d), &mut |line| eprintln!("{line}"), || self.range_once(file, off, len))
    }
}

const RETRY_DELAYS: [Duration; 2] = [Duration::from_secs(2), Duration::from_secs(6)];

pub(crate) enum Attempt {
    Again(String),
    Final(String),
}

pub(crate) fn retry<T>(delays: &[Duration], sleep: &dyn Fn(Duration), say: &mut dyn FnMut(String), mut f: impl FnMut() -> Result<T, Attempt>) -> Result<T, String> {
    // Up to delays.len() + 1 tries: a transient failure (network, timeout, 5xx) waits and tries again with one line each, a final one stops.
    for (i, delay) in delays.iter().enumerate() {
        match f() {
            Ok(v) => return Ok(v),
            Err(Attempt::Final(e)) => return Err(e),
            Err(Attempt::Again(e)) => {
                say(format!("note: {e}; trying again in {} s ({} of {})", delay.as_secs(), i + 2, delays.len() + 1));
                sleep(*delay);
            }
        }
    }
    f().map_err(|a| match a {
        Attempt::Again(e) | Attempt::Final(e) => e,
    })
}

impl HttpBroker {
    fn range_once(&self, file: &str, off: u64, len: u64) -> Result<Vec<u8>, Attempt> {
        // One try of a byte range: a stale download link is renewed once; network trouble and 429 or 5xx are worth another try, other answers are not.
        let mut fresh = false;
        loop {
            let url = self.link(file, fresh).map_err(Attempt::Final)?;
            let req = Self::agent().get(&url).set("Range", &format!("bytes={off}-{}", off + len - 1));
            let again = |e: String| Attempt::Again(format!("pack download: {e}"));
            match req.call() {
                Ok(r) if r.status() == 206 => return read_exact(r.into_reader(), len).map_err(Attempt::Again),
                Ok(r) => {
                    let mut rd = r.into_reader();
                    std::io::copy(&mut (&mut rd).take(off), &mut std::io::sink()).map_err(|e| again(e.to_string()))?;
                    return read_exact(rd, len).map_err(Attempt::Again);
                }
                Err(ureq::Error::Status(403, _)) if !fresh => fresh = true,
                Err(ureq::Error::Status(c, _)) if c == 429 || c >= 500 => return Err(again(format!("HTTP {c}"))),
                Err(ureq::Error::Status(c, _)) => return Err(Attempt::Final(format!("pack download: HTTP {c}"))),
                Err(e) => return Err(again(e.to_string())),
            }
        }
    }
}

fn read_all(r: impl Read) -> Result<Vec<u8>, String> {
    read_capped(r, MAX_INDEX)
}

fn read_capped(r: impl Read, max: u64) -> Result<Vec<u8>, String> {
    // A platform response (index, signature) read whole, refused past `max` bytes.
    let mut v = Vec::new();
    r.take(max + 1).read_to_end(&mut v).map_err(|e| e.to_string())?;
    if v.len() as u64 > max {
        return Err(format!("the console's response is longer than {max} bytes; refused"));
    }
    Ok(v)
}

fn read_exact(r: impl Read, len: u64) -> Result<Vec<u8>, String> {
    let mut v = Vec::with_capacity(len.min(1 << 26) as usize);
    crate::progress::Counted(r).take(len).read_to_end(&mut v).map_err(|e| format!("pack download: {e}"))?;
    if v.len() as u64 != len {
        return Err(format!("pack download: {} of {len} bytes", v.len()));
    }
    Ok(v)
}

pub type Runner<'a> = &'a dyn Fn(&[String]) -> Result<(i32, String), String>;

pub fn turn_reasons(dir: &Path, run: Runner) -> bool {
    // Whether goethe-engine reads this model's turn with a reasoning part (goethe-engine turn): its turn table is the one place a family's markers live.
    run(&["turn".to_string(), dir.display().to_string()]).ok().filter(|(c, _)| *c == 0).and_then(|(_, o)| serde_json::from_str::<Value>(&o).ok()).is_some_and(|v| v["reasoning"] == true)
}

#[cfg(test)]
pub(crate) fn wait_until_runnable(script: &Path) {
    // A process another test forks while this script is still open for writing holds it busy (ETXTBSY) until it execs; wait that out.
    for _ in 0..100 {
        match Command::new(script).output() {
            Err(e) if e.raw_os_error() == Some(libc::ETXTBSY) => std::thread::sleep(std::time::Duration::from_millis(20)),
            _ => return,
        }
    }
}

pub(crate) fn answered(args: &[String], code: i32) -> bool {
    // Exit 3 is an answer only from pack match (no pack has these weights) and pack runs (this GPU runs none); from a verify it is a failure.
    let answers_no = args.first().is_some_and(|a| a == "pack") && args.get(1).is_some_and(|a| a == "match" || a == "runs");
    code == 0 || (code == 3 && answers_no)
}

pub fn python_runner(home: &Path) -> impl Fn(&[String]) -> Result<(i32, String), String> {
    // Each call is bounded: the engine reads only signatures, manifests and pack blobs (published packs are under 1 GB, never weights), so minutes mean a hung engine or driver.
    runner_within(home, ENGINE_CALL_LIMIT)
}

fn runner_within(home: &Path, limit: Duration) -> impl Fn(&[String]) -> Result<(i32, String), String> {
    // The interpreter is looked up on every call: a runner made before the engine layer is installed uses the py-env python once it exists.
    let home = home.to_path_buf();
    move |args| {
        let py = resolve_python(&home);
        let name = args.iter().take(2).cloned().collect::<Vec<_>>().join(" ");
        let out = match crate::sys::output_within(Command::new(&py).args(["-m", "goethe_engine"]).args(args), limit) {
            Ok(out) => out,
            Err(e) if e.kind() == std::io::ErrorKind::TimedOut => {
                return Err(crate::errcode::coded(crate::errcode::Code::EngineTimeout, format!("goethe-engine {name} {e}; run goethe doctor --deep, then try again")));
            }
            Err(e) => return Err(format!("{}: {e}", py.display())),
        };
        let err = String::from_utf8_lossy(&out.stderr);
        let code = out.status.code().unwrap_or(-1);
        if !answered(args, code) {
            return Err(format!("goethe-engine {name}: exit {code}: {}", err.trim()));
        }
        Ok((code, String::from_utf8_lossy(&out.stdout).into_owned()))
    }
}

const INDEX_VERSION: u64 = 3;
const ENGINE_ABI_MAJOR: u64 = 3;
const ENGINE_RUNTIMES: &[(&str, u64)] = &[("gc-c", 1)];
const CATALOG_MISS_SECS: u64 = 300;
const ENGINE_CALL_LIMIT: Duration = Duration::from_secs(300);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Offer {
    pub arch: String,
    pub hf_repo: String,
    pub revision: String,
    pub format: String,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Overlay {
    pub file: String,
    pub base: String,
    pub size: u64,
    pub sha256: String,
    pub sig: Value,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Entry {
    pub offer: Offer,
    pub file: String,
    pub manifest_sha256: String,
    pub size: u64,
    pub sig: Value,
    pub aux: Value,
    pub drafter: Value,
    pub min_engine: (u64, u64, u64),
    pub(crate) overlays: Vec<Overlay>,
    pub untested: bool,
    pub max_ctx: Option<u64>,
    pub lanes: Option<u64>,
}


pub fn catalog(home: &Path) -> Option<Vec<u8>> {
    // The platform's public pack index (unverified bytes), revalidated with its ETag and cached under packs/catalog. Only decides what to offer: everything installed is verified by goethe-engine against the signed index again. None when the platform is unreachable and nothing is cached; a failure is remembered for a few minutes.
    if cfg!(target_os = "macos") {
        return None;
    }
    let dir = home.join("packs").join("catalog");
    let (body, etag, miss) = (dir.join("index.json"), dir.join("etag"), dir.join("miss"));
    let cached = || std::fs::read(&body).ok();
    let recent_miss = std::fs::metadata(&miss)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.elapsed().ok())
        .is_some_and(|age| age.as_secs() < CATALOG_MISS_SECS);
    if recent_miss || crate::hf::offline_mode() {
        return cached();
    }
    let base = Source::of(home).ok()?.platform_url;
    let mut req = crate::net::agent().get(&format!("{}/packs/v2/index.json", base.trim_end_matches('/'))).timeout(std::time::Duration::from_secs(10));
    if let (Some(tag), true) = (std::fs::read_to_string(&etag).ok(), body.is_file()) {
        req = req.set("If-None-Match", tag.trim());
    }
    let _ = std::fs::create_dir_all(&dir);
    match req.call() {
        Ok(r) if r.status() == 304 => {
            let _ = std::fs::remove_file(&miss);
            cached()
        }
        Ok(r) => {
            let tag = r.header("ETag").map(String::from);
            let bytes = read_all(r.into_reader()).ok()?;
            let _ = std::fs::write(&body, &bytes);
            match tag {
                Some(t) => std::fs::write(&etag, t).ok(),
                None => std::fs::remove_file(&etag).ok(),
            };
            let _ = std::fs::remove_file(&miss);
            Some(bytes)
        }
        Err(_) => {
            let _ = std::fs::write(&miss, b"");
            cached()
        }
    }
}

pub fn may_match(index: &[u8], archs: &[String], gguf_arch: Option<&str>, config_archs: &[String], pack_archs: &dyn Fn(&str, &str) -> Vec<String>) -> bool {
    // Whether any pack on these GPUs could have the structure of these weights, before goethe-engine is installed to check exactly: a GGUF pack whose metadata keys are of the weights' architecture, or a safetensors pack whose config names one of theirs.
    let Ok(ix) = serde_json::from_slice::<Value>(index) else { return false };
    ix["entries"].as_array().into_iter().flatten().filter(|e| e["arch"].as_str().is_some_and(|a| archs.iter().any(|x| x == a))).any(|e| {
        let m = &e["model"];
        match m["format"].as_str() {
            Some("gguf") => gguf_arch.is_some_and(|arch| {
                let prefix = format!("{arch}.");
                m["structure"].as_array().into_iter().flatten().flat_map(|s| s["keys"].as_array().into_iter().flatten()).any(|k| k.as_str().is_some_and(|k| k.starts_with(&prefix)))
            }),
            _ => {
                !config_archs.is_empty() && {
                    let theirs = pack_archs(m["hf_repo"].as_str().unwrap_or_default(), m["revision"].as_str().unwrap_or("main"));
                    theirs.iter().any(|a| config_archs.contains(a))
                }
            }
        }
    })
}

pub fn offers(index: &[u8], model_id: &str, archs: &[String]) -> Vec<Offer> {
    offers_for(index, model_id, archs, crate::pyenv::ENGINE_VERSION)
}

pub fn offers_for(index: &[u8], model_id: &str, archs: &[String], engine: &str) -> Vec<Offer> {
    // Packs of `index` for `model_id` on one of `archs` that `engine` can run.
    dedup(
        entries(index, archs, |repo| repo.eq_ignore_ascii_case(model_id))
            .into_iter()
            .filter(|e| runnable_at(e, engine))
            .map(|e| e.offer)
            .collect(),
    )
}

pub fn sized(index: &[u8], model_id: &str, archs: &[String]) -> Option<Entry> {
    // The pack of this model goethe installs on these archs when its signed entry gives goethe-engine's pack plan numbers (context cap, lanes); None: no such pack, or an index that predates them.
    best(index, model_id, archs, crate::pyenv::ENGINE_VERSION).filter(|e| e.max_ctx.is_some() || e.lanes.is_some())
}

pub(crate) fn best(index: &[u8], model_id: &str, archs: &[String], engine: &str) -> Option<Entry> {
    // The pack of model_id for `engine`: on the first of `archs` with an entry it runs, the runnable entry needing the newest engine (index order on ties), so a newer build is staged for newer engines only. O(entries x archs).
    let es: Vec<Entry> = entries(index, archs, |r| r.eq_ignore_ascii_case(model_id)).into_iter().filter(|e| runnable_at(e, engine)).collect();
    let arch = es.first()?.offer.arch.clone();
    es.into_iter().filter(|e| e.offer.arch == arch).min_by_key(|e| std::cmp::Reverse(e.min_engine))
}

pub fn offers_any(index: &[u8], archs: &[String]) -> Vec<Offer> {
    // Every pack of `index` on one of `archs` that the pinned engine can run, whatever the model.
    dedup(entries(index, archs, |_| true).into_iter().filter(runnable).map(|e| e.offer).collect())
}

fn dedup(v: Vec<Offer>) -> Vec<Offer> {
    let mut out: Vec<Offer> = Vec::new();
    for o in v {
        if !out.contains(&o) {
            out.push(o);
        }
    }
    out
}

pub fn pack_engine_version(home: &Path) -> String {
    // Installed wheel when present (fail-closed against pin/installed skew); else the pin this binary will install.
    crate::pyenv::engine_installed(home).unwrap_or_else(|| crate::pyenv::ENGINE_VERSION.to_string())
}

fn runnable(e: &Entry) -> bool {
    runnable_at(e, crate::pyenv::ENGINE_VERSION)
}

pub fn runnable_at(e: &Entry, engine: &str) -> bool {
    // `engine` is the goethe-engine that can actually load the pack (installed, or the pin when none is).
    Some(e.min_engine) <= version(engine)
}

pub fn engine_too_old_at(index: &[u8], model_id: &str, archs: &[String], engine: &str) -> Option<String> {
    // A note when the index has packs for `model_id` on `archs` but each needs a newer goethe-engine than `engine`.
    let es = entries(index, archs, |r| r.eq_ignore_ascii_case(model_id));
    if es.iter().any(|e| runnable_at(e, engine)) {
        return None;
    }
    let (a, b, c) = es.iter().map(|e| e.min_engine).min()?;
    let hint = if engine == crate::pyenv::ENGINE_VERSION {
        "run goethe update"
    } else {
        "run goethe update engine"
    };
    Some(format!("engine_too_old: {model_id} needs goethe-engine >= {a}.{b}.{c}, installed {engine}: {hint}"))
}

pub fn pack_archs(index: &[u8], model_id: &str) -> Vec<String> {
    // The archs the index has a pack of `model_id` for, whatever GPUs this machine has.
    let ix: Value = serde_json::from_slice(index).unwrap_or_default();
    let all: Vec<String> = ix["entries"].as_array().into_iter().flatten().filter_map(|e| e["arch"].as_str().map(String::from)).collect();
    let mut out: Vec<String> = entries(index, &all, |r| r.eq_ignore_ascii_case(model_id)).into_iter().map(|e| e.offer.arch).collect();
    out.sort();
    out.dedup();
    out
}

pub fn built_for(index: &[u8], model_id: &str) -> String {
    // The GPU architectures (with their families) the index has a pack of `model_id` for.
    pack_archs(index, model_id).iter().map(|a| crate::gpu_arch::SUPPORTED.iter().find(|x| &x.tag() == a).map_or(a.clone(), |x| format!("{a}, {}", x.family))).collect::<Vec<_>>().join("; ")
}

pub fn unsupported_here(index: &[u8], model_id: &str, archs: &[String], local: &str) -> Option<String> {
    // One line when the index has packs of `model_id` but none for this machine's GPUs: which GPUs the packs are built for, and that this one is not among them.
    let theirs = pack_archs(index, model_id);
    if theirs.is_empty() || theirs.iter().any(|a| archs.contains(a)) {
        return None;
    }
    let built = built_for(index, model_id);
    let here = if local.is_empty() { archs.join(", ") } else { format!("{local} ({})", archs.join(", ")) };
    Some(format!("It {ONLY_PACK}, built for {built}; this machine has {here}, so it is not supported here and {NOTHING_DOWNLOADED}"))
}

pub fn entries(index: &[u8], archs: &[String], model: impl Fn(&str) -> bool) -> Vec<Entry> {
    // Index entries on one of `archs` (in that order) for a model `model` accepts, in a format, ABI and runtime this goethe runs, whatever min_engine they need (`runnable` filters).
    let Ok(ix) = serde_json::from_slice::<Value>(index) else { return Vec::new() };
    if ix["schema"] != "gc-pack-index" || ix["version"] != INDEX_VERSION {
        return Vec::new();
    }
    let mut out = Vec::new();
    for arch in archs {
        for e in ix["entries"].as_array().into_iter().flatten() {
            let m = &e["model"];
            let runs = ENGINE_RUNTIMES.iter().any(|(k, v)| e["runtime"]["kind"] == *k && e["runtime"]["version"] == *v);
            let file = e["file"].as_str().unwrap_or_default();
            let manifest = e["manifest_sha256"].as_str().unwrap_or_default();
            let Some(min_engine) = e["min_engine"].as_str().and_then(version) else { continue };
            let fits = e["arch"].as_str() == Some(arch.as_str())
                && e["abi_major"].as_u64() == Some(ENGINE_ABI_MAJOR)
                && runs
                && m["hf_repo"].as_str().is_some_and(&model)
                && pack_file_name(file)
                && is_sha256(manifest)
                && e["size"].as_u64().is_some();
            if !fits {
                continue;
            }
            out.push(Entry {
                offer: Offer {
                    arch: arch.clone(),
                    hf_repo: m["hf_repo"].as_str().unwrap_or_default().to_string(),
                    revision: m["revision"].as_str().filter(|r| !r.is_empty()).unwrap_or("main").to_string(),
                    format: m["format"].as_str().unwrap_or_default().to_string(),
                },
                file: file.to_string(),
                manifest_sha256: manifest.to_string(),
                size: e["size"].as_u64().unwrap_or(0),
                sig: e["sig"].clone(),
                aux: e["aux"].clone(),
                drafter: drafter_of(e),
                min_engine,
                overlays: overlays_of(e),
                untested: e["tier"] == "untested",
                max_ctx: e["max_ctx"].as_u64().filter(|n| *n > 0),
                lanes: e["lanes"].as_u64().filter(|n| *n > 0),
            });
        }
    }
    out
}

fn drafter_of(e: &Value) -> Value {
    // The entry's drafter: its `drafter` object, else the first drafter under `model.with` (in the same names), else Null.
    if e["drafter"].is_object() {
        return e["drafter"].clone();
    }
    let with = e["model"]["with"].as_array().into_iter().flatten().find(|w| w["role"] == "drafter");
    with.map_or(Value::Null, |w| serde_json::json!({"name": w["variant"], "repo": w["hf_repo"], "revision": w["revision"], "files": w["files"]}))
}

fn overlays_of(e: &Value) -> Vec<Overlay> {
    // The overlays an index entry lists: a small signed file per base manifest, with its size and sha256; a malformed one is left out.
    e["overlays"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|o| {
            let (file, base, sha256) = (o["file"].as_str()?, o["base"].as_str()?, o["sha256"].as_str()?);
            (safe_name(file) && is_sha256(base) && is_sha256(sha256) && o["size"].as_u64().is_some_and(|n| n > 0 && n < (64 << 20))).then_some(())?;
            Some(Overlay { file: file.to_string(), base: base.to_string(), size: o["size"].as_u64()?, sha256: sha256.to_string(), sig: o["sig"].clone() })
        })
        .collect()
}

pub(crate) fn version(s: &str) -> Option<(u64, u64, u64)> {
    let mut it = s.split('.').map(|x| x.parse::<u64>().ok());
    let v = (it.next()??, it.next()??, it.next()??);
    it.next().is_none().then_some(v)
}

fn is_sha256(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
}

fn pack_file_name(f: &str) -> bool {
    // The pack's asset name (goethe-engine's slug): it becomes a URL path segment, never a local path.
    f.len() <= 134
        && f.ends_with(".gcpack")
        && f.len() > ".gcpack".len()
        && f.as_bytes()[0].is_ascii_alphanumeric()
        && f.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

pub fn aux(e: &Entry) -> Option<(String, Option<String>, Vec<String>)> {
    // The model's own config and tokenizer files the signed entry names (repo, revision, files): a GGUF repo ships none.
    let repo = e.aux["repo"].as_str().filter(|r| crate::paths::validate_model_id(r).is_ok())?;
    let files: Vec<String> = e.aux["files"].as_array()?.iter().filter_map(|f| f.as_str()).filter(|f| safe_name(f)).map(String::from).collect();
    (!files.is_empty()).then(|| (repo.to_string(), e.aux["revision"].as_str().map(String::from), files))
}

pub(crate) struct Drafter {
    pub name: String,
    pub repo: String,
    pub revision: Option<String>,
    pub files: Vec<(String, u64, String)>,
}

pub(crate) fn drafter(e: &Entry) -> Option<Drafter> {
    // The speculative-decoding drafter the signed entry names: aux's rules, plus each file's bytes and sha256; any bad field drops it whole.
    let d = &e.drafter;
    let repo = d["repo"].as_str().filter(|r| crate::paths::validate_model_id(r).is_ok())?.to_string();
    let files = d["files"].as_array()?.iter().map(|f| Some((f["name"].as_str().filter(|n| safe_name(n))?.to_string(), f["bytes"].as_u64()?, f["sha256"].as_str().filter(|h| is_sha256(h))?.to_string())));
    let files: Vec<(String, u64, String)> = files.collect::<Option<_>>().filter(|f: &Vec<_>| !f.is_empty())?;
    Some(Drafter { name: d["name"].as_str().unwrap_or("drafter").to_string(), repo, revision: d["revision"].as_str().filter(|r| !r.is_empty()).map(String::from), files })
}

fn safe_name(f: &str) -> bool {
    // A plain file name in the repo root: the download and the model dir never see a path from a pack.
    !f.is_empty() && !f.contains(['/', '\\']) && f != "." && f != ".." && !f.starts_with('.')
}

pub fn local_archs(home: &Path) -> Vec<String> {
    // The distinct pack architectures (sm_XX tags) of this machine's usable GPUs, most GPUs first.
    let Ok(hw) = crate::hw::profile(home) else { return Vec::new() };
    let denied = crate::db::open(home).ok().and_then(|c| crate::gpu_policy::denied_set(&c).ok()).unwrap_or_default();
    let mut count: Vec<(String, usize)> = Vec::new();
    for g in hw.gpus.into_iter().filter(|g| !denied.contains(&g.index)) {
        if let Some(a) = crate::gpu_arch::lookup(&g.compute_capability) {
            match count.iter_mut().find(|(t, _)| *t == a.tag()) {
                Some(c) => c.1 += 1,
                None => count.push((a.tag(), 1)),
            }
        }
    }
    count.sort_by_key(|c| std::cmp::Reverse(c.1));
    count.into_iter().map(|(t, _)| t).collect()
}

pub fn arch_ccs(arch: &str) -> Vec<String> {
    // The compute capabilities whose pack architecture is `arch`: the card's supported_sm, so placement keeps the model on GPUs the pack was built for.
    crate::gpu_arch::supported_list().into_iter().filter(|cc| crate::gpu_arch::lookup(cc).is_some_and(|a| a.tag() == arch)).collect()
}

pub fn model_gb(home: &Path, o: &Offer) -> Option<f64> {
    // Download size of a pack's model when its repo has one model file (projector files aside), cached per repo revision.
    let path = home.join("packs").join("catalog").join("sizes.json");
    let key = format!("{}@{}", o.hf_repo, o.revision);
    let mut cache: serde_json::Map<String, Value> = std::fs::read(&path).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
    if let Some(v) = cache.get(&key) {
        return v.as_f64();
    }
    if crate::hf::offline_mode() {
        return None;
    }
    let pre = crate::hf::preflight_model(&o.hf_repo, Some(&o.revision)).ok()?;
    let ext = if o.format == "gguf" { ".gguf" } else { ".safetensors" };
    let models: Vec<u64> = pre.siblings.iter().filter(|s| s.rfilename.ends_with(ext) && !s.rfilename.contains("mmproj")).map(|s| s.size).collect();
    let gb = match (o.format.as_str(), models.as_slice()) {
        ("gguf", [one]) => Some(*one as f64 / crate::model_facts::GIB),
        ("safetensors", all) if !all.is_empty() => Some(all.iter().sum::<u64>() as f64 / crate::model_facts::GIB),
        _ => None,
    };
    cache.insert(key, gb.map_or(Value::Null, Value::from));
    let _ = std::fs::write(&path, Value::Object(cache).to_string());
    gb
}

pub(crate) struct SerialUpdate {
    _lock: crate::pyenv::Lock,
    path: PathBuf,
    last: u64,
    serial: u64,
}

impl SerialUpdate {
    pub(crate) fn store(&self) -> Result<(), String> {
        // The accepted index is recorded atomically and an unchanged serial needs no write.
        if self.serial == self.last {
            return Ok(());
        }
        let dir = self.path.parent().expect("the pack serial has a parent directory");
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        crate::paths::write_private(&self.path, format!("{}\n", self.serial).as_bytes())
            .map_err(|e| format!("{}: {e}", self.path.display()))
    }
}

fn index_lock(home: &Path) -> Result<crate::pyenv::Lock, String> {
    // The verified index files and the serial are protected by one lock.
    crate::pyenv::lock_file(&home.join("run/pack-index.lock"), "Another goethe is installing or updating a kernel pack; waiting for it to finish")
}

pub(crate) fn serial_update(home: &Path, serial: u64) -> Result<SerialUpdate, String> {
    // The serial is rechecked under the same process lock used through pack publication.
    let lock = index_lock(home)?;
    let last = last_serial(home)?;
    if serial < last {
        return Err(format!("kernel pack index serial {serial} is older than the one installed ({last}); retry with the current index"));
    }
    Ok(SerialUpdate { _lock: lock, path: serial_path(home), last, serial })
}

fn serial_path(home: &Path) -> PathBuf {
    home.join("packs").join("serial")
}

pub(crate) fn last_serial(home: &Path) -> Result<u64, String> {
    // A missing file starts at zero and a damaged or unreadable serial is reported.
    let path = serial_path(home);
    match std::fs::read_to_string(&path) {
        Ok(s) => s.trim().parse().map_err(|e| format!("{}: invalid kernel pack index serial: {e}", path.display())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(0),
        Err(e) => Err(format!("{}: {e}", path.display())),
    }
}

pub(crate) fn accepted_serial(code: i32, serial: Option<u64>, last: u64) -> Result<u64, String> {
    // The serial of an index goethe-engine verified (exit 0) against the pinned keys and `last`, the last one installed; refused without one or below `last`, so a rolled-back index is never taken even from an engine that let it pass. Kani proves it (the trust proofs module).
    match (code, serial) {
        (0, Some(serial)) if serial >= last => Ok(serial),
        (0, Some(_)) => Err("its serial is older than the one installed".to_string()),
        _ => Err("the engine gave no serial".to_string()),
    }
}

fn s(p: &Path) -> String {
    p.to_string_lossy().into_owned()
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Variant {
    pub id: String,
    pub quant: String,
    pub files: Vec<String>,
    pub max_ctx: Option<u64>,
    pub lanes: Option<u64>,
    pub why: Option<String>,
}

#[derive(Debug, Clone)]
pub struct Plan {
    pub entry: Entry,
    pub prefix: Vec<u8>,
    pub(crate) variants: Vec<Variant>,
    pub serial: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PlanError {
    Unreachable(String),
    Refused(String),
}

impl From<String> for PlanError {
    fn from(e: String) -> Self {
        PlanError::Refused(e)
    }
}

impl From<&str> for PlanError {
    fn from(e: &str) -> Self {
        PlanError::Refused(e.to_string())
    }
}

impl From<PlanError> for String {
    fn from(e: PlanError) -> Self {
        match e {
            PlanError::Unreachable(e) | PlanError::Refused(e) => e,
        }
    }
}

fn fetch_prefix(broker: &impl Broker, entry: &Entry) -> Result<(Vec<u8>, usize), PlanError> {
    // The pack's head, container header and manifest (its first bytes, no weights), the manifest checked against the index entry's hash; and where the manifest starts in them. A store that does not answer is Unreachable, a pack that does not check out is Refused.
    let head = broker.range(&entry.file, 0, 16).map_err(PlanError::Unreachable)?;
    if &head[..8] != b"GCPACK3\n" {
        return Err(format!("{}: not a pack of ABI 3", entry.file).into());
    }
    let n = u64::from_le_bytes(head[8..16].try_into().map_err(|_| "pack header")?);
    if n == 0 || n > MAX_HEADER || 16 + n > entry.size {
        return Err(format!("{}: bad container header length", entry.file).into());
    }
    let header = broker.range(&entry.file, 16, n).map_err(PlanError::Unreachable)?;
    let h: Value = serde_json::from_slice(&header).map_err(|e| format!("{}: container header: {e}", entry.file))?;
    let (off, len) = (h["manifest"][0].as_u64().ok_or("container header: manifest")?, h["manifest"][1].as_u64().ok_or("container header: manifest")?);
    let end = off.checked_add(len).and_then(|x| x.checked_add(16 + n));
    if len == 0 || len > MAX_MANIFEST || !end.is_some_and(|e| e <= entry.size) {
        return Err(format!("{}: bad manifest range", entry.file).into());
    }
    let body = broker.range(&entry.file, 16 + n, off + len).map_err(PlanError::Unreachable)?;
    let at = 16 + n as usize + off as usize;
    let manifest = &body[off as usize..];
    if crate::sha::digest_hex(manifest) != entry.manifest_sha256 {
        return Err(format!("{}: manifest differs from the signed index", entry.file).into());
    }
    Ok(([head, header, body].concat(), at))
}

pub fn plan(home: &Path, model_id: &str, arch: &str, quant: Option<&str>, broker: &impl Broker, run: Runner) -> Result<Option<Plan>, PlanError> {
    // The signed index's pack for this model and arch, and per target variant of this repo what goethe-engine `pack plan` reads from its manifest (files to download, longest context, why this GPU runs none of it); only the variant a quant names (id or quant, any case). None: no pack. A store that does not answer is Unreachable; an index or pack that does not verify is Refused.
    let work = home.join("packs");
    std::fs::create_dir_all(&work).map_err(|e| e.to_string())?;
    let (ix, sg) = (work.join("index.json"), work.join("index.sig"));
    let raw = broker.index().map_err(PlanError::Unreachable)?;
    let signature = broker.index_sig().map_err(PlanError::Unreachable)?;
    let guard = index_lock(home)?;
    crate::paths::write_private(&ix, &raw).map_err(|e| e.to_string())?;
    crate::paths::write_private(&sg, &signature).map_err(|e| e.to_string())?;
    let v = |x: &str| x.to_string();
    let last = last_serial(home)?;
    let (code, verified) = run(&[v("index"), v("verify"), v("--index"), s(&ix), v("--sig"), s(&sg), v("--last-serial"), last.to_string()])?;
    let serial = serde_json::from_str::<Value>(&verified).map_err(|e| format!("index verify: {e}"))?["serial"].as_u64();
    let serial = accepted_serial(code, serial, last).map_err(|e| format!("index verify: {e}"))?;
    drop(guard);
    let Some(entry) = best(&raw, model_id, &[arch.to_string()], crate::pyenv::ENGINE_VERSION) else { return Ok(None) };
    let (prefix, _) = fetch_prefix(broker, &entry)?;
    let tmp = crate::paths::private_dir_in(&work, "plan")?;
    let pre = tmp.join("pack.prefix");
    let out = std::fs::write(&pre, &prefix).map_err(|e| e.to_string()).and_then(|()| run(&[v("pack"), v("plan"), s(&pre)]));
    let _ = std::fs::remove_dir_all(&tmp);
    let p: Value = serde_json::from_str(&out?.1).map_err(|e| format!("pack plan: {e}"))?;
    let (mut variants, mut all): (Vec<Variant>, Vec<String>) = (Vec::new(), Vec::new());
    for x in p["variants"].as_array().into_iter().flatten().filter(|x| x["role"] == "target") {
        if x["source"]["hf_repo"].as_str().is_some_and(|r| !r.eq_ignore_ascii_case(&entry.offer.hf_repo)) {
            continue;
        }
        let id = x["id"].as_str().unwrap_or_default();
        let q = x["quant"].as_str().unwrap_or(id);
        all.push(q.to_string());
        if quant.is_some_and(|w| !w.eq_ignore_ascii_case(id) && !w.eq_ignore_ascii_case(q)) {
            continue;
        }
        let files: Vec<String> = x["files"].as_array().into_iter().flatten().filter_map(|f| f["name"].as_str().map(String::from)).collect();
        if !files.is_empty() && files.iter().all(|f| safe_name(f)) && !variants.iter().any(|v| v.files == files) {
            let why = (x["runs"] == false).then(|| x["why"].as_str().unwrap_or("this GPU runs none of its kernels").to_string());
            variants.push(Variant { id: id.to_string(), quant: q.to_string(), files, max_ctx: x["max_ctx"].as_u64(), lanes: x["lanes"].as_u64(), why });
        }
    }
    if variants.is_empty() {
        return Err(match quant {
            Some(q) => format!("{model_id}: its kernel pack has no variant {q} (available: {})", all.join(", ")),
            None => format!("{}: the manifest names no model files", entry.file),
        }
        .into());
    }
    Ok(Some(Plan { entry, prefix, variants, serial }))
}

pub(crate) fn pick(variants: &[Variant], in_repo: impl Fn(&str) -> bool, fits: impl Fn(&[String]) -> bool) -> Result<&Variant, Option<String>> {
    // The variant to download: among those this GPU runs with every file in the repo, the first that fits disk and VRAM, else the first. Err(Some(why)): this GPU runs none; Err(None): no runnable variant's files are in the repo. O(variants x files).
    let ok: Vec<&Variant> = variants.iter().filter(|v| v.why.is_none() && v.files.iter().all(|f| in_repo(f))).collect();
    ok.iter().find(|v| fits(&v.files)).or(ok.first()).copied().ok_or_else(|| variants.iter().find_map(|v| v.why.clone()))
}

pub fn by_structure(home: &Path, dir: &Path, archs: &[String], broker: &impl Broker, run: Runner) -> Result<Option<(String, Plan)>, String> {
    // The signed index's pack, on the first of `archs` with one, whose structure (tensor table and metadata keys, never weight values) the weights in `dir` have, whatever repo they came from.
    let work = home.join("packs");
    std::fs::create_dir_all(&work).map_err(|e| e.to_string())?;
    let (ix, sg) = (work.join("index.json"), work.join("index.sig"));
    let (raw, signature) = (broker.index()?, broker.index_sig()?);
    let v = |x: &str| x.to_string();
    for arch in archs {
        let guard = index_lock(home)?;
        crate::paths::write_private(&ix, &raw).map_err(|e| e.to_string())?;
        crate::paths::write_private(&sg, &signature).map_err(|e| e.to_string())?;
        let (code, out) = run(&[v("pack"), v("match"), v("--index"), s(&ix), v("--sig"), s(&sg), v("--model-dir"), s(dir), v("--arch"), v(arch), v("--last-serial"), last_serial(home)?.to_string()])?;
        if code == 3 {
            continue;
        }
        let hit: Value = serde_json::from_str(&out).map_err(|e| format!("pack match: {e}"))?;
        let repo = hit["model"]["hf_repo"].as_str().ok_or("pack match: no model.hf_repo")?;
        drop(guard);
        if let Some(p) = plan(home, repo, arch, None, broker, run)?.filter(|p| hit["file"] == p.entry.file.as_str()) {
            return Ok(Some((arch.clone(), p)));
        }
    }
    Ok(None)
}

fn merged(mut ranges: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    // Byte ranges sorted, with neighbours closer than MERGE_GAP joined, so a partial download takes few requests.
    ranges.sort();
    let mut out: Vec<(u64, u64)> = Vec::new();
    for (o, l) in ranges {
        match out.last_mut() {
            Some((po, pl)) if o <= *po + *pl + MERGE_GAP => *pl = (*pl).max(o + l - *po),
            _ => out.push((o, l)),
        }
    }
    out
}

pub fn finish(home: &Path, dir: &Path, arch: &str, plan: &Plan, broker: &impl Broker, run: Runner) -> Result<String, String> {
    // The pack is verified and its serial recorded while the publication lock is held.
    let serial = serial_update(home, plan.serial)?;
    let (variant, _) = finish_as(home, dir, arch, plan, broker, run, Next { suffix: "", donor: None, serial: &serial })?;
    Ok(variant)
}

pub struct Donor {
    pub pack: PathBuf,
    pub ranges: Vec<(u64, u64, String)>,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Delta {
    pub fetched: u64,
    pub reused: u64,
}

#[derive(Clone, Copy)]
pub(crate) struct Next<'a> {
    pub suffix: &'a str,
    pub donor: Option<&'a Donor>,
    pub(crate) serial: &'a SerialUpdate,
}

pub(crate) fn finish_as(
    home: &Path,
    dir: &Path,
    arch: &str,
    plan: &Plan,
    broker: &impl Broker,
    run: Runner,
    next: Next,
) -> Result<(String, Delta), String> {
    // finish into files named with `suffix` (an update builds the next pack beside the installed one); blocks the donor pack already holds by hash are copied, only the rest is fetched.
    let Next { suffix, donor, serial } = next;
    let e = &plan.entry;
    let (pack, psig, pv, pre) = (
        dir.join(format!("{PACK_FILE}{suffix}")),
        dir.join(format!("{PACK_FILE}.sig{suffix}")),
        dir.join(format!("{PACK_VERIFY}{suffix}")),
        dir.join(format!("pack.prefix{suffix}")),
    );
    let mut delta = Delta::default();
    let undo = |err: String| {
        for p in [&pack, &psig, &pv, &pre] {
            let _ = std::fs::remove_file(p);
        }
        err
    };
    let work = home.join("packs");
    let v = |x: &str| x.to_string();
    let (code, out) = run(&[
        v("pack"), v("match"), v("--index"), s(&work.join("index.json")), v("--sig"), s(&work.join("index.sig")),
        v("--model-dir"), s(dir), v("--arch"), v(arch), v("--last-serial"), last_serial(home)?.to_string(),
    ]).map_err(undo)?;
    if code == 3 {
        return Err(undo(format!("the downloaded files of {} do not match its kernel pack", e.offer.hf_repo)));
    }
    let hit: Value = serde_json::from_str(&out).map_err(|err| undo(format!("pack match: {err}")))?;
    if hit["file"].as_str() != Some(e.file.as_str()) {
        return Err(undo(format!("pack match chose {} instead of {}", hit["file"], e.file)));
    }
    let variant = hit["variant"].as_str().unwrap_or_default().to_string();
    std::fs::write(&pre, &plan.prefix).map_err(|err| undo(err.to_string()))?;
    let need: Value = serde_json::from_str(&run(&[v("pack"), v("need"), s(&pre), v("--model-dir"), s(dir), v("--arch"), v(arch)]).map_err(undo)?.1)
        .map_err(|err| undo(format!("pack need: {err}")))?;
    if need["manifest_sha256"].as_str() != Some(e.manifest_sha256.as_str()) {
        return Err(undo("pack need: the manifest differs from the signed index".into()));
    }
    let ranges: Vec<(u64, u64, String, bool)> = need["ranges"].as_array().into_iter().flatten()
        .filter_map(|r| Some((r["off"].as_u64()?, r["len"].as_u64()?, r["sha256"].as_str()?.to_string(), matches!(r["codec"].as_str(), None | Some("none") | Some("raw")))))
        .collect();
    if ranges.iter().any(|(o, l, h, _)| !o.checked_add(*l).is_some_and(|end| end <= e.size) || !is_sha256(h)) {
        return Err(undo("pack need: a range lies outside the pack".into()));
    }
    let sig = serde_json::to_vec(&e.sig).map_err(|err| undo(err.to_string()))?;
    std::fs::write(&psig, sig).map_err(|err| undo(err.to_string()))?;
    let verify = || run(&[v("pack"), v("verify"), s(&pack), v("--sig"), s(&psig), v("--arch"), v(arch), v("--partial"), v("--model-dir"), s(dir)]);
    let reuse = std::fs::metadata(&pack).is_ok_and(|m| m.len() == e.size) && verify().is_ok_and(|(c, _)| c == 0);
    if !reuse {
        let mut f = std::fs::File::create(&pack).map_err(|err| undo(format!("{}: {err}", pack.display())))?;
        f.set_len(e.size).map_err(|err| undo(err.to_string()))?;
        f.write_all(&plan.prefix).map_err(|err| undo(err.to_string()))?;
        let mut missing = Vec::new();
        for r in &ranges {
            let held = donor.and_then(|d| d.ranges.iter().find(|(_, l, h)| *l == r.1 && *h == r.2).map(|(from, ..)| (d, *from)));
            let copied = match held {
                Some((d, from)) if r.3 => {
                    let mut bytes = vec![0u8; r.1 as usize];
                    let read = std::fs::File::open(&d.pack).and_then(|mut old| old.seek(SeekFrom::Start(from)).and_then(|_| std::io::Read::read_exact(&mut old, &mut bytes)));
                    let good = read.is_ok() && crate::sha::digest_hex(&bytes) == r.2;
                    if good {
                        f.seek(SeekFrom::Start(r.0)).and_then(|_| f.write_all(&bytes)).map_err(|err| undo(err.to_string()))?;
                        delta.reused += r.1;
                    }
                    good
                }
                _ => false,
            };
            if !copied {
                missing.push(r.clone());
            }
        }
        let runs = merged(missing.iter().map(|(o, l, ..)| (*o, *l)).collect());
        let total: u64 = runs.iter().map(|(_, l)| *l).sum();
        let started_at = crate::progress::NET_BYTES.load(std::sync::atomic::Ordering::Relaxed);
        let ticker = (total > 0).then(|| {
            let counted = move || crate::progress::NET_BYTES.load(std::sync::atomic::Ordering::Relaxed).saturating_sub(started_at);
            crate::progress::Ticker::fetching("kernel pack", "the Goethe console", Some(total), crate::progress::every(), counted, crate::progress::eprint_line)
        });
        for (o, l) in runs {
            delta.fetched += l;
            let bytes = broker.range(&e.file, o, l).map_err(undo)?;
            for (ro, rl, h, _) in missing.iter().filter(|(ro, rl, _, stored)| *stored && *ro >= o && ro + rl <= o + l) {
                let part = &bytes[(ro - o) as usize..(ro - o + rl) as usize];
                if crate::sha::digest_hex(part) != *h {
                    return Err(undo(format!("pack download: a block of {} does not hash to its name", e.file)));
                }
            }
            f.seek(SeekFrom::Start(o)).and_then(|_| f.write_all(&bytes)).map_err(|err| undo(err.to_string()))?;
        }
        drop(ticker);
        f.sync_all().map_err(|err| undo(err.to_string()))?;
    }
    let mut ok = verify().map_err(undo)?.1;
    if let Some(d) = drafter(e).filter(|d| dir.join("drafter").join(&d.files[0].0).is_file()) {
        match d.files.iter().all(|(n, _, h)| crate::sha::sha256_file(&dir.join("drafter").join(n)).ok().as_deref() == Some(h.as_str())) {
            true => {
                let mut v: Value = serde_json::from_str(&ok).map_err(|err| undo(format!("pack verify: {err}")))?;
                v["drafter"] = d.files.iter().map(|(n, ..)| format!("drafter/{n}")).collect();
                ok = v.to_string();
            }
            false => eprintln!("note: the {} drafter files differ from the signed index; speculative decoding off", d.name),
        }
    }
    if suffix.is_empty() {
        serial.store().inspect_err(|_| { let _ = std::fs::remove_file(&pre); })?;
    }
    crate::paths::write_private(&pv, ok.as_bytes()).map_err(|err| undo(err.to_string()))?;
    let _ = std::fs::remove_file(&pre);
    Ok((variant, delta))
}

pub fn max_ctx(dir: &Path, variant: &str, run: Runner) -> Result<u64, String> {
    // The longest context a bucket of `variant` in the verified pack serves (`goethe-engine pack show`): the card's ctx cap.
    let (_, out) = run(&["pack".into(), "show".into(), s(&dir.join(PACK_FILE))])?;
    out.lines()
        .filter(|l| variant.is_empty() || l.split_whitespace().nth(1) == Some(variant))
        .filter_map(|l| l.split_whitespace().skip_while(|w| *w != "maxctx").nth(1)?.parse::<u64>().ok())
        .max()
        .ok_or_else(|| "pack show: no bucket lists a maxctx".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::io::{BufRead, BufReader};
    use std::net::TcpListener;

    const BLOB: &[u8] = b"kernel blob bytes";

    use crate::sha::digest_hex as sha;

    struct Pack {
        bytes: Vec<u8>,
        manifest: Vec<u8>,
        blob_off: u64,
    }

    fn container() -> Pack {
        let manifest = serde_json::json!({"model": {"weights": [{"file": "m-Q8_0.gguf"}, {"file": "m-Q4_0.gguf"}]},
            "variants": {"q8": {"weights": [0]}, "q4": {"weights": [1]}}}).to_string().into_bytes();
        let header = serde_json::json!({"manifest": [0, manifest.len()], "blobs": {sha(BLOB): [manifest.len() + 100, BLOB.len()]}}).to_string().into_bytes();
        let mut bytes = b"GCPACK3\n".to_vec();
        bytes.extend((header.len() as u64).to_le_bytes());
        bytes.extend(&header);
        bytes.extend(&manifest);
        bytes.extend(vec![0u8; 100]);
        let blob_off = bytes.len() as u64;
        bytes.extend(BLOB);
        Pack { bytes, manifest, blob_off }
    }

    fn index_of(p: &Pack, manifest_sha: &str) -> Vec<u8> {
        serde_json::json!({"schema": "gc-pack-index", "version": 3, "serial": 7, "entries": [{
            "model": {"hf_repo": "org/M-GGUF", "revision": "abc", "format": "gguf", "structure": []},
            "arch": "sm_120a", "abi_major": 3, "runtime": {"kind": "gc-c", "version": 1}, "min_engine": "0.2.0", "tier": "base",
            "file": "m.gcpack", "manifest_sha256": manifest_sha, "size": p.bytes.len(), "sig": {"keyid": "k"},
            "aux": {"repo": "org/M", "revision": "def", "files": ["config.json", "tokenizer.json", "../x"]},
            "drafter": {"name": "DFlash2", "repo": "org/D", "revision": "r", "files": [{"name": "d.gguf", "bytes": 3, "sha256": sha(b"abc")}]}}]})
        .to_string()
        .into_bytes()
    }

    #[test]
    fn a_catalog_model_with_a_sized_pack_is_budgeted_as_its_pack_loads() {
        let p = container();
        let plain = index_of(&p, &"a".repeat(64));
        let sized_ix = String::from_utf8(plain.clone()).unwrap().replace(r#""tier":"base""#, r#""tier":"base","max_ctx":262144,"lanes":1"#).into_bytes();
        let archs = ["sm_120a".to_string()];
        assert!(sized(&plain, "org/M-GGUF", &archs).is_none(), "an index without the plan numbers sizes nothing");
        let e = sized(&sized_ix, "org/m-gguf", &archs).expect("sized entry");
        let m: crate::registry::RegistryModel = serde_json::from_value(serde_json::json!({"id": "org/M-GGUF", "static_vram_gb": 20.0, "kv_elems_per_token": 4096, "max_ctx": 1048576, "default_max_conc": 4, "supported_sm": ["9.0"]})).unwrap();
        let input = crate::recommend::pack_registry_input(&m, &e);
        assert_eq!((input.max_ctx, input.ctx, input.max_conc), (262144, 262144, 1), "the pack's context cap and lanes, not the catalog's");
        assert_eq!((input.overhead_gb, input.supported_sm.clone()), (crate::engines::goethe_engine::ENGINE.overhead_gb, arch_ccs("sm_120a")));
    }

    #[test]
    fn an_entry_at_tier_untested_says_so_and_a_base_one_does_not() {
        let p = container();
        let base = index_of(&p, &"a".repeat(64));
        let untested = String::from_utf8(base.clone()).unwrap().replace(r#""tier":"base""#, r#""tier":"untested""#).into_bytes();
        let got = |ix: &[u8]| entries(ix, &["sm_120a".to_string()], |_| true).iter().map(|e| e.untested).collect::<Vec<_>>();
        assert_eq!((got(&base), got(&untested)), (vec![false], vec![true]));
    }

    struct Fake {
        pack: Pack,
        index: Vec<u8>,
        tamper: bool,
        refuse: bool,
        ranges: RefCell<Vec<(u64, u64)>>,
    }

    fn fake() -> Fake {
        let pack = container();
        let index = index_of(&pack, &sha(&pack.manifest));
        Fake { pack, index, tamper: false, refuse: false, ranges: RefCell::new(Vec::new()) }
    }

    impl Broker for Fake {
        fn index(&self) -> Result<Vec<u8>, String> {
            Ok(self.index.clone())
        }
        fn index_sig(&self) -> Result<Vec<u8>, String> {
            Ok(b"sig".to_vec())
        }
        fn range(&self, _: &str, off: u64, len: u64) -> Result<Vec<u8>, String> {
            if self.refuse {
                return Err("the pack store refused the download".into());
            }
            self.ranges.borrow_mut().push((off, len));
            let mut b = self.pack.bytes[off as usize..(off + len) as usize].to_vec();
            if self.tamper && off + len > self.pack.blob_off {
                let last = b.len() - 1;
                b[last] ^= 1;
            }
            Ok(b)
        }
    }

    fn engine(p: &Pack, codes: &[(&str, i32)]) -> impl Fn(&[String]) -> Result<(i32, String), String> {
        // A fake goethe-engine: exit code and stdout per subcommand ("index verify", "pack match", "pack need", "pack verify").
        let codes: HashMap<String, i32> = codes.iter().map(|(k, v)| (k.to_string(), *v)).collect();
        let (msha, off) = (sha(&p.manifest), p.blob_off);
        move |a| {
            let key = format!("{} {}", a[0], a[1]);
            let code = codes.get(&key).copied().unwrap_or(0);
            if code == 1 {
                return Err(format!("goethe-engine {key}: exit 1"));
            }
            let out = match key.as_str() {
                "index verify" => r#"{"serial": 7}"#.to_string(),
                "pack match" => r#"{"file": "m.gcpack", "variant": "q8", "model": {"hf_repo": "org/M-GGUF"}}"#.to_string(),
                "pack need" => serde_json::json!({"manifest_sha256": msha, "ranges": [{"off": off, "len": BLOB.len(), "sha256": sha(BLOB)}]}).to_string(),
                "pack show" => "a q8 K1 ncol 1 maxctx 4096 3 files\nb q4 K1 ncol 1 maxctx 8192 3 files\n".to_string(),
                "pack plan" => PLANNED.to_string(),
                _ => r#"{"ok": true, "weights": ["m-Q8_0.gguf"]}"#.to_string(),
            };
            Ok((code, out))
        }
    }

    const PLANNED: &str = r#"{"variants": [
        {"id": "q4", "role": "target", "quant": "q4_0", "source": {"hf_repo": "org/M-GGUF"}, "files": [{"name": "m-Q4_0.gguf"}], "max_ctx": 8192, "lanes": 1, "runs": true},
        {"id": "q8", "role": "target", "quant": null, "source": null, "files": [{"name": "m-Q8_0.gguf"}], "max_ctx": 4096, "runs": null},
        {"id": "st", "role": "target", "quant": "nvfp4", "source": {"hf_repo": "org/M"}, "files": [{"name": "model.safetensors"}], "max_ctx": 4096, "runs": true},
        {"id": "d", "role": "drafter", "quant": "bf16", "source": {"hf_repo": "org/M-GGUF"}, "files": [{"name": "d.gguf"}], "max_ctx": 4096, "runs": null}]}"#;

    fn dirs() -> (tempfile::TempDir, tempfile::TempDir) {
        (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap())
    }

    fn nothing_left(dir: &Path) {
        for f in [PACK_FILE.to_string(), format!("{PACK_FILE}.sig"), PACK_VERIFY.to_string(), "pack.prefix".to_string()] {
            assert!(!dir.join(&f).exists(), "{f} left behind");
        }
    }

    #[test]
    fn exit_3_is_an_answer_only_where_the_engine_defines_one() {
        let a = |x: &str| x.split(' ').map(String::from).collect::<Vec<_>>();
        for (args, code, ok) in [("pack match", 3, true), ("pack runs", 3, true), ("index verify", 3, false), ("pack verify", 3, false), ("pack plan", 0, true), ("pack match", 1, false)] {
            assert_eq!(answered(&a(args), code), ok, "{args} exit {code}");
        }
    }

    #[test]
    fn a_transient_pack_failure_is_tried_again_with_one_line_each_and_a_final_one_is_not() {
        let delays = [Duration::from_secs(1), Duration::from_secs(2)];
        let (mut said, mut calls) = (Vec::new(), 0);
        let slept = std::cell::RefCell::new(Vec::new());
        let got = retry(&delays, &|d| slept.borrow_mut().push(d.as_secs()), &mut |l| said.push(l), || {
            calls += 1;
            if calls < 3 { Err(Attempt::Again("pack download: timed out reading response".into())) } else { Ok(calls) }
        });
        assert_eq!(got, Ok(3));
        assert_eq!((said.len(), slept.borrow().clone()), (2, vec![1, 2]));
        assert!(said[0].ends_with("trying again in 1 s (2 of 3)") && said[1].ends_with("trying again in 2 s (3 of 3)"), "{said:?}");
        let mut tries = 0;
        let fin: Result<(), String> = retry(&delays, &|_| {}, &mut |_| {}, || {
            tries += 1;
            Err(Attempt::Final("pack download: HTTP 404".into()))
        });
        assert_eq!((fin.unwrap_err().as_str(), tries), ("pack download: HTTP 404", 1));
        let mut all = 0;
        let out: Result<(), String> = retry(&delays, &|_| {}, &mut |_| {}, || {
            all += 1;
            Err(Attempt::Again("pack download: timed out".into()))
        });
        assert_eq!((out.is_err(), all), (true, 3), "three tries, then the last error");
    }

    #[test]
    fn a_platform_response_past_the_cap_is_refused() {
        assert_eq!(read_capped(std::io::repeat(b'x').take(10), 10).unwrap().len(), 10);
        assert!(read_capped(std::io::repeat(b'x'), 1 << 20).unwrap_err().contains("longer than"));
    }

    fn py_env_python(home: &Path, body: &str) {
        // A real on-disk layout: home/py-env/bin/python, a shell script with this body.
        use std::os::unix::fs::PermissionsExt;
        let bin = home.join("py-env/bin");
        std::fs::create_dir_all(&bin).unwrap();
        std::fs::write(bin.join("python"), format!("#!/bin/sh\n{body}\n")).unwrap();
        std::fs::set_permissions(bin.join("python"), std::fs::Permissions::from_mode(0o755)).unwrap();
        wait_until_runnable(&bin.join("python"));
    }

    #[test]
    fn a_runner_made_before_the_engine_layer_exists_uses_its_python_once_it_does() {
        let home = tempfile::tempdir().unwrap();
        let run = python_runner(home.path());
        py_env_python(home.path(), r#"echo "py-env python: $*""#);
        let (code, out) = run(&["pack".to_string(), "match".to_string()]).unwrap();
        assert_eq!((code, out.trim()), (0, "py-env python: -m goethe_engine pack match"));
    }

    #[test]
    fn a_hung_engine_call_is_stopped_at_the_limit() {
        let home = tempfile::tempdir().unwrap();
        py_env_python(home.path(), "[ $# -eq 0 ] || exec sleep 5");
        let started = Instant::now();
        let err = runner_within(home.path(), Duration::from_millis(300))(&["pack".to_string(), "plan".to_string()]).unwrap_err();
        assert!(started.elapsed() < Duration::from_secs(4), "the call ends at the limit, not when the engine does");
        assert!(err.starts_with("goethe-engine pack plan did not finish within"), "{err}");
    }

    #[test]
    fn a_plan_lists_the_target_variants_of_this_repo_the_engine_reads_from_the_manifest() {
        let (home, _) = dirs();
        let b = fake();
        let p = plan(home.path(), "org/m-gguf", "sm_120a", None, &b, &engine(&b.pack, &[])).unwrap().unwrap();
        let ids: Vec<(&str, &str, &[String], Option<u64>)> = p.variants.iter().map(|v| (v.id.as_str(), v.quant.as_str(), &v.files[..], v.max_ctx)).collect();
        assert_eq!(ids, [("q4", "q4_0", &["m-Q4_0.gguf".to_string()][..], Some(8192)), ("q8", "q8", &["m-Q8_0.gguf".to_string()][..], Some(4096))], "no drafter, no other repo's variant");
        assert!(p.variants.iter().all(|v| v.why.is_none()), "runs null (the engine saw no GPU) is not a refusal");
        assert_eq!(p.variants.iter().map(|v| v.lanes).collect::<Vec<_>>(), [Some(1), None], "the lanes the engine reports, none from an older engine");
        assert!(!home.path().join("packs").read_dir().unwrap().any(|e| e.unwrap().file_name().to_string_lossy().starts_with("plan")), "the prefix copy is removed");
        assert_eq!(p.prefix, b.pack.bytes[..p.prefix.len()]);
        let files = vec!["config.json".to_string(), "tokenizer.json".to_string()];
        assert_eq!(aux(&p.entry), Some(("org/M".to_string(), Some("def".to_string()), files)), "a path in aux files is dropped");
        let q8 = plan(home.path(), "org/m-gguf", "sm_120a", Some("Q8"), &b, &engine(&b.pack, &[])).unwrap().unwrap();
        assert_eq!(q8.variants.iter().map(|v| v.id.as_str()).collect::<Vec<_>>(), ["q8"], "a quant names one variant by id");
        let q4 = plan(home.path(), "org/m-gguf", "sm_120a", Some("Q4_0"), &b, &engine(&b.pack, &[])).unwrap().unwrap();
        assert_eq!(q4.variants.iter().map(|v| v.id.as_str()).collect::<Vec<_>>(), ["q4"], "or by its quant");
        let e = plan(home.path(), "org/m-gguf", "sm_120a", Some("q5"), &b, &engine(&b.pack, &[])).unwrap_err();
        assert_eq!(e, PlanError::Refused("org/m-gguf: its kernel pack has no variant q5 (available: q4_0, q8)".into()));
        assert!(plan(home.path(), "org/other", "sm_120a", None, &b, &engine(&b.pack, &[])).unwrap().is_none());
        assert!(plan(home.path(), "org/m-gguf", "sm_90a", None, &b, &engine(&b.pack, &[])).unwrap().is_none());
    }

    #[test]
    fn a_variant_this_gpu_runs_none_of_says_why() {
        let (home, _) = dirs();
        let b = fake();
        let base = engine(&b.pack, &[]);
        let refused = PLANNED.replacen(r#""max_ctx": 8192, "lanes": 1, "runs": true"#, r#""max_ctx": 8192, "lanes": 1, "runs": false, "why": "no SKU for cc 8.9""#, 1);
        let run = |a: &[String]| if a[1] == "plan" { Ok((0, refused.clone())) } else { base(a) };
        let p = plan(home.path(), "org/m-gguf", "sm_120a", None, &b, &run).unwrap().unwrap();
        assert_eq!(p.variants.iter().map(|v| v.why.as_deref()).collect::<Vec<_>>(), [Some("no SKU for cc 8.9"), None]);
    }

    #[test]
    fn the_download_is_a_variant_this_gpu_runs_with_its_files_in_the_repo_and_the_first_that_fits() {
        // Each row: the variants, the file missing from the repo, the variant that fits, the pick.
        let v = |id: &str, why: Option<&str>| Variant { id: id.into(), quant: id.into(), files: vec![format!("{id}.gguf")], max_ctx: None, lanes: None, why: why.map(String::from) };
        let (big, small, cold) = (v("big", None), v("small", None), v("cold", Some("no SKU for cc 8.9")));
        let table = [
            (vec![big.clone(), small.clone()], "", "small", Ok("small")),
            (vec![big.clone(), small.clone()], "", "none", Ok("big")),
            (vec![cold.clone(), small.clone()], "", "small", Ok("small")),
            (vec![cold, small], "small.gguf", "small", Err(Some("no SKU for cc 8.9"))),
            (vec![big], "big.gguf", "big", Err(None)),
        ];
        for (vs, missing, fit, want) in table {
            let got = pick(&vs, |f| f != missing, |files| files[0] == format!("{fit}.gguf"));
            assert_eq!(got.map(|v| v.id.as_str()), want.map_err(|e| e.map(String::from)));
        }
    }

    #[test]
    fn the_drafter_comes_from_the_entry_or_from_model_with() {
        let b = fake();
        let old = entries(&b.index, &["sm_120a".to_string()], |_| true).remove(0);
        assert_eq!(drafter(&old).map(|d| (d.name, d.repo, d.revision)), Some(("DFlash2".into(), "org/D".into(), Some("r".into()))));
        let mut ix: Value = serde_json::from_slice(&b.index).unwrap();
        let e = &mut ix["entries"][0];
        e["model"]["with"] = serde_json::json!([{"role": "drafter", "variant": "mtp", "hf_repo": "org/D2", "revision": "",
                                                 "files": [{"name": "mtp.safetensors", "bytes": 3, "sha256": sha(b"abc")}]}]);
        e.as_object_mut().unwrap().remove("drafter");
        let new = entries(&serde_json::to_vec(&ix).unwrap(), &["sm_120a".to_string()], |_| true).remove(0);
        let d = drafter(&new).unwrap();
        assert_eq!((d.name.as_str(), d.repo.as_str(), d.revision, d.files), ("mtp", "org/D2", None, vec![("mtp.safetensors".into(), 3, sha(b"abc"))]));
    }

    #[test]
    fn weights_of_another_repo_find_the_pack_whose_structure_they_have() {
        let (home, dir) = dirs();
        let b = fake();
        let archs = vec!["sm_90a".to_string(), "sm_120a".to_string()];
        let (arch, p) = by_structure(home.path(), dir.path(), &archs, &b, &engine(&b.pack, &[])).unwrap().unwrap();
        assert_eq!((arch.as_str(), p.entry.file.as_str(), p.entry.offer.hf_repo.as_str()), ("sm_120a", "m.gcpack", "org/M-GGUF"), "sm_90a has no entry");
        assert!(by_structure(home.path(), dir.path(), &archs, &b, &engine(&b.pack, &[("pack match", 3)])).unwrap().is_none());
        assert!(by_structure(home.path(), dir.path(), &archs, &b, &engine(&b.pack, &[("pack match", 1)])).is_err());
    }

    struct Spy(Fake);

    impl Broker for Spy {
        fn index(&self) -> Result<Vec<u8>, String> {
            self.0.index()
        }
        fn index_sig(&self) -> Result<Vec<u8>, String> {
            self.0.index_sig()
        }
        fn range(&self, file: &str, off: u64, len: u64) -> Result<Vec<u8>, String> {
            if off <= 16 {
                return self.0.range(file, off, len);
            }
            Err(format!("asked for {len} bytes at {off}"))
        }
    }

    #[test]
    fn a_container_header_whose_manifest_range_overflows_is_refused_before_any_request() {
        let (home, _) = dirs();
        let header = serde_json::json!({"manifest": [u64::MAX - 100, 200]}).to_string().into_bytes();
        let mut bytes = b"GCPACK3\n".to_vec();
        bytes.extend((header.len() as u64).to_le_bytes());
        bytes.extend(&header);
        let pack = Pack { manifest: b"{}".to_vec(), blob_off: 0, bytes };
        let index = index_of(&pack, &sha(&pack.manifest));
        let b = Spy(Fake { pack, index, tamper: false, refuse: false, ranges: RefCell::new(Vec::new()) });
        let e = plan(home.path(), "org/m-gguf", "sm_120a", None, &b, &engine(&b.0.pack, &[])).unwrap_err();
        assert_eq!(e, PlanError::Refused(e.clone().into()), "a pack that does not check out is refused, not a store that did not answer");
        assert!(String::from(e).contains("bad manifest range"));
    }

    #[test]
    fn a_needed_range_that_overflows_is_refused_not_wrapped() {
        let (home, dir) = dirs();
        let b = fake();
        let inner = engine(&b.pack, &[]);
        let run = move |a: &[String]| {
            let (c, out) = inner(a)?;
            if a[0] == "pack" && a[1] == "need" {
                let mut v: Value = serde_json::from_str(&out).map_err(|e| e.to_string())?;
                v["ranges"] = serde_json::json!([{"off": u64::MAX - 5, "len": 10, "sha256": sha(BLOB)}]);
                return Ok((c, v.to_string()));
            }
            Ok((c, out))
        };
        let p = plan(home.path(), "org/m-gguf", "sm_120a", None, &b, &run).unwrap().unwrap();
        let e = finish(home.path(), dir.path(), "sm_120a", &p, &b, &run).unwrap_err();
        assert!(e.contains("outside the pack"), "{e}");
        nothing_left(dir.path());
    }

    #[test]
    fn a_manifest_that_differs_from_the_signed_index_is_refused() {
        let (home, _) = dirs();
        let mut b = fake();
        b.index = index_of(&b.pack, &"0".repeat(64));
        assert!(plan(home.path(), "org/m-gguf", "sm_120a", None, &b, &engine(&b.pack, &[])).map_err(String::from).unwrap_err().contains("manifest differs"));
    }

    #[test]
    fn an_index_the_engine_refuses_fails_before_any_download() {
        let (home, _) = dirs();
        let b = fake();
        assert!(plan(home.path(), "org/m-gguf", "sm_120a", None, &b, &engine(&b.pack, &[("index verify", 1)])).is_err());
        assert!(b.ranges.borrow().is_empty());
    }

    #[test]
    fn a_compressed_block_is_named_by_its_raw_bytes_so_only_pack_verify_checks_it() {
        // The real engine names an xz block by the sha256 of what it decompresses to (`pack need` says codec xz); hashing the stored bytes would refuse every real pack.
        let (home, dir) = dirs();
        let b = fake();
        let inner = engine(&b.pack, &[]);
        let run = move |a: &[String]| {
            let (c, out) = inner(a)?;
            if a[0] == "pack" && a[1] == "need" {
                let mut v: Value = serde_json::from_str(&out).map_err(|e| e.to_string())?;
                for r in v["ranges"].as_array_mut().into_iter().flatten() {
                    r["codec"] = "xz".into();
                    r["sha256"] = sha(b"the raw bytes").into();
                }
                return Ok((c, v.to_string()));
            }
            Ok((c, out))
        };
        let p = plan(home.path(), "org/m-gguf", "sm_120a", None, &b, &run).unwrap().unwrap();
        assert_eq!(finish(home.path(), dir.path(), "sm_120a", &p, &b, &run).unwrap(), "q8");
        let got = std::fs::read(dir.path().join(PACK_FILE)).unwrap();
        assert_eq!(&got[b.pack.blob_off as usize..], BLOB, "the stored bytes are written as they are");
    }

    #[test]
    fn an_index_older_than_the_installed_serial_is_refused_even_when_the_engine_passed_it() {
        let (home, dir) = dirs();
        let b = fake();
        serial_update(home.path(), 7).unwrap().store().unwrap();
        assert!(plan(home.path(), "org/m-gguf", "sm_120a", None, &b, &engine(&b.pack, &[])).unwrap().is_some(), "the same serial again is taken");
        serial_update(home.path(), 8).unwrap().store().unwrap();
        let err = plan(home.path(), "org/m-gguf", "sm_120a", None, &b, &engine(&b.pack, &[])).unwrap_err();
        assert_eq!(err, PlanError::Refused("index verify: its serial is older than the one installed".to_string()));
        assert_eq!(accepted_serial(0, None, 0), Err("the engine gave no serial".to_string()));
        assert!(accepted_serial(3, Some(9), 0).is_err());
        nothing_left(dir.path());
    }

    #[test]
    fn concurrent_serial_updates_keep_the_highest_accepted_value() {
        let home = tempfile::tempdir().unwrap();
        let low = serial_update(home.path(), 7).unwrap();
        low.store().unwrap();
        drop(low);
        let newest = serial_update(home.path(), 10).unwrap();
        let ready = std::sync::Barrier::new(2);
        std::thread::scope(|scope| {
            let path = home.path();
            let result = scope.spawn(|| {
                ready.wait();
                serial_update(path, 8).and_then(|update| update.store())
            });
            ready.wait();
            newest.store().unwrap();
            drop(newest);
            assert!(result.join().unwrap().unwrap_err().contains("older than the one installed"));
        });
        serial_update(home.path(), 10).unwrap().store().unwrap();
        assert_eq!(last_serial(home.path()).unwrap(), 10);
    }

    #[test]
    fn an_interrupted_serial_update_leaves_the_previous_value_readable() {
        let home = tempfile::tempdir().unwrap();
        serial_update(home.path(), 7).unwrap().store().unwrap();
        let interrupted = serial_update(home.path(), 8).unwrap();
        drop(interrupted);
        assert_eq!(last_serial(home.path()).unwrap(), 7);
        assert!(serial_update(home.path(), 6).is_err());
    }

    #[test]
    fn a_damaged_serial_cannot_be_overwritten() {
        let home = tempfile::tempdir().unwrap();
        serial_update(home.path(), 7).unwrap().store().unwrap();
        let path = serial_path(home.path());
        std::fs::write(&path, "broken").unwrap();
        assert!(last_serial(home.path()).unwrap_err().contains("invalid kernel pack index serial"));
        assert!(serial_update(home.path(), 8).is_err());
        assert_eq!(std::fs::read_to_string(path).unwrap(), "broken");
    }

    #[test]
    fn an_older_plan_is_refused_before_finishing_its_pack() {
        let (home, dir) = dirs();
        let b = fake();
        let run = engine(&b.pack, &[]);
        let planned = plan(home.path(), "org/m-gguf", "sm_120a", None, &b, &run).unwrap().unwrap();
        serial_update(home.path(), 8).unwrap().store().unwrap();
        assert!(finish(home.path(), dir.path(), "sm_120a", &planned, &b, &run).unwrap_err().contains("older than the one installed"));
        nothing_left(dir.path());
        assert_eq!(last_serial(home.path()).unwrap(), 8);
    }

    #[test]
    fn finish_fetches_only_the_needed_blob_and_verifies_and_stores_the_serial() {
        let (home, dir) = dirs();
        let b = fake();
        let run = engine(&b.pack, &[]);
        let p = plan(home.path(), "org/m-gguf", "sm_120a", None, &b, &run).unwrap().unwrap();
        let d = drafter(&p.entry).unwrap();
        assert_eq!((d.name.as_str(), d.repo.as_str(), d.files[0].1), ("DFlash2", "org/D", 3));
        std::fs::create_dir(dir.path().join("drafter")).unwrap();
        std::fs::write(dir.path().join("drafter/d.gguf"), b"abc").unwrap();
        b.ranges.borrow_mut().clear();
        assert_eq!(finish(home.path(), dir.path(), "sm_120a", &p, &b, &run).unwrap(), "q8");
        let v: Value = serde_json::from_slice(&std::fs::read(dir.path().join(PACK_VERIFY)).unwrap()).unwrap();
        assert_eq!(v["drafter"], serde_json::json!(["drafter/d.gguf"]), "a drafter with its signed sha256 is listed");
        std::fs::write(dir.path().join("drafter/d.gguf"), b"abd").unwrap();
        finish(home.path(), dir.path(), "sm_120a", &p, &b, &run).unwrap();
        let v: Value = serde_json::from_slice(&std::fs::read(dir.path().join(PACK_VERIFY)).unwrap()).unwrap();
        assert!(v["drafter"].is_null(), "a drafter that differs from the index is not listed");
        assert_eq!(*b.ranges.borrow(), vec![(b.pack.blob_off, BLOB.len() as u64)]);
        let got = std::fs::read(dir.path().join(PACK_FILE)).unwrap();
        assert_eq!(got.len(), b.pack.bytes.len());
        assert_eq!(&got[b.pack.blob_off as usize..], BLOB);
        assert!(dir.path().join(format!("{PACK_FILE}.sig")).is_file() && dir.path().join(PACK_VERIFY).is_file());
        assert!(!dir.path().join("pack.prefix").exists());
        assert_eq!(std::fs::read_to_string(home.path().join("packs/serial")).unwrap().trim(), "7");
        assert_eq!(max_ctx(dir.path(), "q8", &run).unwrap(), 4096);
    }

    #[test]
    fn a_pack_already_in_place_is_not_downloaded_again() {
        let (home, dir) = dirs();
        let b = fake();
        let run = engine(&b.pack, &[]);
        let p = plan(home.path(), "org/m-gguf", "sm_120a", None, &b, &run).unwrap().unwrap();
        std::fs::write(dir.path().join(PACK_FILE), &b.pack.bytes).unwrap();
        b.ranges.borrow_mut().clear();
        finish(home.path(), dir.path(), "sm_120a", &p, &b, &run).unwrap();
        assert!(b.ranges.borrow().is_empty());
    }

    #[test]
    fn a_tampered_block_fails_and_leaves_nothing() {
        let (home, dir) = dirs();
        let mut b = fake();
        let run = engine(&b.pack, &[]);
        let p = plan(home.path(), "org/m-gguf", "sm_120a", None, &b, &run).unwrap().unwrap();
        b.tamper = true;
        assert!(finish(home.path(), dir.path(), "sm_120a", &p, &b, &run).unwrap_err().contains("does not hash"));
        nothing_left(dir.path());
    }

    #[test]
    fn files_that_match_no_pack_and_a_refused_download_fail_and_leave_nothing() {
        let (home, dir) = dirs();
        let mut b = fake();
        let p = plan(home.path(), "org/m-gguf", "sm_120a", None, &b, &engine(&b.pack, &[])).unwrap().unwrap();
        assert!(finish(home.path(), dir.path(), "sm_120a", &p, &b, &engine(&b.pack, &[("pack match", 3)])).unwrap_err().contains("do not match"));
        nothing_left(dir.path());
        for f in [format!("{PACK_FILE}.sig"), PACK_VERIFY.to_string()] {
            std::fs::write(dir.path().join(f), b"old").unwrap();
        }
        b.refuse = true;
        assert!(finish(home.path(), dir.path(), "sm_120a", &p, &b, &engine(&b.pack, &[])).unwrap_err().contains("refused"));
        nothing_left(dir.path());
        assert!(!home.path().join("packs/serial").exists());
    }

    #[test]
    fn a_pack_the_engine_refuses_is_removed() {
        let (home, dir) = dirs();
        let b = fake();
        let p = plan(home.path(), "org/m-gguf", "sm_120a", None, &b, &engine(&b.pack, &[])).unwrap().unwrap();
        assert!(finish(home.path(), dir.path(), "sm_120a", &p, &b, &engine(&b.pack, &[("pack verify", 1)])).is_err());
        nothing_left(dir.path());
    }

    #[test]
    fn a_pack_only_model_on_an_unbuilt_gpu_is_named_before_any_download() {
        let p = container();
        let ix = index_of(&p, &sha(&p.manifest));
        let here = |a: &str| vec![a.to_string()];
        let line = unsupported_here(&ix, "org/M-GGUF", &here("sm_89"), "NVIDIA GeForce RTX 4090").unwrap();
        for part in ["sm_120a", "Blackwell", "NVIDIA GeForce RTX 4090 (sm_89)", "not supported here", "nothing was downloaded"] {
            assert!(line.contains(part), "{part} in {line}");
        }
        assert_eq!(unsupported_here(&ix, "org/M-GGUF", &here("sm_120a"), "RTX 5090"), None, "a pack for this GPU");
        assert_eq!(unsupported_here(&ix, "org/other", &here("sm_89"), "RTX 4090"), None, "a model with no pack");
    }

    #[test]
    fn offers_follow_the_model_the_local_archs_and_what_the_engine_runs() {
        let archs = vec!["sm_120a".to_string(), "sm_90a".to_string()];
        let p = container();
        let mut ix: Value = serde_json::from_slice(&index_of(&p, &sha(&p.manifest))).unwrap();
        let base = ix["entries"][0].clone();
        let with = |k: &str, v: Value| {
            let mut e = base.clone();
            e[k] = v;
            e
        };
        ix["entries"] = serde_json::json!([
            with("abi_major", 2.into()), with("min_engine", "9.0.0".into()), with("file", "../x.gcpack".into()),
            with("arch", "sm_100a".into()), with("arch", "sm_90a".into()), base.clone()
        ]);
        let o = offers(ix.to_string().as_bytes(), "ORG/m-gguf", &archs);
        assert_eq!(o.iter().map(|o| o.arch.as_str()).collect::<Vec<_>>(), ["sm_120a", "sm_90a"]);
        assert_eq!(offers_any(ix.to_string().as_bytes(), &archs).len(), 2);
        assert_eq!(pack_archs(ix.to_string().as_bytes(), "org/M-GGUF"), ["sm_100a", "sm_120a", "sm_90a"]);
        ix["version"] = 2.into();
        assert!(offers(ix.to_string().as_bytes(), "org/m-gguf", &archs).is_empty());
        assert!(offers(b"not json", "org/m-gguf", &archs).is_empty());
    }

    #[test]
    fn a_pack_only_a_newer_engine_runs_is_named() {
        let archs = vec!["sm_120a".to_string()];
        let p = container();
        let mut ix: Value = serde_json::from_slice(&index_of(&p, &sha(&p.manifest))).unwrap();
        assert_eq!(engine_too_old_at(ix.to_string().as_bytes(), "org/m-gguf", &archs, crate::pyenv::ENGINE_VERSION), None);
        ix["entries"][0]["min_engine"] = "9.0.0".into();
        let e = engine_too_old_at(ix.to_string().as_bytes(), "org/m-gguf", &archs, crate::pyenv::ENGINE_VERSION).unwrap();
        assert!(e.starts_with("engine_too_old: org/m-gguf needs goethe-engine >= 9.0.0, installed "), "{e}");
        let raw = ix.to_string();
        let old = engine_too_old_at(raw.as_bytes(), "org/m-gguf", &archs, "0.0.1").unwrap();
        assert!(old.contains("goethe update engine"), "{old}");
        assert!(offers_for(raw.as_bytes(), "org/m-gguf", &archs, "0.0.1").is_empty());
        assert!(!offers_for(raw.as_bytes(), "org/m-gguf", &archs, "9.0.0").is_empty());
    }

    #[test]
    fn neighbouring_ranges_are_fetched_together() {
        assert_eq!(merged(vec![(100, 10), (0, 10), (MERGE_GAP * 5, 1)]), vec![(0, 110), (MERGE_GAP * 5, 1)]);
    }

    #[test]
    fn the_card_names_the_compute_capabilities_of_the_pack_arch() {
        let ccs = arch_ccs("sm_120a");
        assert!(ccs.contains(&"12.0".to_string()) && !ccs.contains(&"9.0".to_string()));
    }

    fn serve(reply: String) -> (String, std::thread::JoinHandle<String>) {
        // One-shot HTTP server: replies to one request, returns the request head it saw.
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", l.local_addr().unwrap());
        let h = std::thread::spawn(move || {
            let (mut c, _) = l.accept().unwrap();
            let mut head = String::new();
            let mut r = BufReader::new(c.try_clone().unwrap());
            loop {
                let mut line = String::new();
                if r.read_line(&mut line).unwrap() == 0 || line == "\r\n" {
                    break;
                }
                head += &line;
            }
            c.write_all(reply.as_bytes()).unwrap();
            head
        });
        (url, h)
    }

    #[test]
    fn the_token_goes_to_the_platform_and_the_range_request_to_the_link_without_it() {
        let (target, target_seen) = serve("HTTP/1.1 206 Partial Content\r\nContent-Length: 4\r\nConnection: close\r\n\r\nabcd".into());
        let (store, store_seen) = serve(format!("HTTP/1.1 302 Found\r\nLocation: {target}/blob\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"));
        let b = HttpBroker::new(&store, Some("SECRET".into()));
        assert_eq!(b.range("m.gcpack", 10, 4).unwrap(), b"abcd");
        let (s, t) = (store_seen.join().unwrap(), target_seen.join().unwrap());
        assert!(s.contains("GET /packs/v2/pack/m.gcpack") && s.contains("Bearer SECRET"));
        assert!(t.contains("GET /blob") && t.to_ascii_lowercase().contains("range: bytes=10-13") && !t.contains("SECRET"));
    }

    #[test]
    fn a_machine_without_a_login_asks_without_a_token() {
        let (store, seen) = serve("HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}".into());
        assert_eq!(HttpBroker::new(&store, None).index().unwrap(), b"{}");
        assert!(!seen.join().unwrap().to_ascii_lowercase().contains("authorization"));
    }
    #[test]
    fn store_serial_survives_interrupted_temp_file() {
        let (home, dir) = dirs();
        let b = fake();
        serial_update(home.path(), 8).unwrap().store().unwrap();
        std::fs::write(home.path().join("packs/serial.99999.0.tmp"), "corrupt").unwrap();
        assert_eq!(last_serial(home.path()).unwrap(), 8);
        let err = plan(home.path(), "org/m-gguf", "sm_120a", None, &b, &engine(&b.pack, &[])).unwrap_err();
        assert_eq!(err, PlanError::Refused("index verify: its serial is older than the one installed".to_string()));
        serial_update(home.path(), 12).unwrap().store().unwrap();
        assert_eq!(last_serial(home.path()).unwrap(), 12);
        nothing_left(dir.path());
    }
}
