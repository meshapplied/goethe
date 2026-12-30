// Engines goethe did not start (vLLM, SGLang, llama-server, Ollama) behind the gateway: the URL rule, the probe, and the attached table it routes from.

use crate::errcode::{coded, Code};
use crate::gateway_cache::Route;
use rusqlite::{Connection, TransactionBehavior};
use serde_json::{json, Value};
use std::io;
use std::net::{IpAddr, SocketAddr, ToSocketAddrs};
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

const PROBE: Duration = Duration::from_secs(3);
const NAME_MAX: usize = 200;
const DDL: &str = "CREATE TABLE IF NOT EXISTS attached (
    model_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    url TEXT NOT NULL,
    upstream TEXT NOT NULL,
    routes TEXT NOT NULL,
    attached_at INTEGER NOT NULL DEFAULT (strftime('%s','now'))
)";

#[derive(Clone, Debug, PartialEq)]
pub struct Upstream {
    pub model: String,
    pub routes: Vec<String>,
}

pub(crate) fn ensure_table(con: &Connection) -> rusqlite::Result<()> {
    con.execute_batch(DDL)
}

fn allowed(ip: IpAddr) -> bool {
    // Loopback or a private network; public and link-local (169.254/16, fe80::/10, which the gateway's labels count as lan) are refused.
    let link_local = match ip.to_canonical() {
        IpAddr::V4(a) => a.is_link_local(),
        IpAddr::V6(a) => a.segments()[0] & 0xffc0 == 0xfe80,
    };
    !link_local && crate::netif::network_of(ip) != "public"
}

pub fn addrs(netloc: &str) -> io::Result<Vec<SocketAddr>> {
    // What host:port resolves to, IPv4 first, when every address is loopback or private; one public address refuses the name, at attach and at every request.
    let mut all: Vec<SocketAddr> = netloc.to_socket_addrs()?.collect();
    if all.is_empty() || !all.iter().all(|a| allowed(a.ip())) {
        return Err(io::Error::new(io::ErrorKind::PermissionDenied, format!("{netloc} is not a loopback or private address")));
    }
    all.sort_by_key(SocketAddr::is_ipv6);
    Ok(all)
}

struct Private;

impl ureq::Resolver for Private {
    fn resolve(&self, netloc: &str) -> io::Result<Vec<SocketAddr>> {
        addrs(netloc)
    }
}

#[derive(Debug, PartialEq)]
pub struct Url {
    pub base: String,
    netloc: String,
}

pub fn parse_url(raw: &str) -> Result<Url, String> {
    // http://HOST[:PORT][/PATH] without user, query or fragment; a trailing / or /v1 is dropped, since the gateway adds /v1 itself.
    let bad = || format!("{raw:?} is not an engine address: use http://HOST:PORT, such as http://127.0.0.1:8000");
    let (scheme, rest) = raw.trim().split_once("://").ok_or_else(bad)?;
    match scheme.to_ascii_lowercase().as_str() {
        "http" => {}
        "https" => return Err(format!("{raw:?} is https, which goethe attach does not speak yet; use the engine's plain http address on this machine or a private network")),
        _ => return Err(bad()),
    }
    if rest.contains(['?', '#', '@', '\\']) || rest.chars().any(|c| !c.is_ascii_graphic()) || rest.len() > 1024 {
        return Err(bad());
    }
    let (authority, path) = rest.split_once('/').unwrap_or((rest, ""));
    crate::client::link::url_host(authority).ok_or_else(bad)?;
    let authority = authority.to_ascii_lowercase();
    let explicit = authority.rsplit_once(':').is_some_and(|(h, _)| !h.contains(':') || h.ends_with(']'));
    let netloc = if explicit { authority.clone() } else { format!("{authority}:80") };
    let path = format!("/{path}");
    let path = path.trim_end_matches('/');
    let path = path.strip_suffix("/v1").unwrap_or(path);
    Ok(Url { base: format!("http://{authority}{path}"), netloc })
}

pub fn reach(base: &str) -> io::Result<(String, String)> {
    // An attached base with its host replaced by the address it resolves to now, and the Host header it was attached with: the gateway connects only where the attach rule allows, even after a name moves.
    let url = parse_url(base).map_err(io::Error::other)?;
    let rest = &url.base["http://".len()..];
    let (authority, path) = rest.split_at(rest.find('/').unwrap_or(rest.len()));
    Ok((format!("http://{}{path}", addrs(&url.netloc)?[0]), authority.to_string()))
}

fn agent(timeout: Duration) -> ureq::Agent {
    ureq::AgentBuilder::new().resolver(Private).redirects(0).timeout_connect(timeout).timeout(timeout).build()
}

fn down(name: &str, url: &Url, why: impl std::fmt::Display) -> String {
    coded(Code::UpstreamDown, format!("{name} at {} did not answer ({why}); start the engine, then attach again", url.base))
}

fn keyed(name: &str, url: &Url) -> String {
    coded(Code::UpstreamKey, format!("{name} at {} asks for an API key; bind the engine to 127.0.0.1 without a key, or wait for upstream-key support", url.base))
}

fn models(agent: &ureq::Agent, name: &str, url: &Url) -> Result<Vec<String>, String> {
    // The ids the engine lists at /v1/models (the OpenAI shape); ids a client could not send back (spaces, commas, control characters) are left out.
    #[derive(serde::Deserialize)]
    struct List {
        data: Vec<Id>,
    }
    #[derive(serde::Deserialize)]
    struct Id {
        id: String,
    }
    let reply = match agent.get(&format!("{}/v1/models", url.base)).call() {
        Ok(r) => r,
        Err(ureq::Error::Status(401 | 403, _)) => return Err(keyed(name, url)),
        Err(ureq::Error::Status(code, _)) => return Err(coded(Code::UpstreamModels, format!("{name} at {} answered {code} at /v1/models; is it an OpenAI-compatible engine?", url.base))),
        Err(e) => return Err(down(name, url, e)),
    };
    let list: List = reply.into_string().ok().and_then(|t| serde_json::from_str(&t).ok()).ok_or_else(|| coded(Code::UpstreamModels, format!("{name} at {} did not list its models at /v1/models in the OpenAI shape", url.base)))?;
    Ok(list.data.into_iter().map(|m| m.id).filter(|id| usable(id)).collect())
}

fn usable(id: &str) -> bool {
    !id.is_empty() && id.len() <= NAME_MAX && id.chars().all(|c| c.is_ascii_graphic() && c != ',')
}

fn routes(agent: &ureq::Agent, name: &str, url: &Url) -> Result<Vec<String>, String> {
    // The gateway routes the engine answers: an empty JSON body is refused by a route that exists (400, 422) and 404, 405 or 501 by one that does not. Time: one request per route.
    let mut out = Vec::new();
    for tail in crate::engines::TEXT_ROUTES {
        match agent.post(&format!("{}/v1{tail}", url.base)).set("Content-Type", "application/json").send_string("{}") {
            Err(ureq::Error::Status(401 | 403, _)) => return Err(keyed(name, url)),
            Err(ureq::Error::Status(404 | 405 | 501, _)) => {}
            Ok(_) | Err(ureq::Error::Status(..)) => out.push(tail.to_string()),
            Err(e) => return Err(down(name, url, e)),
        }
    }
    Ok(out)
}

pub fn attach(home: &Path, name: &str, raw_url: &str) -> Result<String, String> {
    // Probe the engine, then register each model it serves as NAME/model in one transaction; a name or model id already taken is refused.
    if name.contains('/') || crate::paths::validate_model_id(name).is_err() {
        return Err(format!("{name:?} is not an attach name: use letters, digits, '.', '_' or '-', such as ollama"));
    }
    let url = parse_url(raw_url).map_err(|e| coded(Code::UpstreamUrl, e))?;
    addrs(&url.netloc).map_err(|e| coded(Code::UpstreamUrl, format!("{} ({e}); goethe attaches engines on this machine or a private network only", url.base)))?;
    let agent = agent(PROBE);
    let ids = models(&agent, name, &url)?;
    if ids.is_empty() {
        return Err(coded(Code::UpstreamModels, format!("{name} at {} lists no model goethe can serve; load one in the engine first", url.base)));
    }
    let served = routes(&agent, name, &url)?;
    if served.is_empty() {
        return Err(coded(Code::UpstreamRoute, format!("{name} at {} answers none of the gateway's routes", url.base)));
    }
    let mut con = crate::db::open(home).map_err(|e| e.to_string())?;
    let tx = con.transaction_with_behavior(TransactionBehavior::Immediate).map_err(|e| e.to_string())?;
    let taken = |sql: &str, v: &str| tx.query_row(sql, [v], |_| Ok(())).is_ok();
    if taken("SELECT 1 FROM attached WHERE name = ?1", name) {
        return Err(coded(Code::UpstreamClash, format!("{name} is already attached; goethe detach {name} first")));
    }
    let ids: Vec<(String, String)> = ids.into_iter().map(|id| (format!("{name}/{id}"), id)).collect();
    for (id, _) in &ids {
        if taken("SELECT 1 FROM installed_models WHERE model_id = ?1", id) || taken("SELECT 1 FROM attached WHERE model_id = ?1", id) {
            return Err(coded(Code::UpstreamClash, format!("{id} is already a model here; attach under another name")));
        }
    }
    for (id, upstream) in &ids {
        tx.execute("INSERT INTO attached (model_id, name, url, upstream, routes) VALUES (?1, ?2, ?3, ?4, ?5)", [id, name, &url.base, upstream, &served.join(" ")])
            .map_err(|e| e.to_string())?;
    }
    tx.commit().map_err(|e| e.to_string())?;
    let mut text = format!("Attached {name} ({}): {}\nRoutes: {}\n", url.base, ids.iter().map(|(id, _)| id.as_str()).collect::<Vec<_>>().join(", "), served.join(", "));
    if let Some(w) = open_port(name, &url) {
        text.push_str(&format!("warning: {w}\n"));
    }
    Ok(text)
}

pub fn detach(home: &Path, name: &str) -> Result<Vec<String>, String> {
    // Remove an attachment's models and the aliases that pointed at them; the engine itself keeps running.
    let mut con = crate::db::open(home).map_err(|e| e.to_string())?;
    let tx = con.transaction().map_err(|e| e.to_string())?;
    let ids: Vec<String> = tx
        .prepare("SELECT model_id FROM attached WHERE name = ?1 ORDER BY model_id")
        .and_then(|mut s| s.query_map([name], |r| r.get(0))?.collect())
        .map_err(|e| e.to_string())?;
    if ids.is_empty() {
        return Err(format!("nothing is attached as {name}; goethe ps lists what is"));
    }
    tx.execute("DELETE FROM model_aliases WHERE model_id IN (SELECT model_id FROM attached WHERE name = ?1)", [name]).map_err(|e| e.to_string())?;
    tx.execute("DELETE FROM attached WHERE name = ?1", [name]).map_err(|e| e.to_string())?;
    tx.commit().map_err(|e| e.to_string())?;
    Ok(ids)
}

pub struct Row {
    pub model_id: String,
    pub name: String,
    pub url: String,
    pub attached_at: i64,
    pub route: Route,
}

pub fn rows(con: &Connection) -> rusqlite::Result<Vec<Row>> {
    // Every attached model with the gateway route to it; one shared route list per attachment.
    let mut stmt = con.prepare("SELECT model_id, name, url, upstream, routes, attached_at FROM attached ORDER BY model_id")?;
    let rows = stmt.query_map([], |r| {
        let (url, model, routes): (String, String, String) = (r.get(2)?, r.get(3)?, r.get(4)?);
        let upstream = Upstream { model, routes: routes.split_whitespace().map(str::to_string).collect() };
        Ok(Row {
            model_id: r.get(0)?,
            name: r.get(1)?,
            attached_at: r.get(5)?,
            route: Route { instance_id: r.get(1)?, base: url.clone(), engine_key: None, draining: false, max_conc: None, upstream: Some(Arc::new(upstream)) },
            url,
        })
    })?;
    rows.collect()
}

pub fn is_attached(con: &Connection, model_id: &str) -> bool {
    con.query_row("SELECT 1 FROM attached WHERE model_id = ?1", [model_id], |_| Ok(())).is_ok()
}

fn up(url: &str) -> bool {
    // Health as goethe ps and doctor show it: /v1/models answers 2xx within two seconds.
    parse_url(url).is_ok_and(|u| agent(Duration::from_secs(2)).get(&format!("{}/v1/models", u.base)).call().is_ok())
}

fn open_port(name: &str, url: &Url) -> Option<String> {
    // A loopback engine that also listens on another address: anyone who reaches it there skips goethe's keys.
    let local = addrs(&url.netloc).ok()?.iter().all(|a| a.ip().is_loopback());
    let port = url.netloc.rsplit_once(':')?.1.parse().ok()?;
    (local && crate::listener::listens_beyond_loopback(port))
        .then(|| format!("{name} also listens on a network address without a key, so anyone who reaches it there skips goethe's keys; bind it to 127.0.0.1"))
}

pub fn health(home: &Path) -> Vec<(String, String, bool, Option<String>)> {
    // (name, URL, up, open-port warning) per attachment, probed in parallel. Time: one bounded probe per attachment.
    let Ok(con) = crate::db::open(home) else { return Vec::new() };
    let mut seen: Vec<(String, String)> = rows(&con).unwrap_or_default().into_iter().map(|r| (r.name, r.url)).collect();
    seen.dedup();
    let probes: Vec<_> = seen
        .into_iter()
        .map(|(name, url)| std::thread::spawn(move || {
            let warn = parse_url(&url).ok().and_then(|u| open_port(&name, &u));
            (up(&url), warn, name, url)
        }))
        .collect();
    probes.into_iter().filter_map(|h| h.join().ok()).map(|(up, warn, name, url)| (name, url, up, warn)).collect()
}

pub fn ps_rows(home: &Path) -> Vec<Value> {
    // goethe ps rows for attached models, beside the instances goethed runs: UP or DOWN by a live probe.
    let Ok(con) = crate::db::open(home) else { return Vec::new() };
    let live = health(home);
    rows(&con)
        .unwrap_or_default()
        .into_iter()
        .map(|r| {
            let up = live.iter().any(|(n, _, ok, _)| *n == r.name && *ok);
            let port = parse_url(&r.url).ok().and_then(|u| u.netloc.rsplit_once(':').and_then(|(_, p)| p.parse::<u16>().ok())).unwrap_or(0);
            json!({"instance_id": r.name, "model_id": r.model_id, "runtime": "attached", "slot_key": r.url, "status": if up { "UP" } else { "DOWN" },
                "internal_port": port, "in_flight": crate::inflight::instance_count(&r.name), "tokens_per_s_1m": crate::metrics::model_tokens_per_s_1m(&r.model_id)})
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::client::api::mock;

    #[test]
    fn engine_addresses_are_loopback_or_private_and_normalised() {
        // (input, base URL or None for refused): the gateway adds /v1, so a trailing /v1 or / is dropped.
        for (raw, want) in [
            ("http://127.0.0.1:8000", Some("http://127.0.0.1:8000")),
            ("http://127.0.0.1:8000/v1/", Some("http://127.0.0.1:8000")),
            ("HTTP://LocalHost:8443/llm/v1", Some("http://localhost:8443/llm")),
            ("https://127.0.0.1:8443", None),
            ("http://[::1]:11434", Some("http://[::1]:11434")),
            ("http://192.168.1.5", Some("http://192.168.1.5")),
            ("ftp://127.0.0.1:21", None),
            ("http://user:pw@127.0.0.1:8000", None),
            ("http://127.0.0.1:8000/?x=1", None),
            ("http://127.0.0.1:99999", None),
            ("127.0.0.1:8000", None),
            ("http://exa mple:1", None),
        ] {
            assert_eq!(parse_url(raw).ok().map(|u| u.base), want.map(str::to_string), "{raw}");
        }
        assert_eq!(parse_url("http://192.168.1.5").unwrap().netloc, "192.168.1.5:80");
        assert_eq!(parse_url("http://[::1]/").unwrap().netloc, "[::1]:80");
        assert!(parse_url("https://127.0.0.1").unwrap_err().contains("plain http address"));
        for (base, want) in [("http://localhost:8000/llm", ("http://127.0.0.1:8000/llm", "localhost:8000")), ("http://[::1]", ("http://[::1]:80", "[::1]"))] {
            assert_eq!(reach(base).unwrap(), (want.0.to_string(), want.1.to_string()), "{base}");
        }
        assert!(reach("http://203.0.113.7:8000").is_err());
        for (netloc, ok) in [("127.0.0.1:1", true), ("10.1.2.3:1", true), ("172.16.0.9:1", true), ("192.168.0.1:1", true), ("100.64.1.2:1", true), ("[fd12::1]:1", true),
            ("[::1]:1", true), ("localhost:1", true), ("203.0.113.7:1", false), ("8.8.8.8:1", false), ("0.0.0.0:1", false), ("[2001:db8::1]:1", false), ("169.254.1.1:1", false), ("[fe80::1]:1", false),
            ("[::ffff:169.254.1.1]:1", false)] {
            assert_eq!(addrs(netloc).is_ok(), ok, "{netloc}");
        }
    }

    #[test]
    fn model_ids_a_client_cannot_send_back_are_left_out() {
        for (id, ok) in [("qwen3:1.7b", true), ("Qwen/Qwen3-1.7B", true), ("/models/x.gguf", true), ("a b", false), ("a,b", false), ("", false), ("caf\u{e9}", false)] {
            assert_eq!(usable(id), ok, "{id:?}");
        }
    }

    fn home() -> tempfile::TempDir {
        let h = tempfile::tempdir().unwrap();
        crate::db::open(h.path()).unwrap();
        h
    }

    #[test]
    fn an_engine_is_attached_with_the_routes_it_answers_and_clashes_are_refused() {
        // Replies in probe order: /v1/models, then one per gateway route.
        let models = r#"{"object":"list","data":[{"id":"qwen3:1.7b"},{"id":"bad name"}]}"#.to_string();
        let mut replies = vec![(200, models)];
        replies.extend(crate::engines::TEXT_ROUTES.iter().map(|t| (if *t == "/chat/completions" || *t == "/messages" { 400 } else { 404 }, String::new())));
        let engine = mock::serve(replies.clone());
        let h = home();
        let text = attach(h.path(), "ollama", &engine.url).unwrap();
        assert!(text.contains("ollama/qwen3:1.7b") && text.contains("/chat/completions, /messages"), "{text}");
        let seen = engine.seen.lock().unwrap().clone();
        assert!(seen.iter().all(|s| s.authorization.is_none()) && seen.len() == 1 + crate::engines::TEXT_ROUTES.len());
        let con = crate::db::open(h.path()).unwrap();
        let r = &rows(&con).unwrap()[0];
        assert_eq!((r.model_id.as_str(), r.route.upstream.as_ref().unwrap().model.as_str()), ("ollama/qwen3:1.7b", "qwen3:1.7b"));
        assert_eq!(r.route.upstream.as_ref().unwrap().routes, ["/chat/completions", "/messages"]);
        assert!(attach(h.path(), "ollama", &mock::serve(replies.clone()).url).unwrap_err().contains("already attached"));
        con.execute("INSERT INTO installed_models (model_id, local_path, architecture, static_vram_gb, kv_bytes_per_token, default_ctx, default_max_conc, default_tp) VALUES ('other/qwen3:1.7b', 'x', 'a', 1, 1, 1, 1, 1)", []).unwrap();
        assert!(attach(h.path(), "other", &mock::serve(replies).url).unwrap_err().contains("already a model here"));
        con.execute("INSERT INTO model_aliases (alias, model_id) VALUES ('fast', 'ollama/qwen3:1.7b')", []).unwrap();
        assert_eq!(detach(h.path(), "ollama").unwrap(), ["ollama/qwen3:1.7b"]);
        assert!(rows(&con).unwrap().is_empty() && crate::alias::resolve(&con, "fast").is_none(), "its aliases go with it");
        assert!(detach(h.path(), "ollama").is_err());
    }

    #[test]
    fn a_keyed_down_or_empty_engine_is_refused_with_its_code() {
        // (replies, words of the refusal): nothing is stored for any of them.
        let h = home();
        for (replies, want) in [
            (vec![(401, String::new())], "API key"),
            (vec![(200, r#"{"data":[{"id":"m"}]}"#.to_string()), (403, String::new())], "API key"),
            (vec![(200, r#"{"data":[]}"#.to_string())], "lists no model"),
            (vec![(200, "<html>".to_string())], "OpenAI shape"),
            (vec![(200, r#"{"data":[{"id":"m"}]}"#.to_string()), (404, String::new())], "none of the gateway's routes"),
        ] {
            let err = attach(h.path(), "x", &mock::serve(replies).url).unwrap_err();
            assert!(err.contains(want), "{want}: {err}");
        }
        let closed = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        assert!(attach(h.path(), "x", &format!("http://127.0.0.1:{closed}")).unwrap_err().contains("did not answer"));
        assert!(attach(h.path(), "x", "http://203.0.113.7:8000").unwrap_err().contains("private network only"));
        assert!(attach(h.path(), "a/b", "http://127.0.0.1:1").is_err());
        assert!(rows(&crate::db::open(h.path()).unwrap()).unwrap().is_empty());
    }
}
