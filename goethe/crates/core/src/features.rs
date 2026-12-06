// Feature counters (SPEC 6 3.1): CLI commands, SDK families and API paths, counted per name from goethe_proto::FEATURES; the raw User-Agent is classified and dropped, and a linked node sends the counts since its last accepted heartbeat.

use rusqlite::Connection;
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Mutex, MutexGuard};

const DDL: &str = "CREATE TABLE IF NOT EXISTS feature_counts (name TEXT PRIMARY KEY, count INTEGER NOT NULL) WITHOUT ROWID;";

static LIVE: Mutex<BTreeMap<&'static str, i64>> = Mutex::new(BTreeMap::new());

fn live() -> MutexGuard<'static, BTreeMap<&'static str, i64>> {
    LIVE.lock().unwrap_or_else(|e| e.into_inner())
}

pub fn ensure_table(con: &Connection) -> rusqlite::Result<()> {
    con.execute_batch(DDL)
}

fn known(name: &str) -> Option<&'static str> {
    goethe_proto::FEATURES.iter().copied().find(|f| *f == name)
}

const SDK_PREFIXES: &[(&str, &str)] = &[
    ("openai/python", "openai-python"),
    ("openai/js", "openai-node"),
    ("anthropic/python", "anthropic-python"),
    ("anthropic/js", "anthropic-node"),
    ("curl/", "curl"),
];

pub fn sdk_families() -> Vec<&'static str> {
    // Every name sdk_family can return, for the check that goethe_proto::FEATURES lists them.
    SDK_PREFIXES.iter().map(|(_, f)| *f).chain(["other"]).collect()
}

pub const API_NAMES: &[&str] = &["chat", "completions", "messages", "embeddings", "responses", "models", "other"];

fn sdk_family(user_agent: &str) -> &'static str {
    // The SDK a request came from, by the User-Agent prefix each vendor SDK sends; anything else, or none, is other.
    let ua = user_agent.trim().to_ascii_lowercase();
    SDK_PREFIXES.iter().find(|(prefix, _)| ua.starts_with(prefix)).map_or("other", |(_, f)| f)
}

fn api_name(tail: &str) -> &'static str {
    // An API route (without /v1) as its feature name.
    match tail {
        "/chat/completions" => "chat",
        "/completions" => "completions",
        "/messages" => "messages",
        "/embeddings" => "embeddings",
        "/responses" => "responses",
        "/models" | "/model/info" | "/model_group/info" => "models",
        t if t.starts_with("/models/") => "models",
        _ => "other",
    }
}

pub fn request(tail: &str, user_agent: Option<&str>) {
    // One API request at the gateway: its path and SDK family, in memory until the next usage write.
    let mut l = live();
    for name in [format!("api.{}", api_name(tail)), format!("sdk.{}", sdk_family(user_agent.unwrap_or("")))] {
        if let Some(n) = known(&name) {
            l.entry(n).and_modify(|c| *c += 1).or_insert(1);
        }
    }
}

pub fn flush(con: &Connection) -> rusqlite::Result<()> {
    // Adds the counts held in memory to the table; on failure they stay in memory for the next try.
    let taken = std::mem::take(&mut *live());
    let added = add(con, taken.iter().map(|(k, v)| (*k, *v)));
    if added.is_err() {
        let mut l = live();
        for (k, v) in taken {
            l.entry(k).and_modify(|c| *c += v).or_insert(v);
        }
    }
    added
}

fn add<'a>(con: &Connection, counts: impl Iterator<Item = (&'a str, i64)>) -> rusqlite::Result<()> {
    let mut st = con.prepare_cached("INSERT INTO feature_counts (name, count) VALUES (?1, ?2) ON CONFLICT(name) DO UPDATE SET count = count + excluded.count")?;
    for (k, v) in counts {
        st.execute(rusqlite::params![k, v])?;
    }
    Ok(())
}

pub fn command(home: &Path, name: &str) {
    // One top-level CLI command; counted only in a home that already has its state.db, so a bare --help never makes one.
    let Some(n) = known(&format!("cli.{name}")) else {
        return;
    };
    if home.join("state.db").exists() {
        if let Ok(con) = crate::db::open(home) {
            let _ = add(&con, std::iter::once((n, 1)));
        }
    }
}

pub fn pending(con: &Connection) -> BTreeMap<String, u64> {
    // Every count not yet confirmed by the console, at most one row per known name.
    con.prepare("SELECT name, count FROM feature_counts WHERE count > 0 ORDER BY name")
        .and_then(|mut s| s.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?)))?.collect::<rusqlite::Result<Vec<_>>>())
        .unwrap_or_default()
        .into_iter()
        .filter(|(k, _)| known(k).is_some())
        .map(|(k, v)| (k, v as u64))
        .collect()
}

pub fn mark_sent(home: &Path, sent: &BTreeMap<String, u64>) {
    // The console has these counts: take them off, so what was counted while the heartbeat was in flight stays for the next one.
    if sent.is_empty() {
        return;
    }
    if let Ok(con) = crate::db::open(home) {
        for (k, v) in sent {
            let _ = con.execute("UPDATE feature_counts SET count = count - ?2 WHERE name = ?1", rusqlite::params![k, *v as i64]);
        }
        let _ = con.execute("DELETE FROM feature_counts WHERE count <= 0", []);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn api_names_cover_every_route_name() {
        for tail in ["/chat/completions", "/completions", "/messages", "/embeddings", "/responses", "/models", "/models/x", "/model/info", "/rerank", ""] {
            assert!(API_NAMES.contains(&api_name(tail)), "{tail} maps to {} outside API_NAMES", api_name(tail));
        }
        assert!(API_NAMES.iter().all(|n| *n == "other" || ["/chat/completions", "/completions", "/messages", "/embeddings", "/responses", "/models"].iter().any(|t| api_name(t) == *n)), "API_NAMES lists only names api_name returns");
    }

    #[test]
    fn user_agents_map_to_families_and_never_leave_as_text() {
        assert_eq!(sdk_family("OpenAI/Python 1.54.3"), "openai-python");
        assert_eq!(sdk_family("OpenAI/JS 4.67.1"), "openai-node");
        assert_eq!(sdk_family("Anthropic/Python 0.39.0"), "anthropic-python");
        assert_eq!(sdk_family("Anthropic/JS 0.32.1"), "anthropic-node");
        assert_eq!(sdk_family("curl/8.5.0"), "curl");
        assert_eq!(sdk_family("Mozilla/5.0 (X11; Linux x86_64) secret-host"), "other");
        assert_eq!(sdk_family(""), "other");
        assert_eq!((api_name("/chat/completions"), api_name("/models/org/m"), api_name("/rerank")), ("chat", "models", "other"));
        for f in ["openai-python", "openai-node", "anthropic-python", "anthropic-node", "curl", "other"] {
            assert!(known(&format!("sdk.{f}")).is_some(), "{f}");
        }
        for t in ["/chat/completions", "/completions", "/messages", "/embeddings", "/responses", "/models", "/x"] {
            assert!(known(&format!("api.{}", api_name(t))).is_some(), "{t}");
        }
    }

    #[test]
    fn counts_go_until_the_console_has_them_and_later_ones_stay() {
        let h = tempfile::tempdir().unwrap();
        command(h.path(), "load");
        assert!(!h.path().join("state.db").exists(), "no state.db is made for a count");
        let con = crate::db::open(h.path()).unwrap();
        command(h.path(), "load");
        command(h.path(), "load");
        command(h.path(), "not-a-command");
        add(&con, [("api.chat", 3), ("sdk.curl", 3)].into_iter()).unwrap();
        let sent = pending(&con);
        assert_eq!(sent, BTreeMap::from([("api.chat".into(), 3), ("cli.load".into(), 2), ("sdk.curl".into(), 3)]));
        command(h.path(), "load");
        mark_sent(h.path(), &sent);
        assert_eq!(pending(&con), BTreeMap::from([("cli.load".into(), 1)]), "a count made while the heartbeat was in flight stays");
        request("/chat/completions", Some("curl/8.5.0"));
        flush(&con).unwrap();
        let after = pending(&con);
        assert!(after["api.chat"] >= 1 && after["sdk.curl"] >= 1, "gateway counts reach the table on the next usage write");
        con.execute("INSERT INTO feature_counts VALUES ('free text', 1)", []).unwrap();
        assert!(!pending(&con).contains_key("free text"), "only listed names are sent");
    }
}
