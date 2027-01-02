// Workspace API keys this node holds: the signed records from heartbeat replies and the node's cluster id, kept in state.db for the gateway; a key once dropped from the list stays revoked.

use goethe_proto::WorkspaceApiKey;
use rusqlite::Connection;
use serde_json::Value;
use std::collections::HashSet;
use std::path::Path;

const DDL: &str = "CREATE TABLE IF NOT EXISTS workspace_api_keys (key_id TEXT PRIMARY KEY, key_hash TEXT NOT NULL, record TEXT NOT NULL) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS workspace_api_keys_revoked (key_id TEXT PRIMARY KEY) WITHOUT ROWID;";
const CLUSTER_KEY: &str = "cluster_id";

pub fn ensure_tables(con: &Connection) -> rusqlite::Result<()> {
    con.execute_batch(DDL)
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct Applied {
    pub held: usize,
    pub revoked: usize,
    pub refused: usize,
}

pub fn receive(home: &Path, workspace_id: &str, list: &Value) -> Result<Applied, String> {
    // A reply's api_keys: the records a pinned passkey of their user signed for this workspace are held; a held key missing from them is revoked for good, and a revoked id never comes back.
    let Some(items) = list.as_array() else {
        return Err("api_keys is not a list".into());
    };
    let trust = super::remote::status(home).trust;
    let mut out = Applied::default();
    let mut con = crate::db::open(home).map_err(|e| e.to_string())?;
    let tx = con.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate).map_err(|e| e.to_string())?;
    let revoked: HashSet<String> = ids(&tx, "SELECT key_id FROM workspace_api_keys_revoked")?;
    let mut keep: Vec<WorkspaceApiKey> = Vec::new();
    for item in items {
        match serde_json::from_value::<WorkspaceApiKey>(item.clone()) {
            Ok(r) if r.signed(&trust, workspace_id) && !revoked.contains(&r.key_id) && !keep.iter().any(|k| k.key_id == r.key_id) => keep.push(r),
            _ => out.refused += 1,
        }
    }
    let sql = |e: rusqlite::Error| e.to_string();
    let before: std::collections::HashMap<String, String> = tx
        .prepare("SELECT key_id, record FROM workspace_api_keys")
        .and_then(|mut st| st.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?.collect())
        .map_err(sql)?;
    let mut gone: Vec<&String> = before.keys().filter(|id| !keep.iter().any(|k| &k.key_id == *id)).collect();
    gone.sort();
    for id in gone {
        tx.execute("INSERT OR IGNORE INTO workspace_api_keys_revoked (key_id) VALUES (?1)", [id]).map_err(sql)?;
        let old = serde_json::from_str::<WorkspaceApiKey>(&before[id]).ok();
        crate::key_lifecycle::record(&tx, crate::key_lifecycle::Event {
            credential: "workspace_api_key",
            key_id: Some(id),
            action: "revoke",
            success: true,
            actor: None,
            model_count: old.as_ref().and_then(model_count),
            overlap_until: None,
        })?;
        out.revoked += 1;
    }
    for k in &keep {
        let old = before.get(&k.key_id).and_then(|t| serde_json::from_str::<WorkspaceApiKey>(t).ok());
        let action = match &old {
            None => Some("receive"),
            Some(o) if o.key_hash != k.key_hash => Some("rotate"),
            Some(o) if o.models != k.models || o.rpm != k.rpm || o.expires != k.expires || o.cluster() != k.cluster() => Some("update"),
            Some(_) => None,
        };
        if let Some(action) = action {
            let actor = format!("user:{}", k.user_id);
            crate::key_lifecycle::record(&tx, crate::key_lifecycle::Event {
                credential: "workspace_api_key",
                key_id: Some(&k.key_id),
                action,
                success: true,
                actor: Some(&actor),
                model_count: model_count(k),
                overlap_until: None,
            })?;
        }
    }
    tx.execute("DELETE FROM workspace_api_keys", []).map_err(sql)?;
    for k in &keep {
        let record = serde_json::to_string(k).map_err(|e| e.to_string())?;
        tx.execute("INSERT INTO workspace_api_keys (key_id, key_hash, record) VALUES (?1, ?2, ?3)", rusqlite::params![k.key_id, k.key_hash, record]).map_err(sql)?;
    }
    out.held = keep.len();
    tx.commit().map_err(sql)?;
    Ok(out)
}

pub(crate) fn model_count(k: &WorkspaceApiKey) -> Option<i64> {
    (!k.models.is_empty()).then_some(k.models.len() as i64)
}

fn ids(con: &Connection, sql: &str) -> Result<HashSet<String>, String> {
    con.prepare(sql).and_then(|mut s| s.query_map([], |r| r.get(0))?.collect()).map_err(|e| e.to_string())
}

pub fn set_cluster(home: &Path, cluster_id: Option<&str>) -> Result<(), String> {
    // The node's cluster as the reply names it; null clears it.
    let con = crate::db::open(home).map_err(|e| e.to_string())?;
    match cluster_id.filter(|c| !c.is_empty()) {
        Some(c) => crate::db::set_setting(&con, CLUSTER_KEY, c).map_err(|e| e.to_string()),
        None => con.execute("DELETE FROM goethe_settings WHERE key = ?1", [CLUSTER_KEY]).map(|_| ()).map_err(|e| e.to_string()),
    }
}

pub fn held(con: &Connection) -> rusqlite::Result<Vec<WorkspaceApiKey>> {
    // The held records this node may use now: not expired, and for every cluster or this node's.
    let cluster = crate::db::setting(con, CLUSTER_KEY);
    let now = crate::sys::unix_secs();
    let mut st = con.prepare("SELECT record FROM workspace_api_keys")?;
    let rows: Vec<String> = st.query_map([], |r| r.get(0))?.collect::<rusqlite::Result<_>>()?;
    Ok(rows.iter().filter_map(|t| serde_json::from_str::<WorkspaceApiKey>(t).ok()).filter(|k| usable(k, cluster.as_deref(), now)).collect())
}

pub fn elsewhere(con: &Connection) -> rusqlite::Result<std::collections::HashSet<String>> {
    // The hashes of held, unexpired records for another cluster than this node's, so the gateway can say the key is valid elsewhere.
    let cluster = crate::db::setting(con, CLUSTER_KEY);
    let now = crate::sys::unix_secs();
    let mut st = con.prepare("SELECT record FROM workspace_api_keys")?;
    let rows: Vec<String> = st.query_map([], |r| r.get(0))?.collect::<rusqlite::Result<_>>()?;
    Ok(rows
        .iter()
        .filter_map(|t| serde_json::from_str::<WorkspaceApiKey>(t).ok())
        .filter(|k| k.expires.is_none_or(|e| e > now) && !usable(k, cluster.as_deref(), now))
        .map(|k| k.key_hash)
        .collect())
}

pub fn usable(k: &WorkspaceApiKey, cluster: Option<&str>, now: i64) -> bool {
    k.expires.is_none_or(|e| e > now) && (k.cluster().is_empty() || Some(k.cluster()) == cluster)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use goethe_proto::testkit::Passkey;
    use goethe_proto::{wskey_challenge, Kind, CONSOLE_ORIGIN, RP_ID};

    pub fn record(pk: &Passkey, ws: &str, key_id: &str, secret: &str, cluster: Option<&str>, models: &[&str], expires: Option<i64>) -> Value {
        let hash = crate::sha::digest_hex(secret.as_bytes());
        let models: Vec<String> = models.iter().map(|m| m.to_string()).collect();
        let c = wskey_challenge(ws, key_id, &hash, cluster.unwrap_or(""), &models, Some(60), expires);
        serde_json::json!({"key_id": key_id, "key_hash": hash, "prefix": &secret[..13], "cluster_id": cluster, "models": models, "rpm": 60, "expires": expires,
            "user_id": "u1", "assertion": pk.assert(&c, RP_ID, CONSOLE_ORIGIN, true)})
    }

    #[test]
    fn signed_records_are_held_and_a_dropped_key_never_comes_back() {
        let h = tempfile::tempdir().unwrap();
        let pk = Passkey::new("k1");
        super::super::remote::pin(h.path(), pk.trust("u1", Kind::Trust), "login").unwrap();
        let a = record(&pk, "w1", "ck-a", "goethe_ck_aaaaaaaaaaaaaaaa", None, &[], None);
        let b = record(&pk, "w1", "ck-b", "goethe_ck_bbbbbbbbbbbbbbbb", Some("c1"), &["org/m"], None);
        let forged = record(&Passkey::new("k1"), "w1", "ck-f", "goethe_ck_ffffffffffffffff", None, &[], None);
        let elsewhere = record(&pk, "w2", "ck-w", "goethe_ck_wwwwwwwwwwwwwwww", None, &[], None);
        let got = receive(h.path(), "w1", &serde_json::json!([a, b, forged, elsewhere])).unwrap();
        assert_eq!(got, Applied { held: 2, revoked: 0, refused: 2 });
        let con = crate::db::open(h.path()).unwrap();
        let ids = |con: &Connection| held(con).unwrap().into_iter().map(|k| k.key_id).collect::<Vec<_>>();
        assert_eq!(ids(&con), ["ck-a"], "ck-b is for another cluster");
        set_cluster(h.path(), Some("c1")).unwrap();
        assert_eq!(ids(&con).len(), 2);
        assert_eq!(receive(h.path(), "w1", &serde_json::json!([a])).unwrap(), Applied { held: 1, revoked: 1, refused: 0 });
        assert_eq!(receive(h.path(), "w1", &serde_json::json!([a, b])).unwrap(), Applied { held: 1, revoked: 0, refused: 1 }, "a replayed record of a revoked key stays out");
        assert_eq!(ids(&con), ["ck-a"]);
        assert_eq!(receive(h.path(), "w1", &serde_json::json!([])).unwrap().revoked, 1, "an empty list revokes every held key");
        assert!(receive(h.path(), "w1", &serde_json::json!({"x": 1})).is_err());
        set_cluster(h.path(), None).unwrap();
        let k: WorkspaceApiKey = serde_json::from_value(record(&pk, "w1", "x", "goethe_ck_xxxxxxxxxxxxxxxx", None, &[], Some(100))).unwrap();
        assert!(usable(&k, None, 99) && !usable(&k, None, 100), "expiry is exclusive");
    }
}
