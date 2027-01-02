// SQLite connection ownership and durable key lifecycle updates.

use super::ConnectionRecord;
use crate::security;
use rusqlite::{Connection, OptionalExtension, TransactionBehavior};
use std::collections::BTreeMap;

const STATE_KEY: &str = "harness_connections";
pub(super) type State = BTreeMap<String, ConnectionRecord>;

pub(super) fn load_state(con: &Connection) -> Result<State, String> {
    let raw: Option<String> = con
        .query_row(
            "SELECT value FROM goethe_settings WHERE key = ?1",
            [STATE_KEY],
            |r| r.get(0),
        )
        .optional()
        .map_err(|e| e.to_string())?;
    match raw {
        Some(s) if !s.trim().is_empty() => {
            serde_json::from_str(&s).map_err(|e| format!("corrupt harness state: {e}"))
        }
        _ => Ok(State::new()),
    }
}

pub(super) fn save_state(con: &Connection, state: &State) -> Result<(), String> {
    let serialized = serde_json::to_string(state).map_err(|e| e.to_string())?;
    con.execute(
        "INSERT INTO goethe_settings (key, value) VALUES (?1, ?2) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        rusqlite::params![STATE_KEY, serialized],
    ).map_err(|e| e.to_string())?;
    Ok(())
}

pub(super) fn scoped_aliases(con: &Connection, ids: &[String]) -> Result<Vec<String>, String> {
    // Only exact aliases pointing at approved model ids are allowed in scoped discovery.
    let mut stmt = con
        .prepare("SELECT alias, model_id FROM model_aliases")
        .map_err(|e| e.to_string())?;
    let rows = stmt
        .query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))
        .map_err(|e| e.to_string())?;
    let mut aliases = Vec::new();
    for row in rows {
        let (alias, target) = row.map_err(|e| e.to_string())?;
        if !crate::alias::is_pattern(&alias) && ids.contains(&target) {
            aliases.push(alias);
        }
    }
    Ok(aliases)
}

pub(super) fn approved_scope(
    con: &Connection,
    record: &ConnectionRecord,
) -> Result<Vec<String>, String> {
    // A narrower scope applied in the API-key manager is honored on an implicit reconnect.
    let scope: Option<Option<String>> = con
        .query_row(
            "SELECT model_scope FROM api_keys WHERE key_id = ?1",
            [&record.key_id],
            |r| r.get(0),
        )
        .optional()
        .map_err(|e| e.to_string())?;
    let mut approved = record.models.clone();
    if let Some(Some(scope)) = scope {
        approved.retain(|id| scope.split(',').any(|allowed| allowed.trim() == id));
    }
    Ok(approved)
}

pub(super) fn usable_key(
    con: &Connection,
    id: &str,
    token: &str,
    scope: &str,
) -> Result<bool, String> {
    con.query_row(
        "SELECT EXISTS(SELECT 1 FROM api_keys WHERE key_id = ?1 AND token_hash = ?2 AND model_scope = ?3 AND is_admin = 0)",
        rusqlite::params![id, security::token_hash(token), scope],
        |r| r.get(0),
    ).map_err(|e| e.to_string())
}

pub(super) fn begin(
    con: &mut Connection,
    state: &mut State,
    record: &mut ConnectionRecord,
    token: &str,
    scope: String,
) -> Result<(), String> {
    // The key and ownership journal are created in a single transaction.
    let tx = con
        .transaction_with_behavior(TransactionBehavior::Immediate)
        .map_err(|e| e.to_string())?;
    let hash = record
        .credential_hash
        .as_deref()
        .ok_or("missing harness credential hash")?;
    let previous_limits = match &record.previous {
        Some(old) => tx
            .query_row(
                "SELECT rpm_limit, expires_at FROM api_keys WHERE key_id = ?1",
                [&old.key_id],
                |r| Ok((r.get::<_, i64>(0)?, r.get::<_, Option<String>>(1)?)),
            )
            .optional()
            .map_err(|e| e.to_string())?,
        None => None,
    };
    let (rpm, expiry) = previous_limits.unwrap_or((120, None));
    record.key_id = security::insert_key_row(
        &tx,
        &format!("harness-{}", record.harness),
        (hash, &token[..14]),
        rpm,
        expiry,
        Some(scope),
        false,
    )?;
    let mut next = state.clone();
    next.insert(record.harness.clone(), record.clone());
    commit_state(tx, state, next)
}

pub(super) fn cancel(
    con: &mut Connection,
    state: &mut State,
    record: &ConnectionRecord,
) -> Result<(), String> {
    // After a discovery failure no client files have been touched and the prior record can be restored.
    let tx = con
        .transaction_with_behavior(TransactionBehavior::Immediate)
        .map_err(|e| e.to_string())?;
    delete_key(&tx, &record.key_id)?;
    let mut next = state.clone();
    match &record.previous {
        Some(previous) => next.insert(record.harness.clone(), *previous.clone()),
        None => next.remove(&record.harness),
    };
    commit_state(tx, state, next)
}

pub(super) fn activate(
    con: &mut Connection,
    state: &mut State,
    record: &ConnectionRecord,
) -> Result<(), String> {
    // The old key is retired only after the new credential and config have both been installed.
    let tx = con
        .transaction_with_behavior(TransactionBehavior::Immediate)
        .map_err(|e| e.to_string())?;
    let valid: bool = tx.query_row(
        "SELECT EXISTS(SELECT 1 FROM api_keys WHERE key_id = ?1 AND token_hash = ?2 AND model_scope = ?3 AND is_admin = 0)",
        rusqlite::params![record.key_id, record.credential_hash, record.models.join(",")],
        |r| r.get(0),
    ).map_err(|e| e.to_string())?;
    if !valid {
        return Err("scoped harness key changed before connection completed".into());
    }
    let mut active = record.clone();
    if let Some(previous) = active.previous.take() {
        delete_key(&tx, &previous.key_id)?;
    }
    active.status = "active".into();
    let mut next = state.clone();
    next.insert(record.harness.clone(), active);
    commit_state(tx, state, next)
}

pub(super) fn revoke(
    con: &mut Connection,
    state: &mut State,
    record: &mut ConnectionRecord,
) -> Result<bool, String> {
    // Both keys from an interrupted replacement are revoked and the tracked file cleanup can be retried.
    let tx = con
        .transaction_with_behavior(TransactionBehavior::Immediate)
        .map_err(|e| e.to_string())?;
    let mut revoked = revoke_record(&tx, record)?;
    if let Some(previous) = record.previous.as_mut() {
        revoked |= revoke_record(&tx, previous)?;
    }
    record.status = "disconnecting".into();
    let mut next = state.clone();
    next.insert(record.harness.clone(), record.clone());
    commit_state(tx, state, next)?;
    Ok(revoked)
}

fn commit_state(
    tx: rusqlite::Transaction<'_>,
    state: &mut State,
    mut next: State,
) -> Result<(), String> {
    // Cleanup callers retain the original journal if the transaction fails.
    save_state(&tx, &next)?;
    tx.commit().map_err(|e| e.to_string())?;
    std::mem::swap(state, &mut next);
    Ok(())
}

pub(super) fn write_connection(home: &std::path::Path) -> Result<Connection, String> {
    // Journal transitions are synced before credential files are changed.
    let con = crate::db::open(home).map_err(|e| e.to_string())?;
    con.pragma_update(None, "synchronous", "FULL")
        .map_err(|e| e.to_string())?;
    Ok(con)
}

fn revoke_record(con: &Connection, record: &mut ConnectionRecord) -> Result<bool, String> {
    // The hash is recovered from older records before the key row is deleted.
    if record.credential_hash.is_none() {
        record.credential_hash = con
            .query_row(
                "SELECT token_hash FROM api_keys WHERE key_id = ?1",
                [&record.key_id],
                |r| r.get(0),
            )
            .optional()
            .map_err(|e| e.to_string())?;
    }
    delete_key(con, &record.key_id)
}

fn delete_key(con: &Connection, id: &str) -> Result<bool, String> {
    crate::key_lifecycle::atomic(con, || {
        con.execute("DELETE FROM api_keys WHERE key_id = ?1", [id])
            .map(|n| n != 0)
            .map_err(|e| format!("could not revoke harness key {id}: {e}"))
    })
}
