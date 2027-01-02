// Local API key rotation overlap and the transactional credential audit trail.

use crate::db;
use rusqlite::{params, Connection, OptionalExtension};
use std::cell::RefCell;
use std::io::Write;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::Path;

pub const MAX_OVERLAP_SECS: i64 = 3600;
pub const AUDIT_MAX_AGE_SECS: i64 = 90 * 86_400;
pub const AUDIT_MAX_EVENTS: i64 = 10_000;

const DDL: &str = r#"
CREATE TABLE IF NOT EXISTS api_key_overlaps (
    key_id TEXT PRIMARY KEY,
    token_hash TEXT NOT NULL,
    until INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS credential_audit (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    at INTEGER NOT NULL,
    credential TEXT NOT NULL,
    key_id TEXT,
    action TEXT NOT NULL,
    result TEXT NOT NULL CHECK (result IN ('success', 'failure')),
    actor TEXT,
    admin INTEGER,
    model_count INTEGER,
    overlap_until INTEGER
);
CREATE INDEX IF NOT EXISTS credential_audit_at ON credential_audit(at);
"#;

fn scope(row: &str) -> String {
    format!(
        "CASE WHEN {row}.model_scope IS NULL OR trim({row}.model_scope) = '' THEN NULL
         ELSE 1 + length({row}.model_scope) - length(replace({row}.model_scope, ',', '')) END"
    )
}

pub(crate) fn ensure_tables(con: &Connection) -> rusqlite::Result<()> {
    // Additive tables and triggers: every local key change, from this or an older binary, is audited in its own transaction.
    let n = scope("NEW");
    let o = scope("OLD");
    con.execute_batch(&format!(
        r#"{DDL}
CREATE TRIGGER IF NOT EXISTS credential_audit_create AFTER INSERT ON api_keys BEGIN
 INSERT INTO credential_audit (at, credential, key_id, action, result, admin, model_count)
 VALUES (CAST(strftime('%s','now') AS INTEGER), 'api_key', NEW.key_id, 'create', 'success', NEW.is_admin, {n});
END;
CREATE TRIGGER IF NOT EXISTS credential_audit_rotate BEFORE UPDATE OF token_hash ON api_keys
WHEN OLD.token_hash <> NEW.token_hash BEGIN
 INSERT INTO credential_audit (at, credential, key_id, action, result, admin, model_count)
 VALUES (CAST(strftime('%s','now') AS INTEGER), 'api_key', NEW.key_id, 'rotate', 'success', NEW.is_admin, {n});
 DELETE FROM api_key_overlaps WHERE key_id = OLD.key_id;
END;
CREATE TRIGGER IF NOT EXISTS credential_audit_delete BEFORE DELETE ON api_keys BEGIN
 INSERT INTO credential_audit (at, credential, key_id, action, result, admin, model_count)
 VALUES (CAST(strftime('%s','now') AS INTEGER), 'api_key', OLD.key_id, 'revoke', 'success', OLD.is_admin, {o});
 DELETE FROM api_key_overlaps WHERE key_id = OLD.key_id;
END;
CREATE TRIGGER IF NOT EXISTS credential_audit_scope AFTER UPDATE OF model_scope ON api_keys
WHEN OLD.model_scope IS NOT NEW.model_scope BEGIN
 INSERT INTO credential_audit (at, credential, key_id, action, result, admin, model_count)
 VALUES (CAST(strftime('%s','now') AS INTEGER), 'api_key', NEW.key_id, 'scope', 'success', NEW.is_admin, {n});
END;
CREATE TRIGGER IF NOT EXISTS credential_audit_limits AFTER UPDATE OF rpm_limit, expires_at ON api_keys
WHEN OLD.rpm_limit IS NOT NEW.rpm_limit OR OLD.expires_at IS NOT NEW.expires_at BEGIN
 INSERT INTO credential_audit (at, credential, key_id, action, result, admin, model_count)
 VALUES (CAST(strftime('%s','now') AS INTEGER), 'api_key', NEW.key_id, 'limits', 'success', NEW.is_admin, {n});
END;
CREATE TRIGGER IF NOT EXISTS credential_audit_prune AFTER INSERT ON credential_audit BEGIN
 DELETE FROM credential_audit WHERE id IN (
   SELECT id FROM credential_audit WHERE at <= NEW.at - {AUDIT_MAX_AGE_SECS} ORDER BY at LIMIT 100);
 DELETE FROM credential_audit WHERE id IN (
   SELECT id FROM credential_audit
   WHERE id <= (SELECT id FROM credential_audit ORDER BY id DESC LIMIT 1 OFFSET {AUDIT_MAX_EVENTS})
   ORDER BY id LIMIT 100);
END;
"#
    ))
}

pub(crate) fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}

#[cfg(any(test, feature = "test-clock"))]
type Clocks = std::sync::Mutex<std::collections::HashMap<std::path::PathBuf, i64>>;

#[cfg(any(test, feature = "test-clock"))]
fn clocks() -> &'static Clocks {
    static CLOCKS: std::sync::OnceLock<Clocks> = std::sync::OnceLock::new();
    CLOCKS.get_or_init(Default::default)
}

#[cfg(any(test, feature = "test-clock"))]
pub fn set_test_clock(home: &Path, time: Option<i64>) {
    let mut c = clocks().lock().unwrap_or_else(|e| e.into_inner());
    match time {
        Some(t) => {
            c.insert(home.join("state.db"), t);
        }
        None => {
            c.remove(&home.join("state.db"));
        }
    }
}

pub fn now(home: &Path) -> i64 {
    #[cfg(any(test, feature = "test-clock"))]
    if let Some(t) = clocks().lock().unwrap_or_else(|e| e.into_inner()).get(&home.join("state.db")) {
        return *t;
    }
    let _ = home;
    crate::sys::unix_secs()
}

fn now_con(con: &Connection) -> i64 {
    #[cfg(any(test, feature = "test-clock"))]
    if let Some(p) = con.path() {
        if let Some(t) = clocks().lock().unwrap_or_else(|e| e.into_inner()).get(Path::new(p)) {
            return *t;
        }
    }
    let _ = con;
    crate::sys::unix_secs()
}

thread_local! {
    static ACTOR: RefCell<Option<String>> = const { RefCell::new(None) };
}

pub(crate) fn with_actor<T>(actor: String, f: impl FnOnce() -> T) -> T {
    // Scope the verified signer to this blocking command, restoring the previous actor even on unwind.
    struct Restore(Option<String>);
    impl Drop for Restore {
        fn drop(&mut self) {
            let previous = self.0.take();
            ACTOR.with(|a| *a.borrow_mut() = previous);
        }
    }
    let _restore = Restore(ACTOR.with(|a| a.borrow_mut().replace(actor)));
    f()
}

pub(crate) fn actor() -> Option<String> {
    let a = ACTOR
        .with(|a| a.borrow().clone())
        .unwrap_or_else(|| format!("local:uid:{}", unsafe { libc::geteuid() }));
    clean_actor(&a)
}

fn clean_actor(a: &str) -> Option<String> {
    if a.is_empty()
        || a.len() > 270
        || a.chars().any(char::is_control)
        || a.contains("goethe_sk_")
        || a.contains("goethe_ck_")
    {
        return None;
    }
    Some(a.to_string())
}

fn clean_id(id: &str) -> Option<String> {
    // Only identifiers already held by the node are recorded; bound them and drop anything shaped like a secret.
    if id.is_empty()
        || id.len() > 256
        || id.chars().any(char::is_control)
        || id.contains("goethe_sk_")
        || id.contains("goethe_ck_")
    {
        return None;
    }
    Some(id.to_string())
}

fn sequence(con: &Connection) -> rusqlite::Result<i64> {
    con.query_row(
        "SELECT COALESCE((SELECT seq FROM sqlite_sequence WHERE name = 'credential_audit'), 0)",
        [],
        |r| r.get(0),
    )
}

pub(crate) fn atomic<T>(con: &Connection, f: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
    // Commit a credential change and its audit together; join an enclosing transaction with a savepoint.
    let nested = !con.is_autocommit();
    con.execute_batch(if nested {
        "SAVEPOINT credential_change"
    } else {
        "BEGIN IMMEDIATE"
    })
    .map_err(err)?;
    let result = (|| {
        let before = sequence(con).map_err(err)?;
        let out = f()?;
        let rows: Vec<(i64, Option<String>, Option<String>)> = {
            let mut st = con
                .prepare("SELECT id, key_id, actor FROM credential_audit WHERE id > ?1")
                .map_err(err)?;
            let rows = st.query_map([before], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?))).map_err(err)?;
            rows.collect::<rusqlite::Result<_>>().map_err(err)?
        };
        for (id, key, existing) in rows {
            let a = existing.or_else(actor);
            con.execute(
                "UPDATE credential_audit SET key_id = ?1, actor = ?2, at = ?3 WHERE id = ?4",
                params![key.as_deref().and_then(clean_id), a, now_con(con), id],
            )
            .map_err(err)?;
        }
        Ok(out)
    })();
    match result {
        Ok(out) => {
            let end = if nested { "RELEASE credential_change" } else { "COMMIT" };
            if let Err(e) = con.execute_batch(end) {
                rollback(con, nested);
                return Err(err(e));
            }
            Ok(out)
        }
        Err(e) => {
            rollback(con, nested);
            Err(e)
        }
    }
}

fn rollback(con: &Connection, nested: bool) {
    let sql = if nested {
        "ROLLBACK TO credential_change; RELEASE credential_change"
    } else {
        "ROLLBACK"
    };
    let _ = con.execute_batch(sql);
}

pub(crate) struct Event<'a> {
    pub credential: &'a str,
    pub key_id: Option<&'a str>,
    pub action: &'a str,
    pub success: bool,
    pub actor: Option<&'a str>,
    pub model_count: Option<i64>,
    pub overlap_until: Option<i64>,
}

pub(crate) fn record(con: &Connection, e: Event<'_>) -> Result<(), String> {
    con.execute(
        "INSERT INTO credential_audit (at, credential, key_id, action, result, actor, model_count, overlap_until)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
        params![
            now_con(con),
            e.credential,
            e.key_id.and_then(clean_id),
            e.action,
            if e.success { "success" } else { "failure" },
            e.actor.and_then(clean_actor),
            e.model_count,
            e.overlap_until
        ],
    )
    .map_err(err)?;
    Ok(())
}

pub(crate) fn key_failure<T>(
    home: &Path,
    action: &'static str,
    key_id: Option<&str>,
    result: Result<T, String>,
) -> Result<T, String> {
    // Record a failed attempt without its error text; an unknown supplied identifier may itself be a secret and is omitted.
    if let Err(original) = &result {
        let saved = (|| {
            let con = db::open(home).map_err(err)?;
            let known: Option<String> = match key_id {
                Some(id) => con
                    .query_row("SELECT key_id FROM api_keys WHERE key_id = ?1", [id], |r| r.get(0))
                    .optional()
                    .map_err(err)?,
                None => None,
            };
            record(
                &con,
                Event {
                    credential: "api_key",
                    key_id: known.as_deref(),
                    action,
                    success: false,
                    actor: actor().as_deref(),
                    model_count: None,
                    overlap_until: None,
                },
            )
        })();
        if let Err(e) = saved {
            return Err(format!(
                "{original}; could not record the failed attempt in the credential audit: {e}"
            ));
        }
    }
    result
}

fn expiry_end(expires: &Option<String>) -> Option<i64> {
    // The first second at which the key's own expiry refuses it, matching security::key_expired_at.
    let raw = expires.as_ref().map(|s| s.trim()).filter(|s| !s.is_empty())?;
    if let Ok(t) = chrono::DateTime::parse_from_rfc3339(raw) {
        return Some(t.timestamp());
    }
    chrono::NaiveDate::parse_from_str(raw, "%Y-%m-%d")
        .ok()
        .and_then(|d| d.succ_opt())
        .and_then(|d| d.and_hms_opt(0, 0, 0))
        .map(|d| d.and_utc().timestamp())
}

pub fn rotate(home: &Path, key_id: &str, overlap: Option<i64>) -> Result<(String, Option<String>), String> {
    // Replace the secret now; with an overlap, keep the previous secret until the stored deadline, never past the key's expiry.
    let result = (|| {
        if let Some(s) = overlap {
            if !(1..=MAX_OVERLAP_SECS).contains(&s) {
                return Err(format!("overlap must be from 1 to {MAX_OVERLAP_SECS} seconds"));
            }
        }
        let token = crate::security::new_token();
        let hash = crate::security::token_hash(&token);
        let con = db::open(home).map_err(err)?;
        let until = atomic(&con, || replace(&con, key_id, &hash, &token[..14], overlap, now(home)))?;
        crate::security::sync_api_keys_conf(home);
        let until = until
            .and_then(|t| chrono::DateTime::from_timestamp(t, 0))
            .map(|t| t.to_rfc3339_opts(chrono::SecondsFormat::Secs, true));
        Ok((token, until))
    })();
    key_failure(home, "rotate", Some(key_id), result)
}

pub(crate) fn check_overlap_collision(con: &Connection, hash: &str, key_id: &str) -> Result<(), String> {
    let now = now_con(con);
    let collision: bool = con
        .query_row(
            "SELECT EXISTS(SELECT 1 FROM api_key_overlaps WHERE token_hash = ?1 AND key_id <> ?2 AND until > ?3)",
            params![hash, key_id, now],
            |r| r.get(0),
        )
        .map_err(err)?;
    if collision {
        return Err("the new secret is already in use by another key".into());
    }
    Ok(())
}

fn replace(
    con: &Connection,
    key_id: &str,
    hash: &str,
    prefix: &str,
    overlap: Option<i64>,
    now: i64,
) -> Result<Option<i64>, String> {
    let row: Option<(String, Option<String>)> = con
        .query_row(
            "SELECT token_hash, expires_at FROM api_keys WHERE key_id = ?1",
            [key_id],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .optional()
        .map_err(err)?;
    let (old, expires) = row.ok_or_else(|| format!("key {key_id} not found"))?;
    check_overlap_collision(con, hash, key_id)?;
    let mut until = None;
    if let Some(seconds) = overlap {
        if crate::security::key_expired_at(&expires, now) {
            return Err(format!("key {key_id} has expired; rotate without overlap"));
        }
        let active: Option<i64> = con
            .query_row(
                "SELECT until FROM api_key_overlaps WHERE key_id = ?1 AND until > ?2",
                params![key_id, now],
                |r| r.get(0),
            )
            .optional()
            .map_err(err)?;
        if active.is_some() {
            return Err(format!(
                "key {key_id} already has an overlap; end it with goethe api keys end-overlap {key_id}, or rotate without --overlap"
            ));
        }
        let end = now + seconds;
        until = Some(expiry_end(&expires).map_or(end, |e| end.min(e)));
    }
    finish_expired(con, key_id, now)?;
    let before = sequence(con).map_err(err)?;
    con.execute(
        "UPDATE api_keys SET token_hash = ?1, raw_prefix = ?2, token = NULL WHERE key_id = ?3",
        params![hash, prefix, key_id],
    )
    .map_err(err)?;
    if let Some(end) = until {
        con.execute(
            "INSERT INTO api_key_overlaps (key_id, token_hash, until) VALUES (?1, ?2, ?3)",
            params![key_id, old, end],
        )
        .map_err(err)?;
        con.execute(
            "UPDATE credential_audit SET action = 'rotate_overlap', overlap_until = ?1 WHERE id > ?2 AND key_id = ?3 AND action = 'rotate'",
            params![end, before, key_id],
        )
        .map_err(err)?;
    }
    Ok(until)
}

pub(crate) fn replace_hash(home: &Path, key_id: &str, hash: &str, prefix: &str) -> Result<(), String> {
    let con = db::open(home).map_err(err)?;
    atomic(&con, || {
        replace(&con, key_id, hash, prefix, None, now(home)).map(|_| ())
    })?;
    crate::security::sync_api_keys_conf(home);
    Ok(())
}

pub(crate) fn finish_expired(con: &Connection, key_id: &str, now: i64) -> Result<(), String> {
    let until: Option<i64> = con
        .query_row(
            "SELECT until FROM api_key_overlaps WHERE key_id = ?1 AND until <= ?2",
            params![key_id, now],
            |r| r.get(0),
        )
        .optional()
        .map_err(err)?;
    if let Some(until) = until {
        end_overlap_row(con, key_id, "overlap_expire", until, None)?;
    }
    Ok(())
}

fn end_overlap_row(con: &Connection, key_id: &str, action: &str, until: i64, by: Option<&str>) -> Result<(), String> {
    let n = con
        .execute("DELETE FROM api_key_overlaps WHERE key_id = ?1", [key_id])
        .map_err(err)?;
    if n > 0 {
        let (admin, count): (Option<i64>, Option<i64>) = con
            .query_row(
                &format!("SELECT is_admin, {} FROM api_keys WHERE key_id = ?1", scope("api_keys")),
                [key_id],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()
            .map_err(err)?
            .unwrap_or((None, None));
        record(
            con,
            Event {
                credential: "api_key",
                key_id: Some(key_id),
                action,
                success: true,
                actor: by,
                model_count: count,
                overlap_until: Some(until),
            },
        )?;
        con.execute(
            "UPDATE credential_audit SET admin = ?1 WHERE id = (SELECT MAX(id) FROM credential_audit)",
            [admin],
        )
        .map_err(err)?;
    }
    Ok(())
}

pub fn end_overlap(home: &Path, key_id: &str) -> Result<(), String> {
    // End the previous secret now and keep the current one; ending an already ended overlap succeeds.
    let result = (|| {
        let con = db::open(home).map_err(err)?;
        atomic(&con, || {
            let exists: bool = con
                .query_row(
                    "SELECT EXISTS(SELECT 1 FROM api_keys WHERE key_id = ?1)",
                    [key_id],
                    |r| r.get(0),
                )
                .map_err(err)?;
            if !exists {
                return Err(format!("key {key_id} not found"));
            }
            let until: Option<i64> = con
                .query_row("SELECT until FROM api_key_overlaps WHERE key_id = ?1", [key_id], |r| {
                    r.get(0)
                })
                .optional()
                .map_err(err)?;
            if let Some(until) = until {
                let now = now(home);
                let by = actor();
                if until <= now {
                    end_overlap_row(&con, key_id, "overlap_expire", until, None)?;
                } else {
                    end_overlap_row(&con, key_id, "overlap_end", until, by.as_deref())?;
                }
            }
            Ok(())
        })?;
        crate::security::sync_api_keys_conf(home);
        Ok(())
    })();
    key_failure(home, "overlap_end", Some(key_id), result)
}

pub(crate) fn narrow_overlap(con: &Connection, key_id: &str, expires: &Option<String>) -> Result<(), String> {
    // A shortened original expiry permanently shortens the active overlap; extending the key later does not restore it.
    if let Some(end) = expiry_end(expires) {
        con.execute(
            "UPDATE api_key_overlaps SET until = MIN(until, ?1) WHERE key_id = ?2",
            params![end, key_id],
        )
        .map_err(err)?;
    }
    Ok(())
}

pub(crate) fn expire_overlaps(con: &Connection, home: &Path) -> Result<(), String> {
    // Persist elapsed overlaps so a later backward clock change cannot revive the previous secret.
    let now = now(home);
    let ids: Vec<String> = {
        let mut st = con
            .prepare("SELECT key_id FROM api_key_overlaps WHERE until <= ?1 LIMIT 100")
            .map_err(err)?;
        let rows = st.query_map([now], |r| r.get(0)).map_err(err)?;
        rows.collect::<rusqlite::Result<_>>().map_err(err)?
    };
    if ids.is_empty() {
        return Ok(());
    }
    con.execute_batch("BEGIN IMMEDIATE").map_err(err)?;
    let result = (|| {
        for id in &ids {
            finish_expired(con, id, now)?;
        }
        Ok(())
    })();
    match result {
        Ok(()) => con.execute_batch("COMMIT").map_err(|e| {
                rollback(con, false);
                err(e)
            }),
        Err(e) => {
            rollback(con, false);
            Err(e)
        }
    }
}

pub fn export_audit(home: &Path, output: &Path) -> Result<usize, String> {
    // Write a new 0600 JSON file atomically; never replace an existing file or follow a link at the destination.
    let db_path = home.join("state.db");
    let meta = std::fs::symlink_metadata(&db_path).map_err(|e| format!("cannot read {}: {e}", db_path.display()))?;
    let uid = unsafe { libc::geteuid() };
    if !meta.file_type().is_file() || meta.uid() != uid || meta.mode() & 0o077 != 0 {
        return Err(format!(
            "{} must be a regular file owned by you and private; fix it with chmod 600 {}",
            db_path.display(),
            db_path.display()
        ));
    }
    let con = db::open(home).map_err(err)?;
    let now = now(home);
    let mut events = Vec::new();
    atomic(&con, || {
        prune(&con, now)?;
        let mut st = con
            .prepare(
                "SELECT id, at, credential, key_id, action, result, actor, admin, model_count, overlap_until
                 FROM credential_audit WHERE at > ?1 ORDER BY id LIMIT ?2",
            )
            .map_err(err)?;
        let rows = st
            .query_map(params![now - AUDIT_MAX_AGE_SECS, AUDIT_MAX_EVENTS], |r| {
                let admin: Option<i64> = r.get(7)?;
                let count: Option<i64> = r.get(8)?;
                let overlap: Option<i64> = r.get(9)?;
                let mut scope = serde_json::Map::new();
                if let Some(a) = admin {
                    scope.insert("admin".into(), (a != 0).into());
                    scope.insert(
                        "models".into(),
                        match count {
                            Some(n) => serde_json::json!({"restricted": true, "count": n}),
                            None => serde_json::json!({"restricted": false}),
                        },
                    );
                } else if let Some(n) = count {
                    scope.insert("models".into(), serde_json::json!({"restricted": true, "count": n}));
                }
                if let Some(t) = overlap {
                    scope.insert("overlap_until".into(), t.into());
                }
                Ok(serde_json::json!({
                    "id": r.get::<_, i64>(0)?,
                    "time": r.get::<_, i64>(1)?,
                    "credential": r.get::<_, String>(2)?,
                    "key_id": r.get::<_, Option<String>>(3)?,
                    "action": r.get::<_, String>(4)?,
                    "result": r.get::<_, String>(5)?,
                    "actor": r.get::<_, Option<String>>(6)?,
                    "scope": scope,
                }))
            })
            .map_err(err)?;
        events = rows.collect::<rusqlite::Result<Vec<_>>>().map_err(err)?;
        Ok(())
    })?;
    let data = serde_json::to_vec_pretty(&serde_json::json!({
        "events": events,
        "max_age_seconds": AUDIT_MAX_AGE_SECS,
        "max_events": AUDIT_MAX_EVENTS,
    }))
    .map_err(err)?;
    write_new(output, &data).map_err(|e| format!("cannot write {}: {e}", output.display()))?;
    Ok(events.len())
}

pub(crate) fn prune(con: &Connection, now: i64) -> Result<(), String> {
    // One bounded batch, on a write or an export; there is no idle pruning loop.
    con.execute(
        "DELETE FROM credential_audit WHERE id IN (
           SELECT id FROM credential_audit WHERE at <= ?1 ORDER BY at LIMIT 100)",
        [now - AUDIT_MAX_AGE_SECS],
    )
    .map_err(err)?;
    con.execute(
        "DELETE FROM credential_audit WHERE id IN (
           SELECT id FROM credential_audit
           WHERE id <= (SELECT id FROM credential_audit ORDER BY id DESC LIMIT 1 OFFSET ?1)
           ORDER BY id LIMIT 100)",
        [AUDIT_MAX_EVENTS],
    )
    .map_err(err)?;
    Ok(())
}

fn write_new(output: &Path, data: &[u8]) -> std::io::Result<()> {
    // Publish a complete private file without replacing an existing destination.
    let dir = output.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or_else(|| Path::new("."));
    let tmp = dir.join(format!(".goethe-audit-{}.tmp", crate::security::random_hex(12)));
    let mut f = std::fs::OpenOptions::new().write(true).create_new(true).mode(0o600).open(&tmp)?;
    let result = (|| {
        f.write_all(data)?;
        f.sync_all()?;
        std::fs::hard_link(&tmp, output)
    })();
    let _ = std::fs::remove_file(&tmp);
    result?;
    if let Ok(d) = std::fs::File::open(dir) {
        let _ = d.sync_all();
    }
    Ok(())
}

#[cfg(test)]
#[path = "key_lifecycle_tests.rs"]
mod tests;
