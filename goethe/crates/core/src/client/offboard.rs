// Node-local preview and application of a workspace member's offboarding.

use super::remote;
use crate::{db, key_lifecycle, security};
use goethe_proto::WorkspaceApiKey;
use rusqlite::{Connection, OpenFlags, OptionalExtension};
use serde::Serialize;
use std::collections::BTreeSet;
use std::path::Path;

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Grant {
    pub key_id: String,
    pub kind: String,
    pub cap: String,
    pub user_id: String,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Credential {
    pub key_id: String,
    pub credential: String,
    pub action: &'static str,
    pub public_share: bool,
}

#[derive(Debug, Serialize)]
pub struct Report {
    pub user_id: String,
    pub applied: bool,
    pub trust: Vec<Grant>,
    pub credentials: Vec<Credential>,
    pub trust_added_for_others: Vec<Grant>,
    pub unattributed_local_keys: Vec<String>,
    pub workspace_membership: &'static str,
    pub other_nodes: &'static str,
    pub workspace_encryption: &'static str,
}

fn grant(t: &goethe_proto::TrustEntry) -> Grant {
    Grant {
        key_id: t.key_id.clone(),
        kind: t.kind.name().to_string(),
        cap: t.cap.name().to_string(),
        user_id: t.user_id.clone(),
    }
}

fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}

fn table(con: &Connection, name: &str) -> Result<bool, String> {
    con.query_row(
        "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?1)",
        [name],
        |r| r.get(0),
    )
    .map_err(err)
}

fn strings(con: &Connection, sql: &str, args: impl rusqlite::Params) -> Result<Vec<String>, String> {
    con.prepare(sql)
        .and_then(|mut st| st.query_map(args, |r| r.get(0))?.collect())
        .map_err(err)
}

pub fn run(home: &Path, user_id: &str, selected: &[String], apply: bool) -> Result<Report, String> {
    // Preview by default. Applying removes this user's console grants and only the credentials the administrator selected.
    if user_id.is_empty() || user_id.len() > 256 || user_id.chars().any(char::is_control) {
        return Err("user id must be 1 to 256 printable characters".into());
    }
    let stored = remote::load(home)?;
    let path = home.join("state.db");
    let con = if path.exists() {
        Some(
            Connection::open_with_flags(
                &path,
                OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
            )
            .map_err(err)?,
        )
    } else {
        None
    };
    let actor = format!("user:{user_id}");
    let share = crate::public_share::load(home).filter(|s| s.active_at(crate::sys::unix_secs()));
    let public = |id: &str| {
        share
            .as_ref()
            .is_some_and(|s| s.keys.iter().any(|k| k == id) || s.grants.iter().any(|g| g.key == id))
    };
    let selected: BTreeSet<&str> = selected.iter().map(String::as_str).collect();
    let mut report = Report {
        user_id: user_id.to_string(),
        applied: false,
        trust: stored.trust.iter().filter(|t| t.user_id == user_id).map(grant).collect(),
        credentials: Vec::new(),
        trust_added_for_others: stored
            .trust
            .iter()
            .filter(|t| t.user_id != user_id && (t.added_by == user_id || stored.trust.iter().any(|m| m.user_id == user_id && m.key_id == t.added_by)))
            .map(grant)
            .collect(),
        unattributed_local_keys: Vec::new(),
        workspace_membership: "managed in the console; this command changes only this node",
        other_nodes: "not confirmed; run offboarding on each node and remove the member in the console; offline nodes apply workspace changes after reconnecting",
        workspace_encryption: "unchanged; rotate the workspace encryption key separately in the console",
    };
    let mut known = !report.trust.is_empty() || stored.log.iter().any(|l| l.user_id == user_id);
    let mut previously_revoked = BTreeSet::new();
    if let Some(con) = &con {
        let tx = con.unchecked_transaction().map_err(err)?;
        let has_audit = table(&tx, "credential_audit")?;
        let local_ids = strings(&tx, "SELECT key_id FROM api_keys ORDER BY key_id", [])?;
        for id in local_ids {
            let creator: Option<String> = if has_audit {
                tx.query_row(
                    "SELECT actor FROM credential_audit WHERE credential = 'api_key' AND key_id = ?1 AND action = 'create' AND result = 'success' ORDER BY id LIMIT 1",
                    [&id],
                    |r| r.get::<_, Option<String>>(0),
                )
                .optional()
                .map_err(err)?
                .flatten()
            } else {
                None
            };
            if creator.as_deref() == Some(actor.as_str()) {
                known = true;
                let action = if selected.contains(id.as_str()) {
                    "revoke"
                } else {
                    "keep"
                };
                report.credentials.push(Credential {
                    public_share: public(&id),
                    key_id: id,
                    credential: "api_key".into(),
                    action,
                });
            } else if creator.is_none() {
                report.unattributed_local_keys.push(id);
            }
        }
        if table(&tx, "workspace_api_keys")? {
            for raw in strings(&tx, "SELECT record FROM workspace_api_keys ORDER BY key_id", [])? {
                let k: WorkspaceApiKey = serde_json::from_str(&raw).map_err(err)?;
                if k.user_id == user_id {
                    known = true;
                    let action = if selected.contains(k.key_id.as_str()) {
                        "revoke"
                    } else {
                        "expires_at_next_workspace_key_update"
                    };
                    report.credentials.push(Credential {
                        public_share: public(&k.key_id),
                        key_id: k.key_id,
                        credential: "workspace_api_key".into(),
                        action,
                    });
                }
            }
        }
        if has_audit {
            previously_revoked.extend(strings(
                &tx,
                "SELECT DISTINCT c.key_id FROM credential_audit c
                 WHERE c.key_id IS NOT NULL AND c.result = 'success'
                 AND ((c.credential = 'api_key' AND c.action = 'create' AND c.actor = ?1)
                   OR (c.credential = 'workspace_api_key' AND c.actor = ?1))",
                [&actor],
            )?);
            known |= !previously_revoked.is_empty();
            let audited: bool = tx
                .query_row(
                    "SELECT EXISTS(SELECT 1 FROM credential_audit WHERE credential = 'member' AND key_id = ?1 AND action = 'offboard' AND result = 'success')",
                    [user_id],
                    |r| r.get(0),
                )
                .map_err(err)?;
            known |= audited;
        }
        for id in &selected {
            let matches = report.credentials.iter().filter(|c| c.key_id == *id).count();
            if matches > 1 {
                return Err(format!(
                    "key id {id} names both a local and a workspace key; nothing was changed"
                ));
            }
            if matches == 0 {
                let workspace_exists = if table(&tx, "workspace_api_keys")? {
                    tx.query_row(
                        "SELECT EXISTS(SELECT 1 FROM workspace_api_keys WHERE key_id = ?1)",
                        [id],
                        |r| r.get::<_, bool>(0),
                    )
                    .map_err(err)?
                } else {
                    false
                };
                let exists: bool = tx
                    .query_row("SELECT EXISTS(SELECT 1 FROM api_keys WHERE key_id = ?1)", [id], |r| {
                        r.get(0)
                    })
                    .map_err(err)?;
                if exists || workspace_exists || !previously_revoked.contains(*id) {
                    return Err(format!(
                        "key {id} is not a credential recorded for user {user_id}; nothing was changed"
                    ));
                }
                report.credentials.push(Credential {
                    key_id: (*id).to_string(),
                    credential: "previous".into(),
                    action: "already_revoked",
                    public_share: false,
                });
            }
        }
    } else if !selected.is_empty() {
        return Err("no state database; none of the selected keys can be revoked".into());
    }
    drop(con);
    if !known {
        return Err(format!(
            "no credentials or trust recorded for user {user_id} on this node"
        ));
    }
    if !apply {
        return Ok(report);
    }

    remote::remove_member(home, user_id, crate::sys::unix_ms())?;
    let mut errors = Vec::new();
    for c in report.credentials.iter().filter(|c| c.action == "revoke") {
        let result = if c.credential == "api_key" {
            security::revoke_key(home, &c.key_id)
        } else {
            revoke_workspace(home, &c.key_id, user_id)
        };
        if let Err(e) = result {
            errors.push(format!("{}: {e}", c.key_id));
        }
    }
    let con = db::open(home).map_err(err)?;
    let who = key_lifecycle::actor();
    key_lifecycle::record(
        &con,
        key_lifecycle::Event {
            credential: "member",
            key_id: Some(user_id),
            action: "offboard",
            success: errors.is_empty(),
            actor: who.as_deref(),
            model_count: None,
            overlap_until: None,
        },
    )?;
    if !errors.is_empty() {
        return Err(format!(
            "offboarding is incomplete; rerun the same command to retry: {}",
            errors.join(", ")
        ));
    }
    report.applied = true;
    Ok(report)
}

fn revoke_workspace(home: &Path, key_id: &str, user_id: &str) -> Result<(), String> {
    // Remove a selected workspace key on this node and keep a tombstone, so a later heartbeat cannot restore it.
    let con = db::open(home).map_err(err)?;
    key_lifecycle::atomic(&con, || {
        let raw: Option<String> = con
            .query_row(
                "SELECT record FROM workspace_api_keys WHERE key_id = ?1",
                [key_id],
                |r| r.get(0),
            )
            .optional()
            .map_err(err)?;
        let Some(raw) = raw else { return Ok(()) };
        let k: WorkspaceApiKey = serde_json::from_str(&raw).map_err(err)?;
        if k.user_id != user_id {
            return Err("workspace key changed signer; nothing was revoked".into());
        }
        con.execute(
            "INSERT OR IGNORE INTO workspace_api_keys_revoked (key_id) VALUES (?1)",
            [key_id],
        )
        .map_err(err)?;
        con.execute("DELETE FROM workspace_api_keys WHERE key_id = ?1", [key_id])
            .map_err(err)?;
        key_lifecycle::record(
            &con,
            key_lifecycle::Event {
                credential: "workspace_api_key",
                key_id: Some(key_id),
                action: "revoke",
                success: true,
                actor: key_lifecycle::actor().as_deref(),
                model_count: super::wskeys::model_count(&k),
                overlap_until: None,
            },
        )
    })
}
