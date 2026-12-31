// Persistent harness connect, disconnect, and recovery operations.

use super::{
    config, env_path_with, files, parse_semver, probe, probe_version, state, ConnectOutcome,
    ConnectionRecord, DisconnectOutcome, Harness, SkippedModel,
};
use crate::launch::{self, Served};
use crate::security;
use files::Snapshot;
use rusqlite::Connection;
use state::{load_state, save_state, State};
use std::ffi::OsString;
use std::path::{Path, PathBuf};

fn select_models(
    h: Harness,
    served: Vec<Served>,
    requested_models: Option<&[String]>,
) -> Result<(Vec<Served>, Vec<SkippedModel>), String> {
    // The local served metadata is used for model selection and for harness context limits.
    if served.is_empty() {
        return Err("no models are currently loaded: run goethe load <model> first".to_string());
    }

    let chosen: Vec<Served> = match requested_models {
        Some(req) if !req.is_empty() => {
            let mut out = Vec::new();
            for id in req {
                let found = served.iter().find(|s| s.model == *id).ok_or_else(|| {
                    format!(
                        "model '{id}' is not loaded; loaded models: {}",
                        served
                            .iter()
                            .map(|s| s.model.as_str())
                            .collect::<Vec<_>>()
                            .join(", ")
                    )
                })?;
                if !out.iter().any(|x: &Served| x.model == found.model) {
                    out.push(found.clone());
                }
            }
            out
        }
        _ => served,
    };
    let mut skipped_models = Vec::new();
    let chosen = if let Some(min_ctx) = h.min_context() {
        let mut ok = Vec::new();
        for s in chosen {
            if s.ctx < min_ctx {
                skipped_models.push(SkippedModel {
                    model: s.model,
                    context: s.ctx,
                    min_context: min_ctx,
                });
            } else {
                ok.push(s);
            }
        }
        if ok.is_empty() {
            let detail = skipped_models
                .iter()
                .map(|s| {
                    format!(
                        "{} (context {} < minimum {})",
                        s.model, s.context, s.min_context
                    )
                })
                .collect::<Vec<_>>()
                .join(", ");
            return Err(format!(
                "no loaded model meets {} minimum context of {} tokens; skipped: {}",
                h.display_name(),
                min_ctx,
                detail
            ));
        }
        ok
    } else {
        chosen
    };
    if chosen.iter().any(|m| {
        m.model.is_empty()
            || m.model
                .chars()
                .any(|c| c == ',' || c.is_whitespace() || c.is_control())
    }) {
        return Err("loaded model id cannot be represented in a scoped harness key".into());
    }
    Ok((chosen, skipped_models))
}

pub fn connect(
    goethe_home: &Path,
    user_home: &Path,
    h: Harness,
    requested: Option<&[String]>,
) -> Result<ConnectOutcome, String> {
    let version = probe_version(h)?;
    let endpoint = probe::local_endpoint(goethe_home)?;
    let served = launch::loaded_for_harness(goethe_home);
    connect_with_env(
        goethe_home,
        user_home,
        h,
        requested,
        version,
        endpoint,
        served,
        true,
        &|name| std::env::var_os(name),
    )
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn connect_with(
    goethe_home: &Path,
    user_home: &Path,
    h: Harness,
    requested: Option<&[String]>,
    version: String,
    endpoint: String,
    served: Vec<Served>,
    verify: bool,
) -> Result<ConnectOutcome, String> {
    connect_with_env(
        goethe_home,
        user_home,
        h,
        requested,
        version,
        endpoint,
        served,
        verify,
        &|_| None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn connect_with_env(
    goethe_home: &Path,
    user_home: &Path,
    h: Harness,
    requested: Option<&[String]>,
    version: String,
    endpoint: String,
    served: Vec<Served>,
    verify: bool,
    env: &dyn Fn(&str) -> Option<OsString>,
) -> Result<ConnectOutcome, String> {
    // The complete adapter edits are prepared and validated before the scoped credential is created.
    let version = probe::supported_version(h, &version)?;
    probe::validate_endpoint(&endpoint)?;
    let cfg_path =
        std::path::absolute(h.config_path_with(user_home, env)).map_err(|e| e.to_string())?;
    let cred_path = std::path::absolute(h.cred_path_with(goethe_home, user_home, env))
        .map_err(|e| e.to_string())?;
    if cfg_path.to_str().is_none() || cred_path.to_str().is_none() {
        return Err("harness config and credential paths must be UTF-8".into());
    }
    if h == Harness::Hermes && env(h.env_var()).is_some() {
        return Err(format!("{} is already set in the environment", h.env_var()));
    }
    let _lock = files::lock(goethe_home)?;
    let mut con = state::write_connection(goethe_home)?;
    let mut state = load_state(&con)?;
    let interrupted = state.get(h.id()).filter(|r| r.status != "active").cloned();
    let recovered_scope = if let Some(record) = interrupted.as_ref() {
        let prior = record.previous.as_deref().unwrap_or(record);
        let scope = state::approved_scope(&con, prior)?;
        match recover_pending(h, &mut con, &mut state, record) {
            Ok(true) => security::sync_api_keys_conf(goethe_home),
            Ok(false) => {
                disconnect_locked(goethe_home, user_home, h, &mut con, &mut state)?;
            }
            Err(error) => {
                disconnect_locked(goethe_home, user_home, h, &mut con, &mut state).map_err(
                    |cleanup| format!("{error}; harness cleanup must be retried: {cleanup}"),
                )?;
                return Err(error);
            }
        }
        Some(scope)
    } else {
        None
    };
    let previous = state.get(h.id()).cloned();
    let prior_scope = previous
        .as_ref()
        .map(|r| state::approved_scope(&con, r))
        .transpose()?
        .or(recovered_scope);
    let approved = requested
        .filter(|ids| !ids.is_empty())
        .or(prior_scope.as_deref());
    if approved.is_some_and(<[String]>::is_empty) {
        return Err("previous harness key approval is empty; specify --models explicitly".into());
    }
    let (mut models, skipped_models) = select_models(h, served, approved)?;
    models.sort_unstable_by(|a, b| a.model.cmp(&b.model));
    let model_ids: Vec<String> = models.iter().map(|m| m.model.clone()).collect();

    if let Some(record) = &previous {
        if cfg_path != Path::new(&record.config_path) || cred_path != Path::new(&record.cred_path) {
            return Err(format!(
                "{} config location changed; disconnect the previous connection first",
                h.display_name()
            ));
        }
    }

    let cfg = Snapshot::read(&cfg_path)?;
    let cred = Snapshot::read(&cred_path)?;
    check_companion_config(h, user_home, &cfg_path, env)?;
    let empty = config::Entries::new();
    let owned = previous.as_ref().map(|r| &r.entries).unwrap_or(&empty);
    let version_tuple = parse_semver(&version).unwrap();
    let (updated_cfg, entries) = config::render(
        h,
        version_tuple,
        cfg.text(),
        &format!("{endpoint}/v1"),
        &cred_path,
        &models,
        owned,
    )?;
    let current_token = files::credential(h, &cred)?;
    let previous_hash = previous.as_ref().and_then(|r| r.credential_hash.as_deref());
    if let Some(token) = current_token.as_deref() {
        let current_hash = security::token_hash(token);
        if previous_hash != Some(current_hash.as_str()) {
            return Err(format!(
                "existing harness credential at {} is unmanaged or has been edited",
                cred_path.display()
            ));
        }
    }

    if verify {
        probe::verify_gateway(&endpoint)?;
    }
    let aliases = state::scoped_aliases(&con, &model_ids)?;
    let check_models = |token: &str| {
        if verify {
            probe::verify_models(&endpoint, token, &model_ids, &aliases)
        } else {
            Ok(())
        }
    };

    let scope = model_ids.join(",");
    let can_reuse = match (previous.as_ref(), current_token.as_deref()) {
        (Some(old), Some(token)) if old.models == model_ids && cfg.text() == updated_cfg => {
            state::usable_key(&con, &old.key_id, token, &scope)?
        }
        _ => false,
    };
    let (key_id, reused_key) = if can_reuse {
        let mut old = previous.unwrap();
        check_models(current_token.as_deref().unwrap())?;
        cred.replace(&cred_path, cred.content.as_deref(), true)?;
        old.version.clone_from(&version);
        state.insert(h.id().into(), old.clone());
        save_state(&con, &state)?;
        (old.key_id, true)
    } else {
        let token = security::new_token();
        let credential_hash = security::token_hash(&token);
        let mut record = ConnectionRecord {
            harness: h.id().into(),
            version: version.clone(),
            key_id: String::new(),
            endpoint: endpoint.clone(),
            models: model_ids.clone(),
            config_path: cfg_path.display().to_string(),
            cred_path: cred_path.display().to_string(),
            owned_keys: entries.keys().cloned().collect(),
            status: "pending".into(),
            entries,
            credential_hash: Some(credential_hash),
            created_config_hash: if cfg.content.is_none()
                || previous
                    .as_ref()
                    .and_then(|r| r.created_config_hash.as_deref())
                    == Some(crate::sha::digest_hex(cfg.text().as_bytes()).as_str())
            {
                Some(crate::sha::digest_hex(updated_cfg.as_bytes()))
            } else {
                None
            },
            created_credential: cred.content.is_none()
                || previous.as_ref().is_some_and(|r| r.created_credential),
            previous: previous.map(Box::new),
        };
        state::begin(&mut con, &mut state, &mut record, &token, scope)?;
        if let Err(e) = check_models(&token) {
            state::cancel(&mut con, &mut state, &record)
                .map_err(|cleanup| format!("{e}; cannot roll back harness key: {cleanup}"))?;
            return Err(e);
        }
        let applied = (|| {
            let credential = files::credential_text(h, &cred, Some(&token));
            cred.replace(&cred_path, credential.as_deref(), true)?;
            cfg.replace(&cfg_path, Some(&updated_cfg), false)?;
            state::activate(&mut con, &mut state, &record)
        })();
        if let Err(e) = applied {
            return match disconnect_locked(goethe_home, user_home, h, &mut con, &mut state) {
                Ok(_) => Err(e),
                Err(cleanup) => Err(format!("{e}; harness cleanup must be retried: {cleanup}")),
            };
        }
        security::sync_api_keys_conf(goethe_home);
        (record.key_id, false)
    };
    Ok(ConnectOutcome {
        harness: h.id().into(),
        version,
        endpoint,
        key_id,
        models: model_ids,
        skipped_models,
        config_path: cfg_path.display().to_string(),
        cred_path: cred_path.display().to_string(),
        reused_key,
    })
}

fn recover_pending(
    h: Harness,
    con: &mut Connection,
    state: &mut State,
    record: &ConnectionRecord,
) -> Result<bool, String> {
    // When both files match one side of the journal, that connection can be recovered without deleting its credential.
    if record.status != "pending" || record.entries.is_empty() {
        return Ok(false);
    }
    let cfg = Snapshot::read(Path::new(&record.config_path))?;
    let cred = Snapshot::read(Path::new(&record.cred_path))?;
    let entries = config::entries(h, cfg.text())?;
    let credential = files::credential(h, &cred)?;
    let matches = |r: &ConnectionRecord, other: Option<&ConnectionRecord>| {
        r.entries
            .iter()
            .all(|(key, hash)| entries.get(key) == Some(hash))
            && other.is_none_or(|other| {
                other
                    .entries
                    .keys()
                    .all(|key| r.entries.contains_key(key) || !entries.contains_key(key))
            })
            && credential.as_deref().is_some_and(|token| {
                r.credential_hash.as_deref() == Some(security::token_hash(token).as_str())
            })
    };
    if matches(record, record.previous.as_deref())
        && state::usable_key(
            con,
            &record.key_id,
            credential.as_deref().unwrap(),
            &record.models.join(","),
        )?
    {
        state::activate(con, state, record)?;
        return Ok(true);
    }
    if record
        .previous
        .as_ref()
        .is_some_and(|r| matches(r, Some(record)))
    {
        state::cancel(con, state, record)?;
        return Ok(true);
    }
    Ok(false)
}

fn check_companion_config(
    h: Harness,
    user_home: &Path,
    config_path: &Path,
    env: &dyn Fn(&str) -> Option<OsString>,
) -> Result<(), String> {
    // A competing provider in OpenCode's other merged global file is left untouched.
    if h == Harness::OpenCode {
        if let Some(inline) = env("OPENCODE_CONFIG_CONTENT").and_then(|v| v.into_string().ok()) {
            if !config::entries(h, &inline)?.is_empty() {
                return Err("Goethe provider already exists in OPENCODE_CONFIG_CONTENT".into());
            }
        }
    }
    if h == Harness::OpenCode && env_path_with(env, "OPENCODE_CONFIG").is_none() {
        let primary = h.config_path_with(user_home, env);
        let companion = if primary.extension().is_some_and(|ext| ext == "jsonc") {
            "json"
        } else {
            "jsonc"
        };
        let companion = std::path::absolute(config_path.with_extension(companion))
            .map_err(|e| e.to_string())?;
        if !config::entries(h, Snapshot::read(&companion)?.text())?.is_empty() {
            return Err(format!(
                "Goethe provider already exists in {}",
                companion.display()
            ));
        }
    }
    Ok(())
}

pub fn disconnect(
    goethe_home: &Path,
    user_home: &Path,
    h: Harness,
) -> Result<DisconnectOutcome, String> {
    let _lock = files::lock(goethe_home)?;
    let mut con = state::write_connection(goethe_home)?;
    let mut state = load_state(&con)?;
    disconnect_locked(goethe_home, user_home, h, &mut con, &mut state)
}

fn disconnect_locked(
    goethe_home: &Path,
    user_home: &Path,
    h: Harness,
    con: &mut Connection,
    state: &mut State,
) -> Result<DisconnectOutcome, String> {
    // Revocation and retry state are committed first, so broken client files cannot keep a key active.
    let Some(mut record) = state.get(h.id()).cloned() else {
        return Ok(DisconnectOutcome {
            harness: h.id().into(),
            key_id: String::new(),
            key_revoked: false,
            config_path: h.config_path(user_home).display().to_string(),
            removed_entries: Vec::new(),
            preserved_entries: Vec::new(),
        });
    };
    let revoked = state::revoke(con, state, &mut record)?;
    security::sync_api_keys_conf(goethe_home);
    let mut removed_entries = Vec::new();
    let mut preserved_entries = Vec::new();
    let cfg_path = Path::new(&record.config_path);
    let cred_path = if record.cred_path.is_empty() {
        h.cred_path(goethe_home, user_home)
    } else {
        PathBuf::from(&record.cred_path)
    };
    let cred = Snapshot::read(&cred_path)?;
    if let Some(token) = files::credential(h, &cred)? {
        let hash = security::token_hash(&token);
        if record.owns_credential(&hash) {
            let cleaned = files::credential_text(h, &cred, None)
                .filter(|text| !text.is_empty() || !record.credential_file_was_created());
            cred.replace(&cred_path, cleaned.as_deref(), true)?;
        } else {
            preserved_entries.push(cred_path.display().to_string());
        }
    }
    let cfg = Snapshot::read(cfg_path)?;
    if cfg.content.is_some() {
        for (key, hash) in config::entries(h, cfg.text())? {
            if record.owns_entry(&key, &hash) {
                removed_entries.push(key);
            } else if record.owned_keys.contains(&key)
                || record
                    .previous
                    .as_ref()
                    .is_some_and(|r| r.owned_keys.contains(&key))
            {
                preserved_entries.push(key);
            }
        }
        let cleaned = config::cleanup(h, cfg.text(), &removed_entries)?;
        let remove_file = record.owns_config_file(&crate::sha::digest_hex(cfg.text().as_bytes()));
        cfg.replace(cfg_path, (!remove_file).then_some(cleaned.as_str()), false)?;
    }

    state.remove(h.id());
    save_state(con, state)?;
    Ok(DisconnectOutcome {
        harness: h.id().into(),
        key_id: record.key_id,
        key_revoked: revoked,
        config_path: record.config_path,
        removed_entries,
        preserved_entries,
    })
}
