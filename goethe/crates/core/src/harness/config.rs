// Harness adapter dispatch and checks for owned or conflicting provider entries.

use super::{grok, json, yaml, Harness};
use crate::launch::Served;
use crate::sha::digest_hex;
use std::collections::BTreeMap;
use std::path::Path;

pub(super) type Entries = BTreeMap<String, String>;

fn json_groups(h: Harness) -> &'static [&'static str] {
    if h == Harness::OpenCode {
        &["provider", "providers"]
    } else {
        &["providers"]
    }
}

pub(super) fn entries(h: Harness, raw: &str) -> Result<Entries, String> {
    // Only entry hashes are recorded in state, including when a user added inline credentials.
    let values = match h {
        Harness::OpenCode | Harness::Pi => {
            let mut out = BTreeMap::new();
            for group in json_groups(h) {
                if let Some(entry) = json::entry(raw, h == Harness::OpenCode, group)? {
                    out.insert(format!("{group}.goethe"), entry);
                }
            }
            out
        }
        Harness::GrokBuild => grok::entries(raw)?,
        Harness::Hermes => yaml::entry(raw)?
            .into_iter()
            .map(|entry| ("providers.goethe".into(), entry))
            .collect(),
    };
    Ok(values
        .into_iter()
        .map(|(key, value)| (key, digest_hex(value.as_bytes())))
        .collect())
}

pub(super) fn render(
    h: Harness,
    version: (u64, u64, u64),
    raw: &str,
    v1: &str,
    cred: &Path,
    models: &[Served],
    owned: &Entries,
) -> Result<(String, Entries), String> {
    // Existing entries can only be replaced when their source still matches the recorded ownership.
    let present = entries(h, raw)?;
    let mut updated = raw.to_owned();
    let owned_keys: Vec<_> = owned.keys().cloned().collect();
    let opencode_v2 = version.0 >= 2;
    let mut desired: Vec<String> = match h {
        Harness::OpenCode => vec![format!(
            "{}.goethe",
            if opencode_v2 { "providers" } else { "provider" }
        )],
        Harness::GrokBuild => Vec::new(),
        _ => vec!["providers.goethe".into()],
    };
    match h {
        Harness::OpenCode | Harness::Pi => {
            for group in json_groups(h) {
                let key = format!("{group}.goethe");
                let want = desired.contains(&key);
                if want || h == Harness::OpenCode {
                    check(&present, owned, &key)?;
                }
                let replacement = want.then(|| match h {
                    Harness::OpenCode => json::opencode(v1, cred, models, version),
                    _ => json::pi(v1, cred, models),
                });
                if want || owned.contains_key(&key) {
                    updated = json::edit(
                        &updated,
                        h == Harness::OpenCode,
                        group,
                        replacement.as_ref(),
                    )?;
                }
            }
        }
        Harness::GrokBuild => {
            let tables = grok::render(v1, cred, models)?;
            desired.extend(tables.keys().cloned());
            for key in desired.iter().chain(&owned_keys) {
                check(&present, owned, key)?;
            }
            updated = grok::edit(raw, &owned_keys, tables)?;
        }
        Harness::Hermes => {
            check(&present, owned, "providers.goethe")?;
            updated = yaml::edit(raw, Some(&yaml::render(v1, models, version >= (1, 1, 2))))?;
        }
    }
    let mut owned_after = entries(h, &updated)?;
    owned_after.retain(|key, _| desired.contains(key));
    if desired.len() != owned_after.len() {
        return Err("could not validate the generated harness configuration".into());
    }
    Ok((updated, owned_after))
}

fn check(present: &Entries, owned: &Entries, key: &str) -> Result<(), String> {
    if let Some(hash) = present.get(key) {
        if owned.get(key) != Some(hash) {
            return Err(format!(
                "existing harness entry {key} is unmanaged or has been edited"
            ));
        }
    }
    Ok(())
}

pub(super) fn cleanup(h: Harness, raw: &str, remove: &[String]) -> Result<String, String> {
    // Only entries whose content still matches the connection record are passed to the adapters.
    if remove.is_empty() {
        return Ok(raw.to_owned());
    }
    let updated = match h {
        Harness::OpenCode | Harness::Pi => {
            let mut result = raw.to_owned();
            for key in remove {
                let (group, _) = key.split_once('.').unwrap();
                result = json::edit(&result, h == Harness::OpenCode, group, None)?;
            }
            result
        }
        Harness::GrokBuild => grok::edit(raw, remove, BTreeMap::new())?,
        Harness::Hermes => yaml::edit(raw, None)?,
    };
    entries(h, &updated)?;
    Ok(updated)
}
