// Grok Build scoped auth-provider and static model tables.

use super::{out_limit, shell_quote};
use crate::launch::Served;
use std::collections::BTreeMap;
use std::path::Path;
use toml_edit::{DocumentMut, Item, Table, Value};

pub fn grok_slug(model_id: &str) -> String {
    let mut slug = String::from("goethe-");
    let mut prev_dash = false;
    for ch in model_id.chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash {
            slug.push('-');
            prev_dash = true;
        }
    }
    slug.trim_end_matches('-').to_string()
}

fn parse(raw: &str) -> Result<DocumentMut, String> {
    // TOML values are excluded from diagnostics because Grok permits inline credentials.
    raw.parse().map_err(|_| "invalid Grok Build TOML".into())
}

pub(super) fn entries(raw: &str) -> Result<BTreeMap<String, String>, String> {
    let doc = parse(raw)?;
    let mut entries = BTreeMap::new();
    for group in ["auth_provider", "model"] {
        let Some(item) = doc.get(group) else { continue };
        let table = item
            .as_table_like()
            .ok_or_else(|| format!("Grok Build '{group}' must be a table"))?;
        for (name, value) in table.iter() {
            if (group == "auth_provider" && name == "goethe")
                || (group == "model" && (name == "goethe" || name.starts_with("goethe-")))
            {
                entries.insert(format!("{group}.{name}"), value.to_string());
            }
        }
    }
    Ok(entries)
}

pub(super) fn render(
    v1: &str,
    cred: &Path,
    models: &[Served],
) -> Result<BTreeMap<String, Table>, String> {
    let mut auth = Table::new();
    auth.insert(
        "command",
        Item::Value(Value::from(format!(
            "cat {}",
            shell_quote(&cred.display().to_string())
        ))),
    );
    let mut tables = BTreeMap::from([("auth_provider.goethe".to_string(), auth)]);
    for model in models {
        let mut table = Table::new();
        table.insert("model", toml_edit::value(&model.model));
        table.insert("base_url", toml_edit::value(v1));
        table.insert("name", toml_edit::value(format!("Goethe: {}", model.model)));
        table.insert("auth_provider", toml_edit::value("goethe"));
        table.insert("api_backend", toml_edit::value("chat_completions"));
        table.insert(
            "context_window",
            toml_edit::value(
                i64::try_from(model.ctx).map_err(|_| "model context exceeds TOML integer range")?,
            ),
        );
        table.insert(
            "max_completion_tokens",
            toml_edit::value(out_limit(model.ctx) as i64),
        );
        let key = format!("model.{}", grok_slug(&model.model));
        if tables.insert(key.clone(), table).is_some() {
            return Err(format!(
                "approved model ids collide on Grok Build config table {key}"
            ));
        }
    }
    Ok(tables)
}

pub(super) fn edit(
    raw: &str,
    remove: &[String],
    mut add: BTreeMap<String, Table>,
) -> Result<String, String> {
    // Table positions and comments outside the entries are retained by the TOML editor.
    let mut doc = parse(raw)?;
    for group in ["auth_provider", "model"] {
        let has_new = add.keys().any(|k| k.starts_with(&format!("{group}.")));
        if doc.get(group).is_none() {
            if !has_new {
                continue;
            }
            let mut table = Table::new();
            table.set_implicit(true);
            doc.as_table_mut().insert(group, Item::Table(table));
        }
        let table = doc[group]
            .as_table_like_mut()
            .ok_or_else(|| format!("Grok Build '{group}' must be a table"))?;
        for key in remove {
            if let Some((g, name)) = key.split_once('.') {
                if g == group && !add.contains_key(key) {
                    table.remove(name);
                }
            }
        }
        for key in add
            .keys()
            .filter(|k| k.starts_with(&format!("{group}.")))
            .cloned()
            .collect::<Vec<_>>()
        {
            let (_, name) = key.split_once('.').unwrap();
            let mut entry = add.remove(&key).unwrap();
            if let Some(old) = table.get(name).and_then(Item::as_table) {
                if let Some(position) = old.position() {
                    entry.set_position(position);
                }
                entry.decor_mut().clone_from(old.decor());
            }
            table.insert(name, Item::Table(entry));
        }
    }
    Ok(doc.to_string())
}
