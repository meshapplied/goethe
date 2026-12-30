// Hermes provider discovery and narrow YAML source edits.

use crate::launch::Served;
use serde_yaml_ng::Value;
use std::ops::Range;

struct Provider {
    insert_at: usize,
    indent: usize,
    entry: Option<Range<usize>>,
    empty_mapping: Option<Range<usize>>,
}

fn layout(raw: &str) -> Result<Option<Provider>, String> {
    // YAML is parsed first and only a block mapping with identifiable source spans is edited.
    let config: Value = serde_yaml_ng::from_str(raw).map_err(|e| match e.location() {
        Some(at) => format!(
            "invalid Hermes YAML at line {}, column {}",
            at.line(),
            at.column()
        ),
        None => "invalid Hermes YAML".into(),
    })?;
    if config.is_null()
        && raw
            .lines()
            .all(|l| l.trim().is_empty() || l.trim_start().starts_with('#'))
    {
        return Ok(None);
    }
    let root = config.as_mapping().ok_or("Hermes YAML must be a mapping")?;
    let Some(providers) = root.get("providers") else {
        if raw.trim_start().starts_with('{')
            || raw.lines().any(|l| matches!(l.trim(), "---" | "..."))
        {
            return Err("Hermes config uses an unsupported YAML layout".into());
        }
        return Ok(None);
    };
    if !providers.is_null() && !providers.is_mapping() {
        return Err("Hermes 'providers' must be a mapping".into());
    }
    let mut at = 0;
    let mut lines = raw.split_inclusive('\n').map(|line| {
        let start = at;
        at += line.len();
        (start, line)
    });
    let (header, line) = lines
        .find(|(_, line)| key(line) == Some("providers"))
        .ok_or("Hermes 'providers' must use an identifiable block mapping")?;
    if line.starts_with(char::is_whitespace) {
        return Err("Hermes 'providers' must be a top-level block".into());
    }
    let colon = line.find(':').unwrap() + 1;
    let tail = &line[colon..];
    let suffix = tail.trim_start();
    let empty_mapping = if suffix.starts_with("{}") {
        let start = header + colon + tail.len() - suffix.len();
        Some(start..start + 2)
    } else if suffix.is_empty() || suffix.starts_with('#') {
        None
    } else {
        return Err("Hermes 'providers' must use a block mapping".into());
    };
    let mut indent = None;
    let mut entry = None;
    let mut active = false;
    for (start, line) in lines {
        let stripped = line.trim_start();
        if stripped.is_empty() || stripped.starts_with('#') {
            continue;
        }
        let spaces = line.len() - stripped.len();
        if spaces == 0 {
            break;
        }
        let level = *indent.get_or_insert(spaces);
        if spaces == level {
            active = key(stripped) == Some("goethe");
            if active {
                entry = Some(start..start + line.len());
            }
        } else if active {
            entry.as_mut().unwrap().end = start + line.len();
        }
    }
    if providers.get("goethe").is_some() != entry.is_some() {
        return Err("Hermes 'goethe' provider uses an unsupported YAML layout".into());
    }
    Ok(Some(Provider {
        insert_at: header + line.len(),
        indent: indent.unwrap_or(2),
        entry,
        empty_mapping,
    }))
}

fn key(line: &str) -> Option<&str> {
    // Plain keys and both ordinary quoted forms are recognized.
    let (name, _) = line.split_once(':')?;
    Some(name.trim_end().trim_matches(['"', '\'']))
}

pub(super) fn entry(raw: &str) -> Result<Option<String>, String> {
    Ok(layout(raw)?.and_then(|p| p.entry.map(|span| raw[span].to_owned())))
}

pub(super) fn render(v1: &str, models: &[Served], native: bool) -> String {
    let mut block = format!(
        "goethe:\n  api: {}\n  key_env: GOETHE_HERMES_API_KEY\n  transport: chat_completions\n",
        serde_json::json!(v1)
    );
    if native {
        block.push_str("  discover_models: true\n");
    }
    block.push_str("  models:\n");
    for model in models {
        block.push_str(&format!(
            "    {}:\n      context_length: {}\n",
            serde_json::json!(model.model),
            model.ctx
        ));
    }
    block
}

pub(super) fn edit(raw: &str, replacement: Option<&str>) -> Result<String, String> {
    // The existing providers header, surrounding comments, and sibling entries are retained.
    let mut updated = raw.to_owned();
    let Some(p) = layout(raw)? else {
        if let Some(block) = replacement {
            if !updated.is_empty() && !updated.ends_with('\n') {
                updated.push('\n');
            }
            updated.push_str("providers:\n");
            updated.push_str(&indent(block, 2));
        }
        return Ok(updated);
    };
    match (p.entry, replacement) {
        (Some(span), Some(block)) => updated.replace_range(span, &indent(block, p.indent)),
        (Some(span), None) => updated.replace_range(span, ""),
        (None, Some(block)) => {
            let suffix = if raw[..p.insert_at].ends_with('\n') {
                ""
            } else {
                "\n"
            };
            updated.insert_str(p.insert_at, &format!("{suffix}{}", indent(block, p.indent)));
            if let Some(span) = p.empty_mapping {
                updated.replace_range(span, "");
            }
        }
        (None, None) => {}
    }
    Ok(updated)
}

fn indent(block: &str, spaces: usize) -> String {
    let pad = " ".repeat(spaces);
    block
        .split_inclusive('\n')
        .map(|line| format!("{pad}{line}"))
        .collect()
}
