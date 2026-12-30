// Format-preserving OpenCode JSONC provider edits and Pi JSON rendering.

use super::{out_limit, shell_quote};
use crate::launch::Served;
use std::path::Path;

fn strip_jsonc(input: &str) -> String {
    // Strip line/block comments and trailing commas outside strings so standard JSON parser can validate JSONC.
    let bytes = input.as_bytes();
    let mut no_comments = Vec::with_capacity(input.len());
    let mut i = 0;
    let mut in_str = false;
    let mut esc = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            no_comments.push(b);
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        if b == b'"' {
            in_str = true;
            no_comments.push(b'"');
            i += 1;
            continue;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            continue;
        }
        no_comments.push(b);
        i += 1;
    }
    let nb = &no_comments;
    let mut out = Vec::with_capacity(no_comments.len());
    in_str = false;
    esc = false;
    i = 0;
    while i < nb.len() {
        let b = nb[i];
        if in_str {
            out.push(b);
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        if b == b'"' {
            in_str = true;
            out.push(b'"');
            i += 1;
            continue;
        }
        if b == b',' {
            let mut j = i + 1;
            while j < nb.len() && nb[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < nb.len() && (nb[j] == b'}' || nb[j] == b']') {
                i += 1;
                continue;
            }
        }
        out.push(b);
        i += 1;
    }
    String::from_utf8(out).expect("only ASCII syntax was removed")
}

fn skip_ws_and_comments(bytes: &[u8], mut i: usize, limit: usize) -> usize {
    while i < limit {
        if bytes[i].is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if bytes[i] == b'/' && i + 1 < limit && bytes[i + 1] == b'/' {
            i += 2;
            while i < limit && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if bytes[i] == b'/' && i + 1 < limit && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < limit && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(limit);
            continue;
        }
        break;
    }
    i
}

fn read_json_string(src: &str, start: usize) -> Option<(String, usize)> {
    let bytes = src.as_bytes();
    if bytes.get(start) != Some(&b'"') {
        return None;
    }
    let mut i = start + 1;
    let mut esc = false;
    while i < bytes.len() {
        let b = bytes[i];
        if esc {
            esc = false;
        } else if b == b'\\' {
            esc = true;
        } else if b == b'"' {
            let s: String = serde_json::from_str(&src[start..=i]).ok()?;
            return Some((s, i + 1));
        }
        i += 1;
    }
    None
}

fn skip_jsonc_value(bytes: &[u8], start: usize, limit: usize) -> Option<usize> {
    if start >= limit {
        return None;
    }
    match bytes[start] {
        b'{' | b'[' => {
            let mut i = start;
            let mut depth = 0usize;
            while i < limit {
                if bytes[i] == b'"' {
                    i += 1;
                    let mut esc = false;
                    while i < limit {
                        if esc {
                            esc = false;
                        } else if bytes[i] == b'\\' {
                            esc = true;
                        } else if bytes[i] == b'"' {
                            i += 1;
                            break;
                        }
                        i += 1;
                    }
                    continue;
                }
                if bytes[i] == b'/'
                    && i + 1 < limit
                    && (bytes[i + 1] == b'/' || bytes[i + 1] == b'*')
                {
                    i = skip_ws_and_comments(bytes, i, limit);
                    continue;
                }
                if bytes[i] == b'{' || bytes[i] == b'[' {
                    depth += 1;
                } else if bytes[i] == b'}' || bytes[i] == b']' {
                    depth -= 1;
                    if depth == 0 {
                        return Some(i + 1);
                    }
                }
                i += 1;
            }
            None
        }
        b'"' => {
            let mut i = start + 1;
            let mut esc = false;
            while i < limit {
                if esc {
                    esc = false;
                } else if bytes[i] == b'\\' {
                    esc = true;
                } else if bytes[i] == b'"' {
                    return Some(i + 1);
                }
                i += 1;
            }
            None
        }
        _ => {
            let mut i = start;
            while i < limit
                && !matches!(
                    bytes[i],
                    b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n' | b'/'
                )
            {
                i += 1;
            }
            Some(i)
        }
    }
}

fn indent_block(s: &str, spaces: usize) -> String {
    let pad = " ".repeat(spaces);
    s.lines()
        .enumerate()
        .map(|(idx, line)| {
            if idx == 0 {
                line.to_string()
            } else {
                format!("{pad}{line}")
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::ops::Range;

struct Property {
    key_start: usize,
    value: Range<usize>,
    comma: Option<usize>,
}

fn properties(raw: &str, object: Range<usize>) -> Result<BTreeMap<String, Property>, String> {
    // The spans of direct children are indexed so other entries and their comments can be left in place.
    let bytes = raw.as_bytes();
    if bytes.get(object.start) != Some(&b'{') {
        return Err("harness provider settings must be an object".into());
    }
    let close = object.end - 1;
    let mut at = object.start + 1;
    let mut out = BTreeMap::new();
    loop {
        at = skip_ws_and_comments(bytes, at, close);
        if at == close {
            return Ok(out);
        }
        let key_start = at;
        let (key, end) = read_json_string(raw, at).ok_or("invalid provider property")?;
        let colon = skip_ws_and_comments(bytes, end, close);
        let start = skip_ws_and_comments(bytes, colon + 1, close);
        let end = skip_jsonc_value(bytes, start, close).ok_or("invalid provider value")?;
        at = skip_ws_and_comments(bytes, end, close);
        let comma = (at < close && bytes[at] == b',').then_some(at);
        if out
            .insert(
                key,
                Property {
                    key_start,
                    value: start..end,
                    comma,
                },
            )
            .is_some()
        {
            return Err("duplicate properties in harness configuration".into());
        }
        at += usize::from(comma.is_some());
    }
}

fn root(raw: &str, jsonc: bool) -> Result<Option<Range<usize>>, String> {
    // Strict JSON is used for Pi and JSONC is accepted for OpenCode.
    let stripped = if jsonc {
        strip_jsonc(raw)
    } else {
        raw.to_owned()
    };
    if stripped.trim().is_empty() {
        return Ok(None);
    }
    let _: Value =
        serde_json::from_str(&stripped).map_err(|e| format!("invalid harness JSON: {e}"))?;
    let start = skip_ws_and_comments(raw.as_bytes(), 0, raw.len());
    let end = skip_jsonc_value(raw.as_bytes(), start, raw.len()).ok_or("invalid JSON root")?;
    Ok(Some(start..end))
}

pub(super) fn entry(raw: &str, jsonc: bool, group: &str) -> Result<Option<String>, String> {
    let Some(root) = root(raw, jsonc)? else {
        return Ok(None);
    };
    let top = properties(raw, root)?;
    let Some(group) = top.get(group) else {
        return Ok(None);
    };
    let providers = properties(raw, group.value.clone())?;
    Ok(providers
        .get("goethe")
        .map(|p| raw[p.value.clone()].to_owned()))
}

pub(super) fn edit(
    raw: &str,
    jsonc: bool,
    group: &str,
    value: Option<&Value>,
) -> Result<String, String> {
    // Existing provider values are replaced in place and new properties are inserted before the first sibling.
    let Some(root) = root(raw, jsonc)? else {
        return Ok(match value {
            Some(value) => format!(
                "{raw}\n{}\n",
                serde_json::to_string_pretty(&json!({group: {"goethe": value}}))
                    .map_err(|e| e.to_string())?
            ),
            None => raw.to_owned(),
        });
    };
    let top = properties(raw, root.clone())?;
    let Some(provider_group) = top.get(group) else {
        return Ok(match value {
            Some(value) => insert(raw, root.start, &top, group, &json!({"goethe": value}), 2)?,
            None => raw.to_owned(),
        });
    };
    let providers = properties(raw, provider_group.value.clone())?;
    let mut updated = raw.to_owned();
    match (providers.get("goethe"), value) {
        (Some(existing), Some(value)) => {
            updated.replace_range(existing.value.clone(), &formatted(value, 4)?);
        }
        (None, Some(value)) => {
            updated = insert(
                raw,
                provider_group.value.start,
                &providers,
                "goethe",
                value,
                4,
            )?;
        }
        (Some(existing), None) => {
            if let Some(comma) = existing.comma {
                updated.remove(comma);
            }
            updated.replace_range(existing.key_start..existing.value.end, "");
            if existing.comma.is_none() && !jsonc {
                if let Some(comma) = providers
                    .values()
                    .filter_map(|p| p.comma)
                    .filter(|c| *c < existing.key_start)
                    .max()
                {
                    updated.remove(comma);
                }
            }
        }
        (None, None) => {}
    }
    Ok(updated)
}

fn formatted(value: &Value, indent: usize) -> Result<String, String> {
    Ok(indent_block(
        &serde_json::to_string_pretty(value).map_err(|e| e.to_string())?,
        indent,
    ))
}

fn insert(
    raw: &str,
    open: usize,
    siblings: &BTreeMap<String, Property>,
    key: &str,
    value: &Value,
    indent: usize,
) -> Result<String, String> {
    let mut updated = raw.to_owned();
    let comma = if siblings.is_empty() { "" } else { "," };
    let pad = " ".repeat(indent);
    let at = open + 1;
    let suffix = if raw[at..].starts_with('\n') {
        ""
    } else {
        "\n"
    };
    updated.insert_str(
        at,
        &format!(
            "\n{pad}\"{key}\": {}{comma}{suffix}",
            formatted(value, indent)?
        ),
    );
    Ok(updated)
}

pub(super) fn opencode(
    v1: &str,
    cred: &Path,
    models: &[Served],
    version: (u64, u64, u64),
) -> Value {
    // Loaded context and reasoning metadata are supplied as model overrides for both major versions.
    let native = version.0 >= 2;
    let models: serde_json::Map<String, Value> = models
        .iter()
        .map(|m| {
            let limits = json!({"context": m.ctx, "output": out_limit(m.ctx)});
            let metadata = if native {
                json!({"name": m.model, "limit": limits})
            } else {
                json!({"name": m.model, "limit": limits, "reasoning": m.reasoning})
            };
            (m.model.clone(), metadata)
        })
        .collect();
    let options = json!({"baseURL": v1, "apiKey": format!("{{file:{}}}", cred.display())});
    if native {
        let mut provider = json!({
            "package": "@opencode/ai/providers/openai-compatible",
            "name": "Goethe",
            "settings": options,
            "models": models,
        });
        if version >= (2, 6, 0) {
            provider["discovery"] = json!({"format": "openai"});
        }
        provider
    } else {
        json!({
            "npm": "@ai-sdk/openai-compatible",
            "name": "Goethe",
            "options": options,
            "models": models,
        })
    }
}

pub(super) fn pi(v1: &str, cred: &Path, models: &[Served]) -> Value {
    let models: Vec<_> = models
        .iter()
        .map(|m| {
            json!({
                "id": m.model,
                "name": format!("Goethe: {}", m.model),
                "reasoning": m.reasoning,
                "input": ["text"],
                "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 },
                "contextWindow": m.ctx,
                "maxTokens": out_limit(m.ctx),
            })
        })
        .collect();
    json!({
        "baseUrl": v1,
        "api": "openai-completions",
        "apiKey": format!("!cat {}", shell_quote(&cred.display().to_string())),
        "authHeader": true,
        "models": models,
    })
}
