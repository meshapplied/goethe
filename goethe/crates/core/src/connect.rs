// Pure logic for `goethe connect`: model selection, the Codex config merge and the Claude Code and Codex launchers.

use std::collections::BTreeSet;
use toml_edit::{table, value, DocumentMut, Item};

#[derive(Clone, Debug, PartialEq)]
pub struct ModelSize {
    pub id: String,
    pub bytes: u64,
    pub ctx: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ConnectDefaults {
    pub model: Option<String>,
    pub fast_model: Option<String>,
}

pub fn pick_models(
    available: &[ModelSize],
    cli_model: Option<&str>,
    cli_fast_model: Option<&str>,
    defaults: &ConnectDefaults,
) -> Result<(String, String), String> {
    // --model/--fast-model win, then goethe.toml's [models] default/fast, then the largest and smallest loaded models.
    if available.is_empty() {
        return Err("no models are loaded on this node; load one with goethe install --load".to_string());
    }
    let known: BTreeSet<&str> = available.iter().map(|m| m.id.as_str()).collect();
    let resolve = |picked: Option<&str>, label: &str| -> Result<Option<String>, String> {
        match picked {
            Some(id) if known.contains(id) => Ok(Some(id.to_string())),
            Some(id) => Err(format!("{label} '{id}' is not a model this node serves")),
            None => Ok(None),
        }
    };
    let model = resolve(cli_model, "--model")?.or_else(|| resolve(defaults.model.as_deref(), "models.default").ok().flatten());
    let fast = resolve(cli_fast_model, "--fast-model")?.or_else(|| resolve(defaults.fast_model.as_deref(), "models.fast").ok().flatten());
    let mut by_size = available.to_vec();
    by_size.sort_by(|a, b| a.bytes.cmp(&b.bytes).then_with(|| a.id.cmp(&b.id)));
    let largest = by_size.last().unwrap().id.clone();
    let smallest = by_size.first().unwrap().id.clone();
    Ok((model.unwrap_or(largest), fast.unwrap_or(smallest)))
}

pub fn codex_merge(existing: &str, node_url: &str, key: &str, model: &str) -> Result<String, String> {
    // Adds [model_providers.goethe] (Responses API, goethe key in X-Goethe-Key, the node's Codex catalog for the /model picker) and [profiles.goethe] with its model; never touches any other table, including the user's default provider.
    let mut doc = existing.parse::<DocumentMut>().map_err(|e| format!("~/.codex/config.toml: {e}"))?;
    let providers = doc.entry("model_providers").or_insert(table());
    let providers = providers.as_table_mut().ok_or("model_providers is not a table in ~/.codex/config.toml")?;
    let mut goethe_provider = toml_edit::Table::new();
    goethe_provider["name"] = value("goethe");
    goethe_provider["base_url"] = value(format!("{node_url}/v1"));
    goethe_provider["model_catalog_url"] = value(format!("{node_url}/v1/codex/models"));
    goethe_provider["wire_api"] = value("responses");
    let mut headers = toml_edit::InlineTable::new();
    headers.insert("X-Goethe-Key", key.into());
    goethe_provider["http_headers"] = value(headers);
    providers["goethe"] = Item::Table(goethe_provider);
    let profiles = doc.entry("profiles").or_insert(table());
    let profiles = profiles.as_table_mut().ok_or("profiles is not a table in ~/.codex/config.toml")?;
    let mut goethe_profile = toml_edit::Table::new();
    goethe_profile["model_provider"] = value("goethe");
    goethe_profile["model"] = value(model);
    profiles["goethe"] = Item::Table(goethe_profile);
    Ok(doc.to_string())
}

pub fn codex_remove(existing: &str) -> Result<String, String> {
    // Reverses codex_merge: drops model_providers.goethe and profiles.goethe, leaving every other key untouched.
    let mut doc = existing.parse::<DocumentMut>().map_err(|e| format!("~/.codex/config.toml: {e}"))?;
    if let Some(t) = doc.get_mut("model_providers").and_then(Item::as_table_mut) {
        t.remove("goethe");
    }
    if let Some(t) = doc.get_mut("profiles").and_then(Item::as_table_mut) {
        t.remove("goethe");
    }
    Ok(doc.to_string())
}

pub fn shell_quote(v: &str) -> String {
    // Single-quotes a value for /bin/sh so node URLs, keys and model ids from a remote node can never run as code.
    format!("'{}'", v.replace('\'', "'\\''"))
}

pub fn codex_launcher(ca: Option<&str>) -> String {
    // codex --profile goethe, trusting the node's own certificate for that session (Codex reads a custom CA only from its environment); plain codex keeps its roots.
    let ca = ca.map(|c| format!("export CODEX_CA_CERTIFICATE={}\n", shell_quote(c))).unwrap_or_default();
    format!("#!/bin/sh\n# goethe connect: launches codex against this goethe node for this session only\n{ca}exec codex --profile goethe \"$@\"\n")
}

pub fn claude_launcher(node_url: &str, key: &str, model: &str, fast_model: &str, ctx: Option<u64>, ca: Option<&str>) -> String {
    // A session-scoped exec wrapper: the normal claude login and ~/.claude/settings.json are never touched. Models go by their automatic claude-goethe- names, so the node's models show in /model (Claude Code's discovery keeps only "claude" ids) and its Opus, Sonnet and Haiku rows stay on this node.
    let (model, fast) = (crate::alias::claude_name(model), crate::alias::claude_name(fast_model));
    let mut env = vec![
        ("ANTHROPIC_BASE_URL", node_url.to_string()),
        ("ANTHROPIC_AUTH_TOKEN", key.to_string()),
        ("ANTHROPIC_CUSTOM_HEADERS", "X-Goethe-Client: claude-code".to_string()),
        ("CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY", "1".to_string()),
        ("ANTHROPIC_MODEL", model.clone()),
        ("ANTHROPIC_DEFAULT_OPUS_MODEL", model.clone()),
        ("ANTHROPIC_DEFAULT_SONNET_MODEL", model),
        ("ANTHROPIC_DEFAULT_HAIKU_MODEL", fast.clone()),
        ("CLAUDE_CODE_SUBAGENT_MODEL", fast),
    ];
    if let Some(ctx) = ctx {
        env.push(("CLAUDE_CODE_MAX_CONTEXT_TOKENS", ctx.to_string()));
    }
    if let Some(ca) = ca {
        env.push(("NODE_EXTRA_CA_CERTS", ca.to_string()));
    }
    let exports: String = env.iter().map(|(k, v)| format!("export {k}={}\n", shell_quote(v))).collect();
    format!("#!/bin/sh\n# goethe connect: launches claude against this goethe node for this session only\n{exports}exec claude \"$@\"\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn models(pairs: &[(&str, u64)]) -> Vec<ModelSize> {
        pairs.iter().map(|(id, b)| ModelSize { id: (*id).to_string(), bytes: *b, ctx: 0 }).collect()
    }

    #[test]
    fn picks_largest_and_smallest_by_default() {
        let avail = models(&[("small", 1), ("big", 100), ("mid", 50)]);
        let defaults = ConnectDefaults { model: None, fast_model: None };
        assert_eq!(pick_models(&avail, None, None, &defaults).unwrap(), ("big".to_string(), "small".to_string()));
    }

    #[test]
    fn cli_overrides_everything_else() {
        let avail = models(&[("small", 1), ("big", 100)]);
        let defaults = ConnectDefaults { model: Some("small".to_string()), fast_model: None };
        assert_eq!(pick_models(&avail, Some("small"), Some("big"), &defaults).unwrap(), ("small".to_string(), "big".to_string()));
    }

    #[test]
    fn toml_defaults_used_when_no_cli_override() {
        let avail = models(&[("small", 1), ("big", 100), ("mid", 50)]);
        let defaults = ConnectDefaults { model: Some("mid".to_string()), fast_model: Some("small".to_string()) };
        assert_eq!(pick_models(&avail, None, None, &defaults).unwrap(), ("mid".to_string(), "small".to_string()));
    }

    #[test]
    fn unknown_model_is_rejected() {
        let avail = models(&[("small", 1)]);
        let defaults = ConnectDefaults { model: None, fast_model: None };
        assert!(pick_models(&avail, Some("ghost"), None, &defaults).unwrap_err().contains("ghost"));
    }

    #[test]
    fn empty_catalog_is_rejected() {
        let defaults = ConnectDefaults { model: None, fast_model: None };
        assert!(pick_models(&[], None, None, &defaults).unwrap_err().contains("no models"));
    }

    #[test]
    fn codex_merge_adds_provider_and_profile_without_touching_other_keys() {
        let existing = "model = \"gpt-5\"\n\n[model_providers.openai]\nname = \"OpenAI\"\n";
        let merged = codex_merge(existing, "https://node.example/api", "goethe_sk_test", "org/model").unwrap();
        assert!(merged.contains("model = \"gpt-5\""), "{merged}");
        assert!(merged.contains("[model_providers.openai]"), "{merged}");
        assert!(merged.contains("[model_providers.goethe]"), "{merged}");
        assert!(merged.contains("base_url = \"https://node.example/api/v1\""), "{merged}");
        assert!(merged.contains("X-Goethe-Key = \"goethe_sk_test\""), "{merged}");
        assert!(merged.contains("[profiles.goethe]"), "{merged}");
    }

    #[test]
    fn codex_merge_is_idempotent() {
        let once = codex_merge("", "https://node", "goethe_sk_test", "org/model").unwrap();
        let twice = codex_merge(&once, "https://node", "goethe_sk_test", "org/model").unwrap();
        assert_eq!(once, twice);
    }

    #[test]
    fn codex_profile_carries_the_model_and_uses_the_responses_api() {
        let merged = codex_merge("", "https://node", "goethe_sk_test", "org/model").unwrap();
        assert!(merged.contains("model = \"org/model\""), "{merged}");
        assert!(merged.contains("wire_api = \"responses\""), "{merged}");
        assert!(merged.contains("model_catalog_url = \"https://node/v1/codex/models\""), "{merged}");
    }

    #[test]
    fn codex_remove_reverses_merge_and_keeps_user_keys() {
        let existing = "model = \"gpt-5\"\n\n[model_providers.openai]\nname = \"OpenAI\"\n\n[profiles.default]\nmodel_provider = \"openai\"\n";
        let merged = codex_merge(existing, "https://node", "goethe_sk_test", "org/model").unwrap();
        let removed = codex_remove(&merged).unwrap();
        assert!(!removed.contains("goethe"), "{removed}");
        assert!(removed.contains("model = \"gpt-5\""), "{removed}");
        assert!(removed.contains("[model_providers.openai]"), "{removed}");
        assert!(removed.contains("[profiles.default]"), "{removed}");
    }

    #[test]
    fn codex_remove_on_file_without_goethe_is_a_no_op() {
        let existing = "model = \"gpt-5\"\n";
        let removed = codex_remove(existing).unwrap();
        assert_eq!(removed.trim(), existing.trim());
    }

    #[test]
    fn claude_launcher_never_touches_login_and_names_every_model_for_claude_code() {
        let script = claude_launcher("https://node", "goethe_sk_x", "org/Big", "org/small", Some(262144), Some("/h/nginx/certs/server.crt"));
        assert!(script.starts_with("#!/bin/sh\n"));
        assert!(script.contains("ANTHROPIC_BASE_URL='https://node'"));
        assert!(script.contains("ANTHROPIC_AUTH_TOKEN='goethe_sk_x'"));
        assert!(script.contains("ANTHROPIC_CUSTOM_HEADERS='X-Goethe-Client: claude-code'"));
        assert!(script.contains("CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY='1'"));
        for var in ["ANTHROPIC_MODEL", "ANTHROPIC_DEFAULT_OPUS_MODEL", "ANTHROPIC_DEFAULT_SONNET_MODEL"] {
            assert!(script.contains(&format!("{var}='claude-goethe-org-big'")), "{var}: {script}");
        }
        assert!(script.contains("ANTHROPIC_DEFAULT_HAIKU_MODEL='claude-goethe-org-small'"));
        assert!(script.contains("CLAUDE_CODE_SUBAGENT_MODEL='claude-goethe-org-small'"));
        assert!(script.contains("CLAUDE_CODE_MAX_CONTEXT_TOKENS='262144'"));
        assert!(script.contains("NODE_EXTRA_CA_CERTS='/h/nginx/certs/server.crt'"));
        assert!(script.contains("exec claude"));
        assert!(!script.contains("settings.json"));
        assert!(!claude_launcher("https://node", "k", "a/b", "a/b", None, None).contains("MAX_CONTEXT"));
    }

    #[test]
    fn the_codex_launcher_trusts_the_nodes_certificate_for_its_session_only() {
        let script = codex_launcher(Some("/h/nginx/certs/server.crt"));
        assert!(script.contains("export CODEX_CA_CERTIFICATE='/h/nginx/certs/server.crt'\nexec codex --profile goethe \"$@\""), "{script}");
        assert!(!codex_launcher(None).contains("CODEX_CA_CERTIFICATE"));
    }

    #[test]
    fn launchers_quote_remote_values_so_they_never_run_as_code() {
        let evil = "m$(touch /tmp/pwned)';rm -rf ~;'";
        let script = claude_launcher(evil, evil, "org/m", "org/m", None, Some(evil));
        assert!(script.contains(&shell_quote(evil)), "{script}");
        assert!(!script.contains("=m$("), "{script}");
        let out = std::process::Command::new("sh").arg("-c").arg(format!("x={}; printf %s \"$x\"", shell_quote(evil))).output().unwrap();
        assert_eq!(String::from_utf8(out.stdout).unwrap(), evil);
    }
}
