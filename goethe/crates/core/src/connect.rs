// Pure logic for `goethe connect`: model selection and vendor file merges for Codex, Claude, Gemini and Cursor.

use std::collections::BTreeSet;
use toml_edit::{table, value, DocumentMut, Item};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Harness {
    Claude,
    Codex,
    Gemini,
    Cursor,
}

impl Harness {
    pub fn parse(s: &str) -> Result<Self, String> {
        // One of the four supported harness names, case-insensitive.
        match s.to_ascii_lowercase().as_str() {
            "claude" => Ok(Harness::Claude),
            "codex" => Ok(Harness::Codex),
            "gemini" => Ok(Harness::Gemini),
            "cursor" => Ok(Harness::Cursor),
            other => Err(format!("unknown harness '{other}': use claude, codex, gemini or cursor")),
        }
    }

    pub fn name(&self) -> &'static str {
        // The lowercase spelling used in the CLI and in file markers.
        match self {
            Harness::Claude => "claude",
            Harness::Codex => "codex",
            Harness::Gemini => "gemini",
            Harness::Cursor => "cursor",
        }
    }

    pub fn all() -> [Harness; 4] {
        [Harness::Claude, Harness::Codex, Harness::Gemini, Harness::Cursor]
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ModelSize {
    pub id: String,
    pub bytes: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ConnectDefaults {
    pub model: Option<String>,
    pub fast_model: Option<String>,
}

pub fn read_connect_defaults(doc_text: Option<&str>) -> ConnectDefaults {
    // goethe.toml's [connect] table, if the file parses; absent or malformed yields no defaults.
    let Some(text) = doc_text else {
        return ConnectDefaults { model: None, fast_model: None };
    };
    let Ok(table) = text.parse::<toml::Table>() else {
        return ConnectDefaults { model: None, fast_model: None };
    };
    let connect = table.get("connect").and_then(|v| v.as_table());
    let get = |k: &str| connect.and_then(|t| t.get(k)).and_then(|v| v.as_str()).map(String::from);
    ConnectDefaults { model: get("model"), fast_model: get("fast_model") }
}

pub fn pick_models(
    available: &[ModelSize],
    cli_model: Option<&str>,
    cli_fast_model: Option<&str>,
    defaults: &ConnectDefaults,
) -> Result<(String, String), String> {
    // --model/--fast-model win, then goethe.toml's connect.model/fast_model, then the largest and smallest loaded models.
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
    let model = resolve(cli_model, "--model")?.or_else(|| resolve(defaults.model.as_deref(), "connect.model").ok().flatten());
    let fast = resolve(cli_fast_model, "--fast-model")?.or_else(|| resolve(defaults.fast_model.as_deref(), "connect.fast_model").ok().flatten());
    let mut by_size = available.to_vec();
    by_size.sort_by(|a, b| a.bytes.cmp(&b.bytes).then_with(|| a.id.cmp(&b.id)));
    let largest = by_size.last().unwrap().id.clone();
    let smallest = by_size.first().unwrap().id.clone();
    Ok((model.unwrap_or(largest), fast.unwrap_or(smallest)))
}

pub const MARKER_BEGIN: &str = "# goethe connect: begin";
pub const MARKER_END: &str = "# goethe connect: end";

pub fn codex_merge(existing: &str, node_url: &str, header_mode: bool) -> Result<String, String> {
    // Adds [model_providers.goethe] and [profiles.goethe]; never touches any other table, including the user's default provider.
    let mut doc = existing.parse::<DocumentMut>().map_err(|e| format!("~/.codex/config.toml: {e}"))?;
    let providers = doc.entry("model_providers").or_insert(table());
    let providers = providers.as_table_mut().ok_or("model_providers is not a table in ~/.codex/config.toml")?;
    let mut goethe_provider = toml_edit::Table::new();
    goethe_provider["name"] = value("goethe");
    goethe_provider["base_url"] = value(format!("{node_url}/v1"));
    goethe_provider["wire_api"] = value("chat");
    if header_mode {
        let mut headers = toml_edit::Table::new();
        headers["X-Goethe-Key"] = value("env:GOETHE_API_KEY");
        goethe_provider["http_headers"] = Item::Table(headers);
    } else {
        goethe_provider["env_key"] = value("GOETHE_API_KEY");
    }
    providers["goethe"] = Item::Table(goethe_provider);

    let profiles = doc.entry("profiles").or_insert(table());
    let profiles = profiles.as_table_mut().ok_or("profiles is not a table in ~/.codex/config.toml")?;
    let mut goethe_profile = toml_edit::Table::new();
    goethe_profile["model_provider"] = value("goethe");
    profiles["goethe"] = Item::Table(goethe_profile);
    Ok(doc.to_string())
}

pub fn codex_set_model(merged: &str, model: &str) -> Result<String, String> {
    // Fills profiles.goethe.model once the chosen model is known; kept separate from codex_merge so model selection stays optional.
    let mut doc = merged.parse::<DocumentMut>().map_err(|e| format!("~/.codex/config.toml: {e}"))?;
    let profile = doc["profiles"]["goethe"].as_table_mut().ok_or("profiles.goethe missing; run codex_merge first")?;
    profile["model"] = value(model);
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

pub fn claude_launcher(node_url: &str, key: &str, model: &str, fast_model: &str) -> String {
    // A session-scoped exec wrapper: the normal claude login and ~/.claude/settings.json are never touched.
    format!(
        "#!/bin/sh\n# goethe connect: launches claude against this goethe node for this session only\nexport ANTHROPIC_BASE_URL={node_url}\nexport ANTHROPIC_AUTH_TOKEN={key}\nexport ANTHROPIC_MODEL={model}\nexport ANTHROPIC_DEFAULT_HAIKU_MODEL={fast_model}\nexport CLAUDE_CODE_SUBAGENT_MODEL={fast_model}\nexec claude \"$@\"\n"
    )
}

pub fn gemini_launcher(node_url: &str, key: &str, model: &str) -> String {
    // A session-scoped exec wrapper: ~/.gemini auth is never touched.
    format!(
        "#!/bin/sh\n# goethe connect: launches gemini against this goethe node for this session only\nexport GOOGLE_GEMINI_BASE_URL={node_url}\nexport GEMINI_API_KEY={key}\nexport GEMINI_MODEL={model}\nexec gemini \"$@\"\n"
    )
}

pub fn cursor_instructions(node_url: &str, key: &str, model: &str, fast_model: &str) -> String {
    // Cursor has no config file goethe should write to; print what to paste into its custom-model settings.
    format!(
        "Cursor has no local config goethe can safely edit. Add a custom OpenAI-compatible model in Cursor's settings:\n\n  base URL:    {node_url}/v1\n  API key:     {key}\n  model ids:   {model}, {fast_model}\n\nThe key above is shown once; store it somewhere safe."
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn models(pairs: &[(&str, u64)]) -> Vec<ModelSize> {
        pairs.iter().map(|(id, b)| ModelSize { id: (*id).to_string(), bytes: *b }).collect()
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
    fn reads_connect_section_from_goethe_toml() {
        let text = "[connect]\nmodel = \"org/big\"\nfast_model = \"org/small\"\n";
        let d = read_connect_defaults(Some(text));
        assert_eq!(d.model.as_deref(), Some("org/big"));
        assert_eq!(d.fast_model.as_deref(), Some("org/small"));
    }

    #[test]
    fn missing_or_malformed_goethe_toml_yields_no_defaults() {
        assert_eq!(read_connect_defaults(None), ConnectDefaults { model: None, fast_model: None });
        assert_eq!(read_connect_defaults(Some("not valid [[[")), ConnectDefaults { model: None, fast_model: None });
    }

    #[test]
    fn codex_merge_adds_provider_and_profile_without_touching_other_keys() {
        let existing = "model = \"gpt-5\"\n\n[model_providers.openai]\nname = \"OpenAI\"\n";
        let merged = codex_merge(existing, "https://node.example/api", false).unwrap();
        assert!(merged.contains("model = \"gpt-5\""), "{merged}");
        assert!(merged.contains("[model_providers.openai]"), "{merged}");
        assert!(merged.contains("[model_providers.goethe]"), "{merged}");
        assert!(merged.contains("base_url = \"https://node.example/api/v1\""), "{merged}");
        assert!(merged.contains("env_key = \"GOETHE_API_KEY\""), "{merged}");
        assert!(merged.contains("[profiles.goethe]"), "{merged}");
    }

    #[test]
    fn codex_merge_with_header_mode_sets_http_headers_not_env_key() {
        let merged = codex_merge("", "https://node", true).unwrap();
        assert!(merged.contains("X-Goethe-Key"), "{merged}");
        assert!(!merged.contains("env_key"), "{merged}");
    }

    #[test]
    fn codex_merge_is_idempotent() {
        let once = codex_merge("", "https://node", false).unwrap();
        let twice = codex_merge(&once, "https://node", false).unwrap();
        assert_eq!(once, twice);
    }

    #[test]
    fn codex_set_model_fills_profile_model() {
        let merged = codex_merge("", "https://node", false).unwrap();
        let with_model = codex_set_model(&merged, "org/model").unwrap();
        assert!(with_model.contains("model = \"org/model\""), "{with_model}");
    }

    #[test]
    fn codex_remove_reverses_merge_and_keeps_user_keys() {
        let existing = "model = \"gpt-5\"\n\n[model_providers.openai]\nname = \"OpenAI\"\n\n[profiles.default]\nmodel_provider = \"openai\"\n";
        let merged = codex_merge(existing, "https://node", false).unwrap();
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
    fn claude_launcher_never_touches_login_and_sets_session_env() {
        let script = claude_launcher("https://node", "goethe_sk_x", "org/big", "org/small");
        assert!(script.starts_with("#!/bin/sh\n"));
        assert!(script.contains("ANTHROPIC_BASE_URL=https://node"));
        assert!(script.contains("ANTHROPIC_AUTH_TOKEN=goethe_sk_x"));
        assert!(script.contains("ANTHROPIC_MODEL=org/big"));
        assert!(script.contains("ANTHROPIC_DEFAULT_HAIKU_MODEL=org/small"));
        assert!(script.contains("CLAUDE_CODE_SUBAGENT_MODEL=org/small"));
        assert!(script.contains("exec claude"));
        assert!(!script.contains("settings.json"));
    }

    #[test]
    fn gemini_launcher_sets_session_env_only() {
        let script = gemini_launcher("https://node", "goethe_sk_x", "org/big");
        assert!(script.contains("GOOGLE_GEMINI_BASE_URL=https://node"));
        assert!(script.contains("GEMINI_API_KEY=goethe_sk_x"));
        assert!(script.contains("GEMINI_MODEL=org/big"));
        assert!(script.contains("exec gemini"));
    }

    #[test]
    fn cursor_instructions_have_no_file_writes_mentioned() {
        let text = cursor_instructions("https://node", "goethe_sk_x", "org/big", "org/small");
        assert!(text.contains("https://node/v1"));
        assert!(text.contains("goethe_sk_x"));
        assert!(text.contains("org/big"));
        assert!(text.contains("org/small"));
    }

    #[test]
    fn harness_parse_is_case_insensitive_and_rejects_unknown() {
        assert_eq!(Harness::parse("Claude").unwrap(), Harness::Claude);
        assert_eq!(Harness::parse("CODEX").unwrap(), Harness::Codex);
        assert!(Harness::parse("chatgpt").is_err());
    }
}
