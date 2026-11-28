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

pub fn codex_merge(existing: &str, node_url: &str, key: &str) -> Result<String, String> {
    // Adds [model_providers.goethe] (goethe key in X-Goethe-Key) and [profiles.goethe]; never touches any other table, including the user's default provider.
    let mut doc = existing.parse::<DocumentMut>().map_err(|e| format!("~/.codex/config.toml: {e}"))?;
    let providers = doc.entry("model_providers").or_insert(table());
    let providers = providers.as_table_mut().ok_or("model_providers is not a table in ~/.codex/config.toml")?;
    let mut goethe_provider = toml_edit::Table::new();
    goethe_provider["name"] = value("goethe");
    goethe_provider["base_url"] = value(format!("{node_url}/v1"));
    goethe_provider["wire_api"] = value("chat");
    let mut headers = toml_edit::InlineTable::new();
    headers.insert("X-Goethe-Key", key.into());
    goethe_provider["http_headers"] = value(headers);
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

pub fn shell_quote(v: &str) -> String {
    // Single-quotes a value for /bin/sh so node URLs, keys and model ids from a remote node can never run as code.
    format!("'{}'", v.replace('\'', "'\\''"))
}

pub fn claude_launcher(node_url: &str, key: &str, model: &str, fast_model: &str) -> String {
    // A session-scoped exec wrapper: the normal claude login and ~/.claude/settings.json are never touched.
    format!(
        "#!/bin/sh\n# goethe connect: launches claude against this goethe node for this session only\nexport ANTHROPIC_BASE_URL={}\nexport ANTHROPIC_AUTH_TOKEN={}\nexport ANTHROPIC_MODEL={}\nexport ANTHROPIC_DEFAULT_HAIKU_MODEL={}\nexport CLAUDE_CODE_SUBAGENT_MODEL={}\nexec claude \"$@\"\n",
        shell_quote(node_url),
        shell_quote(key),
        shell_quote(model),
        shell_quote(fast_model),
        shell_quote(fast_model)
    )
}

pub fn gemini_launcher(node_url: &str, key: &str, model: &str) -> String {
    // A session-scoped exec wrapper: ~/.gemini auth is never touched.
    format!(
        "#!/bin/sh\n# goethe connect: launches gemini against this goethe node for this session only\nexport GOOGLE_GEMINI_BASE_URL={}\nexport GEMINI_API_KEY={}\nexport GEMINI_MODEL={}\nexec gemini \"$@\"\n",
        shell_quote(node_url),
        shell_quote(key),
        shell_quote(model)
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
    fn codex_merge_adds_provider_and_profile_without_touching_other_keys() {
        let existing = "model = \"gpt-5\"\n\n[model_providers.openai]\nname = \"OpenAI\"\n";
        let merged = codex_merge(existing, "https://node.example/api", "goethe_sk_test").unwrap();
        assert!(merged.contains("model = \"gpt-5\""), "{merged}");
        assert!(merged.contains("[model_providers.openai]"), "{merged}");
        assert!(merged.contains("[model_providers.goethe]"), "{merged}");
        assert!(merged.contains("base_url = \"https://node.example/api/v1\""), "{merged}");
        assert!(merged.contains("X-Goethe-Key = \"goethe_sk_test\""), "{merged}");
        assert!(merged.contains("[profiles.goethe]"), "{merged}");
    }

    #[test]
    fn codex_merge_is_idempotent() {
        let once = codex_merge("", "https://node", "goethe_sk_test").unwrap();
        let twice = codex_merge(&once, "https://node", "goethe_sk_test").unwrap();
        assert_eq!(once, twice);
    }

    #[test]
    fn codex_set_model_fills_profile_model() {
        let merged = codex_merge("", "https://node", "goethe_sk_test").unwrap();
        let with_model = codex_set_model(&merged, "org/model").unwrap();
        assert!(with_model.contains("model = \"org/model\""), "{with_model}");
    }

    #[test]
    fn codex_remove_reverses_merge_and_keeps_user_keys() {
        let existing = "model = \"gpt-5\"\n\n[model_providers.openai]\nname = \"OpenAI\"\n\n[profiles.default]\nmodel_provider = \"openai\"\n";
        let merged = codex_merge(existing, "https://node", "goethe_sk_test").unwrap();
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
        assert!(script.contains("ANTHROPIC_BASE_URL='https://node'"));
        assert!(script.contains("ANTHROPIC_AUTH_TOKEN='goethe_sk_x'"));
        assert!(script.contains("ANTHROPIC_MODEL='org/big'"));
        assert!(script.contains("ANTHROPIC_DEFAULT_HAIKU_MODEL='org/small'"));
        assert!(script.contains("CLAUDE_CODE_SUBAGENT_MODEL='org/small'"));
        assert!(script.contains("exec claude"));
        assert!(!script.contains("settings.json"));
    }

    #[test]
    fn gemini_launcher_sets_session_env_only() {
        let script = gemini_launcher("https://node", "goethe_sk_x", "org/big");
        assert!(script.contains("GOOGLE_GEMINI_BASE_URL='https://node'"));
        assert!(script.contains("GEMINI_API_KEY='goethe_sk_x'"));
        assert!(script.contains("GEMINI_MODEL='org/big'"));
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

    #[test]
    fn launchers_quote_remote_values_so_they_never_run_as_code() {
        let evil = "m$(touch /tmp/pwned)';rm -rf ~;'";
        let script = claude_launcher("https://n", "goethe_sk_x", evil, evil);
        assert!(script.contains(&shell_quote(evil)), "{script}");
        assert!(!script.contains("=m$("), "{script}");
        let out = std::process::Command::new("sh").arg("-c").arg(format!("x={}; printf %s \"$x\"", shell_quote(evil))).output().unwrap();
        assert_eq!(String::from_utf8(out.stdout).unwrap(), evil);
    }
}
