// goethe.toml: a small user-editable settings file, env var > file > built-in default.

use crate::configure::Mode;
use std::path::{Path, PathBuf};

const KNOWN_SECTIONS: [&str; 3] = ["api", "models", "connect"];
const KNOWN_KEYS: [(&str, &str); 5] =
    [("api", "port"), ("api", "expose"), ("models", "default"), ("models", "fast"), ("connect", "node_url")];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    Env,
    File,
    Default,
}

impl Source {
    pub fn label(self) -> &'static str {
        match self {
            Source::Env => "env",
            Source::File => "file",
            Source::Default => "default",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Field<T> {
    pub value: Option<T>,
    pub source: Source,
}

impl<T> Field<T> {
    fn absent() -> Self {
        Field { value: None, source: Source::Default }
    }
}

#[derive(Clone, Debug)]
pub struct Settings {
    pub api_port: Field<u16>,
    pub api_expose: Field<Mode>,
    pub models_default: Field<String>,
    pub models_fast: Field<String>,
    pub connect_node_url: Field<String>,
    pub warnings: Vec<String>,
}

pub fn path(home: &Path) -> PathBuf {
    home.join("goethe.toml")
}

const TEMPLATE: &str = r#"# goethe.toml: the handful of settings people actually change by hand.
# Everything here is optional; a missing key keeps Goethe's existing default.
# Precedence for every key: environment variable > this file > built-in default.
# goethed and goethe read this file at startup; restart goethed after editing it.

[api]
# port = 8443        # same variable as GOETHE_PUBLIC_PORT; an env var always wins over this file
# expose = "local"   # one of: local, vpn, public (public still needs an existing allowlist)

[models]
# default = "org/model-name"
# fast = "org/small-model-name"

[connect]
# node_url = "https://node.example.com"
"#;

pub fn template() -> &'static str {
    TEMPLATE
}

fn line_of(text: &str, byte_offset: usize) -> usize {
    text.as_bytes()[..byte_offset.min(text.len())].iter().filter(|b| **b == b'\n').count() + 1
}

fn line_for(text: &str, section: &str, key: &str) -> usize {
    // Scans the raw text for `key =` under `[section]`, so an error can name a line even after toml re-serializes nothing.
    let mut in_section = false;
    for (i, raw) in text.lines().enumerate() {
        let l = raw.trim();
        if let Some(name) = l.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
            in_section = name == section;
            continue;
        }
        if in_section && l.split('=').next().map(str::trim) == Some(key) {
            return i + 1;
        }
    }
    1
}

fn invalid(section: &str, key: &str, line: usize, why: &str) -> String {
    format!("goethe.toml: [{section}] {key} at line {line}: {why}")
}

fn str_field(table: &toml::Table, text: &str, section: &str, key: &str, env: &str) -> Result<Field<String>, String> {
    if let Ok(v) = std::env::var(env) {
        if !v.is_empty() {
            return Ok(Field { value: Some(v), source: Source::Env });
        }
    }
    let Some(sec) = table.get(section).and_then(|v| v.as_table()) else {
        return Ok(Field::absent());
    };
    let Some(v) = sec.get(key) else {
        return Ok(Field::absent());
    };
    match v.as_str() {
        Some(s) if !s.trim().is_empty() => Ok(Field { value: Some(s.trim().to_string()), source: Source::File }),
        _ => Err(invalid(section, key, line_for(text, section, key), "must be a non-empty string")),
    }
}

fn port_field(table: &toml::Table, text: &str) -> Result<Field<u16>, String> {
    if let Ok(v) = std::env::var("GOETHE_PUBLIC_PORT") {
        if !v.is_empty() {
            let p: u16 = v.parse().map_err(|_| format!("GOETHE_PUBLIC_PORT={v:?} is not a valid port"))?;
            return Ok(Field { value: Some(p), source: Source::Env });
        }
    }
    let Some(sec) = table.get("api").and_then(|v| v.as_table()) else {
        return Ok(Field::absent());
    };
    let Some(v) = sec.get("port") else {
        return Ok(Field::absent());
    };
    let line = line_for(text, "api", "port");
    let n = v.as_integer().ok_or_else(|| invalid("api", "port", line, "must be an integer"))?;
    let p = u16::try_from(n).ok().filter(|p| *p != 0).ok_or_else(|| invalid("api", "port", line, "must be between 1 and 65535"))?;
    Ok(Field { value: Some(p), source: Source::File })
}

fn expose_field(table: &toml::Table, text: &str) -> Result<Field<Mode>, String> {
    if let Ok(v) = std::env::var("GOETHE_API_EXPOSE") {
        if !v.is_empty() {
            let m = Mode::parse(&v).map_err(|e| format!("GOETHE_API_EXPOSE: {e}"))?;
            return Ok(Field { value: Some(m), source: Source::Env });
        }
    }
    let Some(sec) = table.get("api").and_then(|v| v.as_table()) else {
        return Ok(Field::absent());
    };
    let Some(v) = sec.get("expose") else {
        return Ok(Field::absent());
    };
    let line = line_for(text, "api", "expose");
    let s = v.as_str().ok_or_else(|| invalid("api", "expose", line, "must be a string"))?;
    let m = Mode::parse(s).map_err(|e| invalid("api", "expose", line, &e))?;
    Ok(Field { value: Some(m), source: Source::File })
}

fn unknown_key_warnings(table: &toml::Table) -> Vec<String> {
    // Collected once per load so a caller can print each at most once; an unknown key never fails the load.
    let mut warnings = Vec::new();
    for (section, value) in table {
        if !KNOWN_SECTIONS.contains(&section.as_str()) {
            warnings.push(format!("goethe.toml: unknown section [{section}] is ignored"));
            continue;
        }
        let Some(sec) = value.as_table() else { continue };
        for key in sec.keys() {
            if !KNOWN_KEYS.contains(&(section.as_str(), key.as_str())) {
                warnings.push(format!("goethe.toml: unknown key [{section}] {key} is ignored"));
            }
        }
    }
    warnings
}

impl Settings {
    pub fn load(home: &Path) -> Result<Settings, String> {
        // env wins outright per key; otherwise the file is parsed once and a missing key leaves the caller's own default.
        let text = std::fs::read_to_string(path(home)).unwrap_or_default();
        let table: toml::Table = if text.trim().is_empty() {
            toml::Table::new()
        } else {
            toml::from_str(&text).map_err(|e| {
                let line = e.span().map_or(1, |s| line_of(&text, s.start));
                format!("goethe.toml: line {line}: {e}")
            })?
        };
        Ok(Settings {
            api_port: port_field(&table, &text)?,
            api_expose: expose_field(&table, &text)?,
            models_default: str_field(&table, &text, "models", "default", "GOETHE_DEFAULT_MODEL")?,
            models_fast: str_field(&table, &text, "models", "fast", "GOETHE_FAST_MODEL")?,
            connect_node_url: str_field(&table, &text, "connect", "node_url", "GOETHE_CONNECT_NODE_URL")?,
            warnings: unknown_key_warnings(&table),
        })
    }
}

pub fn ensure_template(home: &Path) -> Result<PathBuf, String> {
    // Creates the commented template on first use; leaves an existing file untouched.
    let p = path(home);
    if !p.is_file() {
        std::fs::write(&p, TEMPLATE).map_err(|e| format!("{}: {e}", p.display()))?;
    }
    Ok(p)
}

fn has_named_client(list: &[String]) -> bool {
    // A client more specific than "everyone" and not just this machine, i.e. one `goethe api expose public --allow` added on purpose.
    list.iter().any(|c| {
        let canon = crate::security::canonical_cidr(c).unwrap_or_else(|_| c.clone());
        !canon.ends_with("/0") && canon != "127.0.0.1/32"
    })
}

pub fn check_public_expose_allowed() -> Result<(), String> {
    // A public expose named in goethe.toml must find an allowlist already set up by hand; the file itself never opens the gate.
    let list = crate::security::allowlist_list()?;
    if has_named_client(&list) {
        Ok(())
    } else {
        Err("goethe.toml sets [api] expose = \"public\" but no client is allowlisted yet; \
             run `goethe api expose public --allow <their-ip>/32 --yes` once first, from a terminal you trust. \
             Refusing to bind publicly with an empty allowlist."
            .to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    fn write(dir: &Path, text: &str) {
        std::fs::write(path(dir), text).unwrap();
    }

    #[test]
    fn missing_file_is_all_defaults() {
        let _guard = ENV_LOCK.lock().unwrap();
        let dir = tempfile::tempdir().unwrap();
        let s = Settings::load(dir.path()).unwrap();
        assert!(s.api_port.value.is_none() && s.api_expose.value.is_none());
        assert!(s.warnings.is_empty());
    }

    #[test]
    fn parses_known_keys() {
        let _guard = ENV_LOCK.lock().unwrap();
        let dir = tempfile::tempdir().unwrap();
        write(
            dir.path(),
            "[api]\nport = 9000\nexpose = \"vpn\"\n[models]\ndefault = \"org/big\"\nfast = \"org/small\"\n[connect]\nnode_url = \"https://n\"\n",
        );
        let s = Settings::load(dir.path()).unwrap();
        assert_eq!(s.api_port.value, Some(9000));
        assert_eq!(s.api_port.source, Source::File);
        assert_eq!(s.api_expose.value, Some(Mode::Vpn));
        assert_eq!(s.models_default.value.as_deref(), Some("org/big"));
        assert_eq!(s.models_fast.value.as_deref(), Some("org/small"));
        assert_eq!(s.connect_node_url.value.as_deref(), Some("https://n"));
    }

    #[test]
    fn env_beats_file() {
        let _guard = ENV_LOCK.lock().unwrap();
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), "[api]\nport = 9000\n");
        std::env::set_var("GOETHE_PUBLIC_PORT", "7000");
        let s = Settings::load(dir.path());
        std::env::remove_var("GOETHE_PUBLIC_PORT");
        let s = s.unwrap();
        assert_eq!(s.api_port.value, Some(7000));
        assert_eq!(s.api_port.source, Source::Env);
    }

    #[test]
    fn invalid_port_names_the_key_and_line() {
        let _guard = ENV_LOCK.lock().unwrap();
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), "[api]\nexpose = \"local\"\nport = 0\n");
        let err = Settings::load(dir.path()).unwrap_err();
        assert!(err.contains("line 3") && err.contains("port"), "{err}");
    }

    #[test]
    fn invalid_expose_names_the_key() {
        let _guard = ENV_LOCK.lock().unwrap();
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), "[api]\nexpose = \"lan\"\n");
        let err = Settings::load(dir.path()).unwrap_err();
        assert!(err.contains("expose") && err.contains("unknown mode"), "{err}");
    }

    #[test]
    fn unknown_keys_warn_without_failing() {
        let _guard = ENV_LOCK.lock().unwrap();
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), "[api]\nport = 9000\nbogus = 1\n[weird]\nx = 1\n");
        let s = Settings::load(dir.path()).unwrap();
        assert_eq!(s.warnings.len(), 2);
        assert!(s.warnings.iter().any(|w| w.contains("bogus")));
        assert!(s.warnings.iter().any(|w| w.contains("[weird]")));
    }

    #[test]
    fn template_round_trips() {
        let _guard = ENV_LOCK.lock().unwrap();
        let dir = tempfile::tempdir().unwrap();
        let p = ensure_template(dir.path()).unwrap();
        assert!(p.is_file());
        let before = std::fs::read_to_string(&p).unwrap();
        let s = Settings::load(dir.path()).unwrap();
        assert!(s.api_port.value.is_none(), "an all-comments template changes nothing");
        ensure_template(dir.path()).unwrap();
        assert_eq!(std::fs::read_to_string(&p).unwrap(), before, "a second call leaves an existing file untouched");
    }

    #[test]
    fn public_expose_fails_closed_without_a_named_client() {
        assert!(!has_named_client(&[]));
        assert!(!has_named_client(&["127.0.0.1/32".to_string()]));
        assert!(!has_named_client(&["0.0.0.0/0".to_string()]));
        assert!(has_named_client(&["203.0.113.7/32".to_string()]));
    }
}
