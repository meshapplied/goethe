// Persistent harness connections (OpenCode, Pi, Grok Build, Hermes) with scoped revocable keys and owned-entry cleanup.

use crate::db;
use serde::{Deserialize, Serialize};
use std::ffi::OsString;
use std::path::{Path, PathBuf};

mod config;
mod connection;
mod files;
mod grok;
mod json;
mod probe;
mod state;
mod yaml;

pub use connection::{connect, disconnect};
pub use grok::grok_slug;
pub use probe::{local_endpoint, parse_semver, probe_version};
use state::load_state;

pub const HERMES_MIN_CONTEXT: u64 = 64_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Harness {
    OpenCode,
    Pi,
    GrokBuild,
    Hermes,
}

impl Harness {
    pub const ALL: &'static [Harness] = &[
        Harness::OpenCode,
        Harness::Pi,
        Harness::GrokBuild,
        Harness::Hermes,
    ];

    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "opencode" => Ok(Self::OpenCode),
            "pi" => Ok(Self::Pi),
            "grok" | "grok-build" | "grok_build" => Ok(Self::GrokBuild),
            "hermes" | "hermes-agent" => Ok(Self::Hermes),
            "claude" | "claude-code" => Err("Claude Code is session-only; use: goethe launch claude".to_string()),
            "codex" => Err("Codex is session-only; use: goethe launch codex".to_string()),
            other => Err(format!("unknown harness '{other}' (supported: opencode, pi, grok, hermes; session-only via goethe launch: claude, codex)")),
        }
    }

    pub fn id(self) -> &'static str {
        match self {
            Self::OpenCode => "opencode",
            Self::Pi => "pi",
            Self::GrokBuild => "grok",
            Self::Hermes => "hermes",
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            Self::OpenCode => "OpenCode",
            Self::Pi => "Pi",
            Self::GrokBuild => "Grok Build",
            Self::Hermes => "Hermes",
        }
    }

    pub fn bin(self) -> &'static str {
        match self {
            Self::OpenCode => "opencode",
            Self::Pi => "pi",
            Self::GrokBuild => "grok",
            Self::Hermes => "hermes",
        }
    }

    pub fn min_context(self) -> Option<u64> {
        match self {
            Self::Hermes => Some(HERMES_MIN_CONTEXT),
            Self::OpenCode | Self::Pi | Self::GrokBuild => None,
        }
    }

    pub fn min_version(self) -> (u64, u64, u64) {
        match self {
            Self::OpenCode => (1, 0, 0),
            Self::Pi => (0, 1, 0),
            Self::GrokBuild => (0, 1, 0),
            Self::Hermes => (0, 1, 0),
        }
    }

    pub fn env_var(self) -> &'static str {
        match self {
            Self::Hermes => "GOETHE_HERMES_API_KEY",
            _ => "",
        }
    }

    pub fn config_path(self, user_home: &Path) -> PathBuf {
        self.config_path_with(user_home, &|name| std::env::var_os(name))
    }

    pub(crate) fn config_path_with(
        self,
        user_home: &Path,
        env: &dyn Fn(&str) -> Option<OsString>,
    ) -> PathBuf {
        match self {
            Self::OpenCode => {
                if let Some(path) = env_path_with(env, "OPENCODE_CONFIG") {
                    return path;
                }
                let dir = env_path_with(env, "OPENCODE_CONFIG_DIR").unwrap_or_else(|| {
                    env_path_with(env, "XDG_CONFIG_HOME")
                        .unwrap_or_else(|| user_home.join(".config"))
                        .join("opencode")
                });
                let jsonc = dir.join("opencode.jsonc");
                if jsonc.exists() {
                    jsonc
                } else {
                    dir.join("opencode.json")
                }
            }
            Self::Pi => env_path_with(env, "PI_CODING_AGENT_DIR")
                .unwrap_or_else(|| user_home.join(".pi/agent"))
                .join("models.json"),
            Self::GrokBuild => env_path_with(env, "GROK_HOME")
                .unwrap_or_else(|| user_home.join(".grok"))
                .join("config.toml"),
            Self::Hermes => hermes_home_with(user_home, env).join("config.yaml"),
        }
    }

    pub fn cred_path(self, goethe_home: &Path, user_home: &Path) -> PathBuf {
        self.cred_path_with(goethe_home, user_home, &|name| std::env::var_os(name))
    }

    pub(crate) fn cred_path_with(
        self,
        goethe_home: &Path,
        user_home: &Path,
        env: &dyn Fn(&str) -> Option<OsString>,
    ) -> PathBuf {
        match self {
            Self::OpenCode => goethe_home.join("harnesses").join("opencode.key"),
            Self::Pi => goethe_home.join("harnesses").join("pi.key"),
            Self::GrokBuild => goethe_home.join("harnesses").join("grok.key"),
            Self::Hermes => hermes_home_with(user_home, env).join(".env"),
        }
    }
}

pub(super) fn env_path_with(
    env: &dyn Fn(&str) -> Option<OsString>,
    name: &str,
) -> Option<PathBuf> {
    env(name)
        .filter(|path| !path.is_empty())
        .map(PathBuf::from)
}

fn hermes_home_with(user_home: &Path, env: &dyn Fn(&str) -> Option<OsString>) -> PathBuf {
    env_path_with(env, "HERMES_HOME").unwrap_or_else(|| user_home.join(".hermes"))
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct ConnectionRecord {
    pub harness: String,
    pub version: String,
    pub key_id: String,
    pub endpoint: String,
    pub models: Vec<String>,
    pub config_path: String,
    pub cred_path: String,
    pub owned_keys: Vec<String>,
    pub status: String,
    #[serde(default)]
    entries: config::Entries,
    #[serde(default)]
    credential_hash: Option<String>,
    #[serde(default)]
    created_config_hash: Option<String>,
    #[serde(default)]
    created_credential: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    previous: Option<Box<ConnectionRecord>>,
}

#[derive(Clone, Debug, Serialize)]
pub struct DetectedHarness {
    pub harness: String,
    pub name: String,
    pub version: Option<String>,
    pub supported: bool,
    pub connected: bool,
    pub detail: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct SkippedModel {
    pub model: String,
    pub context: u64,
    pub min_context: u64,
}

#[derive(Clone, Debug, Serialize)]
pub struct ConnectOutcome {
    pub harness: String,
    pub version: String,
    pub endpoint: String,
    pub key_id: String,
    pub models: Vec<String>,
    pub skipped_models: Vec<SkippedModel>,
    pub config_path: String,
    pub cred_path: String,
    pub reused_key: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct DisconnectOutcome {
    pub harness: String,
    pub key_id: String,
    pub key_revoked: bool,
    pub config_path: String,
    pub removed_entries: Vec<String>,
    pub preserved_entries: Vec<String>,
}

pub fn detect_all(goethe_home: &Path) -> Vec<DetectedHarness> {
    // Only installed supported clients are advertised by the CLI and menu.
    let state = db::open(goethe_home)
        .ok()
        .and_then(|con| load_state(&con).ok())
        .unwrap_or_default();
    Harness::ALL
        .iter()
        .filter_map(|&h| {
            let version = probe_version(h).ok()?;
            let connected = state.get(h.id()).is_some_and(|r| r.status == "active");
            let detail = if connected {
                format!("v{version} (connected)")
            } else {
                format!("v{version}")
            };
            Some(DetectedHarness {
                harness: h.id().into(),
                name: h.display_name().into(),
                version: Some(version),
                supported: true,
                connected,
                detail,
            })
        })
        .collect()
}

impl ConnectionRecord {
    fn owns_credential(&self, hash: &str) -> bool {
        self.credential_hash.as_deref() == Some(hash)
            || self
                .previous
                .as_ref()
                .is_some_and(|r| r.owns_credential(hash))
    }

    fn owns_config_file(&self, hash: &str) -> bool {
        self.created_config_hash.as_deref() == Some(hash)
            || self
                .previous
                .as_ref()
                .is_some_and(|r| r.owns_config_file(hash))
    }

    fn credential_file_was_created(&self) -> bool {
        self.created_credential
            || self
                .previous
                .as_ref()
                .is_some_and(|r| r.credential_file_was_created())
    }

    fn owns_entry(&self, key: &str, hash: &str) -> bool {
        self.entries.get(key).is_some_and(|v| v == hash)
            || self
                .previous
                .as_ref()
                .is_some_and(|r| r.owns_entry(key, hash))
    }
}

fn out_limit(ctx: u64) -> u64 {
    (ctx / 4).clamp(256, 32768)
}

fn shell_quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', "'\\''"))
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod regressions;
