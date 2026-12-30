// One heartbeat step for goethed: check the link, build and send a snapshot, record the outcome, choose the next delay.

use crate::client::link::{self, PlatformState};
use crate::client::api::{ApiError, Client};
use crate::snapshot::{self, Collector};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

pub const INTERVAL: Duration = Duration::from_secs(10);
const IDLE_LEASE_INTERVAL: Duration = Duration::from_secs(30);
const FULL_REFRESH: Duration = Duration::from_secs(300);
const MAX_BACKOFF: Duration = Duration::from_secs(60);
const SEND_TIMEOUT: Duration = Duration::from_secs(5);
pub const DEBOUNCE: Duration = Duration::from_secs(1);
pub const MIN_GAP: Duration = Duration::from_secs(2);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reason {
    Start,
    Interval,
    Change,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Outcome {
    Unlinked,
    Unreadable(String),
    Revoked,
    Sent,
    RateLimited(Duration),
    Failed(String),
}

pub struct Worker {
    home: PathBuf,
    collector: Collector,
    client: Option<(String, Client)>,
    failures: u32,
    last_loaded: Option<usize>,
    last_state_sig: Option<u64>,
    lease_until: Option<Instant>,
    server_interval: Option<u64>,
    stream_url: Option<String>,
    stream_live: Option<Arc<AtomicBool>>,
    last_note: Option<String>,
    refused_key: Option<u64>,
    install_key: crate::client::install_key::Registrar,
    seed: u64,
}

impl Worker {
    #[cfg(test)]
    fn with_stream_live(mut self, flag: Arc<AtomicBool>) -> Worker {
        self.stream_live = Some(flag);
        self
    }

    fn is_stream_live(&self) -> bool {
        self.stream_live.as_ref().map_or_else(crate::client::connect::is_live, |f| f.load(Ordering::Acquire))
    }

    pub fn stream_url(&self) -> Option<&str> {
        // The platform the console told this node to dial, as of the last accepted heartbeat.
        self.stream_url.as_deref()
    }

    pub fn new(home: PathBuf, collector: Collector) -> Worker {
        let seed = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(1)
            ^ ((std::process::id() as u64) << 32);
        Worker { home, collector, client: None, failures: 0, last_loaded: None, last_state_sig: None, lease_until: None, server_interval: None, stream_url: None, stream_live: None, last_note: None, refused_key: None, install_key: Default::default(), seed: seed | 1 }
    }

    pub fn step(&mut self, reason: Reason) -> (Outcome, Duration) {
        // Without credentials nothing is built or sent; a revoked link waits for a new login.
        let creds = match link::load_credentials(&self.home) {
            Ok(Some(c)) => c,
            Ok(None) => {
                self.forget();
                crate::errcode::report_unlinked(&self.home);
                return (Outcome::Unlinked, INTERVAL);
            }
            Err(e) => {
                self.forget();
                self.note(&format!("console: credentials not used: {e}"));
                return (Outcome::Unreadable(e), MAX_BACKOFF);
            }
        };
        let mut state = link::load_state(&self.home, &link::link_key(&creds));
        if state.revoked_at.is_some() {
            self.forget();
            return (Outcome::Revoked, INTERVAL);
        }
        if self.client.as_ref().map(|(url, _)| url.as_str()) != Some(creds.platform_url.as_str()) {
            self.lease_until = None;
            match Client::new(&creds.platform_url, SEND_TIMEOUT) {
                Ok(c) => self.client = Some((creds.platform_url.clone(), c)),
                Err(e) => return (self.failed(&mut state, e), self.backoff()),
            }
        }
        let snap = self.collector.build(&self.home, &self.reason_word(reason), state.public_ip.as_deref());
        let loaded = snap.models.loaded.len();
        let state_sig = state_signature(&snap);
        let pending_usage = snap.usage.as_ref().is_some_and(|u| !u.models.is_empty() || !u.requests.is_empty());
        let idle = reason == Reason::Interval && self.last_state_sig == Some(state_sig)
            && !pending_usage && snap.errors.is_empty() && snap.features.is_empty();
        let lease = idle && state.last_ok_at.is_some() && self.failures == 0 && self.lease_until.is_some_and(|until| Instant::now() < until);
        let (data, usage_to) = if lease {
            (br#"{"lease":true}"#.to_vec(), snap.usage.as_ref().map(|u| u.to))
        } else {
            match snapshot::encode_sent(&snap) {
                Ok(d) => d,
                Err(e) => return (self.failed(&mut state, e), self.backoff()),
            }
        };
        let Some((_, client)) = self.client.as_ref() else {
            return (Outcome::Failed("no client".into()), self.backoff());
        };
        match client.heartbeat(&creds.token, &data) {
            Ok(mut reply) => {
                let install_line = self.install_key.step(&self.home, &creds, client, reply.install_key.take(), &mut state);
                self.last_loaded = Some(loaded);
                self.last_state_sig = Some(state_sig);
                if !reply.lease_supported {
                    self.lease_until = None;
                } else if !lease {
                    self.lease_until = Some(Instant::now() + FULL_REFRESH);
                }
                self.server_interval = reply.interval;
                self.stream_url = reply.stream_url;
                if let Some(to) = usage_to {
                    crate::usage_log::mark_sent(&self.home, to);
                }
                crate::errcode::mark_sent(&self.home, &snap.errors);
                crate::features::mark_sent(&self.home, &snap.features);
                if let Some(raw) = reply.workspace_key {
                    self.workspace_key(&creds.workspace.id, &raw);
                }
                if let Some(c) = reply.cluster_id {
                    if let Err(e) = crate::client::wskeys::set_cluster(&self.home, c.as_deref()) {
                        self.note(&format!("console: cluster id not stored: {e}"));
                    }
                }
                if let Some(list) = reply.api_keys {
                    match crate::client::wskeys::receive(&self.home, &creds.workspace.id, &list) {
                        Ok(a) if a.refused > 0 => self.note(&format!("console: {} workspace key record(s) not signed by a pinned key were ignored", a.refused)),
                        Ok(_) => {}
                        Err(e) => self.note(&format!("console: workspace keys not updated: {e}")),
                    }
                }
                if let Some(line) = install_line {
                    self.note(&line);
                }
                if self.failures > 0 || state.last_ok_at.is_none() {
                    self.note(&format!("console: heartbeat OK, linked to workspace {}", link::clean_text(&creds.workspace.name, 64)));
                }
                self.failures = 0;
                state.last_ok_at = Some(snapshot::now_rfc3339());
                if let Some(ip) = reply.public_ip {
                    state.public_ip = ip;
                    state.public_ip_at = state.last_ok_at.clone();
                }
                state.last_error = None;
                state.failures = 0;
                let _ = link::save_state(&self.home, &state);
                (Outcome::Sent, self.next_interval(idle))
            }
            Err(ApiError::Unauthorized) => {
                let now = snapshot::now_rfc3339();
                state.revoked_at = Some(now.clone());
                state.last_error = Some(ApiError::Unauthorized.to_string());
                state.last_error_at = Some(now);
                let _ = link::save_state(&self.home, &state);
                self.note("console: the token was revoked or expired; heartbeats stop until goethe login");
                self.client = None;
                (Outcome::Revoked, INTERVAL)
            }
            Err(ApiError::RateLimited(wait)) => (Outcome::RateLimited(wait), wait),
            Err(e) => (self.failed(&mut state, e.to_string()), self.backoff()),
        }
    }

    fn workspace_key(&mut self, workspace_id: &str, raw: &serde_json::Value) {
        // A record from the reply, used from the next heartbeat; a refused one is logged once per version as PRIVATE_KEY_UNTRUSTED.
        match crate::client::private::receive(&self.home, workspace_id, raw) {
            crate::client::private::Received::Accepted(v) => self.note(&format!("console: workspace key version {v} accepted; private fields are sealed to it")),
            crate::client::private::Received::Held => {}
            crate::client::private::Received::Refused { version, why } => {
                if self.refused_key != Some(version) {
                    self.refused_key = Some(version);
                    let line = format!("workspace key version {version} refused: {why}");
                    crate::errcode::record_at(&self.home, crate::errcode::Code::PrivateKeyUntrusted, &line);
                    self.note(&format!("console: {line}; private fields are not sent"));
                }
            }
        }
    }

    fn reason_word(&self, reason: Reason) -> String {
        // load or unload by whether fewer instances are live than at the last send.
        match reason {
            Reason::Start => "start",
            Reason::Interval => "interval",
            Reason::Change => {
                let now = crate::db::open(&self.home)
                    .ok()
                    .and_then(|c| c.query_row("SELECT COUNT(*) FROM loaded_instances WHERE status IN ('STARTING', 'RUNNING', 'RESTARTING', 'DRAINING', 'STOPPING')", [], |r| r.get::<_, i64>(0)).ok());
                match (self.last_loaded, now) {
                    (Some(before), Some(n)) if (n as usize) < before => "unload",
                    _ => "load",
                }
            }
        }
        .to_string()
    }

    fn failed(&mut self, state: &mut PlatformState, e: String) -> Outcome {
        self.failures = self.failures.saturating_add(1);
        state.failures = self.failures;
        state.last_error = Some(link::clean_text(&e, 300));
        state.last_error_at = Some(snapshot::now_rfc3339());
        let _ = link::save_state(&self.home, state);
        if self.failures == 1 {
            self.note(&format!("console: heartbeat failing: {e}"));
        }
        Outcome::Failed(e)
    }

    fn forget(&mut self) {
        self.client = None;
        self.failures = 0;
        self.last_loaded = None;
        self.last_state_sig = None;
        self.server_interval = None;
        self.lease_until = None;
    }

    fn note(&mut self, line: &str) {
        // One goethed.log line per change of situation, never repeated every tick.
        if self.last_note.as_deref() != Some(line) {
            crate::supervisor::append_goethed_log(&self.home, &format!("{line}\n"));
            self.last_note = Some(line.to_string());
        }
    }

    pub fn backoff(&self) -> Duration {
        backoff_for(self.failures)
    }

    fn next_interval(&mut self, idle: bool) -> Duration {
        // Idle leases are renewed inside the console's 45-second presence window.
        let fallback = if idle && self.stream_url.is_some() && self.is_stream_live() { IDLE_LEASE_INTERVAL } else { INTERVAL };
        let base = self.server_interval.map(|s| Duration::from_secs(s.clamp(5, 60))).unwrap_or(fallback);
        let base = if self.lease_until.is_some() { base.min(IDLE_LEASE_INTERVAL) } else { base };
        self.seed ^= self.seed << 13;
        self.seed ^= self.seed >> 7;
        self.seed ^= self.seed << 17;
        let jitter = (self.seed % 2001) as i64 - 1000;
        Duration::from_millis((base.as_millis() as i64 + jitter).max(1000) as u64)
    }
}

fn state_signature(snap: &snapshot::StateSnapshot) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    serde_json::json!({
        "v": &snap.node.goethe_version,
        "gateway": &snap.node.daemon.gateway_running,
        "private": &snap.node_private,
        "sealed_version": snap.private.as_ref().map(|p| p.ver),
        "directory": &snap.directory,
        "gpu_policy": snap.gpus.iter().map(|g| (g.index, g.allowed)).collect::<Vec<_>>(),
        "models": &snap.models,
        "network": &snap.network,
        "apis": &snap.apis,
        "remote": &snap.remote,
    })
    .to_string()
    .hash(&mut h);
    h.finish()
}

fn backoff_for(failures: u32) -> Duration {
    // 10 s, 20 s, 40 s, then 60 s for every later failure in a row.
    if failures == 0 {
        return INTERVAL;
    }
    let secs = INTERVAL.as_secs().saturating_mul(1u64 << (failures - 1).min(6));
    Duration::from_secs(secs).min(MAX_BACKOFF)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::client::link::{Credentials, Secret, Workspace};
    use crate::client::api::mock;
    use std::os::unix::fs::PermissionsExt;

    const TOKEN: &str = "mesh_node_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

    fn home() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
        dir
    }

    fn creds(url: &str) -> Credentials {
        Credentials {
            platform_url: url.into(),
            node_id: "n1".into(),
            workspace: Workspace { id: "w1".into(), name: "Lab".into() },
            token: Secret::new(TOKEN),
            linked_at: "t".into(),
        }
    }

    fn key() -> String {
        link::link_key(&creds("x"))
    }

    fn link(home: &std::path::Path, url: &str) {
        link::save_credentials(home, &creds(url)).unwrap();
    }

    fn worker(home: &std::path::Path) -> Worker {
        Worker::new(home.to_path_buf(), Collector::fixture("2026-11-11T10:00:00Z".into()))
    }

    #[test]
    fn without_credentials_nothing_touches_the_network() {
        let m = mock::serve(vec![(200, r#"{"ok":true}"#.into())]);
        let dir = home();
        let mut w = worker(dir.path());
        for reason in [Reason::Start, Reason::Interval, Reason::Change] {
            assert_eq!(w.step(reason), (Outcome::Unlinked, INTERVAL));
        }
        std::thread::sleep(Duration::from_millis(100));
        assert_eq!(*m.connections.lock().unwrap(), 0, "no connection without a link");
        assert!(!link::state_path(dir.path()).exists(), "no state file without a link");
        assert!(!dir.path().join("logs").exists());
    }

    #[test]
    fn error_rows_ride_the_heartbeat_until_one_is_accepted() {
        let m = mock::serve(vec![(500, r#"{"error":"server_error"}"#.into()), (200, r#"{"ok":true}"#.into()), (200, r#"{"ok":true}"#.into())]);
        let dir = home();
        std::fs::write(dir.path().join("errors.log"), "1700000000\tINSTALL_DOWNLOAD\t0.4.1\tcould not download <url>\n").unwrap();
        link(dir.path(), &m.url);
        let mut w = worker(dir.path());
        for _ in 0..3 {
            w.step(Reason::Start);
            w.failures = 0;
        }
        let seen = m.seen.lock().unwrap();
        let rows = |i: usize| serde_json::from_str::<serde_json::Value>(&seen[i].body).unwrap()["errors"].as_array().map(Vec::len);
        assert_eq!((rows(0), rows(1), rows(2)), (Some(1), Some(1), None), "kept after a 500, sent again, then gone once accepted");
    }

    #[test]
    fn a_link_sends_the_snapshot_with_the_token() {
        let m = mock::serve(vec![
            (200, r#"{"ok":true,"node_id":"n1","at":"t","interval":30,"public_ip":"198.51.100.9"}"#.into()),
            (200, r#"{"ok":true,"interval":600}"#.into()),
        ]);
        let dir = home();
        link(dir.path(), &m.url);
        let mut w = worker(dir.path());
        let (out, next) = w.step(Reason::Start);
        assert_eq!(out, Outcome::Sent);
        assert!(next >= Duration::from_secs(29) && next <= Duration::from_secs(31), "{next:?}");
        let st = link::load_state(dir.path(), &key());
        assert_eq!(st.public_ip.as_deref(), Some("198.51.100.9"));
        assert!(st.public_ip_at.is_some());
        let (_, next) = w.step(Reason::Interval);
        assert!(next <= Duration::from_secs(61), "the server interval is capped at 60 s: {next:?}");
        let seen = m.seen.lock().unwrap();
        assert_eq!(seen.len(), 2);
        assert_eq!(seen[0].path, "/api/device/heartbeat");
        let second: serde_json::Value = serde_json::from_str(&seen[1].body).unwrap();
        assert!(second["network"]["public_ip"].is_null(), "the reply's address stays off the snapshot while nothing is open publicly");
        assert_eq!(link::load_state(dir.path(), &key()).public_ip.as_deref(), Some("198.51.100.9"), "a reply without public_ip keeps the last one");
        assert_eq!(seen[0].authorization.as_deref(), Some(format!("Bearer {TOKEN}").as_str()));
        assert!(!seen[0].body.contains(TOKEN));
        let v: serde_json::Value = serde_json::from_str(&seen[0].body).unwrap();
        assert_eq!((v["schema"].as_u64(), v["reason"].as_str()), (Some(1), Some("start")));
        let st = link::load_state(dir.path(), &key());
        assert!(st.last_ok_at.is_some() && st.last_error.is_none() && st.revoked_at.is_none());
    }

    #[test]
    fn usage_rows_go_with_the_heartbeat_and_only_an_accepted_send_moves_past_them() {
        let m = mock::serve(vec![(503, "{}".into()), (200, r#"{"ok":true}"#.into()), (200, r#"{"ok":true}"#.into())]);
        let dir = home();
        link(dir.path(), &m.url);
        let now = chrono::Utc::now().timestamp();
        let t = now - now.rem_euclid(60) - 600;
        crate::usage_log::put_minute_for_test(&crate::db::open(dir.path()).unwrap(), t, "org/model", 14844);
        let mut w = worker(dir.path());
        assert!(matches!(w.step(Reason::Interval).0, Outcome::Failed(_)));
        assert_eq!(w.step(Reason::Interval).0, Outcome::Sent);
        assert_eq!(w.step(Reason::Interval).0, Outcome::Sent);
        let seen = m.seen.lock().unwrap();
        let body = |i: usize| serde_json::from_str::<serde_json::Value>(&seen[i].body).unwrap();
        for i in [0, 1] {
            let u = &body(i)["usage"];
            assert_eq!((u["models"][0]["t"].as_i64(), u["models"][0]["completion_tokens"].as_i64()), (Some(t), Some(14844)), "sent until accepted");
            assert!(u["models"][0].get("prompt_tokens").is_some() && body(i)["apis"].is_array());
            assert_eq!(u["requests"][0]["modality"].as_str(), Some("chat"), "per-dimension rows go to the console with the minute");
        }
        let after = &body(2)["usage"];
        assert!(after.is_null() || after["models"].as_array().unwrap().is_empty(), "an accepted minute is not sent again: {after}");
    }

    #[test]
    fn a_signed_workspace_key_in_a_reply_seals_from_the_next_heartbeat_and_a_refused_one_is_noted_once() {
        let pk = goethe_proto::testkit::Passkey::new("k1");
        let wdk = goethe_proto::SealKey::generate();
        let good = crate::client::private::tests::record(&pk, "w1", 1, "u1", &wdk);
        let forged = crate::client::private::tests::record(&goethe_proto::testkit::Passkey::new("k1"), "w1", 2, "u1", &goethe_proto::SealKey::generate());
        let reply = |k: &serde_json::Value| (200, serde_json::json!({"ok": true, "workspace_key": k}).to_string());
        let m = mock::serve(vec![reply(&forged), reply(&forged), reply(&good), reply(&good), (200, r#"{"ok":true}"#.into())]);
        let dir = home();
        link(dir.path(), &m.url);
        crate::client::remote::pin(dir.path(), pk.trust("u1", goethe_proto::Kind::Trust), "login").unwrap();
        crate::db::open(dir.path()).unwrap();
        crate::features::command(dir.path(), "status");
        let mut w = worker(dir.path());
        for _ in 0..5 {
            assert_eq!(w.step(Reason::Interval).0, Outcome::Sent);
        }
        let seen = m.seen.lock().unwrap();
        let body = |i: usize| serde_json::from_str::<serde_json::Value>(&seen[i].body).unwrap();
        assert_eq!(body(0)["features"]["cli.status"], 1);
        assert!(body(1)["features"].is_null(), "an accepted count is not sent again");
        for i in 0..3 {
            assert!(body(i)["private"].is_null(), "nothing sealed before a signed key: {i}");
        }
        let log = std::fs::read_to_string(dir.path().join("errors.log")).unwrap();
        assert_eq!(log.matches("PRIVATE_KEY_UNTRUSTED").count(), 1, "once per refused version: {log}");
        let row = &body(1)["errors"][0];
        assert_eq!((row["code"].as_str(), row["component"].as_str()), (Some("PRIVATE_KEY_UNTRUSTED"), Some("link")));
        assert!(row["detail"].as_str().is_some_and(|d| d.starts_with("workspace key version 2 refused")), "{row}");
        let env: goethe_proto::Envelope = serde_json::from_value(body(3)["private"].clone()).unwrap();
        assert!(goethe_proto::open_private(&wdk, &env).is_some(), "sealed to the accepted key from the next heartbeat");
        assert_eq!(crate::client::private::load(dir.path()).unwrap().version, 1);
    }

    #[test]
    fn a_reply_hands_the_node_its_cluster_and_signed_workspace_keys() {
        let pk = goethe_proto::testkit::Passkey::new("k1");
        let rec = crate::client::wskeys::tests::record(&pk, "w1", "ck-a", "goethe_ck_aaaaaaaaaaaaaaaa", Some("c1"), &[], None);
        let m = mock::serve(vec![
            (200, serde_json::json!({"ok": true, "cluster_id": "c1", "api_keys": [rec]}).to_string()),
            (200, r#"{"ok":true}"#.into()),
            (200, r#"{"ok":true,"cluster_id":null,"api_keys":[]}"#.into()),
        ]);
        let dir = home();
        link(dir.path(), &m.url);
        crate::client::remote::pin(dir.path(), pk.trust("u1", goethe_proto::Kind::Trust), "login").unwrap();
        let mut w = worker(dir.path());
        let held = |d: &std::path::Path| crate::client::wskeys::held(&crate::db::open(d).unwrap()).unwrap().len();
        assert_eq!(w.step(Reason::Interval).0, Outcome::Sent);
        assert_eq!(held(dir.path()), 1, "for this node's cluster");
        assert_eq!(w.step(Reason::Interval).0, Outcome::Sent);
        assert_eq!(held(dir.path()), 1, "a reply without the fields changes nothing");
        assert_eq!(w.step(Reason::Interval).0, Outcome::Sent);
        assert_eq!(held(dir.path()), 0, "an empty list revokes");
        assert!(crate::db::setting(&crate::db::open(dir.path()).unwrap(), "cluster_id").is_none());
    }

    #[test]
    fn failures_back_off_and_recover() {
        let m = mock::serve(vec![(503, "{}".into()), (500, "{}".into()), (200, r#"{"ok":true}"#.into())]);
        let dir = home();
        link(dir.path(), &m.url);
        let mut w = worker(dir.path());
        let (out, next) = w.step(Reason::Interval);
        assert!(matches!(out, Outcome::Failed(_)) && next == Duration::from_secs(10));
        let (_, next) = w.step(Reason::Interval);
        assert_eq!(next, Duration::from_secs(20));
        let st = link::load_state(dir.path(), &key());
        assert_eq!(st.failures, 2);
        assert!(st.last_error.unwrap().contains("500"));
        assert_eq!(w.step(Reason::Interval).0, Outcome::Sent);
        assert_eq!(link::load_state(dir.path(), &key()).failures, 0);
        assert_eq!(backoff_for(3), Duration::from_secs(40));
        assert_eq!(backoff_for(4), MAX_BACKOFF);
        assert_eq!(backoff_for(40), MAX_BACKOFF);
    }

    #[test]
    fn a_429_waits_without_counting_as_a_failure() {
        let m = mock::serve(vec![(200, r#"{"ok":true}"#.into()), (429, r#"{"error":"rate_limited"}"#.into()), (200, r#"{"ok":true}"#.into())]);
        let dir = home();
        link(dir.path(), &m.url);
        let mut w = worker(dir.path());
        assert_eq!(w.step(Reason::Start).0, Outcome::Sent);
        assert_eq!(w.step(Reason::Change), (Outcome::RateLimited(Duration::from_secs(2)), Duration::from_secs(2)));
        let st = link::load_state(dir.path(), &key());
        assert!(st.failures == 0 && st.last_error.is_none() && st.revoked_at.is_none());
        assert_eq!(w.backoff(), INTERVAL, "no backoff growth");
        assert_eq!(w.step(Reason::Change).0, Outcome::Sent);
    }

    #[test]
    fn a_401_marks_the_link_revoked_and_stops_sending() {
        let m = mock::serve(vec![(401, r#"{"error":"unauthorized"}"#.into())]);
        let dir = home();
        link(dir.path(), &m.url);
        let mut w = worker(dir.path());
        assert_eq!(w.step(Reason::Interval).0, Outcome::Revoked);
        assert_eq!(w.step(Reason::Change).0, Outcome::Revoked);
        assert_eq!(w.step(Reason::Interval).0, Outcome::Revoked);
        assert_eq!(m.seen.lock().unwrap().len(), 1, "nothing is sent after a 401");
        assert!(link::load_state(dir.path(), &key()).revoked_at.is_some());
        link::remove_credentials(dir.path()).unwrap();
        assert_eq!(w.step(Reason::Interval).0, Outcome::Unlinked);
    }

    #[test]
    fn unreadable_credentials_are_not_used() {
        let m = mock::serve(vec![(200, r#"{"ok":true}"#.into())]);
        let dir = home();
        link(dir.path(), &m.url);
        std::fs::set_permissions(link::credentials_path(dir.path()), std::fs::Permissions::from_mode(0o640)).unwrap();
        let mut w = worker(dir.path());
        assert!(matches!(w.step(Reason::Start).0, Outcome::Unreadable(e) if e.contains("chmod 600")));
        assert_eq!(*m.connections.lock().unwrap(), 0);
    }

    #[test]
    fn idle_leases_require_negotiation_and_periodic_full_refresh() {
        let reply = r#"{"ok":true,"lease_supported":true,"interval":30}"#;
        let m = mock::serve(vec![(200, reply.into()), (200, reply.into()), (200, reply.into()), (200, "{}".into()), (200, reply.into())]);
        let dir = home();
        link(dir.path(), &m.url);
        let mut w = worker(dir.path());
        assert_eq!(w.step(Reason::Start).0, Outcome::Sent);
        assert_eq!(w.step(Reason::Interval).0, Outcome::Sent);
        w.lease_until = Some(Instant::now());
        assert_eq!(w.step(Reason::Interval).0, Outcome::Sent);
        assert!(matches!(w.step(Reason::Interval).0, Outcome::Failed(_)));
        assert_eq!(w.step(Reason::Interval).0, Outcome::Sent);
        let seen = m.seen.lock().unwrap();
        let lease = r#"{"lease":true}"#;
        assert_eq!(seen[1].body, lease);
        for i in [0, 2, 4] {
            assert!(seen[i].body.contains("\"node\""));
        }
    }

    #[test]
    fn lease_refusal_after_a_console_rollback_restores_full_snapshots() {
        let m = mock::serve(vec![
            (200, r#"{"ok":true,"lease_supported":true}"#.into()),
            (400, r#"{"error":"unsupported_payload"}"#.into()),
            (200, r#"{"ok":true}"#.into()),
            (200, r#"{"ok":true}"#.into()),
        ]);
        let dir = home();
        link(dir.path(), &m.url);
        let mut w = worker(dir.path());
        assert_eq!(w.step(Reason::Start).0, Outcome::Sent);
        assert!(matches!(w.step(Reason::Interval).0, Outcome::Failed(_)));
        assert_eq!(w.step(Reason::Interval).0, Outcome::Sent);
        assert_eq!(w.step(Reason::Interval).0, Outcome::Sent);
        let seen = m.seen.lock().unwrap();
        assert_eq!(seen[1].body, r#"{"lease":true}"#);
        for request in &seen[2..] {
            let body: serde_json::Value = serde_json::from_str(&request.body).unwrap();
            assert!(body["node"].is_object());
        }
    }

    #[test]
    fn pending_usage_and_errors_override_the_idle_lease() {
        let reply = r#"{"ok":true,"lease_supported":true,"interval":60}"#;
        let m = mock::serve(vec![(200, reply.into()); 3]);
        let dir = home();
        link(dir.path(), &m.url);
        let mut w = worker(dir.path());
        let (_, next) = w.step(Reason::Start);
        assert!(next <= Duration::from_secs(31));
        let now = chrono::Utc::now().timestamp();
        let con = crate::db::open(dir.path()).unwrap();
        let t = now - now.rem_euclid(60) - 600;
        crate::db::set_setting(&con, "usage_sent_t", &t.to_string()).unwrap();
        crate::usage_log::put_minute_for_test(&con, t, "org/model", 777);
        crate::errcode::record_at(dir.path(), crate::errcode::Code::ModelFit, "local diagnostic");
        assert_eq!(w.step(Reason::Interval).0, Outcome::Sent);
        assert_eq!(w.step(Reason::Interval).0, Outcome::Sent);
        let seen = m.seen.lock().unwrap();
        let second: serde_json::Value = serde_json::from_str(&seen[1].body).unwrap();
        assert_eq!(second["errors"][0]["code"], "MODEL_FIT");
        assert_eq!(second["usage"]["models"][0]["completion_tokens"], 777);
        assert_eq!(seen[2].body, r#"{"lease":true}"#);
    }

    #[test]
    fn idle_node_with_managed_stream_uses_longer_lease_interval() {
        let m = mock::serve(vec![
            (200, r#"{"ok":true,"stream":{"url":"https://server.goethe.sh"}}"#.into()),
            (200, r#"{"ok":true,"stream":{"url":"https://server.goethe.sh"}}"#.into()),
            (200, r#"{"ok":true,"stream":{"url":"https://server.goethe.sh"}}"#.into()),
            (200, r#"{"ok":true,"stream":{"url":"https://server.goethe.sh"}}"#.into()),
            (200, r#"{"ok":true,"stream":{"url":"https://server.goethe.sh"},"interval":15}"#.into()),
        ]);
        let dir = home();
        link(dir.path(), &m.url);
        let live = Arc::new(AtomicBool::new(false));
        let mut w = worker(dir.path()).with_stream_live(live.clone());
        let (out1, next1) = w.step(Reason::Start);
        assert_eq!(out1, Outcome::Sent);
        assert!(next1 <= Duration::from_secs(12), "initial start keeps normal interval: {next1:?}");
        let (out2, next2) = w.step(Reason::Interval);
        assert_eq!(out2, Outcome::Sent);
        assert!(next2 <= Duration::from_secs(12), "stream URL without live connection keeps 10s interval: {next2:?}");
        live.store(true, Ordering::Release);
        let (out3, next3) = w.step(Reason::Interval);
        assert_eq!(out3, Outcome::Sent);
        assert!(next3 >= Duration::from_secs(29) && next3 <= Duration::from_secs(31), "live stream + idle uses 30s lease fallback: {next3:?}");
        live.store(false, Ordering::Release);
        let (out4, next4) = w.step(Reason::Interval);
        assert_eq!(out4, Outcome::Sent);
        assert!(next4 <= Duration::from_secs(12), "disconnected stream returns to 10s interval: {next4:?}");
        live.store(true, Ordering::Release);
        let (out5, next5) = w.step(Reason::Interval);
        assert_eq!(out5, Outcome::Sent);
        assert!(next5 >= Duration::from_secs(14) && next5 <= Duration::from_secs(16), "explicit server interval preserved for compatibility: {next5:?}");
    }

    #[test]
    fn outage_backs_off_and_preserves_usage_and_errors_without_double_send() {
        let m = mock::serve(vec![
            (503, "{}".into()),
            (503, "{}".into()),
            (200, r#"{"ok":true}"#.into()),
            (200, r#"{"ok":true}"#.into()),
        ]);
        let dir = home();
        link(dir.path(), &m.url);
        let now = chrono::Utc::now().timestamp();
        let t = now - now.rem_euclid(60) - 600;
        crate::usage_log::put_minute_for_test(&crate::db::open(dir.path()).unwrap(), t, "org/model", 777);
        std::fs::write(dir.path().join("errors.log"), "1700000001\tCMD_FAILED\t0.4.1\tsynthetic\n").unwrap();
        let mut w = worker(dir.path());
        let (o1, d1) = w.step(Reason::Interval);
        let (o2, d2) = w.step(Reason::Interval);
        assert!(matches!(o1, Outcome::Failed(_)) && d1 == Duration::from_secs(10));
        assert!(matches!(o2, Outcome::Failed(_)) && d2 == Duration::from_secs(20));
        assert_eq!(w.step(Reason::Interval).0, Outcome::Sent);
        assert_eq!(w.step(Reason::Interval).0, Outcome::Sent);
        let seen = m.seen.lock().unwrap();
        let b2: serde_json::Value = serde_json::from_str(&seen[2].body).unwrap();
        let b3: serde_json::Value = serde_json::from_str(&seen[3].body).unwrap();
        assert_eq!(b2["usage"]["models"][0]["completion_tokens"].as_i64(), Some(777));
        assert_eq!(b2["errors"].as_array().map(Vec::len), Some(1));
        assert!(b3["usage"].is_null() || b3["usage"]["models"].as_array().unwrap().is_empty());
        assert!(b3["errors"].is_null());
    }
}
