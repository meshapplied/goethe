// Regression tests for ownership, journal recovery, and loopback discovery.

use super::{
    config, connection::connect_with, disconnect, files, probe, state, ConnectOutcome, Harness,
};
use crate::{db, launch::Served, security};
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::path::Path;
use std::sync::Barrier;
use std::time::{Duration, Instant};
use tempfile::TempDir;

const ENDPOINT: &str = "http://127.0.0.1:4242";
const MODEL: &str = "org/model";

fn model() -> Served {
    Served {
        model: MODEL.into(),
        ctx: 65_536,
        reasoning: false,
    }
}

fn connect(home: &Path, user: &Path, h: Harness) -> Result<ConnectOutcome, String> {
    connect_with(
        home,
        user,
        h,
        None,
        "2.7.0".into(),
        ENDPOINT.into(),
        vec![model()],
        false,
    )
}

fn key_count(home: &Path) -> i64 {
    db::open(home)
        .unwrap()
        .query_row("SELECT COUNT(*) FROM api_keys", [], |row| row.get(0))
        .unwrap()
}

fn write(path: &Path, value: &str) {
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, value).unwrap();
}

#[test]
fn unmanaged_or_malformed_pi_provider_never_creates_a_key() {
    let home = TempDir::new().unwrap();
    let user = TempDir::new().unwrap();
    let config = Harness::Pi.config_path_with(user.path(), &|_| None);
    for existing in [
        r#"{"providers":{"goethe":{"name":"existing"}}}"#,
        r#"{"providers":[]}"#,
    ] {
        write(&config, existing);
        assert!(connect(home.path(), user.path(), Harness::Pi).is_err());
        assert_eq!(fs::read_to_string(&config).unwrap(), existing);
        assert_eq!(key_count(home.path()), 0);
        assert!(!Harness::Pi.cred_path_with(home.path(), user.path(), &|_| None).exists());
    }
}

#[test]
fn annotated_hermes_provider_header_keeps_the_existing_mapping() {
    let home = TempDir::new().unwrap();
    let user = TempDir::new().unwrap();
    let config = Harness::Hermes.config_path_with(user.path(), &|_| None);
    let original =
        "providers: # existing providers\n    native:\n        api: https://example.invalid\n";
    write(&config, original);
    let out = connect(home.path(), user.path(), Harness::Hermes).unwrap();
    let current = fs::read_to_string(&config).unwrap();
    let parsed: serde_yaml_ng::Value = serde_yaml_ng::from_str(&current).unwrap();
    assert_eq!(
        parsed["providers"]["native"]["api"],
        "https://example.invalid"
    );
    assert_eq!(parsed["providers"]["goethe"]["discover_models"], true);
    assert_eq!(current.matches("providers:").count(), 1);
    disconnect(home.path(), user.path(), Harness::Hermes).unwrap();
    assert_eq!(fs::read_to_string(config).unwrap(), original);
    assert!(!Path::new(&out.cred_path).exists());
}

#[test]
fn disconnect_revokes_but_preserves_user_edits_to_owned_entries_or_credentials() {
    let home = TempDir::new().unwrap();
    let user = TempDir::new().unwrap();
    let connection = connect(home.path(), user.path(), Harness::Pi).unwrap();
    let config = Path::new(&connection.config_path);
    let credential = Path::new(&connection.cred_path);
    let edited = fs::read_to_string(config)
        .unwrap()
        .replace("Goethe: org/model", "User's edit");
    write(config, &edited);
    write(credential, "synthetic-new-user-key\n");
    assert!(connect(home.path(), user.path(), Harness::Pi).is_err());
    let outcome = disconnect(home.path(), user.path(), Harness::Pi).unwrap();
    assert!(outcome.key_revoked);
    assert_eq!(
        outcome.preserved_entries,
        vec![connection.cred_path.clone(), "providers.goethe".to_string()]
    );
    assert_eq!(fs::read_to_string(config).unwrap(), edited);
    assert_eq!(
        fs::read_to_string(credential).unwrap(),
        "synthetic-new-user-key\n"
    );
    assert_eq!(key_count(home.path()), 0);
    assert!(
        !disconnect(home.path(), user.path(), Harness::Pi)
            .unwrap()
            .key_revoked
    );
}

#[test]
fn revocation_failure_is_reported_and_leaves_disconnect_retryable() {
    let home = TempDir::new().unwrap();
    let user = TempDir::new().unwrap();
    let record = connect(home.path(), user.path(), Harness::Pi).unwrap();
    let con = db::open(home.path()).unwrap();
    con.execute_batch("CREATE TRIGGER reject_harness_delete BEFORE DELETE ON api_keys BEGIN SELECT RAISE(FAIL, 'test rejection'); END;").unwrap();
    let error = disconnect(home.path(), user.path(), Harness::Pi).unwrap_err();
    assert!(error.contains("could not revoke harness key"));
    assert!(Path::new(&record.cred_path).exists());
    assert_eq!(key_count(home.path()), 1);
    con.execute_batch("DROP TRIGGER reject_harness_delete")
        .unwrap();
    assert!(
        disconnect(home.path(), user.path(), Harness::Pi)
            .unwrap()
            .key_revoked
    );
    assert_eq!(key_count(home.path()), 0);
    assert!(!Path::new(&record.config_path).exists());
    assert!(!Path::new(&record.cred_path).exists());
}

#[test]
fn connect_serializes_competing_processes_and_reuses_the_committed_key() {
    let home = TempDir::new().unwrap();
    let user = TempDir::new().unwrap();
    let ready = Barrier::new(2);
    let ids = std::thread::scope(|s| {
        let start = || {
            ready.wait();
            connect(home.path(), user.path(), Harness::Pi).unwrap()
        };
        let left = s.spawn(start);
        let right = s.spawn(start);
        [left.join().unwrap(), right.join().unwrap()]
    });
    assert_eq!(ids[0].key_id, ids[1].key_id);
    assert_ne!(ids[0].reused_key, ids[1].reused_key);
    assert_eq!(key_count(home.path()), 1);
}

#[test]
fn recovered_pending_files_activate_the_journal_without_replacing_the_key() {
    let home = TempDir::new().unwrap();
    let user = TempDir::new().unwrap();
    let h = Harness::Pi;
    let connected = connect(home.path(), user.path(), h).unwrap();
    let mut con = state::write_connection(home.path()).unwrap();
    let mut settings = state::load_state(&con).unwrap();
    let old = settings.get(h.id()).unwrap().clone();
    let token = security::new_token();
    let mut pending = old.clone();
    pending.status = "pending".into();
    pending.previous = Some(Box::new(old));
    pending.credential_hash = Some(security::token_hash(&token));
    state::begin(&mut con, &mut settings, &mut pending, &token, MODEL.into()).unwrap();
    let path = Path::new(&connected.cred_path);
    files::Snapshot::read(path)
        .unwrap()
        .replace(path, Some(&format!("{token}\n")), true)
        .unwrap();
    assert_eq!(key_count(home.path()), 2);

    let result = connect(home.path(), user.path(), h).unwrap();
    assert_eq!(result.key_id, pending.key_id);
    assert!(result.reused_key);
    assert_eq!(key_count(home.path()), 1);
}

#[test]
fn an_explicit_scope_change_carries_existing_rate_and_expiry_limits() {
    let home = TempDir::new().unwrap();
    let user = TempDir::new().unwrap();
    let h = Harness::Pi;
    let connected = connect(home.path(), user.path(), h).unwrap();
    let con = db::open(home.path()).unwrap();
    con.execute(
        "UPDATE api_keys SET rpm_limit = 7, expires_at = '2030-01-01' WHERE key_id = ?1",
        [&connected.key_id],
    )
    .unwrap();
    let requested = [MODEL.to_string(), "org/second".to_string()];
    let out = connect_with(
        home.path(),
        user.path(),
        h,
        Some(&requested),
        "2.7.0".into(),
        ENDPOINT.into(),
        vec![
            model(),
            Served {
                model: requested[1].clone(),
                ..model()
            },
        ],
        false,
    )
    .unwrap();
    assert_ne!(connected.key_id, out.key_id);
    assert_eq!(key_count(home.path()), 1);
    let limits: (i64, String) = con
        .query_row(
            "SELECT rpm_limit, expires_at FROM api_keys WHERE key_id = ?1",
            [&out.key_id],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .unwrap();
    assert_eq!(limits, (7, "2030-01-01".into()));
}

fn gateway_replies(listener: TcpListener, responses: &[(u16, &str, bool)]) {
    // The health, denied unauthenticated request, and scoped model discovery are served in order.
    listener.set_nonblocking(true).unwrap();
    for &(status, body, authenticated) in responses {
        let deadline = Instant::now() + Duration::from_secs(3);
        let mut stream = loop {
            match listener.accept() {
                Ok((stream, _)) => break stream,
                Err(e)
                    if e.kind() == std::io::ErrorKind::WouldBlock && Instant::now() < deadline =>
                {
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(e) => panic!("fixture gateway did not receive request: {e}"),
            }
        };
        stream
            .set_read_timeout(Some(Duration::from_secs(3)))
            .unwrap();
        let mut lines = BufReader::new(&stream).lines();
        let mut bearer = false;
        while let Some(line) = lines.next().transpose().unwrap() {
            if line.is_empty() {
                break;
            }
            bearer |= line
                .to_ascii_lowercase()
                .starts_with("authorization: bearer ");
        }
        assert_eq!(bearer, authenticated);
        write!(stream, "HTTP/1.1 {status} Fixture\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
    }
}

#[test]
fn discovery_rejects_an_unapproved_gateway_model_and_rolls_back() {
    let home = TempDir::new().unwrap();
    let user = TempDir::new().unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let endpoint = format!("http://{}", listener.local_addr().unwrap());
    std::thread::scope(|thread| {
        thread.spawn(|| gateway_replies(listener, &[
            (200, r#"{"status":"ok"}"#, false),
            (401, r#"{"error":{"code":"invalid_api_key"}}"#, false),
            (200, r#"{"object":"list","data":[{"id":"org/model","owned_by":"goethe"},{"id":"org/unapproved","owned_by":"goethe"}]}"#, true),
        ]));
        let error = connect_with(
            home.path(),
            user.path(),
            Harness::Pi,
            None,
            "2.7.0".into(),
            endpoint,
            vec![model()],
            true,
        )
        .unwrap_err();
        assert!(error.contains("outside the approved harness scope"));
    });
    assert_eq!(key_count(home.path()), 0);
    assert!(!Harness::Pi.config_path_with(user.path(), &|_| None).exists());
    assert!(!Harness::Pi.cred_path_with(home.path(), user.path(), &|_| None).exists());
}

#[test]
fn native_version_gates_match_the_tested_provider_schemas() {
    let rendering = |h, version| {
        config::render(
            h,
            version,
            "",
            ENDPOINT,
            Path::new("/tmp/fixture.key"),
            &[model()],
            &config::Entries::new(),
        )
        .unwrap()
        .0
    };
    assert!(!rendering(Harness::OpenCode, (2, 5, 1)).contains("discovery"));
    assert!(rendering(Harness::OpenCode, (2, 6, 0)).contains("\"format\": \"openai\""));
    assert!(!rendering(Harness::Hermes, (1, 0, 0)).contains("discover_models"));
    assert!(rendering(Harness::Hermes, (1, 1, 2)).contains("discover_models: true"));
    assert!(probe::supported_version(
        Harness::Hermes,
        "Hermes Agent vunknown (2026.4.28)\nSDK 2.3.4"
    )
    .is_err());
    assert_eq!(
        probe::supported_version(Harness::Hermes, "Hermes Agent v1.1.2 (2026.12.18)").unwrap(),
        "1.1.2"
    );
    assert!(probe::validate_endpoint("https://127.0.0.1:4321").is_err());
    assert!(probe::validate_endpoint("http://127.0.0.1:4321/elsewhere").is_err());
}
