// Controlled-clock tests for key overlap, credential audit and member offboarding.

use super::*;
use crate::gateway_cache::{self, GatewayCache};
use crate::security;
use std::os::unix::fs::PermissionsExt;

struct World {
    dir: tempfile::TempDir,
    t: i64,
}

impl World {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let t = 1_800_000_000;
        set_test_clock(dir.path(), Some(t));
        World { dir, t }
    }
    fn home(&self) -> &Path {
        self.dir.path()
    }
    fn at(&self, offset: i64) {
        set_test_clock(self.home(), Some(self.t + offset));
    }
    fn time(&self, offset: i64) -> String {
        chrono::DateTime::from_timestamp(self.t + offset, 0)
            .unwrap()
            .to_rfc3339_opts(chrono::SecondsFormat::Secs, true)
    }
}

impl Drop for World {
    fn drop(&mut self) {
        set_test_clock(self.home(), None);
    }
}

fn valid(home: &Path, token: &str) -> bool {
    let s = gateway_cache::load(home);
    s.has_key_hash(&security::token_hash(token))
}

fn audit(home: &Path) -> Vec<serde_json::Value> {
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let p = home.join(format!(
        "audit-{}.json",
        N.fetch_add(1, std::sync::atomic::Ordering::SeqCst)
    ));
    export_audit(home, &p).unwrap();
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(&p).unwrap()).unwrap();
    std::fs::remove_file(p).unwrap();
    v["events"].as_array().unwrap().clone()
}

#[tokio::test]
async fn overlap_shares_one_key_and_ends_at_the_exact_boundary_across_restarts() {
    let w = World::new();
    let h = w.home();
    let (id, old) = security::create_key(h, "laptop", Some(7), Some(&w.time(5000)), Some("org/a,org/b"), true).unwrap();
    let (_, other) = security::create_key(h, "other", None, None, None, false).unwrap();
    let cache = GatewayCache::open(h);
    for bad in [0, -1, 3601, i64::MAX] {
        assert!(rotate(h, &id, Some(bad)).is_err());
        assert!(valid(h, &old));
    }
    let new = rotate(h, &id, Some(60)).unwrap().0;
    let old_key = cache.resolve_token(&old).await.unwrap();
    let new_key = cache.resolve_token(&new).await.unwrap();
    assert_eq!(old_key.key_id, id);
    assert_eq!(
        (
            &old_key.key_id,
            old_key.rpm_limit,
            &old_key.expires_at,
            &old_key.model_scope,
            old_key.is_admin
        ),
        (
            &new_key.key_id,
            new_key.rpm_limit,
            &new_key.expires_at,
            &new_key.model_scope,
            new_key.is_admin
        )
    );
    assert!(rotate(h, &id, Some(60)).unwrap_err().contains("already has an overlap"));
    assert!(valid(h, &old) && valid(h, &new));

    security::set_models(h, &id, Some("org/b")).unwrap();
    let _ = cache.exact().await;
    for token in [&old, &new] {
        assert_eq!(
            cache.resolve_token(token).await.unwrap().model_scope.as_deref(),
            Some("org/b")
        );
    }
    drop(cache);
    let restarted = GatewayCache::open(h);
    w.at(59);
    assert!(restarted.exact().await.has_key_hash(&security::token_hash(&old)));
    let before_boundary = restarted.current();
    w.at(60);
    assert!(
        !before_boundary.has_key_hash(&security::token_hash(&old)),
        "even a cached snapshot refuses at the boundary"
    );
    assert!(restarted.resolve_token(&old).await.is_none());
    assert!(restarted.resolve_token(&new).await.is_some());
    assert!(restarted.resolve_token(&other).await.is_some());
    let _ = restarted.exact().await;
    w.at(30);
    assert!(
        !valid(h, &old),
        "a backward clock does not revive an observed expired overlap"
    );

    w.at(60);
    let third = rotate(h, &id, Some(30)).unwrap().0;
    end_overlap(h, &id).unwrap();
    end_overlap(h, &id).unwrap();
    assert!(!valid(h, &new) && valid(h, &third));
    let fourth = rotate(h, &id, Some(30)).unwrap().0;
    let fifth = security::rotate_secret(h, &id).unwrap();
    assert!(!valid(h, &third) && !valid(h, &fourth) && valid(h, &fifth));
    let sixth = rotate(h, &id, Some(30)).unwrap().0;
    security::revoke_key(h, &id).unwrap();
    assert!(!valid(h, &fifth) && !valid(h, &sixth));
    assert!(valid(h, &other));
}

#[test]
fn overlap_never_outlives_the_original_or_a_shortened_expiry() {
    let w = World::new();
    let h = w.home();
    let (id, old) = security::create_key(h, "short", None, Some(&w.time(20)), None, false).unwrap();
    let new = rotate(h, &id, Some(3600)).unwrap().0;
    let con = db::open(h).unwrap();
    let until = || -> i64 {
        con.query_row("SELECT until FROM api_key_overlaps WHERE key_id=?1", [&id], |r| {
            r.get(0)
        })
        .unwrap()
    };
    assert_eq!(until(), w.t + 20);
    w.at(19);
    assert!(valid(h, &old) && valid(h, &new));
    w.at(20);
    assert!(!valid(h, &old) && !valid(h, &new));
    assert!(rotate(h, &id, Some(10)).is_err());

    w.at(0);
    let (id2, old2) = security::create_key(h, "narrow", None, Some(&w.time(1000)), None, false).unwrap();
    let new2 = rotate(h, &id2, Some(100)).unwrap().0;
    security::set_limits(h, &id2, 120, Some(&w.time(10))).unwrap();
    security::set_limits(h, &id2, 120, Some(&w.time(2000))).unwrap();
    w.at(10);
    assert!(!valid(h, &old2));
    assert!(valid(h, &new2));

    let day = chrono::DateTime::from_timestamp(w.t, 0).unwrap().date_naive();
    let midnight = day.succ_opt().unwrap().and_hms_opt(0, 0, 0).unwrap().and_utc().timestamp();
    set_test_clock(h, Some(midnight - 15));
    let (id3, _) = security::create_key(h, "day", None, None, None, false).unwrap();
    con.execute(
        "UPDATE api_keys SET expires_at=?1 WHERE key_id=?2",
        params![day.to_string(), id3],
    )
    .unwrap();
    rotate(h, &id3, Some(60)).unwrap();
    let end: i64 = con
        .query_row("SELECT until FROM api_key_overlaps WHERE key_id=?1", [&id3], |r| {
            r.get(0)
        })
        .unwrap();
    assert_eq!(end, midnight);
}

#[test]
fn concurrent_overlap_rotations_create_only_one_replacement() {
    let w = World::new();
    let h = w.home();
    let (id, old) = security::create_key(h, "concurrent", None, None, None, false).unwrap();
    let barrier = std::sync::Arc::new(std::sync::Barrier::new(4));
    let threads: Vec<_> = (0..4)
        .map(|_| {
            let barrier = barrier.clone();
            let home = h.to_path_buf();
            let id = id.clone();
            std::thread::spawn(move || {
                barrier.wait();
                rotate(&home, &id, Some(60))
            })
        })
        .collect();
    let results: Vec<_> = threads.into_iter().map(|t| t.join().unwrap()).collect();
    let winners: Vec<_> = results.iter().filter_map(|r| r.as_ref().ok()).collect();
    assert_eq!(winners.len(), 1);
    assert!(valid(h, &old) && valid(h, &winners[0].0));
    assert!(security::create_key_from_hash(
        h,
        "collision",
        &security::token_hash(&old),
        "goethe_sk_",
        None,
        None,
        None
    )
    .is_err());
}

#[test]
fn audit_export_is_private_redacted_and_changes_roll_back_with_failed_audit() {
    let w = World::new();
    let h = w.home();
    let (id, old) = with_actor("user:alice".into(), || {
        security::create_key(h, "PRIVATE-NAME-SENTINEL", None, None, Some("org/private-model"), false)
    })
    .unwrap();
    let new = rotate(h, &id, Some(60)).unwrap().0;
    assert!(
        security::rotate_secret(h, &old).is_err(),
        "an accidentally pasted secret is refused"
    );
    let out = h.join("export.json");
    assert_eq!(export_audit(h, &out).unwrap(), 3);
    assert_eq!(std::fs::metadata(&out).unwrap().permissions().mode() & 0o777, 0o600);
    let text = std::fs::read_to_string(&out).unwrap();
    for secret in [
        &old,
        &new,
        &security::token_hash(&old),
        &security::token_hash(&new),
        &"PRIVATE-NAME-SENTINEL".to_string(),
        &"org/private-model".to_string(),
    ] {
        assert!(!text.contains(secret.as_str()), "{text}");
    }
    let events = audit(h);
    assert_eq!(events[0]["actor"], "user:alice");
    assert_eq!(events[0]["time"], w.t);
    assert_eq!(events[1]["action"], "rotate_overlap");
    assert_eq!(events[2]["result"], "failure");
    assert!(events[2]["key_id"].is_null());

    assert!(export_audit(h, &out).is_err());
    assert_eq!(std::fs::read_to_string(&out).unwrap(), text);
    let link = h.join("link.json");
    std::os::unix::fs::symlink(&out, &link).unwrap();
    assert!(export_audit(h, &link).is_err());
    std::fs::set_permissions(h.join("state.db"), std::fs::Permissions::from_mode(0o644)).unwrap();
    assert!(export_audit(h, &h.join("denied.json")).is_err());
    std::fs::set_permissions(h.join("state.db"), std::fs::Permissions::from_mode(0o600)).unwrap();

    let con = db::open(h).unwrap();
    con.execute_batch("CREATE TRIGGER fail_audit BEFORE INSERT ON credential_audit BEGIN SELECT RAISE(ABORT, 'audit unavailable'); END;").unwrap();
    assert!(security::revoke_key(h, &id).is_err());
    assert!(security::rotate_secret(h, &id).is_err());
    assert!(end_overlap(h, &id).is_err());
    assert!(security::create_key(h, "rolled back", None, None, None, false).is_err());
    assert!(valid(h, &old) && valid(h, &new));
    let count: i64 = con.query_row("SELECT COUNT(*) FROM api_keys", [], |r| r.get(0)).unwrap();
    assert_eq!(count, 1);
    con.execute_batch("DROP TRIGGER fail_audit").unwrap();

    {
        let tx = con.unchecked_transaction().unwrap();
        tx.execute("DELETE FROM api_keys WHERE key_id=?1", [&id]).unwrap();
        tx.rollback().unwrap();
    }
    assert!(valid(h, &old) && valid(h, &new));
    assert_eq!(
        audit(h)
            .iter()
            .filter(|e| e["action"] == "revoke" && e["result"] == "success")
            .count(),
        0
    );

    let replacement = security::new_token();
    con.execute(
        "UPDATE api_keys SET token_hash=?1 WHERE key_id=?2",
        params![security::token_hash(&replacement), id],
    )
    .unwrap();
    assert!(
        !valid(h, &old) && !valid(h, &new) && valid(h, &replacement),
        "an older binary's immediate rotation also ends the overlap"
    );
    assert!(audit(h).last().unwrap()["actor"].is_null());
}

#[test]
fn audit_retention_prunes_in_bounded_batches_by_age_and_count() {
    let w = World::new();
    let h = w.home();
    let con = db::open(h).unwrap();
    con.execute_batch(&format!(
        "BEGIN;
         WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM n WHERE i<250)
         INSERT INTO credential_audit(at, credential, action, result) SELECT {}, 'api_key', 'create', 'success' FROM n;
         COMMIT;",
        w.t
    ))
    .unwrap();
    let count = || -> i64 {
        con.query_row("SELECT COUNT(*) FROM credential_audit", [], |r| r.get(0))
            .unwrap()
    };
    w.at(AUDIT_MAX_AGE_SECS - 1);
    assert_eq!(audit(h).len(), 250);
    w.at(AUDIT_MAX_AGE_SECS);
    assert!(audit(h).is_empty());
    assert_eq!(count(), 150);
    prune(&con, w.t + AUDIT_MAX_AGE_SECS).unwrap();
    assert_eq!(count(), 50);
    prune(&con, w.t + AUDIT_MAX_AGE_SECS).unwrap();
    assert_eq!(count(), 0);

    con.execute_batch(&format!(
        "BEGIN;
         WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM n WHERE i<{})
         INSERT INTO credential_audit(at, credential, action, result) SELECT {}, 'api_key', 'create', 'success' FROM n;
         COMMIT;",
        AUDIT_MAX_EVENTS + 3,
        w.t + AUDIT_MAX_AGE_SECS
    ))
    .unwrap();
    assert_eq!(count(), AUDIT_MAX_EVENTS);
    security::create_key(h, "latest", None, None, None, false).unwrap();
    assert_eq!(count(), AUDIT_MAX_EVENTS);
    let latest: String = con
        .query_row(
            "SELECT action FROM credential_audit ORDER BY id DESC LIMIT 1",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(latest, "create");
}

#[test]
fn offboarding_previews_preserves_shared_keys_and_retries_safely() {
    use crate::client::{offboard, remote, wskeys};
    use goethe_proto::testkit::Passkey;
    use goethe_proto::Kind;
    let w = World::new();
    let h = w.home();
    let a = Passkey::new("a1");
    let a2 = Passkey::new("a2");
    let b = Passkey::new("b1");
    remote::pin(h, a.trust("u1", Kind::Trust), "login").unwrap();
    remote::pin(h, a2.trust("u1", Kind::Change), "a1").unwrap();
    remote::pin(h, b.trust("bob", Kind::Trust), "login").unwrap();
    let mine = with_actor("user:u1".into(), || {
        security::create_key(h, "alice-key", None, None, None, false)
    })
    .unwrap();
    let kept = with_actor("user:u1".into(), || {
        security::create_key(h, "shared-local", None, None, None, false)
    })
    .unwrap();
    let unrelated = security::create_key(h, "local", None, None, None, false).unwrap();
    let list = serde_json::json!([
        wskeys::tests::record(&a, "w1", "ck-alice", "goethe_ck_aaaaaaaaaaaaaaaa", None, &[], None),
        wskeys::tests::record(&b, "w1", "ck-bob", "goethe_ck_bbbbbbbbbbbbbbbb", None, &[], None)
    ]);
    let mut list = list;
    {
        let mut k: goethe_proto::WorkspaceApiKey = serde_json::from_value(list[1].clone()).unwrap();
        k.user_id = "bob".into();
        k.assertion = b.assert(
            &k.challenge("w1"),
            goethe_proto::RP_ID,
            goethe_proto::CONSOLE_ORIGIN,
            true,
        );
        list[1] = serde_json::to_value(k).unwrap();
    }
    let received = wskeys::receive(h, "w1", &list).unwrap();
    assert_eq!(received.held, 2);

    let before_remote = std::fs::read(remote::path(h)).unwrap();
    let before_audit = audit(h);
    let selected = vec![mine.0.clone(), "ck-alice".to_string()];
    let preview = offboard::run(h, "u1", &selected, false).unwrap();
    assert!(!preview.applied);
    assert_eq!(preview.trust.len(), 2);
    assert_eq!(preview.credentials.len(), 3);
    assert_eq!(preview.credentials.iter().filter(|c| c.action == "revoke").count(), 2);
    assert_eq!(std::fs::read(remote::path(h)).unwrap(), before_remote);
    assert_eq!(audit(h), before_audit);
    assert!(offboard::run(h, "u1", std::slice::from_ref(&unrelated.0), true).is_err());
    assert!(offboard::run(h, "nobody", &[], true).is_err());
    assert_eq!(std::fs::read(remote::path(h)).unwrap(), before_remote);

    let unselected = offboard::run(h, "u1", &[], false).unwrap();
    assert!(unselected
        .credentials
        .iter()
        .any(|c| c.key_id == "ck-alice" && c.action == "expires_at_next_workspace_key_update"));
    let con = db::open(h).unwrap();
    con.execute_batch(&format!(
        "CREATE TRIGGER fail_one BEFORE DELETE ON api_keys WHEN OLD.key_id='{}' BEGIN SELECT RAISE(ABORT, 'interrupted'); END;",
        mine.0
    )).unwrap();
    assert!(offboard::run(h, "u1", &selected, true).unwrap_err().contains("incomplete"));
    let trust = remote::load(h).unwrap().trust;
    assert_eq!(trust.iter().map(|t| t.user_id.as_str()).collect::<Vec<_>>(), ["bob"]);
    con.execute_batch("DROP TRIGGER fail_one").unwrap();

    assert!(offboard::run(h, "u1", &selected, true).unwrap().applied);
    let again = offboard::run(h, "u1", &selected, true).unwrap();
    assert!(again.applied);
    assert!(again
        .credentials
        .iter()
        .filter(|c| selected.contains(&c.key_id))
        .all(|c| c.action == "already_revoked"));
    assert!(!valid(h, &mine.1));
    assert!(valid(h, &kept.1) && valid(h, &unrelated.1));
    wskeys::receive(h, "w1", &list).unwrap();
    assert!(!valid(h, "goethe_ck_aaaaaaaaaaaaaaaa"));
    assert!(valid(h, "goethe_ck_bbbbbbbbbbbbbbbb"));
}
