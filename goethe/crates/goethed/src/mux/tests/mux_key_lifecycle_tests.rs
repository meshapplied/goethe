// Direct and routed gateway tests for rotation overlap and credential cutoffs.

use super::*;
use goethe_core::key_lifecycle;
use std::sync::atomic::{AtomicUsize, Ordering};

struct Clean(std::path::PathBuf, Vec<tokio::task::AbortHandle>);
impl Drop for Clean {
    fn drop(&mut self) {
        for t in &self.1 {
            t.abort();
        }
        key_lifecycle::set_test_clock(&self.0, None);
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

async fn engine(active: Arc<AtomicUsize>) -> (u16, tokio::task::AbortHandle) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let task = tokio::spawn(async move {
        while let Ok((stream, _)) = listener.accept().await {
            let active = active.clone();
            tokio::spawn(async move {
                let svc = service_fn(move |req: Request<Incoming>| {
                    let active = active.clone();
                    async move {
                        let body = req.into_body().collect().await.unwrap().to_bytes();
                        let v: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
                        let mode = v["test_mode"].as_str().unwrap_or("finish").to_string();
                        let (tx, rx) = tokio::sync::mpsc::channel::<Bytes>(4);
                        if mode == "idle" {
                            active.fetch_add(1, Ordering::SeqCst);
                            std::future::pending::<()>().await;
                        }
                        if mode == "active" {
                            active.fetch_add(1, Ordering::SeqCst);
                            tokio::spawn(async move {
                                loop {
                                    let chunk = Bytes::from_static(
                                        b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"chunk\"}}]}\n\n",
                                    );
                                    if tx.send(chunk).await.is_err() {
                                        break;
                                    }
                                    tokio::select! {
                                        _ = tx.closed() => break,
                                        _ = tokio::time::sleep(Duration::from_millis(20)) => {}
                                    }
                                }
                                active.fetch_sub(1, Ordering::SeqCst);
                            });
                        } else {
                            let _ = tx.send(Bytes::from_static(b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"done\"}}]}\n\ndata: {\"choices\":[],\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":2}}\n\ndata: [DONE]\n\n")).await;
                        }
                        Ok::<_, Infallible>(
                            Response::builder()
                                .header(CONTENT_TYPE, "text/event-stream")
                                .body(ChannelBody(rx))
                                .unwrap(),
                        )
                    }
                });
                let _ = http1::Builder::new().serve_connection(TokioIo::new(stream), svc).await;
            });
        }
    });
    (port, task.abort_handle())
}

struct Gateway {
    w: KeyWorld,
    routed: hyper::client::conn::http2::SendRequest<Full<Bytes>>,
    active: Arc<AtomicUsize>,
    t: i64,
    _clean: Clean,
}

impl Gateway {
    async fn new() -> Self {
        let dir = tempfile_dir("credentials");
        let t = 1_800_000_000;
        key_lifecycle::set_test_clock(&dir, Some(t));
        let active = Arc::new(AtomicUsize::new(0));
        let (port, task) = engine(active.clone()).await;
        let clean = Clean(dir.clone(), vec![task]);
        seed_instance(
            &dir,
            &format!("i-{}", &security::token_hash(&dir.to_string_lossy())[..12]),
            "org/routed",
            port,
            32,
        );
        let node_key = security::create_key(&dir, "laptop", None, None, Some("org/routed"), false).unwrap();
        let w = KeyWorld {
            m: test_mux_at(&dir),
            dir,
            node_key,
            scoped_key: String::new(),
            seen: Arc::new(Mutex::new(Vec::new())),
        };
        let routed = routed_client(&w).await;
        w.m.cache.exact().await;
        Gateway {
            w,
            routed,
            active,
            t,
            _clean: clean,
        }
    }

    async fn send(&mut self, routed: bool, req: Request<Full<Bytes>>) -> Response<Incoming> {
        if routed {
            self.routed.ready().await.unwrap();
            self.routed.send_request(req).await.unwrap()
        } else {
            direct(self.w.m, req).await
        }
    }

    async fn status(&mut self, routed: bool, key: &str, model: &str) -> u16 {
        let r = self.send(routed, chat(key, model)).await;
        let status = r.status().as_u16();
        let _ = r.into_body().collect().await;
        status
    }

    fn start(
        &mut self,
        routed: bool,
        key: &str,
        mode: &str,
    ) -> impl std::future::Future<Output = Response<Incoming>> + Send + 'static {
        let req = Request::post("http://node/v1/chat/completions")
            .header(AUTHORIZATION, format!("Bearer {key}"))
            .body(Full::new(Bytes::from(
                json!({"model":"org/routed","stream":true,"test_mode":mode}).to_string(),
            )))
            .unwrap();
        let m = self.w.m;
        let sender = self.routed.clone();
        async move {
            if routed {
                let mut sender = sender;
                sender.ready().await.unwrap();
                sender.send_request(req).await.unwrap()
            } else {
                direct(m, req).await
            }
        }
    }
}

#[tokio::test]
async fn both_secrets_share_scope_rate_limit_and_usage_on_direct_and_routed_requests() {
    for routed in [false, true] {
        let mut g = Gateway::new().await;
        let h = g.w.dir.clone();
        let (id, old) = g.w.node_key.clone();
        let (_, other) = security::create_key(&h, "other", None, None, None, false).unwrap();
        let new = key_lifecycle::rotate(&h, &id, Some(60)).unwrap().0;
        assert_eq!(g.status(routed, &new, "org/routed").await, 200);
        key_lifecycle::set_test_clock(&h, Some(g.t + 59));
        assert_eq!(g.status(routed, &old, "org/routed").await, 200);

        let con = db::open(&h).unwrap();
        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            let (requests, prompt, completion, _, _, _): (i64, i64, i64, i64, i64, i64) =
                goethe_core::key_usage::totals_for_key(&con, &id).unwrap();
            if requests == 2 {
                assert_eq!((prompt, completion), (14, 4));
                break;
            }
            assert!(Instant::now() < deadline, "usage was not recorded: {requests}");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }

        security::set_limits(&h, &id, 0, None).unwrap();
        security::set_models(&h, &id, Some("org/not-served")).unwrap();
        g.w.m.cache.exact().await;
        let a = g.send(routed, chat(&old, "org/routed")).await;
        let b = g.send(routed, chat(&new, "org/routed")).await;
        assert_eq!(refused_as(&a), (403, Some("model_not_allowed")));
        assert_eq!(refused_as(&b), (403, Some("model_not_allowed")));

        let (limited, old) = security::create_key(&h, "limited", Some(1), None, None, false).unwrap();
        let new = key_lifecycle::rotate(&h, &limited, Some(60)).unwrap().0;
        assert_eq!(g.send(routed, models(&old, None)).await.status(), 200);
        assert_eq!(g.send(!routed, models(&new, None)).await.status(), 429);
        assert_eq!(g.send(routed, models(&old, None)).await.status(), 429);

        let (boundary, previous) = security::create_key(&h, "boundary", None, None, None, false).unwrap();
        let old = (previous, key_lifecycle::rotate(&h, &boundary, Some(1)).unwrap().0);
        assert_eq!(g.status(routed, &old.0, "org/routed").await, 200);
        key_lifecycle::set_test_clock(&h, Some(g.t + 60));
        assert_eq!(g.status(routed, &old.0, "org/routed").await, 401);
        assert_eq!(g.status(routed, &old.1, "org/routed").await, 200);
        g.w.m = test_mux_at(&h);
        assert_eq!(direct(g.w.m, models(&old.0, None)).await.status(), 401);
        assert_eq!(direct(g.w.m, models(&old.1, None)).await.status(), 200);
        assert_eq!(g.status(routed, &other, "org/routed").await, 200);

        let expiry = "2027-01-15T08:00:10Z";
        key_lifecycle::set_test_clock(&h, Some(g.t));
        let (id, old) = security::create_key(&h, "expires", None, Some(expiry), None, false).unwrap();
        let new = key_lifecycle::rotate(&h, &id, Some(60)).unwrap().0;
        key_lifecycle::set_test_clock(&h, Some(g.t + 9));
        assert_eq!(g.status(routed, &old, "org/routed").await, 200);
        assert_eq!(g.status(routed, &new, "org/routed").await, 200);
        key_lifecycle::set_test_clock(&h, Some(g.t + 10));
        assert_eq!(g.status(routed, &old, "org/routed").await, 401);
        assert_eq!(g.status(routed, &new, "org/routed").await, 401);
    }
}

#[tokio::test]
async fn overlap_and_revocation_cut_direct_and_routed_idle_and_active_streams() {
    for routed in [false, true] {
        for action in ["expiry", "end-overlap", "revoke"] {
            let mut g = Gateway::new().await;
            let h = g.w.dir.clone();
            let (id, old) = g.w.node_key.clone();
            let (_, other) = security::create_key(&h, "other", None, None, None, false).unwrap();
            let new = key_lifecycle::rotate(&h, &id, Some(60)).unwrap().0;

            let idle = tokio::spawn(g.start(routed, &old, "idle"));
            let mut active = g.start(routed, &old, "active").await;
            let mut current = g.start(routed, &new, "active").await;
            let mut unrelated = g.start(routed, &other, "active").await;
            for r in [&mut active, &mut current, &mut unrelated] {
                assert_eq!(r.status(), StatusCode::OK);
                assert!(r.body_mut().frame().await.unwrap().unwrap().is_data());
            }
            let deadline = Instant::now() + Duration::from_secs(2);
            while g.active.load(Ordering::SeqCst) < 4 && Instant::now() < deadline {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            assert_eq!(g.active.load(Ordering::SeqCst), 4);

            key_lifecycle::set_test_clock(&h, Some(g.t + 59));
            let _ = g.w.m.cache.exact().await;
            let frame = tokio::time::timeout(Duration::from_secs(1), active.body_mut().frame())
                .await
                .unwrap()
                .unwrap()
                .unwrap();
            assert!(String::from_utf8_lossy(frame.data_ref().unwrap()).contains("chunk"));

            let started = Instant::now();
            match action {
                "expiry" => key_lifecycle::set_test_clock(&h, Some(g.t + 60)),
                "end-overlap" => key_lifecycle::end_overlap(&h, &id).unwrap(),
                _ => security::revoke_key(&h, &id).unwrap(),
            }
            let idle = tokio::time::timeout(Duration::from_secs(2), idle)
                .await
                .expect("idle cutoff")
                .unwrap();
            assert_eq!(idle.status(), StatusCode::UNAUTHORIZED);
            let idle_ms = started.elapsed().as_millis();
            let body = tokio::time::timeout(Duration::from_secs(2), active.into_body().collect())
                .await
                .expect("active cutoff")
                .unwrap()
                .to_bytes();
            let active_ms = started.elapsed().as_millis();
            assert!(String::from_utf8_lossy(&body).contains("authorization_revoked"));
            assert!(active_ms <= 2000);
            assert_eq!(g.status(routed, &old, "org/routed").await, 401);

            let frame = tokio::time::timeout(Duration::from_secs(1), unrelated.body_mut().frame())
                .await
                .unwrap()
                .unwrap()
                .unwrap();
            assert!(String::from_utf8_lossy(frame.data_ref().unwrap()).contains("chunk"));
            if action == "revoke" {
                let body = tokio::time::timeout(Duration::from_secs(2), current.into_body().collect())
                    .await
                    .unwrap()
                    .unwrap()
                    .to_bytes();
                assert!(String::from_utf8_lossy(&body).contains("authorization_revoked"));
                assert_eq!(g.status(routed, &new, "org/routed").await, 401);
            } else {
                let frame = tokio::time::timeout(Duration::from_secs(1), current.body_mut().frame())
                    .await
                    .unwrap()
                    .unwrap()
                    .unwrap();
                assert!(String::from_utf8_lossy(frame.data_ref().unwrap()).contains("chunk"));
                assert_eq!(g.status(routed, &new, "org/routed").await, 200);
            }
            println!(
                "cutoff path={} action={action} idle_ms={idle_ms} active_ms={active_ms} bound_ms=2000",
                if routed { "routed" } else { "direct" }
            );
        }
    }
}

#[tokio::test]
async fn workspace_key_cutoff_starts_when_the_node_receives_the_update() {
    use goethe_core::client::{remote, wskeys};
    use goethe_proto::testkit::Passkey;
    for routed in [false, true] {
        let mut g = Gateway::new().await;
        let h = g.w.dir.clone();
        key_lifecycle::set_test_clock(&h, None);
        let pk = Passkey::browser("b1");
        remote::pin(&h, pk.trust("u1", goethe_proto::Kind::Trust), "login").unwrap();
        let a = signed_ws(&pk, "ck-a", "goethe_ck_aaaaaaaaaaaaaaaa");
        let b = signed_ws(&pk, "ck-b", "goethe_ck_bbbbbbbbbbbbbbbb");
        wskeys::receive(&h, "w1", &json!([a, b.clone()])).unwrap();
        let mut stream = g.start(routed, "goethe_ck_aaaaaaaaaaaaaaaa", "active").await;
        assert_eq!(stream.status(), StatusCode::OK);
        let _ = stream.body_mut().frame().await.unwrap().unwrap();

        tokio::time::sleep(Duration::from_millis(250)).await;
        assert_eq!(
            g.status(routed, "goethe_ck_aaaaaaaaaaaaaaaa", "org/routed").await,
            200,
            "without a received update the disconnected node still holds its last signed key"
        );
        let frame = tokio::time::timeout(Duration::from_secs(1), stream.body_mut().frame())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert!(String::from_utf8_lossy(frame.data_ref().unwrap()).contains("chunk"));

        let started = Instant::now();
        wskeys::receive(&h, "w1", &json!([b])).unwrap();
        let body = tokio::time::timeout(Duration::from_secs(2), stream.into_body().collect())
            .await
            .unwrap()
            .unwrap()
            .to_bytes();
        let ms = started.elapsed().as_millis();
        assert!(String::from_utf8_lossy(&body).contains("authorization_revoked"));
        assert_eq!(g.status(routed, "goethe_ck_aaaaaaaaaaaaaaaa", "org/routed").await, 401);
        assert_eq!(g.status(routed, "goethe_ck_bbbbbbbbbbbbbbbb", "org/routed").await, 200);
        println!(
            "cutoff path={} action=workspace-node-receipt active_ms={ms} bound_ms=2000",
            if routed { "routed" } else { "direct" }
        );
    }
}

fn signed_ws(pk: &goethe_proto::testkit::Passkey, id: &str, secret: &str) -> Value {
    let hash = security::token_hash(secret);
    let challenge = goethe_proto::wskey_challenge("w1", id, &hash, "", &[], None, None);
    json!({"key_id":id,"key_hash":hash,"prefix":"goethe_ck_","cluster_id":null,"models":[],"rpm":null,"expires":null,"user_id":"u1",
        "assertion":pk.assert(&challenge, goethe_proto::RP_ID, goethe_proto::CONSOLE_ORIGIN, true)})
}
