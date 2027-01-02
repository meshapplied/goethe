// API multiplexer on 127.0.0.1 (persisted mux port): OpenAI, Anthropic and LiteLLM routes, key auth, metering, tracing, session notes and upstream auth.

use crate::curator::{self, Gates};
use goethe_core::attach;
use goethe_core::db;
use goethe_core::engines;
use goethe_core::errcode::Code;
use goethe_core::gateway_cache::{GatewayCache, Route, Snapshot};
use goethe_core::hw;
use goethe_core::inflight;
use goethe_core::learn::{self, Store};
use goethe_core::metrics;
use goethe_core::netif;
use goethe_core::nginx;
use goethe_core::paths::goethe_home;
use goethe_core::placement;
use goethe_core::public_share;
use goethe_core::security::{self, ResolvedKey};
use goethe_core::trace::{self, Capture, Recorder};
use goethe_core::trace_assemble::Api as TraceApi;
use goethe_core::usage_log::{self, Dims, Sample};
use http_body_util::{BodyExt, Full, LengthLimitError, Limited};
use hyper::body::{Body, Bytes, Frame, Incoming, SizeHint};
use hyper::header::{HeaderMap, HeaderName, HeaderValue, ALLOW, AUTHORIZATION, CONTENT_LENGTH, CONTENT_TYPE, HOST, RETRY_AFTER};
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{Method, Request, Response, StatusCode};
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::client::legacy::Client;
use hyper_util::rt::{TokioExecutor, TokioIo, TokioTimer};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::convert::Infallible;
use std::fmt::Write as _;
use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::task::{Context, Poll};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::net::{TcpListener, UnixListener};
use tokio::sync::oneshot;

type MuxBody = http_body_util::combinators::BoxBody<Bytes, hyper::Error>;
type Upstream = Client<HttpConnector, Full<Bytes>>;
type MuxRef = &'static Mux;

const HEADER_READ_TIMEOUT: Duration = Duration::from_secs(10);
const UPSTREAM_IDLE: Duration = Duration::from_secs(4);
const PROBE_TIMEOUT: Duration = Duration::from_secs(2);
const READY_TTL: Duration = Duration::from_secs(1);
const JSON_USAGE_CAP: usize = 8 << 20;
const SSE_LINE_CAP: usize = 1 << 20;
const REBUILD_CAP: usize = 64 << 20;
const X_REQUEST_ID: HeaderName = HeaderName::from_static("x-request-id");
const X_SESSION_ID: HeaderName = HeaderName::from_static("x-session-id");
const ROUTER_MS_CAP: u64 = 600_000;

pub struct Mux {
    pub cache: GatewayCache,
    pub client: Upstream,
    max_body: usize,
    rpm: Mutex<HashMap<String, Instant>>,
    ready: Mutex<HashMap<String, (Instant, bool)>>,
    trace: Recorder,
    pub learn: Arc<Store>,
    pub learn_gates: Gates,
}

static MUX: OnceLock<Mux> = OnceLock::new();

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

pub fn spawn_mux() -> Result<tokio::task::JoinHandle<()>, String> {
    // Bind the daemon's persisted mux port now so startup fails fast, then serve it and the public listener in one task, so aborting it (upgrade drain) stops both.
    let home = goethe_home();
    let port = nginx::persisted_mux_port(&home)?;
    raise_nofile_limit();
    let listener = std::net::TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], port))).map_err(|e| {
        format!("mux bind failed on 127.0.0.1:{port} ({e}); set GOETHE_MUX_PORT to a free port")
    })?;
    listener.set_nonblocking(true).map_err(|e| e.to_string())?;
    let listener = TcpListener::from_std(listener).map_err(|e| e.to_string())?;
    let public = public_share::bind_public_mux(&home)
        .and_then(|l| l.set_nonblocking(true).map(|()| l).map_err(|e| e.to_string()))
        .and_then(|l| UnixListener::from_std(l).map_err(|e| e.to_string()))
        .map_err(|e| eprintln!("goethe mux: public gateway listener unavailable ({e})"))
        .ok();
    let max_body = nginx::persist_max_body_mb(&home) as usize * 1024 * 1024;
    nginx::persist_gateway_limits(&home);
    let mux = MUX.get_or_init(|| Mux {
        cache: GatewayCache::open(&home),
        client: upstream_client(),
        max_body,
        rpm: Mutex::new(HashMap::new()),
        ready: Mutex::new(HashMap::new()),
        trace: Recorder::start(&home),
        learn: Store::start(&home),
        learn_gates: Gates::default(),
    });
    curator::spawn_ticker(mux);
    Ok(tokio::spawn(async move {
        match public {
            Some(public) => {
                tokio::join!(serve(mux, listener), serve_public(mux, public));
            }
            None => serve(mux, listener).await,
        }
    }))
}

fn raise_nofile_limit() {
    // Lift the soft RLIMIT_NOFILE to the hard limit so connection bursts do not hit EMFILE.
    let mut lim = libc::rlimit { rlim_cur: 0, rlim_max: 0 };
    unsafe {
        if libc::getrlimit(libc::RLIMIT_NOFILE, &mut lim) == 0 && lim.rlim_cur < lim.rlim_max {
            lim.rlim_cur = lim.rlim_max;
            libc::setrlimit(libc::RLIMIT_NOFILE, &lim);
        }
    }
}

fn upstream_client() -> Upstream {
    // Pooled keep-alive client; idle sockets close before SGLang's 5 s keep-alive would drop them.
    let mut http = HttpConnector::new();
    http.set_nodelay(true);
    http.set_connect_timeout(Some(Duration::from_secs(2)));
    Client::builder(TokioExecutor::new())
        .pool_idle_timeout(UPSTREAM_IDLE)
        .pool_max_idle_per_host(64)
        .pool_timer(TokioTimer::new())
        .build(http)
}

pub(crate) type EngineAt = (String, Option<String>);

pub(crate) async fn engine_at(route: &Route) -> std::io::Result<EngineAt> {
    // Where the route's engine is reached: an engine goethe started at its loopback base; an attached one at the address its name resolves to now, held to the attach rule (attach::reach). Time: one resolve per request to an attached engine.
    if route.upstream.is_none() {
        return Ok((route.base.clone(), None));
    }
    let base = route.base.clone();
    let (at, host) = tokio::task::spawn_blocking(move || attach::reach(&base)).await.map_err(std::io::Error::other)??;
    Ok((at, Some(host)))
}

pub(crate) fn engine_request(route: &Route, at: &EngineAt, method: Method, path: &str) -> hyper::http::request::Builder {
    // A request to the engine with its own key, never the client's.
    let mut builder = Request::builder().method(method).uri(format!("{}{path}", at.0));
    if let Some(h) = &at.1 {
        builder = builder.header(HOST, h);
    }
    if let Some(k) = &route.engine_key {
        builder = builder.header(AUTHORIZATION, format!("Bearer {k}"));
    }
    builder
}

async fn serve(m: MuxRef, listener: TcpListener) {
    // Accept forever; transient accept errors back off 50 ms instead of ending the mux.
    loop {
        match listener.accept().await {
            Ok((stream, _)) => {
                let _ = stream.set_nodelay(true);
                tokio::spawn(connection(m, stream, false));
            }
            Err(e) => accept_failed(e).await,
        }
    }
}

async fn serve_public(m: MuxRef, listener: UnixListener) {
    // The listener behind goethe api share: only nginx can open its socket.
    loop {
        match listener.accept().await {
            Ok((stream, _)) => {
                tokio::spawn(connection(m, stream, true));
            }
            Err(e) => accept_failed(e).await,
        }
    }
}

async fn accept_failed(e: std::io::Error) {
    eprintln!("goethe mux: accept failed: {e}");
    tokio::time::sleep(Duration::from_millis(50)).await;
}

async fn connection<S: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin + Send + 'static>(m: MuxRef, stream: S, public: bool) {
    let svc = service_fn(move |req| async move { Ok::<_, Infallible>(handle(m, req, public).await) });
    let _ = http1::Builder::new().timer(TokioTimer::new()).header_read_timeout(HEADER_READ_TIMEOUT).serve_connection(TokioIo::new(stream), svc).await;
}

async fn handle(m: MuxRef, req: Request<Incoming>, public: bool) -> Response<MuxBody> {
    let rid = request_id(req.headers());
    let anthropic = is_anthropic(req.uri().path());
    let mut resp = if public {
        let path = req.uri().path().to_string();
        api(m, req, &path, &rid, true).await
    } else {
        dispatch(m, req, &rid).await
    };
    if anthropic {
        resp = anthropic_error(resp);
    }
    if let Ok(v) = HeaderValue::from_str(&rid) {
        resp.headers_mut().insert(X_REQUEST_ID, v);
    }
    resp
}

async fn dispatch(m: MuxRef, req: Request<Incoming>, rid: &str) -> Response<MuxBody> {
    // Health needs no key, metrics a direct loopback connection or an admin key; every API route is authenticated.
    let path = req.uri().path().to_string();
    let get = req.method() == Method::GET;
    let metrics_ok = path == "/metrics" && metrics_allowed(m, req.headers()).await;
    match path.as_str() {
        "/metrics" | "/health" | "/health/ready" | "/health/liveliness" | "/health/liveness" | "/health/readiness"
            if !get =>
        {
            method_not_allowed(&Method::GET)
        }
        p if p.starts_with("/health/admin") && !get => method_not_allowed(&Method::GET),
        "/metrics" if !metrics_ok => not_found(),
        "/metrics" => match tokio::task::spawn_blocking(metrics::render_prometheus).await {
            Ok(text) => {
                let mut resp = Response::new(full(text));
                resp.headers_mut().insert(
                    CONTENT_TYPE,
                    HeaderValue::from_static("text/plain; version=0.0.4; charset=utf-8"),
                );
                resp
            }
            Err(_) => error(StatusCode::INTERNAL_SERVER_ERROR, "metrics unavailable", "server_error", "internal"),
        },
        "/health" => json_response(StatusCode::OK, json!({"status": "ok"})),
        "/health/ready" => health_ready(m, req.uri().query()).await,
        "/health/liveliness" | "/health/liveness" => json_response(StatusCode::OK, json!("I'm alive!")),
        "/health/readiness" => json_response(StatusCode::OK, json!({"status": "healthy"})),
        p if p.starts_with("/health/admin") => health_admin(m, req.headers()).await,
        _ => api(m, req, &path, rid, false).await,
    }
}

enum Api {
    Models,
    Model(String),
    ModelInfo { group: bool },
    Proxy(String),
}

fn api_tail(path: &str) -> &str {
    // LiteLLM serves every OpenAI route with and without the /v1 prefix.
    path.strip_prefix("/v1").filter(|t| t.starts_with('/')).unwrap_or(path)
}

fn count_feature(tail: &str, headers: &HeaderMap) {
    // The API path and SDK family of one request; the User-Agent itself is never kept.
    goethe_core::features::request(tail, headers.get(hyper::header::USER_AGENT).and_then(|v| v.to_str().ok()));
}

fn is_anthropic(path: &str) -> bool {
    matches!(api_tail(path), "/messages" | "/messages/count_tokens")
}

fn api_route(path: &str) -> Option<(Method, Api)> {
    // OpenAI, Anthropic Messages and LiteLLM paths; proxied calls go to the engine's /v1 path.
    let tail = api_tail(path);
    match tail {
        "/chat/completions" | "/completions" | "/embeddings" | "/responses" | "/rerank" | "/messages"
        | "/messages/count_tokens" | "/audio/transcriptions" => Some((Method::POST, Api::Proxy(format!("/v1{tail}")))),
        "/models" => Some((Method::GET, Api::Models)),
        "/model/info" => Some((Method::GET, Api::ModelInfo { group: false })),
        "/model_group/info" => Some((Method::GET, Api::ModelInfo { group: true })),
        t => t.strip_prefix("/models/").map(|id| (Method::GET, Api::Model(percent_decode(id, false)))),
    }
}

async fn api(m: MuxRef, req: Request<Incoming>, path: &str, rid: &str, public: bool) -> Response<MuxBody> {
    // Method check, key auth, the public gateway's window and key list, per-key rpm, then the model list or a proxied call.
    let Some((allowed, route)) = api_route(path) else {
        return not_found();
    };
    if req.method() != allowed {
        return method_not_allowed(&allowed);
    }
    let key = match authenticate(m, req.headers()).await {
        Ok(k) => k,
        Err(refused) => return *refused,
    };
    count_feature(api_tail(path), req.headers());
    let client = req.headers().get("x-real-ip").and_then(|v| v.to_str().ok()).and_then(|v| v.trim().parse().ok());
    if public {
        let snap = m.cache.exact().await;
        match public_share::decide_now(snap.public_share(), &key.key_id, key.is_admin, client) {
            public_share::Access::Allowed => {}
            public_share::Access::KeyExpired => {
                return error(StatusCode::FORBIDDEN, "This key's public sharing has ended", "forbidden", "key_public_ended")
            }
            public_share::Access::NotFromHere => {
                return error(StatusCode::FORBIDDEN, "This key may not be used from this address", "forbidden", "address_not_allowed")
            }
            public_share::Access::Closed => {
                return error(StatusCode::FORBIDDEN, "The public gateway is closed", "forbidden", "public_gateway_closed")
            }
            public_share::Access::KeyNotShared => {
                return error(StatusCode::FORBIDDEN, "This key is not allowed on the public gateway", "forbidden", "key_not_public")
            }
        }
    }
    if let Some(refused) = throttle(m, &key) {
        return refused;
    }
    match route {
        Api::Models => list_models(m, &key).await,
        Api::Model(id) => get_model(m, &key, &id).await,
        Api::ModelInfo { group } => model_info(m, &key, group).await,
        Api::Proxy(upstream) => route_post(m, req, &upstream, Caller::Local { key: &key, public, client }, rid, None).await,
    }
}

async fn authenticate(m: &Mux, headers: &HeaderMap) -> Result<Arc<ResolvedKey>, Box<Response<MuxBody>>> {
    // The key check of every API request, direct or routed: a node key or a held workspace key record, by hash; a miss rechecks the DB. Unknown or expired is invalid_api_key, a workspace key for another cluster key_not_for_node.
    let token = client_token(headers);
    let Some(token) = token else { return Err(Box::new(revoked())) };
    match m.cache.resolve_token(token).await {
        Some(k) if security::key_expired(&k.expires_at) => Err(Box::new(refusal(error(StatusCode::UNAUTHORIZED, "key expired", "auth_error", "key_expired"), "invalid_api_key"))),
        Some(k) => Ok(k),
        None if m.cache.elsewhere(token).await => {
            Err(Box::new(refusal(error(StatusCode::FORBIDDEN, "This API key is not valid on this node", "permission_error", "key_not_for_node"), "key_not_for_node")))
        }
        None => Err(Box::new(revoked())),
    }
}

fn throttle(m: &Mux, key: &ResolvedKey) -> Option<Response<MuxBody>> {
    // The key's requests per minute on this node; a refusal is counted in the usage log as rate limited.
    let retry = gcra_check(&mut lock(&m.rpm), &key.key_id, key.rpm_limit, Instant::now())?;
    metrics::inc_rate_limited(&key.key_id);
    let dims = Dims { model: usage_log::RATE_LIMITED.into(), api_key_id: key.key_id.clone(), ..Dims::default() };
    usage_log::record(&dims, &Sample::new(429, false, 0.0, None, 0, 0));
    Some(rate_limited(retry))
}

fn refusal(mut resp: Response<MuxBody>, why: &'static str) -> Response<MuxBody> {
    // A refusal by the key check names itself, so the platform can try the next node.
    resp.headers_mut().insert(goethe_proto::REFUSAL_HEADER, HeaderValue::from_static(why));
    resp
}

const GOETHE_PREFIX: &str = "goethe_sk_";

fn client_token(headers: &HeaderMap) -> Option<&str> {
    // X-Goethe-Key wins; otherwise the first of Authorization, x-litellm-api-key, x-api-key, api-key that holds a goethe_sk_ (node) or goethe_ck_ (workspace) key, so a vendor credential beside it is skipped.
    let get = |name: &str| headers.get(name).and_then(|v| v.to_str().ok());
    if let Some(v) = get("x-goethe-key").map(str::trim).filter(|t| !t.is_empty()) {
        return Some(v);
    }
    [
        get(AUTHORIZATION.as_str()).and_then(parse_bearer),
        get("x-litellm-api-key").map(|v| parse_bearer(v).unwrap_or(v.trim())),
        get("x-api-key").map(str::trim),
        get("api-key").map(str::trim),
    ]
    .into_iter()
    .flatten()
    .find(|t| (t.starts_with(GOETHE_PREFIX) || t.starts_with(goethe_proto::WSKEY_PREFIX)) && !t.contains(|c: char| c.is_ascii_whitespace()))
}

fn parse_bearer(raw: &str) -> Option<&str> {
    // "Bearer <token>": case-insensitive scheme, any surrounding or separating whitespace, one token.
    let (scheme, rest) = raw.trim().split_once(|c: char| c.is_ascii_whitespace())?;
    let token = rest.trim();
    (scheme.eq_ignore_ascii_case("bearer") && !token.is_empty() && !token.contains(|c: char| c.is_ascii_whitespace()))
        .then_some(token)
}

fn gcra_check(tats: &mut HashMap<String, Instant>, key_id: &str, rpm: i64, now: Instant) -> Option<u64> {
    // GCRA: up to rpm requests at once, refilled at rpm per minute; Some(retry-after secs) when limited.
    if rpm <= 0 {
        return None;
    }
    let rpm = u32::try_from(rpm).unwrap_or(u32::MAX);
    let interval = Duration::from_secs(60) / rpm;
    let burst = interval * (rpm - 1);
    let tat = tats.get(key_id).copied().filter(|t| *t > now).unwrap_or(now);
    let ahead = tat.duration_since(now);
    if ahead > burst {
        return Some((ahead - burst).as_secs_f64().ceil().max(1.0) as u64);
    }
    if tats.len() > 10_000 {
        tats.retain(|_, t| *t > now);
    }
    tats.insert(key_id.to_string(), tat + interval);
    None
}

fn model_object(snap: &Snapshot, id: &str) -> Value {
    json!({"id": id, "object": "model", "created": snap.created(id), "owned_by": "goethe"})
}

fn revoked() -> Response<MuxBody> {
    refusal(error(StatusCode::UNAUTHORIZED, "Invalid or missing Goethe API key", "auth_error", "invalid_api_key"), "invalid_api_key")
}

fn model_not_allowed(model: &str) -> Response<MuxBody> {
    refusal(error(StatusCode::FORBIDDEN, &format!("This API key may not use {model}"), "permission_error", "model_not_allowed"), "model_not_allowed")
}

async fn routed_models(m: &Mux, key: &ResolvedKey, headers: &HeaderMap) -> Response<MuxBody> {
    // A routed GET /v1/models: a workspace key lists the workspace's running ids and aliases (goethe-workspace-models) in its cluster and models; a node key, or no list, this node's own.
    #[derive(Deserialize)]
    struct Running {
        id: String,
        cluster_id: Option<String>,
    }
    let (Some(cluster), Some(raw)) = (key.workspace_cluster.as_deref(), headers.get(goethe_proto::WORKSPACE_MODELS_HEADER)) else {
        return list_models(m, key).await;
    };
    let Some(running) = raw.to_str().ok().and_then(|t| serde_json::from_str::<Vec<Running>>(t).ok()) else {
        return bad_request("goethe-workspace-models is not a list of {id, cluster_id}");
    };
    let snap = m.cache.exact().await;
    if !snap.has_key(key) {
        return revoked();
    }
    metrics::record_request("", 200, 0.0, 0, 0);
    m.cache.record_usage(&key.key_id, 0, 0);
    let mut ids: Vec<&str> = running
        .iter()
        .filter(|r| cluster.is_empty() || r.cluster_id.as_deref() == Some(cluster))
        .map(|r| r.id.as_str())
        .filter(|id| security::model_allowed(&key.model_scope, id))
        .collect();
    ids.sort_unstable();
    ids.dedup();
    let data: Vec<Value> = ids.into_iter().map(|id| model_object(&snap, id)).collect();
    json_response(StatusCode::OK, json!({"object": "list", "data": data}))
}

fn scoped_models<'a>(snap: &'a Snapshot, key: &ResolvedKey) -> Vec<&'a str> {
    snap.serving_models().into_iter().filter(|id| security::model_allowed(&key.model_scope, id)).collect()
}

fn scoped_aliases<'a>(snap: &'a Snapshot, key: &ResolvedKey) -> Vec<(&'a str, &'a str)> {
    // Exact aliases whose target the key may use and is serving; patterns resolve but are not model names, so they are not listed.
    let serving = scoped_models(snap, key);
    snap.alias_pairs().into_iter().filter(|(alias, target)| !goethe_core::alias::is_pattern(alias) && serving.contains(target)).collect()
}

async fn list_models(m: &Mux, key: &ResolvedKey) -> Response<MuxBody> {
    // Serving models in the key's scope plus the aliases that reach them; the exact snapshot also refuses a key revoked a moment ago.
    let snap = m.cache.exact().await;
    if !snap.has_key(key) {
        return revoked();
    }
    metrics::record_request("", 200, 0.0, 0, 0);
    m.cache.record_usage(&key.key_id, 0, 0);
    let mut data: Vec<Value> = scoped_models(&snap, key).into_iter().map(|id| model_object(&snap, id)).collect();
    data.extend(scoped_aliases(&snap, key).into_iter().map(|(alias, target)| {
        let mut o = model_object(&snap, target);
        o["id"] = json!(alias);
        o
    }));
    json_response(StatusCode::OK, json!({"object": "list", "data": data}))
}

async fn model_info(m: &Mux, key: &ResolvedKey, group: bool) -> Response<MuxBody> {
    // LiteLLM's /model/info and /model_group/info shapes for the serving models in the key's scope.
    let snap = m.cache.exact().await;
    if !snap.has_key(key) {
        return revoked();
    }
    let data: Vec<Value> = scoped_models(&snap, key)
        .into_iter()
        .map(|id| {
            if group {
                json!({"model_group": id, "providers": ["openai"]})
            } else {
                json!({
                    "model_name": id,
                    "litellm_params": {"model": format!("openai/{id}")},
                    "model_info": {"id": id, "created": snap.created(id), "owned_by": "goethe"},
                })
            }
        })
        .collect();
    metrics::record_request("", 200, 0.0, 0, 0);
    m.cache.record_usage(&key.key_id, 0, 0);
    json_response(StatusCode::OK, json!({"data": data}))
}

async fn get_model(m: &Mux, key: &ResolvedKey, raw: &str) -> Response<MuxBody> {
    // One serving model by id or alias; 404 when not serving or outside the key's scope.
    let snap = m.cache.exact().await;
    if !snap.has_key(key) {
        return revoked();
    }
    let id = snap.resolve_model(raw);
    if scoped_models(&snap, key).contains(&id) {
        return json_response(StatusCode::OK, model_object(&snap, id));
    }
    model_not_found()
}

#[derive(Deserialize)]
struct RequestHead {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    stream: Option<Value>,
}

struct Finish {
    m: MuxRef,
    label: String,
    key_id: String,
    started: Instant,
    dims: Dims,
    router_ms: Option<f64>,
    trailer: Option<oneshot::Sender<HeaderMap>>,
}

impl Finish {
    fn now(self, resp: Response<MuxBody>) -> Response<MuxBody> {
        self.record(resp.status().as_u16(), false, &Metered::default(), None);
        resp
    }

    fn record(&self, code: u16, cancelled: bool, u: &Metered, ttft: Option<f64>) {
        // Metrics and the usage log use the full duration to the last byte; key usage goes to the batched writer.
        let secs = self.started.elapsed().as_secs_f64();
        metrics::record_request(&self.label, code, secs, u.prompt, u.completion);
        let finish = match code {
            _ if cancelled => "cancelled",
            400.. => "error",
            _ => u.finish,
        };
        let dims = Dims {
            finish_reason: finish.into(),
            context_length_bucket: if u.prompt > 0 { usage_log::context_bucket(u.prompt).into() } else { String::new() },
            ..self.dims.clone()
        };
        let sample = Sample {
            code,
            cancelled,
            duration_s: secs,
            ttft_s: ttft,
            prompt: u.prompt,
            completion: u.completion,
            reasoning: u.reasoning,
            cached: u.cached,
            cache_reported: u.cached_reported,
            router_ms: self.router_ms,
        };
        if u.cached_reported {
            metrics::record_cache(&self.label, u.cached, u.prompt);
        }
        usage_log::record(&dims, &sample);
        if let Some(t) = ttft {
            metrics::record_ttft(&self.label, t);
        }
        if !self.key_id.is_empty() {
            self.m.cache.record_usage(&self.key_id, u.prompt, u.completion);
        }
    }
}

pub struct Routed {
    pub request_id: String,
    pub dispatch_ms: Option<u64>,
    pub instance: Option<String>,
}

impl Routed {
    fn from_headers(h: &HeaderMap) -> Routed {
        // The request id, dispatch time and instance the platform puts on a forwarded request; never anything about the key, which the node checks itself.
        let get = |name: &str| h.get(name).and_then(|v| v.to_str().ok()).map(str::trim).filter(|v| !v.is_empty() && v.len() <= 128).map(str::to_string);
        Routed {
            request_id: get(goethe_proto::REQUEST_ID_HEADER).unwrap_or_default(),
            dispatch_ms: get(goethe_proto::DISPATCH_HEADER).and_then(|v| v.parse().ok()),
            instance: get(goethe_proto::INSTANCE_HEADER),
        }
    }

    fn router_ms(&self, now_ms: u64) -> Option<f64> {
        // The platform's dispatch to our receipt, 0 to 10 minutes; a clock ahead of ours gives 0.
        self.dispatch_ms.map(|d| now_ms.saturating_sub(d).min(ROUTER_MS_CAP) as f64)
    }
}

#[derive(Clone, Copy)]
enum Caller<'a> {
    Local { key: &'a ResolvedKey, public: bool, client: Option<std::net::IpAddr> },
    Routed { key: &'a ResolvedKey, r: &'a Routed },
}

#[derive(Clone)]
struct AuthScope {
    key_hash: String,
    key_id: String,
    is_admin: bool,
    public: bool,
    client: Option<std::net::IpAddr>,
}

fn auth_valid(snap: &Snapshot, scope: &AuthScope) -> bool {
    if !snap.has_key_hash(&scope.key_hash) {
        return false;
    }
    if scope.public {
        return public_share::decide_now(snap.public_share(), &scope.key_id, scope.is_admin, scope.client) == public_share::Access::Allowed;
    }
    true
}

async fn wait_auth_cut(mut rx: tokio::sync::watch::Receiver<(u64, Arc<Snapshot>)>, scope: AuthScope) {
    loop {
        if !auth_valid(&rx.borrow_and_update().1, &scope) {
            return;
        }
        if rx.changed().await.is_err() {
            std::future::pending::<()>().await;
        }
    }
}

fn auth_cut_response(m: MuxRef, scope: &AuthScope) -> Response<MuxBody> {
    if scope.public && m.cache.current().has_key_hash(&scope.key_hash) {
        return error(StatusCode::FORBIDDEN, "This key's public sharing has ended", "forbidden", "key_public_ended");
    }
    revoked()
}

pub fn running() -> Option<MuxRef> {
    MUX.get()
}

pub fn gateway(m: MuxRef) -> goethe_core::client::Gateway {
    // The /v1 handler of the node connection (goethe-core client): the connection proves the platform, the client's key header is checked as on the gateway.
    Arc::new(move |req: Request<Incoming>| {
        let r = Routed::from_headers(req.headers());
        Box::pin(routed(m, req, r))
    })
}

async fn routed(m: MuxRef, req: Request<Incoming>, r: Routed) -> Response<MuxBody> {
    // A request the platform forwarded: the client's key checked as on the gateway (no address check), then the local path; an accepted one names its key in goethe-key-id, a proxied answer ends with the goethe-usage trailer.
    let path = req.uri().path().to_string();
    let rid = if r.request_id.is_empty() { request_id(&HeaderMap::new()) } else { r.request_id.clone() };
    let (tx, rx) = oneshot::channel();
    if api_route(&path).is_some() {
        count_feature(api_tail(&path), req.headers());
    }
    let mut resp = match api_route(&path) {
        Some((allowed, _)) if req.method() != allowed => method_not_allowed(&allowed),
        Some((_, route @ (Api::Proxy(_) | Api::Models))) => match authenticate(m, req.headers()).await.and_then(|k| throttle(m, &k).map(Box::new).map_or(Ok(k), Err)) {
            Err(refused) => *refused,
            Ok(key) => {
                let mut resp = match route {
                    Api::Proxy(upstream) => route_post(m, req, &upstream, Caller::Routed { key: &key, r: &r }, &rid, Some(tx)).await,
                    _ => routed_models(m, &key, req.headers()).await,
                };
                if !resp.headers().contains_key(goethe_proto::REFUSAL_HEADER) {
                    if let Ok(v) = HeaderValue::from_str(&key.key_id) {
                        resp.headers_mut().insert(goethe_proto::KEY_ID_HEADER, v);
                    }
                }
                resp
            }
        },
        _ => not_found(),
    };
    if is_anthropic(&path) {
        resp = anthropic_error(resp);
    }
    if let Ok(v) = HeaderValue::from_str(&rid) {
        resp.headers_mut().insert(X_REQUEST_ID, v);
    }
    let (mut parts, body) = resp.into_parts();
    parts.headers.remove(CONTENT_LENGTH);
    Response::from_parts(parts, Unsized(body.with_trailers(async move { rx.await.ok().map(Ok) }).boxed()).boxed())
}

struct Unsized<B>(B);

impl<B: Body + Unpin> Body for Unsized<B> {
    type Data = B::Data;
    type Error = B::Error;

    fn poll_frame(mut self: Pin<&mut Self>, cx: &mut Context) -> Poll<Option<Result<Frame<B::Data>, B::Error>>> {
        // A routed answer of known length too goes out without one, so it can end with the goethe-usage trailer: a fixed-length body is done after its last byte, and the relay to the client never reads the trailer that follows.
        Pin::new(&mut self.0).poll_frame(cx)
    }

    fn is_end_stream(&self) -> bool {
        self.0.is_end_stream()
    }
}

fn modality(path: &str) -> &'static str {
    match api_tail(path) {
        "/embeddings" => "embeddings",
        "/rerank" => "rerank",
        "/audio/transcriptions" => "audio",
        "/messages/count_tokens" => "count_tokens",
        _ => "chat",
    }
}

async fn metrics_allowed(m: MuxRef, headers: &HeaderMap) -> bool {
    // A direct connection to the loopback mux (nginx always sets X-Real-IP) needs no key; through the gateway only an admin key reads metrics.
    if !headers.contains_key("x-real-ip") {
        return true;
    }
    let key = match client_token(headers) {
        Some(t) => m.cache.resolve_token(t).await,
        None => None,
    };
    key.is_some_and(|k| k.is_admin && !security::key_expired(&k.expires_at))
}

async fn route_post(
    m: MuxRef,
    req: Request<Incoming>,
    path: &str,
    caller: Caller<'_>,
    rid: &str,
    trailer: Option<oneshot::Sender<HeaderMap>>,
) -> Response<MuxBody> {
    // Parse the body once, refuse a model outside the key's scope, take the in-flight guard before the drain check, then proxy.
    let started = Instant::now();
    let wall = SystemTime::now();
    let network = match caller {
        Caller::Local { public: true, .. } => "public",
        Caller::Local { .. } => req.headers().get("x-real-ip").and_then(|v| v.to_str().ok()).and_then(|v| v.trim().parse().ok()).map_or("local", netif::network_of),
        Caller::Routed { .. } => "routed",
    };
    let (key, routed, auth) = match caller {
        Caller::Local { key, public, client } => (
            key,
            None,
            AuthScope {
                key_hash: key.token_hash.clone(),
                key_id: key.key_id.clone(),
                is_admin: key.is_admin,
                public,
                client,
            },
        ),
        Caller::Routed { key, r } => (
            key,
            Some(r),
            AuthScope {
                key_hash: key.token_hash.clone(),
                key_id: key.key_id.clone(),
                is_admin: key.is_admin,
                public: false,
                client: None,
            },
        ),
    };
    let key_id = key.key_id.clone();
    let hint = session_hint(req.headers());
    let audio = api_tail(path) == "/audio/transcriptions";
    let content_type = req.headers().get(CONTENT_TYPE).and_then(|v| v.to_str().ok()).unwrap_or("").to_string();
    let declared = req
        .headers()
        .get(CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse::<u64>().ok());
    if declared.is_some_and(|n| n > m.max_body as u64) {
        return too_large();
    }
    let body = match Limited::new(req.into_body(), m.max_body).collect().await {
        Ok(c) => c.to_bytes(),
        Err(e) if e.downcast_ref::<LengthLimitError>().is_some() => return too_large(),
        Err(_) => return bad_request("could not read the request body"),
    };
    let head: RequestHead = if audio {
        match form_field(&content_type, &body, "model") {
            Some(model) => RequestHead { model: Some(model), stream: None },
            None => return bad_request("a multipart/form-data body with a model field is required"),
        }
    } else {
        match serde_json::from_slice(&body) {
            Ok(h) => h,
            Err(e) => return bad_request(&format!("request body is not valid JSON: {e}")),
        }
    };
    let Some(raw_model) = head.model.filter(|s| !s.is_empty()) else {
        return bad_request("model is required");
    };
    let mut snap = m.cache.current();
    if !snap.is_known(snap.resolve_model(&raw_model)) {
        snap = m.cache.exact().await;
    }
    let model = snap.resolve_model(&raw_model).to_string();
    let label = if snap.is_known(&model) { model.clone() } else { metrics::UNKNOWN_MODEL.to_string() };
    let dims = Dims {
        model: label.clone(),
        engine: snap.engine(&model).map_or("", |e| e.id).into(),
        variant: snap.variant(&model).into(),
        api_key_id: key_id.clone(),
        modality: modality(path).into(),
        network_path: network.into(),
        ..Dims::default()
    };
    let now_ms = wall.duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64);
    let router_ms = routed.and_then(|r| r.router_ms(now_ms));
    let finish = Finish { m, label, key_id: key.key_id.clone(), started, dims, router_ms, trailer };
    if !security::model_allowed(&key.model_scope, &model) {
        return finish.now(model_not_allowed(&raw_model));
    }
    let mut guard = inflight::track(&model);
    let snap = m.cache.exact().await;
    if !snap.has_key(key) {
        drop(guard);
        return finish.now(revoked());
    }
    let routes = snap.routes(&model);
    let live: Vec<&Route> = routes.iter().filter(|r| !r.draining).collect();
    if live.is_empty() {
        drop(guard);
        return finish.now(if routes.is_empty() { model_not_found() } else { draining() });
    }
    let pinned = routed.and_then(|r| r.instance.as_deref()).and_then(|id| live.iter().position(|r| r.instance_id == id));
    let caps: Vec<(&str, Option<usize>)> = match pinned {
        Some(i) => vec![(live[i].instance_id.as_str(), live[i].max_conc)],
        None => live.iter().map(|r| (r.instance_id.as_str(), r.max_conc)).collect(),
    };
    let Some(picked) = guard.pick_capped(&caps) else {
        drop(guard);
        return finish.now(overloaded());
    };
    let route = live[pinned.unwrap_or(0) + picked].clone();
    let engine = snap.engine(&model);
    if let Some(e) = engine.filter(|e| !e.routes.contains(&api_tail(path))) {
        drop(guard);
        return finish.now(unsupported("unsupported_task", None, format!("{path} is not served by {}", e.id)));
    }
    if let Some(why) = wrong_task(snap.task(&model), api_tail(path), &model) {
        drop(guard);
        return finish.now(unsupported("unsupported_task", None, why));
    }
    let openai = matches!(api_tail(path), "/chat/completions" | "/completions" | "/embeddings");
    if let Some((e, Err(param))) = engine.filter(|_| openai).map(|e| (e, engines::check_params(e, &body))) {
        drop(guard);
        return finish.now(unsupported("unsupported_parameter", Some(&param), format!("{param} is not supported by {}", e.id)));
    }
    if let Some(u) = route.upstream.as_ref().filter(|u| !u.routes.iter().any(|r| r == api_tail(path))) {
        drop(guard);
        let why = format!("{path} is not answered by the attached engine {}; it answers {}", route.instance_id, u.routes.join(", "));
        return finish.now(unsupported("upstream_route", None, why));
    }
    let stream = matches!(head.stream, Some(Value::Bool(true)));
    let body = upstream_model(prepare_body(path, body), &route);
    let (upstream_body, mode) = streamed(path, stream, &body);
    let (sent, retry, learn_note) = apply_note(m, &snap, path, &model, &key_id, hint.as_deref(), &upstream_body);
    let tap = snap.trace().records(&key_id).then(|| api_tail(path)).filter(|t| TraceApi::from_path(t).is_some()).map(|t| {
        let cfg = snap.trace();
        Box::new(Capture {
            dir: cfg.dir(&goethe_home()),
            max_gb: cfg.max_gb(),
            path: t.to_string(),
            request_id: rid.to_string(),
            key_id: key_id.clone(),
            instance_id: route.instance_id.clone(),
            model: model.clone(),
            session_hint: hint,
            learn_note,
            request: body.to_vec(),
            started_at: wall,
            duration_s: 0.0,
            ttft_s: None,
            status: 0,
            sse: false,
            complete: false,
            response: Vec::new(),
            truncated: false,
        })
    });
    let ctype = if audio { content_type.as_str() } else { "application/json" };
    proxy(m, path, &route, sent, retry, rid, mode, guard, finish, tap, ctype, Some(auth)).await
}

fn form_field(content_type: &str, body: &[u8], name: &str) -> Option<String> {
    // The text value of one multipart/form-data field (RFC 7578): the one part whose Content-Disposition name matches exactly; a repeated field is refused, since parsers disagree on which copy wins.
    content_type.to_ascii_lowercase().starts_with("multipart/form-data").then_some(())?;
    let boundary = content_type.split(';').find_map(|p| p.trim().strip_prefix("boundary="))?.trim_matches('"');
    let delim = format!("\r\n--{boundary}");
    let find = |needle: &[u8], from: usize| body.get(from..)?.windows(needle.len()).position(|w| w == needle).map(|i| i + from);
    let mut head_start = find(&delim.as_bytes()[2..], 0)? + delim.len() - 2;
    let mut found = None;
    while body.get(head_start..head_start + 2) == Some(b"\r\n") {
        let head_end = find(b"\r\n\r\n", head_start)?;
        let next = find(delim.as_bytes(), head_end + 4)?;
        let named = std::str::from_utf8(&body[head_start..head_end]).ok().and_then(disposition_name) == Some(name);
        if named && found.replace(std::str::from_utf8(&body[head_end + 4..next]).ok()?.trim().to_string()).is_some() {
            return None;
        }
        head_start = next + delim.len();
    }
    found
}

fn disposition_name(head: &str) -> Option<&str> {
    // The name parameter of a part's Content-Disposition header (not filename).
    let (_, value) = head.split("\r\n").filter_map(|l| l.split_once(':')).find(|(k, _)| k.trim().eq_ignore_ascii_case("content-disposition"))?;
    value.split(';').find_map(|p| p.trim().strip_prefix("name=")).map(|n| n.trim_matches('"'))
}

struct NoteRetry {
    original: Bytes,
    key_id: String,
    session: String,
}

fn apply_note(
    m: MuxRef,
    snap: &Snapshot,
    path: &str,
    model: &str,
    key_id: &str,
    hint: Option<&str>,
    body: &Bytes,
) -> (Bytes, Option<NoteRetry>, Option<String>) {
    // Session notes need the model turned on and a client session id; anything unusual forwards the client's bytes unchanged.
    let unchanged = || (body.clone(), None, None);
    let (Some(session), true) = (hint, snap.learn().applies(model)) else {
        return unchanged();
    };
    let Some(api) = TraceApi::from_path(api_tail(path)).filter(|a| a.has_messages()) else {
        return unchanged();
    };
    let Some(step) = m.learn.observe(key_id, session, model, api, body, snap.context_length(model)) else {
        return unchanged();
    };
    if let Some(job) = step.job {
        curator::start(m, job);
    }
    if step.block.is_empty() {
        return unchanged();
    }
    let Some(spliced) = learn::splice(api, body, &step.block) else {
        return unchanged();
    };
    let retry = NoteRetry { original: body.clone(), key_id: key_id.to_string(), session: session.to_string() };
    (Bytes::from(spliced), Some(retry), Some(step.block))
}

fn session_hint(headers: &HeaderMap) -> Option<String> {
    // Optional client session id for the trace recorder: 1-128 visible ASCII, like X-Request-Id.
    headers
        .get(X_SESSION_ID)
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty() && s.len() <= 128 && s.bytes().all(|b| b.is_ascii_graphic()))
        .map(str::to_string)
}

fn upstream_model(body: Bytes, route: &Route) -> Bytes {
    // An attached engine gets its own name for the model; engines goethe starts serve goethe's id, and their bodies pass unchanged. Time: one parse of the body.
    let Some(u) = &route.upstream else { return body };
    let Ok(Value::Object(mut v)) = serde_json::from_slice::<Value>(&body) else { return body };
    v.insert("model".into(), json!(u.model));
    serde_json::to_vec(&v).map_or(body, Bytes::from)
}

fn prepare_body(path: &str, body: Bytes) -> Bytes {
    // Anthropic rejects thinking budgets under 1024. Raise only that field; every other body is unchanged.
    if !is_anthropic(path) {
        return body;
    }
    let Ok(mut v) = serde_json::from_slice::<Value>(&body) else {
        return body;
    };
    let Some(budget) = v.get("thinking").and_then(|t| t.get("budget_tokens")).and_then(|n| n.as_u64()) else {
        return body;
    };
    if budget >= 1024 {
        return body;
    }
    if let Some(t) = v.get_mut("thinking") {
        if let Some(obj) = t.as_object_mut() {
            obj.insert("budget_tokens".to_string(), json!(1024));
        }
    }
    Bytes::from(serde_json::to_vec(&v).unwrap_or_else(|_| body.to_vec()))
}

static UPSTREAM_LOGGED: AtomicU64 = AtomicU64::new(0);

fn record_upstream_failure(code: Code, detail: &'static str) {
    // At most one row a minute, on the blocking pool: a dead engine under load must not read errors.log once per request.
    let now = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let last = UPSTREAM_LOGGED.load(Ordering::Relaxed);
    if now.saturating_sub(last) < 60 || UPSTREAM_LOGGED.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return;
    }
    tokio::task::spawn_blocking(move || goethe_core::errcode::record_at(&goethe_home(), code, detail));
}

#[allow(clippy::too_many_arguments)]
async fn proxy(
    m: MuxRef,
    path: &str,
    route: &Route,
    body: Bytes,
    retry: Option<NoteRetry>,
    rid: &str,
    mode: Mode,
    guard: inflight::InflightGuard,
    finish: Finish,
    mut tap: Option<Box<Capture>>,
    content_type: &str,
    auth: Option<AuthScope>,
) -> Response<MuxBody> {
    // Forward with the engine's own key (never the client's), meter and maybe trace the reply; a 400 with a note resends the client's own request once.
    let down = || {
        record_upstream_failure(Code::UpstreamDown, "attached engine unreachable");
        let why = format!("The attached engine {} at {} is not answering; start it again (goethe ps shows UP once it answers)", route.instance_id, route.base);
        error(StatusCode::BAD_GATEWAY, &why, "upstream_error", "upstream_down")
    };
    let Ok(at) = engine_at(route).await else {
        return finish.now(down());
    };
    let send = |payload: Bytes| {
        engine_request(route, &at, Method::POST, path)
            .header(CONTENT_TYPE, content_type)
            .header(X_REQUEST_ID, rid)
            .body(Full::new(payload))
            .map(|req| tokio::time::timeout(goethe_core::nginx::UPSTREAM_TIMEOUT, m.client.request(req)))
    };
    let Ok(call) = send(body) else {
        return finish.now(error(StatusCode::BAD_GATEWAY, "invalid upstream request", "upstream_error", "bad_gateway"));
    };
    let auth_rx = auth.as_ref().map(|_| m.cache.subscribe());
    let mut answered = match (&auth_rx, &auth) {
        (Some(rx), Some(scope)) => {
            tokio::select! {
                biased;
                _ = wait_auth_cut(rx.clone(), scope.clone()) => {
                    drop(guard);
                    return finish.now(auth_cut_response(m, scope));
                }
                res = call => res,
            }
        }
        _ => call.await,
    };
    if let (Some(r), Ok(Ok(first))) = (retry, &answered) {
        if first.status() == StatusCode::BAD_REQUEST {
            if let Ok(call) = send(r.original) {
                if let Some(c) = tap.as_mut() {
                    c.learn_note = None;
                }
                answered = match (&auth_rx, &auth) {
                    (Some(rx), Some(scope)) => {
                        tokio::select! {
                            biased;
                            _ = wait_auth_cut(rx.clone(), scope.clone()) => {
                                drop(guard);
                                return finish.now(auth_cut_response(m, scope));
                            }
                            res = call => res,
                        }
                    }
                    _ => call.await,
                };
                if matches!(&answered, Ok(Ok(second)) if second.status().is_success()) {
                    m.learn.note_rejected(&r.key_id, &r.session);
                }
            }
        }
    }
    let resp = match answered {
        Ok(Ok(r)) if route.upstream.is_some() && matches!(r.status(), StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN) => {
            record_upstream_failure(Code::UpstreamKey, "attached engine asks for a key");
            let why = format!("The attached engine {} asks for an API key; bind it to 127.0.0.1 without a key, or wait for upstream-key support", route.instance_id);
            return finish.now(error(StatusCode::BAD_GATEWAY, &why, "upstream_error", "upstream_key"));
        }
        Ok(Ok(r)) => r,
        Ok(Err(_)) if route.upstream.is_some() => return finish.now(down()),
        Ok(Err(_)) => {
            record_upstream_failure(Code::GatewayUpstream, "engine unreachable");
            return finish.now(error(StatusCode::BAD_GATEWAY, "engine unreachable", "upstream_error", "bad_gateway"));
        }
        Err(_) => {
            record_upstream_failure(Code::GatewayUpstream, "engine did not answer in time");
            return finish.now(error(
                StatusCode::GATEWAY_TIMEOUT,
                "engine did not answer in time",
                "timeout_error",
                "gateway_timeout",
            ));
        }
    };
    let (mut parts, upstream) = resp.into_parts();
    for name in ["connection", "keep-alive", "proxy-connection", "transfer-encoding", "te", "trailer", "upgrade"] {
        parts.headers.remove(name);
    }
    let sse = match parts.headers.get(CONTENT_TYPE).and_then(|v| v.to_str().ok()) {
        Some(ct) => ct.starts_with("text/event-stream"),
        None => mode != Mode::Pass(false),
    };
    let rebuild = (mode == Mode::Rebuild && sse).then(|| TraceApi::from_path(api_tail(path))).flatten();
    let hide = (mode == Mode::HideUsage && sse).then(UsageFilter::default);
    if rebuild.is_some() || hide.is_some() {
        parts.headers.remove(CONTENT_LENGTH);
    }
    let code = parts.status.as_u16();
    let auth_cut = auth_rx
        .zip(auth.clone())
        .map(|(rx, scope)| Mutex::new(Box::pin(wait_auth_cut(rx, scope)) as Pin<Box<dyn std::future::Future<Output = ()> + Send>>));
    let mut body = MeteredBody {
        inner: Some(upstream),
        meter: UsageMeter::new(sse, finish.started),
        done: Some((finish, guard, code)),
        sse,
        cut: false,
        auth_revoked: false,
        ended: false,
        tap,
        cut_event: if is_anthropic(path) { ANTHROPIC_CUT_EVENT } else { STREAM_CUT_EVENT },
        auth_cut_event: if is_anthropic(path) { ANTHROPIC_AUTH_REVOKED_EVENT } else { AUTH_REVOKED_EVENT },
        auth_cut,
        hide,
        defer: rebuild.is_some(),
    };
    match rebuild {
        Some(api) => rebuild_reply(m, auth.as_ref(), parts, &mut body, api, is_anthropic(path)).await,
        None => Response::from_parts(parts, body.boxed()),
    }
}

async fn rebuild_reply(m: MuxRef, auth: Option<&AuthScope>, mut parts: hyper::http::response::Parts, body: &mut MeteredBody, api: TraceApi, anthropic: bool) -> Response<MuxBody> {
    // Read the whole engine stream (capped), assemble the body a non-streaming call returns off the async workers, then pick the status: an engine error inside the stream is an error reply, not a 200.
    let mut raw = Vec::new();
    while let Some(frame) = body.frame().await {
        let Some(data) = frame.ok().and_then(|f| f.into_data().ok()) else {
            continue;
        };
        raw.extend_from_slice(&data);
        if raw.len() > REBUILD_CAP {
            body.cut = true;
            body.settle(StatusCode::BAD_GATEWAY.as_u16());
            return error(StatusCode::BAD_GATEWAY, "the reply is too large to return as one body; send the request with stream: true", "server_error", "reply_too_large");
        }
    }
    if body.auth_revoked {
        let resp = auth.map_or_else(revoked, |scope| auth_cut_response(m, scope));
        body.settle(resp.status().as_u16());
        return resp;
    }
    let assembled = tokio::task::spawn_blocking(move || goethe_core::trace_assemble::assemble(api, true, &raw)).await.unwrap_or(Value::Null);
    let (status, reply) = rebuilt_reply(parts.status, assembled, anthropic);
    body.settle(status.as_u16());
    parts.status = status;
    parts.headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
    Response::from_parts(parts, full(serde_json::to_vec(&reply).unwrap_or_default()))
}

fn rebuilt_reply(engine: StatusCode, assembled: Value, anthropic: bool) -> (StatusCode, Value) {
    // An error the engine put in the stream (or a failed Responses run) becomes the error reply in the API's shape, with the engine's code when it gave one, else 502.
    let failed = assembled.get("status").and_then(Value::as_str) == Some("failed");
    let err = assembled.get("error").filter(|e| !e.is_null()).cloned().or_else(|| failed.then(|| json!({"message": "the engine failed this response"})));
    let Some(err) = err.filter(|_| engine.is_success()) else {
        return (engine, assembled);
    };
    let status = err
        .get("code")
        .and_then(Value::as_u64)
        .and_then(|c| u16::try_from(c).ok())
        .and_then(|c| StatusCode::from_u16(c).ok())
        .filter(|c| c.is_client_error() || c.is_server_error())
        .unwrap_or(StatusCode::BAD_GATEWAY);
    let reply = if anthropic { json!({"type": "error", "error": err}) } else { json!({"error": err}) };
    (status, reply)
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Mode {
    Pass(bool),
    HideUsage,
    Rebuild,
}

fn streamed(path: &str, stream: bool, body: &Bytes) -> (Bytes, Mode) {
    // Every generation request streams from the engine, so time to first token and decode speed are measured one way: Rebuild returns a request the client did not stream as one body, HideUsage hides the usage chunk an OpenAI stream now asks for, Pass(stream) leaves the body as sent.
    let Some(api) = TraceApi::from_path(api_tail(path)) else {
        return (body.clone(), Mode::Pass(stream));
    };
    let Ok(Value::Object(mut v)) = serde_json::from_slice::<Value>(body) else {
        return (body.clone(), Mode::Pass(stream));
    };
    let openai = matches!(api, TraceApi::Chat | TraceApi::Completions);
    let asked = v.get("stream_options").and_then(|o| o.get("include_usage")) == Some(&Value::Bool(true));
    let mode = match (stream, openai && !asked) {
        (false, _) => Mode::Rebuild,
        (true, true) => Mode::HideUsage,
        (true, false) => return (body.clone(), Mode::Pass(true)),
    };
    v.insert("stream".into(), Value::Bool(true));
    if openai {
        match v.entry("stream_options").or_insert_with(|| json!({})).as_object_mut() {
            Some(o) => o.insert("include_usage".into(), Value::Bool(true)),
            None => return (body.clone(), Mode::Pass(stream)),
        };
    }
    match serde_json::to_vec(&v) {
        Ok(b) => (Bytes::from(b), mode),
        Err(_) => (body.clone(), Mode::Pass(stream)),
    }
}

#[derive(Default)]
struct UsageFilter {
    held: Vec<u8>,
    skip_blank: bool,
}

impl UsageFilter {
    fn pass(&mut self, data: &[u8], last: bool) -> Bytes {
        // Whole SSE lines go through except the usage-only chunk (no choices) and the blank line after it; a partial line waits for the next frame.
        self.held.extend_from_slice(data);
        let end = if last { self.held.len() } else { self.held.iter().rposition(|&b| b == b'\n').map_or(0, |i| i + 1) };
        let mut out = Vec::with_capacity(end);
        for line in self.held[..end].split_inclusive(|&b| b == b'\n') {
            let text = line.trim_ascii();
            if self.skip_blank && text.is_empty() {
                self.skip_blank = false;
                continue;
            }
            self.skip_blank = false;
            if text.strip_prefix(b"data:").is_some_and(usage_only) {
                self.skip_blank = true;
                continue;
            }
            match text.strip_prefix(b"data:").and_then(null_content) {
                Some(chunk) => out.extend_from_slice(&[format!("data: {chunk}").as_bytes(), &line[line.trim_ascii_end().len()..]].concat()),
                None => out.extend_from_slice(line),
            }
        }
        self.held.drain(..end);
        Bytes::from(out)
    }
}

fn null_content(data: &[u8]) -> Option<Value> {
    // A delta whose content is null (llama.cpp while it reasons) gets "", so every engine streams one shape; other chunks pass untouched. O(chunk) scan, parsed only when it holds a null.
    if !data.windows(4).any(|w| w == b"null") {
        return None;
    }
    let mut c = serde_json::from_slice::<Value>(data.trim_ascii()).ok()?;
    let mut changed = false;
    for d in c.get_mut("choices").and_then(Value::as_array_mut).into_iter().flatten().filter_map(|ch| ch.get_mut("delta")) {
        if d.get("content").is_some_and(Value::is_null) {
            d["content"] = json!("");
            changed = true;
        }
    }
    changed.then_some(c)
}

fn usage_only(data: &[u8]) -> bool {
    serde_json::from_slice::<Value>(data.trim_ascii()).is_ok_and(|c| c.get("choices").and_then(Value::as_array).is_some_and(|a| a.is_empty()) && c.get("usage").is_some_and(|u| !u.is_null()))
}

struct MeteredBody {
    inner: Option<Incoming>,
    meter: UsageMeter,
    done: Option<(Finish, inflight::InflightGuard, u16)>,
    sse: bool,
    cut: bool,
    auth_revoked: bool,
    ended: bool,
    tap: Option<Box<Capture>>,
    cut_event: &'static [u8],
    auth_cut_event: &'static [u8],
    auth_cut: Option<Mutex<Pin<Box<dyn std::future::Future<Output = ()> + Send>>>>,
    hide: Option<UsageFilter>,
    defer: bool,
}

const STREAM_CUT_EVENT: &[u8] = b"data: {\"error\":{\"message\":\"the engine stopped during this stream (model unloaded or engine crashed)\",\"type\":\"unavailable_error\",\"code\":\"engine_stopped\"}}\n\ndata: [DONE]\n\n";
const ANTHROPIC_CUT_EVENT: &[u8] = b"event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"api_error\",\"message\":\"the engine stopped during this stream (model unloaded or engine crashed)\"}}\n\n";
const AUTH_REVOKED_EVENT: &[u8] = b"data: {\"error\":{\"message\":\"authorization ended during this stream (key revoked or public share closed)\",\"type\":\"authentication_error\",\"code\":\"authorization_revoked\"}}\n\ndata: [DONE]\n\n";
const ANTHROPIC_AUTH_REVOKED_EVENT: &[u8] = b"event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"authentication_error\",\"message\":\"authorization ended during this stream (key revoked or public share closed)\"}}\n\n";

impl MeteredBody {
    fn take_in(&mut self, data: &[u8]) {
        // Every byte from the engine is metered and, when traced, kept as the engine sent it.
        self.meter.feed(data);
        if let Some(c) = self.tap.as_mut() {
            if c.response.len() + data.len() > trace::RESPONSE_CAP {
                c.truncated = true;
            } else {
                c.response.extend_from_slice(data);
            }
        }
    }

    fn finish_unless_deferred(&mut self) {
        if !self.defer {
            self.finish();
        }
    }

    fn settle(&mut self, code: u16) {
        // A deferred body (rebuilt reply) records with the status the client finally gets.
        if let Some(d) = self.done.as_mut() {
            d.2 = code;
        }
        self.finish();
    }

    fn finish(&mut self) {
        // Record once, at end of stream or when the client goes away (neither end nor engine error: cancelled); this also releases the in-flight slot.
        if let Some((mut finish, guard, code)) = self.done.take() {
            let mut used = self.meter.totals();
            if self.cut {
                used.finish = "error";
            }
            let cancelled = !self.ended && !self.cut;
            finish.record(code, cancelled, &used, self.meter.ttft());
            drop(guard);
            if let Some(tx) = finish.trailer.take().filter(|_| self.ended && !self.cut) {
                let _ = tx.send(usage_trailer(&used, self.meter.ttft()));
            }
            if let Some(mut c) = self.tap.take() {
                c.duration_s = finish.started.elapsed().as_secs_f64();
                c.ttft_s = self.meter.ttft();
                c.status = code;
                c.sse = self.sse;
                c.complete = self.ended && !self.cut;
                finish.m.trace.submit(*c);
            }
        }
    }
}

fn usage_trailer(used: &Metered, ttft: Option<f64>) -> HeaderMap {
    let usage = goethe_proto::Usage { prompt: used.prompt.max(0) as u64, completion: used.completion.max(0) as u64, ttft_ms: ttft.map_or(0, |t| (t * 1000.0).round() as u64) };
    let mut map = HeaderMap::new();
    if let Ok(v) = HeaderValue::from_str(&usage.header()) {
        map.insert(goethe_proto::USAGE_TRAILER, v);
    }
    map
}

impl Body for MeteredBody {
    type Data = Bytes;
    type Error = hyper::Error;

    fn poll_frame(self: Pin<&mut Self>, cx: &mut Context) -> Poll<Option<Result<Frame<Bytes>, hyper::Error>>> {
        // Frames pass through while data is metered; a cut SSE stream ends with an error event in its API's shape, not a reset.
        let this = self.get_mut();
        if this.cut || (this.ended && (this.done.is_none() || this.defer)) {
            return Poll::Ready(None);
        }
        if let Some(cut_fut) = this.auth_cut.as_mut() {
            if cut_fut.get_mut().unwrap_or_else(|e| e.into_inner()).as_mut().poll(cx).is_ready() {
                this.auth_cut = None;
                this.auth_revoked = true;
                this.cut = true;
                this.inner = None;
                this.finish_unless_deferred();
                if this.sse {
                    return Poll::Ready(Some(Ok(Frame::data(Bytes::from_static(this.auth_cut_event)))));
                }
                return Poll::Ready(None);
            }
        }
        let Some(inner) = this.inner.as_mut() else {
            return Poll::Ready(None);
        };
        let polled = Pin::new(inner).poll_frame(cx);
        let inner_end = this.inner.as_ref().is_none_or(Body::is_end_stream);
        match &polled {
            Poll::Ready(Some(Ok(frame))) => {
                if let Some(data) = frame.data_ref() {
                    this.take_in(data);
                }
                if inner_end {
                    this.ended = true;
                }
                if let (Some(f), Some(data)) = (this.hide.as_mut(), frame.data_ref()) {
                    return Poll::Ready(Some(Ok(Frame::data(f.pass(data, this.ended)))));
                }
            }
            Poll::Ready(Some(Err(_))) if this.sse => {
                this.cut = true;
                this.inner = None;
                this.finish_unless_deferred();
                return Poll::Ready(Some(Ok(Frame::data(Bytes::from_static(this.cut_event)))));
            }
            Poll::Ready(None) => {
                this.ended = true;
                this.finish_unless_deferred();
                if let Some(rest) = this.hide.as_mut().map(|f| f.pass(&[], true)).filter(|b| !b.is_empty()) {
                    return Poll::Ready(Some(Ok(Frame::data(rest))));
                }
            }
            Poll::Ready(Some(Err(_))) => {
                this.cut = true;
                this.inner = None;
                this.finish_unless_deferred();
            }
            Poll::Pending => {}
        }
        polled
    }

    fn is_end_stream(&self) -> bool {
        self.cut || self.inner.as_ref().is_none_or(Body::is_end_stream)
    }

    fn size_hint(&self) -> SizeHint {
        // A rebuilt or filtered body is not the engine's length; claiming it would make hyper send a wrong Content-Length.
        if self.defer || self.hide.is_some() {
            return SizeHint::default();
        }
        self.inner.as_ref().map_or_else(SizeHint::default, Body::size_hint)
    }
}

impl Drop for MeteredBody {
    fn drop(&mut self) {
        self.finish();
    }
}

#[derive(Deserialize)]
struct TokenDetails {
    #[serde(default)]
    reasoning_tokens: Option<i64>,
    #[serde(default)]
    cached_tokens: Option<i64>,
}

#[derive(Deserialize)]
struct Usage {
    #[serde(default, alias = "input_tokens")]
    prompt_tokens: Option<i64>,
    #[serde(default, alias = "output_tokens")]
    completion_tokens: Option<i64>,
    #[serde(default, alias = "output_tokens_details")]
    completion_tokens_details: Option<TokenDetails>,
    #[serde(default, alias = "input_tokens_details")]
    prompt_tokens_details: Option<TokenDetails>,
    #[serde(default)]
    cache_read_input_tokens: Option<i64>,
    #[serde(default)]
    cache_creation_input_tokens: Option<i64>,
}

impl Usage {
    fn prompt(&self) -> Option<i64> {
        // Anthropic counts cache reads and writes outside input_tokens; the prompt is all three.
        self.prompt_tokens.map(|p| p.saturating_add(self.cache_read_input_tokens.unwrap_or(0)).saturating_add(self.cache_creation_input_tokens.unwrap_or(0)))
    }

    fn cached(&self) -> Option<i64> {
        self.prompt_tokens_details.as_ref().and_then(|d| d.cached_tokens).or(self.cache_read_input_tokens)
    }

    fn reasoning(&self) -> Option<i64> {
        self.completion_tokens_details.as_ref().and_then(|d| d.reasoning_tokens)
    }
}

#[derive(Deserialize)]
struct Incomplete {
    #[serde(default)]
    reason: Option<String>,
}

#[derive(Deserialize)]
struct UsageEnvelope {
    #[serde(default)]
    usage: Option<Usage>,
    #[serde(default)]
    stop_reason: Option<String>,
    #[serde(default)]
    status: Option<String>,
    #[serde(default)]
    incomplete_details: Option<Incomplete>,
}

fn stop_of<'a>(stop_reason: &'a Option<String>, incomplete: &'a Option<Incomplete>, status: &'a Option<String>) -> Option<&'a str> {
    // Anthropic's stop_reason, or a Responses status (an incomplete one by its reason).
    stop_reason
        .as_deref()
        .or_else(|| incomplete.as_ref().and_then(|d| d.reason.as_deref()))
        .or(status.as_deref().filter(|s| *s != "in_progress"))
}

#[derive(Deserialize)]
struct StopDelta {
    #[serde(default)]
    stop_reason: Option<String>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum TopDelta {
    // Anthropic's message_delta carries an object; a Responses text delta is a plain string, which must not fail the whole chunk.
    Stop(StopDelta),
    Other(serde::de::IgnoredAny),
}

#[derive(Deserialize)]
struct StreamChunk {
    #[serde(default, rename = "type")]
    kind: Option<String>,
    #[serde(default)]
    usage: Option<Usage>,
    #[serde(default)]
    stop_reason: Option<String>,
    #[serde(default)]
    status: Option<String>,
    #[serde(default)]
    incomplete_details: Option<Incomplete>,
    #[serde(default)]
    message: Option<UsageEnvelope>,
    #[serde(default)]
    response: Option<UsageEnvelope>,
    #[serde(default)]
    delta: Option<TopDelta>,
    #[serde(default)]
    choices: Vec<StreamChoice>,
}

fn finish_word(raw: &str) -> &'static str {
    // One vocabulary over OpenAI finish_reason, Anthropic stop_reason and Responses status.
    match raw {
        "stop" | "end_turn" | "stop_sequence" | "completed" | "eos" => "stop",
        "length" | "max_tokens" | "max_output_tokens" | "model_context_window_exceeded" => "length",
        "tool_calls" | "tool_use" | "function_call" => "tool_calls",
        "content_filter" | "refusal" => "content_filter",
        _ => "other",
    }
}

impl StreamChunk {
    fn has_output(&self) -> bool {
        // OpenAI choices with text, an Anthropic content_block_delta, or a Responses "*.delta" event.
        self.choices.iter().any(StreamChoice::has_output)
            || self.kind.as_deref().is_some_and(|k| k == "content_block_delta" || k.ends_with(".delta"))
    }
}

#[derive(Deserialize)]
struct StreamChoice {
    #[serde(default)]
    delta: Option<Delta>,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    finish_reason: Option<String>,
}

#[derive(Deserialize)]
struct Delta {
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    reasoning_content: Option<String>,
    #[serde(default)]
    tool_calls: Option<serde::de::IgnoredAny>,
}

impl StreamChoice {
    fn has_reasoning(&self) -> bool {
        self.delta.as_ref().and_then(|d| d.reasoning_content.as_deref()).is_some_and(|t| !t.is_empty())
    }

    fn has_output(&self) -> bool {
        let filled = |s: &Option<String>| s.as_deref().is_some_and(|t| !t.is_empty());
        filled(&self.text)
            || self
                .delta
                .as_ref()
                .is_some_and(|d| filled(&d.content) || filled(&d.reasoning_content) || d.tool_calls.is_some())
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
struct Metered {
    prompt: i64,
    completion: i64,
    reasoning: i64,
    cached: i64,
    cached_reported: bool,
    finish: &'static str,
}

#[cfg(test)]
impl Metered {
    fn tokens(&self) -> (i64, i64) {
        (self.prompt, self.completion)
    }
}

#[derive(Default)]
struct UsageMeter {
    sse: bool,
    started: Option<Instant>,
    buf: Vec<u8>,
    prompt: Option<i64>,
    completion: Option<i64>,
    reasoning: Option<i64>,
    cached: Option<i64>,
    finish: Option<&'static str>,
    chunks: i64,
    reasoning_chunks: i64,
    first_token: Option<Duration>,
    overflow: bool,
}

impl UsageMeter {
    fn new(sse: bool, started: Instant) -> Self {
        Self { sse, started: Some(started), ..Self::default() }
    }

    fn absorb(&mut self, chunk: &StreamChunk) {
        // Reported usage and stop reasons win over earlier ones (Anthropic splits usage over message_start and message_delta).
        let top = (&chunk.usage, stop_of(&chunk.stop_reason, &chunk.incomplete_details, &chunk.status));
        let nested = [chunk.message.as_ref(), chunk.response.as_ref()]
            .into_iter()
            .flatten()
            .map(|e| (&e.usage, stop_of(&e.stop_reason, &e.incomplete_details, &e.status)));
        for (usage, stop) in std::iter::once(top).chain(nested) {
            if let Some(u) = usage {
                self.prompt = u.prompt().or(self.prompt);
                self.completion = u.completion_tokens.or(self.completion);
                self.cached = u.cached().or(self.cached);
                self.reasoning = u.reasoning().or(self.reasoning);
            }
            if let Some(stop) = stop {
                self.finish = Some(finish_word(stop));
            }
        }
        let reasons = chunk.choices.iter().filter_map(|c| c.finish_reason.as_deref());
        let delta = match &chunk.delta {
            Some(TopDelta::Stop(d)) => d.stop_reason.as_deref(),
            _ => None,
        };
        if let Some(stop) = reasons.chain(delta).last() {
            self.finish = Some(finish_word(stop));
        }
    }

    fn feed(&mut self, data: &[u8]) {
        // SSE: account each complete line as it arrives; JSON: buffer (capped) for one parse at the end.
        if self.overflow {
            return;
        }
        self.buf.extend_from_slice(data);
        if !self.sse {
            if self.buf.len() > JSON_USAGE_CAP {
                self.overflow = true;
                self.buf = Vec::new();
            }
            return;
        }
        let Some(last) = self.buf.iter().rposition(|&b| b == b'\n') else {
            if self.buf.len() > SSE_LINE_CAP {
                self.buf.clear();
            }
            return;
        };
        let complete: Vec<u8> = self.buf.drain(..=last).collect();
        for line in complete.split(|&b| b == b'\n') {
            self.sse_line(line);
        }
    }

    fn sse_line(&mut self, line: &[u8]) {
        // Reported usage wins (Anthropic splits it over message_start and message_delta); else each output chunk is one token.
        let line = line.strip_suffix(b"\r").unwrap_or(line);
        let Some(data) = line.strip_prefix(b"data:") else {
            return;
        };
        let data = data.trim_ascii();
        if data == b"[DONE]" {
            return;
        }
        let Ok(chunk) = serde_json::from_slice::<StreamChunk>(data) else {
            return;
        };
        self.absorb(&chunk);
        if chunk.has_output() {
            self.chunks += 1;
            if chunk.choices.iter().any(StreamChoice::has_reasoning) {
                self.reasoning_chunks += 1;
            }
            if self.first_token.is_none() {
                self.first_token = self.started.map(|s| s.elapsed());
            }
        }
    }

    fn totals(&mut self) -> Metered {
        // JSON usage, or for SSE the usage chunk, else the count of output chunks; reasoning tokens as reported, else the count of reasoning chunks.
        if !self.sse {
            if let Ok(chunk) = serde_json::from_slice::<StreamChunk>(&self.buf) {
                self.absorb(&chunk);
            }
            self.buf = Vec::new();
        } else {
            let rest = std::mem::take(&mut self.buf);
            self.sse_line(&rest);
        }
        let counted = self.sse && self.prompt.is_none() && self.completion.is_none();
        Metered {
            prompt: self.prompt.unwrap_or(0),
            completion: if counted { self.chunks } else { self.completion.unwrap_or(if self.sse { self.chunks } else { 0 }) },
            reasoning: self.reasoning.unwrap_or(self.reasoning_chunks),
            cached: self.cached.unwrap_or(0),
            cached_reported: self.cached.is_some(),
            finish: self.finish.unwrap_or(""),
        }
    }

    fn ttft(&self) -> Option<f64> {
        self.first_token.map(|d| d.as_secs_f64())
    }
}

fn request_id(headers: &HeaderMap) -> String {
    // Keep a sane client X-Request-Id (1-128 visible ASCII), else mint a process-unique random one.
    static PREFIX: OnceLock<String> = OnceLock::new();
    static SEQ: AtomicU64 = AtomicU64::new(0);
    if let Some(id) = headers
        .get(X_REQUEST_ID)
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty() && s.len() <= 128 && s.bytes().all(|b| b.is_ascii_graphic()))
    {
        return id.to_string();
    }
    let prefix = PREFIX.get_or_init(|| {
        let mut b = [0u8; 8];
        goethe_core::sys::random_bytes(&mut b);
        b.iter().fold(String::from("req-"), |mut s, x| {
            let _ = write!(s, "{x:02x}");
            s
        })
    });
    format!("{prefix}{:08x}", SEQ.fetch_add(1, Ordering::Relaxed))
}

async fn health_ready(m: MuxRef, query: Option<&str>) -> Response<MuxBody> {
    // Ready when the route cache has a live instance and a cheap keyed engine probe succeeds (throttled per model).
    let Some(raw) = query.and_then(|q| query_param(q, "model")).filter(|s| !s.is_empty()) else {
        return bad_request("model query parameter required");
    };
    let snap = m.cache.exact().await;
    let model = snap.resolve_model(&raw).to_string();
    let route = snap.routes(&model).iter().find(|r| !r.draining).cloned();
    let ready = match route {
        Some(r) => probe_ready(m, &model, &r).await,
        None => false,
    };
    let (status, word) = if ready {
        (StatusCode::OK, "ready")
    } else {
        (StatusCode::SERVICE_UNAVAILABLE, "not_ready")
    };
    json_response(status, json!({"status": word, "model": model}))
}

async fn probe_ready(m: &Mux, model: &str, route: &Route) -> bool {
    // At most one engine probe per model per READY_TTL; callers during a probe reuse the last answer.
    {
        let mut cache = lock(&m.ready);
        let last = cache.get(model).copied();
        if let Some((_, ok)) = last.filter(|(at, _)| at.elapsed() < READY_TTL) {
            return ok;
        }
        cache.insert(model.to_string(), (Instant::now(), last.is_some_and(|(_, ok)| ok)));
    }
    let ok = match engine_at(route).await.map(|at| engine_request(route, &at, Method::GET, "/v1/models").body(Full::new(Bytes::new()))) {
        Ok(Ok(req)) => matches!(
            tokio::time::timeout(PROBE_TIMEOUT, m.client.request(req)).await,
            Ok(Ok(r)) if r.status().is_success()
        ),
        _ => false,
    };
    lock(&m.ready).insert(model.to_string(), (Instant::now(), ok));
    ok
}

fn query_param(query: &str, name: &str) -> Option<String> {
    query.split('&').find_map(|pair| {
        let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
        (percent_decode(k, true) == name).then(|| percent_decode(v, true))
    })
}

fn percent_decode(s: &str, form: bool) -> String {
    // %XX escapes (and '+' as space in query strings); malformed escapes are kept literally.
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        let hex = |c: u8| (c as char).to_digit(16);
        match b[i] {
            b'%' if i + 2 < b.len() => match (hex(b[i + 1]), hex(b[i + 2])) {
                (Some(h), Some(l)) => {
                    out.push((h * 16 + l) as u8);
                    i += 3;
                }
                _ => {
                    out.push(b'%');
                    i += 1;
                }
            },
            b'+' if form => {
                out.push(b' ');
                i += 1;
            }
            c => {
                out.push(c);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

async fn health_admin(m: MuxRef, headers: &HeaderMap) -> Response<MuxBody> {
    // Admin keys only (anything else gets a plain 404); DB and NVML work runs on the blocking pool.
    let key = match client_token(headers) {
        Some(t) => m.cache.resolve_token(t).await,
        None => None,
    };
    if !key.is_some_and(|k| k.is_admin && !security::key_expired(&k.expires_at)) {
        return not_found();
    }
    match tokio::task::spawn_blocking(admin_report).await {
        Ok(Some(v)) => json_response(StatusCode::OK, v),
        _ => not_found(),
    }
}

fn admin_report() -> Option<Value> {
    // GPU memory split (managed vs foreign), instances with in-flight counts, and installed-but-idle models.
    let home = goethe_home();
    let con = db::open(&home).ok()?;
    let managed = placement::managed_pids(&con);
    let snaps = hw::list_gpus_for_placement(&managed).ok()?;
    let names = gpu_names_by_index(&home);
    let mut gpus = Vec::new();
    for snap in snaps {
        let idx = snap.index;
        let (total_mb, used_mb) = hw::refresh_gpu_vram(idx)
            .map(|(t, u, _, _)| (t, u))
            .unwrap_or((0, 0));
        let used_managed_mb = hw::managed_vram_listed_mb(idx, &managed).unwrap_or(0);
        gpus.push(json!({
            "index": idx,
            "name": names.get(&idx).cloned().unwrap_or_default(),
            "total_mb": total_mb,
            "used_managed_mb": used_managed_mb,
            "used_foreign_mb": used_mb.saturating_sub(used_managed_mb),
        }));
    }
    let mut instances = Vec::new();
    if let Ok(mut stmt) = con.prepare(
        "SELECT instance_id, model_id, pid, status, gpu_indices, internal_port FROM loaded_instances ORDER BY model_id, instance_id",
    ) {
        if let Ok(rows) = stmt.query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, i64>(2)?,
                r.get::<_, String>(3)?,
                r.get::<_, String>(4)?,
                r.get::<_, i64>(5)?,
            ))
        }) {
            for (instance_id, model_id, pid, status, gpu_indices, internal_port) in rows.flatten() {
                instances.push(json!({
                    "in_flight": inflight::instance_count(&instance_id),
                    "instance_id": instance_id,
                    "model_id": model_id,
                    "pid": pid,
                    "status": status,
                    "gpu_indices": gpu_indices,
                    "internal_port": internal_port,
                }));
            }
        }
    }
    let mut inactive_models = Vec::new();
    if let Ok(mut stmt) = con.prepare(
        "SELECT model_id FROM installed_models WHERE model_id NOT IN \
         (SELECT DISTINCT model_id FROM loaded_instances WHERE status = 'RUNNING') ORDER BY model_id",
    ) {
        if let Ok(rows) = stmt.query_map([], |r| r.get::<_, String>(0)) {
            inactive_models = rows.flatten().collect();
        }
    }
    Some(json!({"gpus": gpus, "instances": instances, "inactive_models": inactive_models}))
}

fn gpu_names_by_index(home: &std::path::Path) -> HashMap<u32, String> {
    let Ok(data) = std::fs::read_to_string(home.join("hardware_state.json")) else {
        return HashMap::new();
    };
    let Ok(v) = serde_json::from_str::<Value>(&data) else {
        return HashMap::new();
    };
    let Some(arr) = v.get("gpus").and_then(|g| g.as_array()) else {
        return HashMap::new();
    };
    arr.iter()
        .map(|g| {
            let idx = g.get("index").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
            let name = g.get("name").and_then(|x| x.as_str()).unwrap_or("").to_string();
            (idx, name)
        })
        .collect()
}

fn full(bytes: impl Into<Bytes>) -> MuxBody {
    Full::new(bytes.into()).map_err(|never| match never {}).boxed()
}

fn json_response(status: StatusCode, v: Value) -> Response<MuxBody> {
    let (mut parts, body) = Response::new(full(serde_json::to_vec(&v).unwrap_or_default())).into_parts();
    parts.status = status;
    parts.headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
    Response::from_parts(parts, body)
}

#[derive(Clone)]
struct GoetheError(String);

fn error(status: StatusCode, message: &str, kind: &str, code: &str) -> Response<MuxBody> {
    let mut resp = json_response(
        status,
        json!({"error": {"message": message, "type": kind, "param": null, "code": code}}),
    );
    resp.extensions_mut().insert(GoetheError(message.to_string()));
    resp
}

fn unsupported(code: &str, param: Option<&str>, message: String) -> Response<MuxBody> {
    // One refusal shape for every engine: 400, the code, the parameter when one is at fault, a message naming the engine.
    let body = json!({"error": {"message": message, "type": "invalid_request_error", "param": param, "code": code}});
    let mut resp = json_response(StatusCode::BAD_REQUEST, body);
    resp.extensions_mut().insert(GoetheError(message));
    resp
}

fn anthropic_error(resp: Response<MuxBody>) -> Response<MuxBody> {
    // Goethe's own errors on Anthropic routes in the Messages API shape; engine replies pass through untouched.
    let Some(GoetheError(message)) = resp.extensions().get::<GoetheError>().cloned() else {
        return resp;
    };
    let kind = match resp.status().as_u16() {
        400 | 405 => "invalid_request_error",
        401 => "authentication_error",
        403 => "permission_error",
        404 => "not_found_error",
        413 => "request_too_large",
        429 => "rate_limit_error",
        503 => "overloaded_error",
        _ => "api_error",
    };
    let (parts, _) = resp.into_parts();
    let body = json!({"type": "error", "error": {"type": kind, "message": message}});
    Response::from_parts(parts, full(serde_json::to_vec(&body).unwrap_or_default()))
}

fn not_found() -> Response<MuxBody> {
    error(StatusCode::NOT_FOUND, "Not Found", "invalid_request_error", "not_found")
}

fn wrong_task(task: Option<&str>, tail: &str, model: &str) -> Option<String> {
    // An embedding model asked to write text: say which route it answers instead of passing the engine's error on.
    let writes = matches!(tail, "/chat/completions" | "/completions" | "/responses" | "/messages");
    (task == Some("embed") && writes).then(|| format!("{model} is an embedding model; send it to /v1/embeddings"))
}

fn model_not_found() -> Response<MuxBody> {
    error(StatusCode::NOT_FOUND, "Model Not Found", "invalid_request_error", "model_not_found")
}

fn bad_request(message: &str) -> Response<MuxBody> {
    error(StatusCode::BAD_REQUEST, message, "invalid_request_error", "bad_request")
}

fn too_large() -> Response<MuxBody> {
    error(StatusCode::PAYLOAD_TOO_LARGE, "Request body too large", "invalid_request_error", "request_too_large")
}

fn method_not_allowed(allowed: &Method) -> Response<MuxBody> {
    let mut resp = error(StatusCode::METHOD_NOT_ALLOWED, "Method Not Allowed", "invalid_request_error", "method_not_allowed");
    if let Ok(v) = HeaderValue::from_str(allowed.as_str()) {
        resp.headers_mut().insert(ALLOW, v);
    }
    resp
}

fn rate_limited(retry_after_secs: u64) -> Response<MuxBody> {
    let mut resp = refusal(error(StatusCode::TOO_MANY_REQUESTS, "Rate limit exceeded", "rate_limit_error", "rate_limit_exceeded"), "rate_limited");
    resp.headers_mut().insert(RETRY_AFTER, HeaderValue::from(retry_after_secs));
    resp
}

fn overloaded() -> Response<MuxBody> {
    let mut resp = refusal(error(StatusCode::SERVICE_UNAVAILABLE, "Model is overloaded", "overloaded_error", "overloaded"), "overloaded");
    resp.headers_mut().insert(RETRY_AFTER, HeaderValue::from_static("1"));
    resp
}

fn draining() -> Response<MuxBody> {
    let mut resp = error(StatusCode::SERVICE_UNAVAILABLE, "Model is draining", "unavailable_error", "model_draining");
    resp.headers_mut().insert(RETRY_AFTER, HeaderValue::from_static("5"));
    resp
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bearer_parsing() {
        assert_eq!(parse_bearer("Bearer abc"), Some("abc"));
        assert_eq!(parse_bearer("bearer abc"), Some("abc"));
        assert_eq!(parse_bearer("BEARER   abc  "), Some("abc"));
        assert_eq!(parse_bearer("  Bearer\tabc"), Some("abc"));
        assert_eq!(parse_bearer("Bearer"), None);
        assert_eq!(parse_bearer("Bearer "), None);
        assert_eq!(parse_bearer("Basic abc"), None);
        assert_eq!(parse_bearer("Bearer a b"), None);
        assert_eq!(parse_bearer("Bearerabc"), None);
    }

    fn headers(pairs: &[(&str, &str)]) -> HeaderMap {
        let mut h = HeaderMap::new();
        for (k, v) in pairs {
            h.insert(HeaderName::from_bytes(k.as_bytes()).unwrap(), HeaderValue::from_str(v).unwrap());
        }
        h
    }

    #[test]
    fn x_goethe_key_wins_over_every_other_header() {
        let h = headers(&[("x-goethe-key", "goethe_sk_a"), ("authorization", "Bearer goethe_sk_b"), ("x-api-key", "sk-vendor")]);
        assert_eq!(client_token(&h), Some("goethe_sk_a"));
    }

    #[test]
    fn a_vendor_credential_in_one_header_does_not_hide_a_goethe_key_in_another() {
        let h = headers(&[("authorization", "Bearer sk-vendor"), ("x-api-key", "goethe_sk_c")]);
        assert_eq!(client_token(&h), Some("goethe_sk_c"));
        let h = headers(&[("x-api-key", "sk-ant-vendor"), ("api-key", "goethe_sk_d")]);
        assert_eq!(client_token(&h), Some("goethe_sk_d"));
    }

    #[test]
    fn vendor_credentials_alone_are_never_a_goethe_key() {
        for (k, v) in [("authorization", "Bearer sk-vendor"), ("x-litellm-api-key", "sk-x"), ("x-api-key", "sk-ant"), ("api-key", "azure")] {
            assert_eq!(client_token(&headers(&[(k, v)])), None, "{k}");
        }
        assert_eq!(client_token(&headers(&[("x-litellm-api-key", "Bearer goethe_sk_e")])), Some("goethe_sk_e"));
    }

    #[test]
    fn a_workspace_key_is_taken_from_any_key_header() {
        assert_eq!(client_token(&headers(&[("authorization", "Bearer goethe_ck_w")])), Some("goethe_ck_w"));
        assert_eq!(client_token(&headers(&[("x-api-key", "sk-vendor"), ("api-key", "goethe_ck_v")])), Some("goethe_ck_v"));
    }

    #[test]
    fn the_model_of_a_transcription_upload_is_its_form_field() {
        let body = b"--XyZ\r\nContent-Disposition: form-data; name=\"file\"; filename=\"model.wav\"\r\nContent-Type: audio/wav\r\n\r\nRIFF..model..\r\n\
--XyZ\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\norg/asr\r\n--XyZ\r\nContent-Disposition: form-data; name=\"language\"\r\n\r\nen\r\n--XyZ--\r\n";
        assert_eq!(form_field("multipart/form-data; boundary=XyZ", body, "model").as_deref(), Some("org/asr"));
        assert_eq!(form_field("Multipart/Form-Data; boundary=\"XyZ\"", body, "language").as_deref(), Some("en"));
        assert_eq!(form_field("multipart/form-data; boundary=XyZ", body, "prompt"), None);
        assert_eq!(form_field("application/json", br#"{"model": "org/asr"}"#, "model"), None);
    }

    #[test]
    fn a_form_field_is_found_by_its_part_header_only_and_never_twice() {
        let ct = "multipart/form-data; boundary=B";
        let decoy = b"--B\r\nContent-Disposition: form-data; name=\"file\"; filename=\"model\"\r\n\r\nx name=\"model\"\r\n\r\nfake\r\n--B\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nreal\r\n--B--\r\n";
        assert_eq!(form_field(ct, decoy, "model").as_deref(), Some("real"), "bytes inside a file or a filename are not the field");
        let twice = b"--B\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\na\r\n--B\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nb\r\n--B--\r\n";
        assert_eq!(form_field(ct, twice, "model"), None, "which copy an engine reads is not ours to guess");
        assert_eq!(form_field(ct, b"--B\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nunterminated", "model"), None);
    }

    #[test]
    fn the_meter_reads_reasoning_cache_and_finish_from_every_api_shape() {
        let mut o = meter_feed(
            true,
            &[
                b"data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"hm\"}}]}\n\n",
                b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},\"finish_reason\":\"tool_calls\"}]}\n\n",
                b"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":50,\"completion_tokens\":9,\"prompt_tokens_details\":{\"cached_tokens\":32},\"completion_tokens_details\":{\"reasoning_tokens\":4}}}\n\ndata: [DONE]\n\n",
            ],
        );
        assert_eq!(o.totals(), Metered { prompt: 50, completion: 9, reasoning: 4, cached: 32, cached_reported: true, finish: "tool_calls" });
        let mut a = meter_feed(
            true,
            &[
                b"event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":10,\"cache_read_input_tokens\":90,\"output_tokens\":1}}}\n\n",
                b"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"x\"}}\n\n",
                b"event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"max_tokens\"},\"usage\":{\"output_tokens\":7}}\n\n",
            ],
        );
        assert_eq!(a.totals(), Metered { prompt: 100, completion: 7, reasoning: 0, cached: 90, cached_reported: true, finish: "length" });
        let mut r = meter_feed(
            true,
            &[b"data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"usage\":{\"input_tokens\":5,\"output_tokens\":2,\"input_tokens_details\":{\"cached_tokens\":1},\"output_tokens_details\":{\"reasoning_tokens\":1}}}}\n\n"],
        );
        assert_eq!(r.totals(), Metered { prompt: 5, completion: 2, reasoning: 1, cached: 1, cached_reported: true, finish: "stop" });
        let mut j = meter_feed(false, &[b"{\"type\":\"message\",\"stop_reason\":\"end_turn\",\"usage\":{\"input_tokens\":3,\"output_tokens\":8}}"]);
        assert_eq!(j.totals(), Metered { prompt: 3, completion: 8, reasoning: 0, cached: 0, cached_reported: false, finish: "stop" });
        let mut e = meter_feed(false, &[b"{\"data\":[{\"embedding\":[0.1]}],\"usage\":{\"prompt_tokens\":4}}"]);
        assert_eq!(e.totals(), Metered { prompt: 4, ..Metered::default() });
        let mut huge = meter_feed(false, &[b"{\"usage\":{\"input_tokens\":9223372036854775807,\"cache_read_input_tokens\":9}}"]);
        assert_eq!(huge.totals().prompt, i64::MAX, "an absurd count saturates instead of overflowing");
    }

    #[test]
    fn requests_are_labelled_by_the_network_they_came_from() {
        let p = |s: &str| netif::network_of(s.parse().unwrap());
        assert_eq!(
            [p("127.0.0.1"), p("::1"), p("::ffff:192.168.1.4"), p("10.0.0.2"), p("fd12::1"), p("100.64.1.9"), p("fd7a:115c:a1e0::5"), p("100.200.0.1"), p("8.8.8.8")],
            ["local", "local", "lan", "lan", "lan", "tailscale_wireguard", "tailscale_wireguard", "public", "public"]
        );
        assert_eq!(
            ["/v1/chat/completions", "/v1/messages", "/embeddings", "/v1/rerank", "/v1/audio/transcriptions"].map(modality),
            ["chat", "chat", "embeddings", "rerank", "audio"]
        );
    }

    fn meter_feed(sse: bool, parts: &[&[u8]]) -> UsageMeter {
        let mut m = UsageMeter::new(sse, Instant::now());
        for p in parts {
            m.feed(p);
        }
        m
    }

    #[test]
    fn every_generation_request_streams_from_the_engine_and_others_pass() {
        let mode = |path: &str, stream: bool, b: &[u8]| {
            let (sent, mode) = streamed(path, stream, &Bytes::copy_from_slice(b));
            (serde_json::from_slice::<Value>(&sent).unwrap_or(Value::Null), mode)
        };
        let (v, m) = mode("/v1/chat/completions", true, br#"{"stream":true,"stream_options":{"include_usage":false,"x":1}}"#);
        assert_eq!((m, v["stream_options"].clone()), (Mode::HideUsage, json!({"include_usage": true, "x": 1})), "other stream options are kept");
        let own = br#"{"stream":true,"stream_options":{"include_usage":true}}"#;
        assert_eq!(streamed("/v1/chat/completions", true, &Bytes::from_static(own)), (Bytes::from_static(own), Mode::Pass(true)), "a client that asked keeps its usage chunk");
        let (v, m) = mode("/v1/messages", false, br#"{"model":"m"}"#);
        assert_eq!((m, v["stream"].clone(), v.get("stream_options").is_none()), (Mode::Rebuild, json!(true), true), "Anthropic streams carry usage already");
        assert_eq!(mode("/v1/messages", true, br#"{"stream":true}"#).1, Mode::Pass(true));
        assert_eq!(mode("/v1/responses", false, br#"{"input":"x"}"#).1, Mode::Rebuild);
        let emb = br#"{"input":"x"}"#;
        assert_eq!(streamed("/v1/embeddings", false, &Bytes::from_static(emb)), (Bytes::from_static(emb), Mode::Pass(false)), "not a generation route");
    }

    #[test]
    fn only_the_usage_chunk_is_hidden_even_when_split_across_frames() {
        let mut f = UsageFilter::default();
        let a = f.pass(b"data: {\"choices\":[{\"delta\":{\"content\":\"Hi\"}}]}\n\ndata: {\"choices\":[],\"usa", false);
        let b = f.pass(b"ge\":{\"prompt_tokens\":7,\"completion_tokens\":2}}\n\ndata: [DONE]\n\n", true);
        let out = [a, b].concat();
        assert_eq!(String::from_utf8(out).unwrap(), "data: {\"choices\":[{\"delta\":{\"content\":\"Hi\"}}]}\n\ndata: [DONE]\n\n");
        let mut f = UsageFilter::default();
        let keep = b"data: {\"choices\":[{\"delta\":{}}],\"usage\":{\"completion_tokens\":2}}\n\n";
        assert_eq!(f.pass(keep, true).as_ref(), &keep[..], "a chunk with choices is the client's, usage or not");
        let thinking = f.pass(b"data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"a\",\"content\":null}}]}\r\n\r\n", true);
        let chunk: Value = serde_json::from_slice(thinking.strip_prefix(b"data: ").and_then(|t| t.strip_suffix(b"\r\n\r\n")).expect("one event, its line ending kept")).unwrap();
        assert_eq!(chunk["choices"][0]["delta"], json!({"reasoning_content": "a", "content": ""}), "an engine's null content streams as a string");
    }

    #[test]
    fn sse_usage_chunk_wins() {
        let mut m = meter_feed(
            true,
            &[
                b"data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"\"}}]}\n\n",
                b"data: {\"choices\":[{\"delta\":{\"content\":\"Hi\"}}],\"usage\":null}\n\nda",
                b"ta: {\"choices\":[{\"delta\":{\"content\":\" there\"}}]}\r\n\r\n",
                b"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":11,\"total_tokens\":18}}\n\n",
                b"data: [DONE]\n\n",
            ],
        );
        assert_eq!(m.totals().tokens(), (7, 11));
        assert!(m.ttft().is_some());
    }

    #[test]
    fn sse_counts_delta_chunks_without_usage() {
        let mut m = meter_feed(
            true,
            &[
                b"data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\n",
                b"data: {\"choices\":[{\"delta\":{\"content\":\"model=m \"}}]}\n\ndata: {\"choices\":[{\"delta\":{\"con",
                b"tent\":\" t1\\n\"}}]}\n\n: keepalive\n\n",
                b"data: {\"choices\":[{\"text\":\"x\"}]}\n\n",
                b"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0}]}}]}\n\n",
                b"data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"r\"}}]}",
            ],
        );
        assert_eq!(m.totals().tokens(), (0, 5));
    }

    #[test]
    fn json_usage_is_read_once_at_the_end() {
        let mut m = meter_feed(false, &[b"{\"id\":\"x\",\"choices\":[],", b"\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":2}}"]);
        assert_eq!(m.totals().tokens(), (3, 2));
        assert_eq!(m.ttft(), None);
        let mut bad = meter_feed(false, &[b"not json"]);
        assert_eq!(bad.totals().tokens(), (0, 0));
        assert_eq!(meter_feed(false, &[b"And so, my fellow Americans"]).totals().tokens(), (0, 0), "a plain text transcript meters nothing");
    }

    #[test]
    fn anthropic_and_responses_usage_is_metered() {
        let mut a = meter_feed(
            true,
            &[
                b"event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":9,\"output_tokens\":1}}}\n\n",
                b"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"Hi\"}}\n\n",
                b"event: message_delta\ndata: {\"type\":\"message_delta\",\"usage\":{\"output_tokens\":4}}\n\n",
            ],
        );
        assert_eq!(a.totals().tokens(), (9, 4));
        assert!(a.ttft().is_some());
        let mut r = meter_feed(
            true,
            &[
                b"data: {\"type\":\"response.output_text.delta\",\"delta\":\"Hi\"}\n\n",
                b"data: {\"type\":\"response.completed\",\"response\":{\"usage\":{\"input_tokens\":5,\"output_tokens\":2}}}\n\n",
            ],
        );
        assert_eq!(r.totals().tokens(), (5, 2));
        assert!(r.ttft().is_some(), "a Responses text delta (a string, not an object) is output");
        let mut j = meter_feed(false, &[b"{\"type\":\"message\",\"usage\":{\"input_tokens\":3,\"output_tokens\":8}}"]);
        assert_eq!(j.totals().tokens(), (3, 8));
    }

    #[test]
    fn litellm_routes_and_key_headers() {
        let proxied = |p: &str| match api_route(p) {
            Some((Method::POST, Api::Proxy(up))) => Some(up),
            _ => None,
        };
        assert_eq!(wrong_task(Some("embed"), "/chat/completions", "org/e").as_deref(), Some("org/e is an embedding model; send it to /v1/embeddings"));
        assert_eq!(wrong_task(Some("embed"), "/embeddings", "org/e"), None);
        assert_eq!(wrong_task(None, "/chat/completions", "org/m"), None);
        assert_eq!(proxied("/chat/completions").as_deref(), Some("/v1/chat/completions"));
        assert_eq!(proxied("/v1/chat/completions").as_deref(), Some("/v1/chat/completions"));
        assert_eq!(proxied("/v1/messages").as_deref(), Some("/v1/messages"));
        assert_eq!(proxied("/responses").as_deref(), Some("/v1/responses"));
        assert_eq!(proxied("/v1/audio/transcriptions").as_deref(), Some("/v1/audio/transcriptions"));
        assert!(matches!(api_route("/models"), Some((Method::GET, Api::Models))));
        assert!(matches!(api_route("/v1/models/org%2Fm"), Some((_, Api::Model(id))) if id == "org/m"));
        assert!(matches!(api_route("/model/info"), Some((_, Api::ModelInfo { group: false }))));
        assert!(matches!(api_route("/v1/model_group/info"), Some((_, Api::ModelInfo { group: true }))));
        assert!(api_route("/v1").is_none() && api_route("/v1x/models").is_none() && api_route("/metrics").is_none());
        assert!(is_anthropic("/messages") && is_anthropic("/v1/messages/count_tokens") && !is_anthropic("/v1/responses"));
    }

    #[tokio::test]
    async fn metrics_need_a_direct_connection_or_an_admin_key() {
        let dir = tempfile_dir("metrics-gate");
        let admin = security::create_key(&dir, "ops", None, None, None, true).unwrap().1;
        let plain = security::create_key(&dir, "app", None, None, None, false).unwrap().1;
        let m = test_mux_at(&dir);
        let mut h = HeaderMap::new();
        assert!(metrics_allowed(m, &h).await, "a direct connection to the loopback mux has no X-Real-IP");
        h.insert("x-real-ip", HeaderValue::from_static("127.0.0.1"));
        assert!(!metrics_allowed(m, &h).await, "through the gateway, even from this machine, a key is needed");
        h.insert(AUTHORIZATION, HeaderValue::from_str(&format!("Bearer {plain}")).unwrap());
        assert!(!metrics_allowed(m, &h).await, "a non-admin key is refused");
        h.insert(AUTHORIZATION, HeaderValue::from_str(&format!("Bearer {admin}")).unwrap());
        assert!(metrics_allowed(m, &h).await, "an admin key reads metrics through the gateway");
    }

    #[tokio::test]
    async fn goethe_errors_take_the_anthropic_shape_on_messages() {
        let body = |r: Response<MuxBody>| async move {
            serde_json::from_slice::<Value>(&r.into_body().collect().await.unwrap().to_bytes()).unwrap()
        };
        let resp = anthropic_error(rate_limited(3));
        assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(resp.headers()[RETRY_AFTER], "3");
        assert_eq!(
            body(resp).await,
            json!({"type": "error", "error": {"type": "rate_limit_error", "message": "Rate limit exceeded"}})
        );
        let engine = anthropic_error(json_response(StatusCode::OK, json!({"ok": true})));
        assert_eq!(body(engine).await, json!({"ok": true}));
    }

    #[test]
    fn gcra_limits_per_key_and_skips_unlimited() {
        let mut t = HashMap::new();
        let now = Instant::now();
        assert_eq!(gcra_check(&mut t, "k", 2, now), None);
        assert_eq!(gcra_check(&mut t, "k", 2, now + Duration::from_millis(5)), None);
        let retry = gcra_check(&mut t, "k", 2, now + Duration::from_millis(10)).expect("third request limited");
        assert!((1..=30).contains(&retry), "retry {retry}");
        assert_eq!(gcra_check(&mut t, "other", 2, now), None, "keys are independent");
        assert_eq!(gcra_check(&mut t, "k", 2, now + Duration::from_secs(31)), None, "refills over time");
        for _ in 0..1000 {
            assert_eq!(gcra_check(&mut t, "free", 0, now), None);
        }
        assert!(!t.contains_key("free"), "unlimited keys keep no state");
    }

    #[test]
    fn query_values_are_url_decoded() {
        assert_eq!(query_param("model=org%2Fname", "model").as_deref(), Some("org/name"));
        assert_eq!(query_param("a=1&model=my+model&x", "model").as_deref(), Some("my model"));
        assert_eq!(query_param("x=1", "model"), None);
        assert_eq!(percent_decode("100%", true), "100%");
        assert_eq!(percent_decode("%zz%41", true), "%zzA");
        assert_eq!(percent_decode("a+b%2Fc", false), "a+b/c");
    }

    #[test]
    fn request_ids_pass_through_or_are_minted() {
        let mut h = HeaderMap::new();
        h.insert(X_REQUEST_ID, HeaderValue::from_static("abc-123"));
        assert_eq!(request_id(&h), "abc-123");
        h.insert(X_REQUEST_ID, HeaderValue::from_static("has space"));
        let minted = request_id(&h);
        assert!(minted.starts_with("req-") && minted.len() == 28, "{minted}");
        assert_ne!(request_id(&HeaderMap::new()), minted);
    }

    #[test]
    fn anthropic_budget_below_1024_is_raised_and_tools_stay() {
        let raw = concat!(
            r#"{"model":"m","thinking":{"type":"enabled","budget_tokens":128},"#,
            r#""tools":[{"name":"ping"}],"tool_choice":{"type":"tool","name":"ping"}}"#
        )
        .as_bytes();
        let out = prepare_body("/v1/messages", Bytes::from_static(raw));
        let v: Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(v["thinking"]["budget_tokens"], 1024);
        assert_eq!(v["tools"][0]["name"], "ping");
        assert_eq!(v["tool_choice"]["name"], "ping");
        let high = br#"{"thinking":{"budget_tokens":1024},"tools":[{"name":"ping"}]}"#;
        assert_eq!(prepare_body("/v1/messages", Bytes::from_static(high)).as_ref(), &high[..]);
        let openai = br#"{"tools":[{"type":"function","function":{"name":"ping"}}]}"#;
        assert_eq!(prepare_body("/v1/chat/completions", Bytes::from_static(openai)).as_ref(), &openai[..]);
    }

    async fn fake_engine(reply: &'static [u8], content_type: &'static str) -> (u16, Arc<Mutex<Vec<u8>>>) {
        // One connection that records the request body and answers with `reply`.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let seen = Arc::new(Mutex::new(Vec::<u8>::new()));
        let seen_task = seen.clone();
        tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let svc = service_fn(move |req: Request<Incoming>| {
                let seen_task = seen_task.clone();
                async move {
                    let bytes = req.into_body().collect().await.unwrap().to_bytes();
                    seen_task.lock().unwrap().clone_from(&bytes.to_vec());
                    let mut resp = Response::new(Full::new(Bytes::from_static(reply)));
                    resp.headers_mut().insert(CONTENT_TYPE, HeaderValue::from_static(content_type));
                    Ok::<_, Infallible>(resp)
                }
            });
            let _ = http1::Builder::new().serve_connection(TokioIo::new(stream), svc).await;
        });
        tokio::task::yield_now().await;
        (port, seen)
    }

    fn test_mux(name: &str) -> MuxRef {
        let dir = std::env::temp_dir().join(format!("goethe-mux-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        test_mux_at(&dir)
    }

    fn test_mux_at(dir: &std::path::Path) -> MuxRef {
        Box::leak(Box::new(Mux {
            cache: GatewayCache::open(dir),
            client: upstream_client(),
            max_body: 8 << 20,
            rpm: Mutex::new(HashMap::new()),
            ready: Mutex::new(HashMap::new()),
            trace: Recorder::start(dir),
            learn: Store::start(dir),
            learn_gates: Gates::default(),
        }))
    }

    async fn proxied(mux: MuxRef, port: u16, body: &[u8], mode: Mode) -> Response<MuxBody> {
        let route = Route { instance_id: "i".into(), base: format!("http://127.0.0.1:{port}"), engine_key: None, draining: false, max_conc: None, upstream: None };
        let finish = Finish { m: mux, label: "m".into(), key_id: "k".into(), started: Instant::now(), dims: Dims::default(), router_ms: None, trailer: None };
        proxy(mux, "/v1/chat/completions", &route, Bytes::copy_from_slice(body), None, "req-1", mode, inflight::track("m"), finish, None, "application/json", None).await
    }

    async fn send(mux: MuxRef, port: u16, body: &[u8], mode: Mode) -> (Option<String>, Vec<u8>) {
        let resp = proxied(mux, port, body, mode).await;
        let ct = resp.headers().get(CONTENT_TYPE).and_then(|v| v.to_str().ok()).map(str::to_string);
        (ct, resp.into_body().collect().await.unwrap().to_bytes().to_vec())
    }

    #[tokio::test]
    async fn a_filtered_stream_does_not_claim_the_engines_length() {
        let sse = b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"x\"}}]}\n\ndata: {\"choices\":[],\"usage\":{\"completion_tokens\":1}}\n\ndata: [DONE]\n\n";
        let (port, _) = fake_engine(sse, "text/event-stream").await;
        let resp = proxied(test_mux("hide-len"), port, br#"{"model":"m","stream":true}"#, Mode::HideUsage).await;
        assert!(resp.headers().get(CONTENT_LENGTH).is_none() && resp.body().size_hint().exact().is_none());
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        assert!(!body.windows(5).any(|w| w == b"usage") && body.ends_with(b"data: [DONE]\n\n"), "{body:?}");
    }

    #[tokio::test]
    async fn proxied_openai_body_keeps_tools() {
        let (port, seen) = fake_engine(b"{\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":1}}", "application/json").await;
        let raw = br#"{"model":"m","tools":[{"type":"function","function":{"name":"ping"}}]}"#;
        assert_eq!(prepare_body("/v1/chat/completions", Bytes::from_static(raw)).as_ref(), &raw[..]);
        send(test_mux("tools"), port, raw, Mode::Pass(false)).await;
        let v: Value = serde_json::from_slice(&seen.lock().unwrap()).unwrap();
        assert_eq!(v["tools"][0]["function"]["name"], "ping");
    }

    #[tokio::test]
    async fn a_request_the_client_did_not_stream_comes_back_as_one_body() {
        let sse = b"data: {\"id\":\"c1\",\"created\":7,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"Hel\"}}]}\n\n\
data: {\"id\":\"c1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"lo\"},\"finish_reason\":\"stop\"}]}\n\n\
data: {\"id\":\"c1\",\"choices\":[],\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":2,\"total_tokens\":5}}\n\ndata: [DONE]\n\n";
        let (port, seen) = fake_engine(sse, "text/event-stream").await;
        let (upstream, mode) = streamed("/v1/chat/completions", false, &Bytes::from_static(br#"{"model":"m","messages":[]}"#));
        assert_eq!(mode, Mode::Rebuild);
        let (ct, body) = send(test_mux("rebuild"), port, &upstream, mode).await;
        let sent: Value = serde_json::from_slice(&seen.lock().unwrap()).unwrap();
        assert_eq!((sent["stream"].clone(), sent["stream_options"]["include_usage"].clone()), (json!(true), json!(true)), "the engine is asked for a stream with usage");
        assert_eq!(ct.as_deref(), Some("application/json"));
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["object"], "chat.completion");
        assert_eq!((v["choices"][0]["message"]["content"].clone(), v["choices"][0]["finish_reason"].clone()), (json!("Hello"), json!("stop")));
        assert_eq!(v["usage"]["completion_tokens"], 2);
    }

    #[tokio::test]
    async fn a_rebuilt_reply_past_the_cap_ends_in_an_error_instead_of_growing() {
        let line = b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"x\"}}]}\n\n";
        let huge: &'static [u8] = Box::leak(line.repeat(REBUILD_CAP / line.len() + 2).into_boxed_slice());
        let (port, _) = fake_engine(huge, "text/event-stream").await;
        let resp = proxied(test_mux("rebuild-cap"), port, br#"{"model":"m","stream":true}"#, Mode::Rebuild).await;
        assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(serde_json::from_slice::<Value>(&body).unwrap()["error"]["code"], "reply_too_large");
    }

    #[tokio::test]
    async fn an_engine_error_inside_a_rebuilt_stream_is_an_error_reply_not_a_200() {
        let sse = b"data: {\"id\":\"c1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hel\"}}]}\n\n\
data: {\"error\":{\"message\":\"context too long\",\"type\":\"BadRequestError\",\"code\":400}}\n\ndata: [DONE]\n\n";
        let (port, _) = fake_engine(sse, "text/event-stream").await;
        let resp = proxied(test_mux("rebuild-err"), port, br#"{"model":"m","stream":true}"#, Mode::Rebuild).await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let v: Value = serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_eq!(v, json!({"error": {"message": "context too long", "type": "BadRequestError", "code": 400}}));
        let (code, reply) = rebuilt_reply(StatusCode::OK, json!({"type": "message", "error": {"type": "api_error", "message": "stopped"}}), true);
        assert_eq!((code, reply["type"].clone()), (StatusCode::BAD_GATEWAY, json!("error")), "no numeric code: 502, Anthropic shape");
        let fine = json!({"object": "chat.completion"});
        assert_eq!(rebuilt_reply(StatusCode::OK, fine.clone(), false), (StatusCode::OK, fine));
    }

    struct KeyWorld {
        m: MuxRef,
        dir: std::path::PathBuf,
        node_key: (String, String),
        scoped_key: String,
        seen: Arc<Mutex<Vec<u8>>>,
    }

    async fn key_world(name: &str) -> KeyWorld {
        // One running model behind a fake engine, a node key, a node key scoped to another model, and held workspace key records: ck-here (every cluster), ck-there (cluster c2), ck-narrow (org/far only), ck-slow (rpm 1, org/routed and org/far); this node is in cluster c1.
        let sse = b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hi\"}}]}\n\ndata: {\"choices\":[],\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":2}}\n\ndata: [DONE]\n\n";
        let (port, seen) = fake_engine(sse, "text/event-stream").await;
        let dir = tempfile_dir(name);
        let con = db::open(&dir).unwrap();
        con.execute_batch(&format!(
            "INSERT INTO loaded_instances (instance_id, model_id, pid, pgid, internal_port, gpu_indices, allocated_vram_gb_per_gpu, mem_fraction_static, ctx_len, max_conc, status)
             VALUES ('i-0', 'org/routed', 1, 1, 1, '0', 1, 0.8, 4096, 8, 'RUNNING'), ('i-1', 'org/routed', 1, 1, {port}, '0', 1, 0.8, 4096, 8, 'RUNNING');"
        ))
        .unwrap();
        let node_key = security::create_key(&dir, "laptop", None, None, None, false).unwrap();
        let scoped_key = security::create_key(&dir, "scoped", None, None, Some("org/other"), false).unwrap().1;
        for (id, cluster, rpm, models) in [("ck-here", None, None, vec![]), ("ck-there", Some("c2"), None, vec![]), ("ck-narrow", None, None, vec!["org/far"]), ("ck-slow", None, Some(1), vec!["org/routed", "org/far"])] {
            let record = json!({"key_id": id, "key_hash": security::token_hash(&format!("goethe_ck_{id}")), "prefix": "goethe_ck_", "cluster_id": cluster, "models": models,
                "rpm": rpm, "expires": null, "user_id": "u1", "assertion": {"key_id": "b1", "signature_b64": "x"}});
            con.execute("INSERT INTO workspace_api_keys (key_id, key_hash, record) VALUES (?1, ?2, ?3)", [id, record["key_hash"].as_str().unwrap(), &record.to_string()]).unwrap();
        }
        db::set_setting(&con, "cluster_id", "c1").unwrap();
        KeyWorld { m: test_mux_at(&dir), dir, node_key, scoped_key, seen }
    }

    async fn routed_client(w: &KeyWorld) -> hyper::client::conn::http2::SendRequest<Full<Bytes>> {
        // The node connection as goethe-server holds it.
        let node = Arc::new(goethe_core::client::Node::new(w.dir.clone(), "n1", "h1"));
        let (ours, theirs) = tokio::io::duplex(1 << 16);
        tokio::spawn(goethe_core::client::serve(ours, node, gateway(w.m)));
        let (c, conn) = hyper::client::conn::http2::handshake(TokioExecutor::new(), TokioIo::new(theirs)).await.unwrap();
        tokio::spawn(conn);
        c
    }

    async fn direct(m: MuxRef, req: Request<Full<Bytes>>) -> Response<Incoming> {
        // One request to the gateway's own listener.
        let (ours, theirs) = tokio::io::duplex(1 << 16);
        tokio::spawn(connection(m, ours, false));
        let (mut c, conn) = hyper::client::conn::http1::handshake(TokioIo::new(theirs)).await.unwrap();
        tokio::spawn(conn);
        c.send_request(req).await.unwrap()
    }

    fn chat(key: &str, model: &str) -> Request<Full<Bytes>> {
        Request::post("http://node/v1/chat/completions")
            .header(AUTHORIZATION, format!("Bearer {key}"))
            .body(Full::new(Bytes::from(format!(r#"{{"model":"{model}","stream":true}}"#))))
            .unwrap()
    }

    fn models(key: &str, workspace: Option<&str>) -> Request<Full<Bytes>> {
        let mut r = Request::get("http://node/v1/models").header("x-api-key", key);
        if let Some(list) = workspace {
            r = r.header(goethe_proto::WORKSPACE_MODELS_HEADER, list);
        }
        r.body(Full::new(Bytes::new())).unwrap()
    }

    fn refused_as(resp: &Response<Incoming>) -> (u16, Option<&str>) {
        (resp.status().as_u16(), resp.headers().get(goethe_proto::REFUSAL_HEADER).and_then(|v| v.to_str().ok()))
    }

    #[tokio::test]
    async fn every_key_refusal_names_itself_on_both_paths_and_never_reaches_an_engine() {
        let w = key_world("refusals").await;
        let mut routed = routed_client(&w).await;
        let cases = [
            ("goethe_sk_unknown", "org/routed", (401, Some("invalid_api_key"))),
            ("goethe_ck_ck-there", "org/routed", (403, Some("key_not_for_node"))),
            (w.scoped_key.as_str(), "org/routed", (403, Some("model_not_allowed"))),
            ("goethe_ck_ck-narrow", "org/routed", (403, Some("model_not_allowed"))),
        ];
        for (key, model, want) in cases {
            let r = routed.send_request(chat(key, model)).await.unwrap();
            assert_eq!(refused_as(&r), want, "routed {key}");
            assert!(r.headers().get(goethe_proto::KEY_ID_HEADER).is_none(), "a refusal names no key");
            assert_eq!(refused_as(&direct(w.m, chat(key, model)).await), want, "direct {key}");
        }
        let none = routed.send_request(Request::post("http://node/v1/chat/completions").body(Full::new(Bytes::from_static(br#"{"model":"org/routed"}"#))).unwrap()).await.unwrap();
        assert_eq!(refused_as(&none), (401, Some("invalid_api_key")), "no key header at all");
        let body: Value = serde_json::from_slice(&none.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_eq!(body["error"]["code"], "invalid_api_key");
        assert_eq!(refused_as(&routed.send_request(models("goethe_ck_ck-slow", None)).await.unwrap()).0, 200);
        let slow = routed.send_request(models("goethe_ck_ck-slow", None)).await.unwrap();
        assert_eq!(refused_as(&slow), (429, Some("rate_limited")));
        assert!(slow.headers().contains_key(RETRY_AFTER));
        assert_eq!(refused_as(&direct(w.m, models("goethe_ck_ck-slow", None)).await), (429, Some("rate_limited")), "the same budget per node on both paths");
        assert!(w.seen.lock().unwrap().is_empty(), "no refused request reached the engine");
    }

    #[tokio::test]
    async fn a_routed_request_is_checked_like_a_direct_one_streams_back_with_the_usage_trailer_and_names_its_key() {
        let w = key_world("routed").await;
        let mut c = routed_client(&w).await;
        let now_ms = goethe_core::sys::unix_ms();
        let mut req = chat(&w.node_key.1, "org/routed");
        for (k, v) in [(goethe_proto::REQUEST_ID_HEADER, "r-1".to_string()), (goethe_proto::DISPATCH_HEADER, (now_ms - 50).to_string()), (goethe_proto::INSTANCE_HEADER, "i-1".into()), ("x-goethe-key-id", "forged".into())] {
            req.headers_mut().insert(HeaderName::from_static(k), HeaderValue::from_str(&v).unwrap());
        }
        let resp = c.send_request(req).await.unwrap();
        assert_eq!((resp.status(), resp.headers()[X_REQUEST_ID].to_str().unwrap()), (StatusCode::OK, "r-1"));
        assert_eq!(resp.headers()[goethe_proto::KEY_ID_HEADER].to_str().unwrap(), w.node_key.0, "the key the node checked, never a header the platform sent");
        let got = resp.into_body().collect().await.unwrap();
        let trailer = got.trailers().and_then(|t| t.get(goethe_proto::USAGE_TRAILER)).and_then(|v| v.to_str().ok()).map(str::to_string);
        let usage = trailer.as_deref().and_then(goethe_proto::Usage::parse).expect("the answer ends with the usage trailer");
        assert_eq!((usage.prompt, usage.completion), (7, 2));
        assert!(!w.seen.lock().unwrap().is_empty(), "the pinned instance answered");

        usage_log::flush(&w.dir);
        let con = db::open(&w.dir).unwrap();
        let rows: Vec<(String, i64, i64)> = con
            .prepare("SELECT k, router_n, router_ms_sum FROM req_minute")
            .unwrap()
            .query_map([], |r| Ok((r.get::<_, String>(0)?, r.get(1)?, r.get(2)?)))
            .unwrap()
            .map(Result::unwrap)
            .filter(|(k, _, _)| k.split('\u{1f}').nth(3) == Some(w.node_key.0.as_str()))
            .collect();
        assert_eq!(rows.len(), 1, "{rows:?}");
        let (k, n, ms) = &rows[0];
        let parts: Vec<&str> = k.split('\u{1f}').collect();
        assert_eq!((parts[0], parts[6]), ("org/routed", "routed"));
        assert!(*n == 1 && (50..600_000).contains(ms), "router_ms {ms}");
        let missing = c.send_request(Request::post("http://node/v1/nope").body(Full::new(Bytes::new())).unwrap()).await.unwrap();
        assert_eq!(missing.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn a_routed_reply_not_streamed_goes_without_a_length_and_ends_with_the_usage_trailer() {
        let w = key_world("routed-whole").await;
        let mut c = routed_client(&w).await;
        let req = Request::post("http://node/v1/chat/completions")
            .header(AUTHORIZATION, format!("Bearer {}", w.node_key.1))
            .header(goethe_proto::INSTANCE_HEADER, "i-1")
            .body(Full::new(Bytes::from_static(br#"{"model":"org/routed","stream":false}"#)))
            .unwrap();
        let resp = c.send_request(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert!(resp.headers().get(CONTENT_LENGTH).is_none(), "{:?}", resp.headers());
        let got = resp.into_body().collect().await.unwrap();
        let usage = got.trailers().and_then(|t| t.get(goethe_proto::USAGE_TRAILER)).and_then(|v| v.to_str().ok()).and_then(goethe_proto::Usage::parse).expect("a whole reply ends with the usage trailer too");
        assert_eq!((usage.prompt, usage.completion), (7, 2));
        let body: Value = serde_json::from_slice(&got.to_bytes()).unwrap();
        assert_eq!(body["choices"][0]["message"]["content"], "Hi");
    }

    #[tokio::test]
    async fn routed_model_lists_follow_the_key() {
        let w = key_world("models").await;
        let mut c = routed_client(&w).await;
        let workspace = r#"[{"id":"org/routed","cluster_id":"c1"},{"id":"org/far","cluster_id":"c2"},{"id":"org/free","cluster_id":null},{"id":"org/routed","cluster_id":"c1"}]"#;
        let ids = |v: Value| v["data"].as_array().unwrap().iter().map(|m| m["id"].as_str().unwrap().to_string()).collect::<Vec<_>>();
        let list = |r: Response<Incoming>| async move { serde_json::from_slice::<Value>(&r.into_body().collect().await.unwrap().to_bytes()).unwrap() };
        let here = c.send_request(models("goethe_ck_ck-here", Some(workspace))).await.unwrap();
        assert_eq!(here.headers()[goethe_proto::KEY_ID_HEADER], "ck-here");
        assert_eq!(ids(list(here).await), ["org/far", "org/free", "org/routed"], "a key for every cluster sees the workspace");
        assert_eq!(ids(list(c.send_request(models("goethe_ck_ck-slow", Some(workspace))).await.unwrap()).await), ["org/far", "org/routed"], "its models only");
        assert_eq!(ids(list(c.send_request(models(&w.node_key.1, Some(workspace))).await.unwrap()).await), ["org/routed"], "a node key: this node's own models");
        assert_eq!(c.send_request(models("goethe_ck_ck-here", Some("nope"))).await.unwrap().status(), StatusCode::BAD_REQUEST);
        assert_eq!(ids(list(direct(w.m, models("goethe_ck_ck-here", Some(workspace))).await).await), ["org/routed"], "the list header counts only on the node connection");
    }

    async fn fake_upstream(status: u16) -> (u16, Arc<Mutex<Vec<(Vec<String>, Value)>>>) {
        // An engine goethe did not start: records each request's header names and JSON body, answers `status` with a one-chunk stream.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let log = seen.clone();
        tokio::spawn(async move {
            while let Ok((stream, _)) = listener.accept().await {
                let log = log.clone();
                let svc = service_fn(move |req: Request<Incoming>| {
                    let log = log.clone();
                    async move {
                        let names = req.headers().keys().map(|k| k.as_str().to_string()).collect();
                        let body = serde_json::from_slice(&req.into_body().collect().await.unwrap().to_bytes()).unwrap_or(Value::Null);
                        log.lock().unwrap().push((names, body));
                        let sse = Bytes::from_static(b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hi\"}}]}\n\ndata: [DONE]\n\n");
                        Ok::<_, Infallible>(Response::builder().status(status).header(CONTENT_TYPE, "text/event-stream").body(Full::new(sse)).unwrap())
                    }
                });
                tokio::spawn(http1::Builder::new().serve_connection(TokioIo::new(stream), svc));
            }
        });
        (port, seen)
    }

    async fn error_code(resp: Response<Incoming>) -> (u16, String) {
        let status = resp.status().as_u16();
        let v: Value = serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
        (status, v["error"]["code"].as_str().unwrap_or("").to_string())
    }

    #[tokio::test]
    async fn an_attached_engine_gets_its_own_model_name_only_its_routes_and_never_a_client_key() {
        let w = key_world("attached").await;
        let (up, seen) = fake_upstream(200).await;
        let (keyed, _) = fake_upstream(401).await;
        let closed = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        let con = db::open(&w.dir).unwrap();
        for (name, port) in [("ol", up), ("locked", keyed), ("gone", closed)] {
            con.execute("INSERT INTO attached (model_id, name, url, upstream, routes) VALUES (?1, ?2, ?3, 'qwen3:1.7b', '/chat/completions /completions')",
                [format!("{name}/qwen3:1.7b"), name.to_string(), format!("http://127.0.0.1:{port}")]).unwrap();
        }
        let mut req = chat(&w.node_key.1, "ol/qwen3:1.7b");
        req.headers_mut().insert("x-api-key", HeaderValue::from_static("sk-vendor"));
        req.headers_mut().insert("api-key", HeaderValue::from_static("azure-vendor"));
        let resp = direct(w.m, req).await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert!(resp.into_body().collect().await.unwrap().to_bytes().windows(2).any(|w| w == b"Hi"));
        let (names, body) = seen.lock().unwrap()[0].clone();
        assert!(!names.iter().any(|n| ["authorization", "x-api-key", "api-key", "x-goethe-key"].contains(&n.as_str())), "{names:?}");
        assert_eq!(body["model"], "qwen3:1.7b", "the engine gets the name it lists");
        let embed = Request::post("http://node/v1/embeddings").header("x-api-key", w.node_key.1.as_str()).body(Full::new(Bytes::from_static(br#"{"model":"ol/qwen3:1.7b"}"#))).unwrap();
        for (req, want) in [
            (chat(&w.scoped_key, "ol/qwen3:1.7b"), (403, "model_not_allowed")),
            (embed, (400, "upstream_route")),
            (chat(&w.node_key.1, "gone/qwen3:1.7b"), (502, "upstream_down")),
            (chat(&w.node_key.1, "locked/qwen3:1.7b"), (502, "upstream_key")),
        ] {
            let got = error_code(direct(w.m, req).await).await;
            assert_eq!((got.0, got.1.as_str()), want);
        }
        assert_eq!(seen.lock().unwrap().len(), 1, "no refused request reached the engine");
        let listed: Value = serde_json::from_slice(&direct(w.m, models(&w.node_key.1, None)).await.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert!(listed["data"].as_array().unwrap().iter().any(|m| m["id"] == "ol/qwen3:1.7b"));
    }

    #[test]
    fn router_time_is_clamped_and_absent_without_a_dispatch_stamp() {
        let r = |d: Option<u64>| Routed { request_id: String::new(), dispatch_ms: d, instance: None };
        assert_eq!(r(Some(1_000)).router_ms(1_250), Some(250.0));
        assert_eq!(r(Some(2_000)).router_ms(1_000), Some(0.0), "a server clock ahead of ours");
        assert_eq!(r(Some(0)).router_ms(10_000_000), Some(600_000.0));
        assert_eq!(r(None).router_ms(5), None);
    }


    struct ChannelBody(tokio::sync::mpsc::Receiver<Bytes>);

    impl Body for ChannelBody {
        type Data = Bytes;
        type Error = Infallible;

        fn poll_frame(mut self: Pin<&mut Self>, cx: &mut Context) -> Poll<Option<Result<Frame<Bytes>, Infallible>>> {
            self.0.poll_recv(cx).map(|opt| opt.map(|b| Ok(Frame::data(b))))
        }
    }

    async fn hold_engine() -> (u16, Arc<std::sync::atomic::AtomicUsize>, tokio::sync::broadcast::Sender<()>) {
        // Streaming test engine: header x-test-mode=idle waits before headers; default sends one SSE chunk then waits for release or client disconnect.
        use std::sync::atomic::{AtomicUsize, Ordering};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let active = Arc::new(AtomicUsize::new(0));
        let (release_tx, _) = tokio::sync::broadcast::channel::<()>(16);
        let active_srv = active.clone();
        let rel_srv = release_tx.clone();
        tokio::spawn(async move {
            while let Ok((stream, _)) = listener.accept().await {
                let active_conn = active_srv.clone();
                let rel_conn = rel_srv.clone();
                let svc = service_fn(move |req: Request<Incoming>| {
                    let active_req = active_conn.clone();
                    let mut rel = rel_conn.subscribe();
                    async move {
                        let body = req.into_body().collect().await.unwrap().to_bytes();
                        let idle = serde_json::from_slice::<Value>(&body).ok().and_then(|v| v.get("test_idle").and_then(Value::as_bool)).unwrap_or(false);
                        struct ActiveGuard(Arc<AtomicUsize>);
                        impl Drop for ActiveGuard {
                            fn drop(&mut self) {
                                self.0.fetch_sub(1, Ordering::SeqCst);
                            }
                        }
                        active_req.fetch_add(1, Ordering::SeqCst);
                        let guard = ActiveGuard(active_req.clone());
                        if idle {
                            let _ = rel.recv().await;
                            drop(guard);
                            let (tx, rx) = tokio::sync::mpsc::channel(2);
                            let _ = tx.send(Bytes::from_static(b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"late\"}}]}\n\ndata: [DONE]\n\n")).await;
                            return Ok::<_, Infallible>(Response::builder().header(CONTENT_TYPE, "text/event-stream").body(ChannelBody(rx)).unwrap());
                        }
                        let (tx, rx) = tokio::sync::mpsc::channel::<Bytes>(4);
                        tokio::spawn(async move {
                            let _g = guard;
                            let _ = tx.send(Bytes::from_static(b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"chunk1\"}}]}\n\n")).await;
                            tokio::select! {
                                _ = tx.closed() => {}
                                _ = rel.recv() => {
                                    let _ = tx.send(Bytes::from_static(b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"chunk2\"}}]}\n\ndata: [DONE]\n\n")).await;
                                }
                            }
                        });
                        Ok::<_, Infallible>(Response::builder().header(CONTENT_TYPE, "text/event-stream").body(ChannelBody(rx)).unwrap())
                    }
                });
                tokio::spawn(http1::Builder::new().serve_connection(TokioIo::new(stream), svc));
            }
        });
        (port, active, release_tx)
    }

    async fn serve_mux(m: MuxRef, public: bool) -> u16 {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            while let Ok((stream, _)) = listener.accept().await {
                tokio::spawn(connection(m, stream, public));
            }
        });
        port
    }

    async fn http_send(port: u16, req: Request<Full<Bytes>>) -> Response<Incoming> {
        let stream = tokio::net::TcpStream::connect(("127.0.0.1", port)).await.unwrap();
        let (mut send, conn) = hyper::client::conn::http1::handshake(TokioIo::new(stream)).await.unwrap();
        tokio::spawn(async move { let _ = conn.await; });
        send.send_request(req).await.unwrap()
    }

    fn seed_instance(dir: &std::path::Path, instance_id: &str, model: &str, port: u16, max_conc: i64) {
        let con = db::open(dir).unwrap();
        con.execute(
            &format!(
                "INSERT INTO loaded_instances (instance_id, model_id, pid, pgid, internal_port, gpu_indices, allocated_vram_gb_per_gpu, mem_fraction_static, ctx_len, max_conc, status)
                 VALUES ('{instance_id}', '{model}', 1, 1, {port}, '[0]', 1.0, 0.9, 8192, {max_conc}, 'RUNNING')"
            ),
            [],
        )
        .unwrap();
    }

    #[tokio::test]
    async fn overload_returns_503_within_bound_and_client_disconnect_releases_capacity() {
        use std::sync::atomic::Ordering;
        let dir = tempfile_dir("stage5-overload");
        let (engine_port, active, release) = hold_engine().await;
        let (_, tok) = security::create_key(&dir, "load", None, None, None, false).unwrap();
        let inst = format!("i-ov-{}", std::process::id());
        let model = format!("org/ov-{}", std::process::id());
        seed_instance(&dir, &inst, &model, engine_port, 2);
        let m = test_mux_at(&dir);
        let _ = m.cache.exact().await;
        let mux_port = serve_mux(m, false).await;

        let make_req = || {
            Request::post("http://127.0.0.1/v1/chat/completions")
                .header(AUTHORIZATION, format!("Bearer {tok}"))
                .body(Full::new(Bytes::from(json!({"model": model, "stream": true}).to_string())))
                .unwrap()
        };

        let mut r1 = http_send(mux_port, make_req()).await;
        let mut r2 = http_send(mux_port, make_req()).await;
        assert_eq!((r1.status(), r2.status()), (StatusCode::OK, StatusCode::OK));
        let _ = r1.body_mut().frame().await;
        let _ = r2.body_mut().frame().await;
        assert_eq!(inflight::instance_count(&inst), 2);
        assert_eq!(active.load(Ordering::SeqCst), 2);

        let t0 = Instant::now();
        let r3 = http_send(mux_port, make_req()).await;
        let overload_ms = t0.elapsed().as_millis();
        assert_eq!(r3.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(r3.headers().get(RETRY_AFTER).and_then(|v| v.to_str().ok()), Some("1"));
        assert_eq!(r3.headers().get(goethe_proto::REFUSAL_HEADER).and_then(|v| v.to_str().ok()), Some("overloaded"));
        assert!(overload_ms <= 1000, "overload refusal took {overload_ms}ms (> 1000ms CI bound)");
        assert_eq!(active.load(Ordering::SeqCst), 2);

        let t_drop = Instant::now();
        drop(r1);
        let deadline = Instant::now() + Duration::from_millis(2000);
        while (inflight::instance_count(&inst) > 1 || active.load(Ordering::SeqCst) > 1) && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let release_ms = t_drop.elapsed().as_millis();
        assert_eq!(inflight::instance_count(&inst), 1, "slot released after disconnect");
        assert_eq!(active.load(Ordering::SeqCst), 1, "upstream cancelled after disconnect");
        assert!(release_ms <= 2000, "capacity release took {release_ms}ms (> 2000ms CI bound)");

        let mut r4 = http_send(mux_port, make_req()).await;
        assert_eq!(r4.status(), StatusCode::OK);
        let _ = r4.body_mut().frame().await;
        let _ = release.send(());
        let _ = r2.into_body().collect().await;
        let _ = r4.into_body().collect().await;
        let deadline = Instant::now() + Duration::from_millis(2000);
        while inflight::instance_count(&inst) > 0 && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(inflight::instance_count(&inst), 0);
    }

    #[tokio::test]
    async fn key_revocation_cuts_idle_and_streaming_requests_while_unrelated_key_continues() {
        use std::sync::atomic::Ordering;
        let dir = tempfile_dir("stage5-revoke");
        let (engine_port, active, release) = hold_engine().await;
        let (rev_id, rev_tok) = security::create_key(&dir, "rev", None, None, None, false).unwrap();
        let (_, keep_tok) = security::create_key(&dir, "keep", None, None, None, false).unwrap();
        let inst = format!("i-rev-{}", std::process::id());
        let model = format!("org/rev-{}", std::process::id());
        seed_instance(&dir, &inst, &model, engine_port, 8);
        let m = test_mux_at(&dir);
        let _ = m.cache.exact().await;
        let mux_port = serve_mux(m, false).await;

        let req_for = |tok: &str, idle: bool| {
            Request::post("http://127.0.0.1/v1/chat/completions")
                .header(AUTHORIZATION, format!("Bearer {tok}"))
                .body(Full::new(Bytes::from(json!({"model": model, "stream": true, "test_idle": idle}).to_string())))
                .unwrap()
        };

        let idle_task = tokio::spawn(http_send(mux_port, req_for(&rev_tok, true)));
        let mut rev_stream = http_send(mux_port, req_for(&rev_tok, false)).await;
        let mut keep_stream = http_send(mux_port, req_for(&keep_tok, false)).await;
        assert_eq!((rev_stream.status(), keep_stream.status()), (StatusCode::OK, StatusCode::OK));
        let _ = rev_stream.body_mut().frame().await;
        let _ = keep_stream.body_mut().frame().await;
        let wait_up = Instant::now() + Duration::from_millis(2000);
        while active.load(Ordering::SeqCst) < 3 && Instant::now() < wait_up {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(active.load(Ordering::SeqCst), 3);

        let t0 = Instant::now();
        security::revoke_key(&dir, &rev_id).unwrap();

        let idle_resp = tokio::time::timeout(Duration::from_millis(2000), idle_task).await.expect("idle request cut within 500ms").unwrap();
        assert_eq!(idle_resp.status(), StatusCode::UNAUTHORIZED);
        let rev_rest = tokio::time::timeout(Duration::from_millis(2000), rev_stream.into_body().collect()).await.expect("streaming request cut within 500ms").unwrap().to_bytes();
        let cutoff_ms = t0.elapsed().as_millis();
        assert!(rev_rest.windows(21).any(|w| w == b"authorization_revoked"), "revoked stream gets error event: {:?}", String::from_utf8_lossy(&rev_rest));
        assert!(cutoff_ms <= 2000, "revocation cutoff took {cutoff_ms}ms (> 2000ms CI bound)");

        let wait_down = Instant::now() + Duration::from_millis(2000);
        while (active.load(Ordering::SeqCst) > 1 || inflight::instance_count(&inst) > 1) && Instant::now() < wait_down {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(active.load(Ordering::SeqCst), 1, "revoked upstreams cancelled, unrelated stream still open");
        assert_eq!(inflight::instance_count(&inst), 1);

        let refused = http_send(mux_port, req_for(&rev_tok, false)).await;
        assert_eq!(refused.status(), StatusCode::UNAUTHORIZED);

        let _ = release.send(());
        let keep_rest = keep_stream.into_body().collect().await.unwrap().to_bytes();
        assert!(keep_rest.windows(6).any(|w| w == b"chunk2"), "unrelated key stream finished: {:?}", String::from_utf8_lossy(&keep_rest));
    }

    #[tokio::test]
    async fn public_share_end_cuts_idle_and_streaming_public_requests_while_unrelated_key_continues() {
        use std::sync::atomic::Ordering;
        let dir = tempfile_dir("stage5-share");
        let (engine_port, active, release) = hold_engine().await;
        let (k1_id, k1_tok) = security::create_key(&dir, "pub1", None, None, None, false).unwrap();
        let (k2_id, k2_tok) = security::create_key(&dir, "pub2", None, None, None, false).unwrap();
        let inst = format!("i-sh-{}", std::process::id());
        let model = format!("org/sh-{}", std::process::id());
        seed_instance(&dir, &inst, &model, engine_port, 8);
        let until = goethe_core::sys::unix_secs() + 600;
        let write_share = |open: bool, grants: Vec<public_share::Grant>| {
            let share = public_share::Share { open, until, port: 8444, keys: vec![], allow: vec![], grants };
            let p = goethe_core::nginx::nginx_prefix(&dir).join("public_share.json");
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(&p, serde_json::to_vec(&share).unwrap()).unwrap();
        };
        write_share(true, vec![
            public_share::Grant { key: k1_id.clone(), until, allow: vec!["127.0.0.1/32".into()] },
            public_share::Grant { key: k2_id.clone(), until, allow: vec!["127.0.0.1/32".into()] },
        ]);
        let m = test_mux_at(&dir);
        let _ = m.cache.exact().await;
        let mux_port = serve_mux(m, true).await;

        let req_for = |tok: &str, idle: bool| {
            Request::post("http://127.0.0.1/v1/chat/completions")
                .header(AUTHORIZATION, format!("Bearer {tok}"))
                .header("x-real-ip", "127.0.0.1")
                .body(Full::new(Bytes::from(json!({"model": model, "stream": true, "test_idle": idle}).to_string())))
                .unwrap()
        };

        let idle_task = tokio::spawn(http_send(mux_port, req_for(&k1_tok, true)));
        let mut s1 = http_send(mux_port, req_for(&k1_tok, false)).await;
        let mut s2 = http_send(mux_port, req_for(&k2_tok, false)).await;
        assert_eq!((s1.status(), s2.status()), (StatusCode::OK, StatusCode::OK));
        let _ = s1.body_mut().frame().await;
        let _ = s2.body_mut().frame().await;
        let wait_up = Instant::now() + Duration::from_millis(2000);
        while active.load(Ordering::SeqCst) < 3 && Instant::now() < wait_up {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(active.load(Ordering::SeqCst), 3);

        let t0 = Instant::now();
        write_share(true, vec![
            public_share::Grant { key: k2_id.clone(), until, allow: vec!["127.0.0.1/32".into()] },
        ]);

        let idle_resp = tokio::time::timeout(Duration::from_millis(2000), idle_task).await.expect("idle public request cut within 500ms").unwrap();
        assert_eq!(idle_resp.status(), StatusCode::FORBIDDEN);
        let s1_rest = tokio::time::timeout(Duration::from_millis(2000), s1.into_body().collect()).await.expect("public stream cut within 500ms").unwrap().to_bytes();
        assert!(s1_rest.windows(21).any(|w| w == b"authorization_revoked"));
        assert!(t0.elapsed().as_millis() <= 2000);

        let refused = http_send(mux_port, req_for(&k1_tok, false)).await;
        assert_eq!(refused.status(), StatusCode::FORBIDDEN);

        let wait_down = Instant::now() + Duration::from_millis(2000);
        while (active.load(Ordering::SeqCst) > 1 || inflight::instance_count(&inst) > 1) && Instant::now() < wait_down {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(active.load(Ordering::SeqCst), 1);

        let _ = release.send(());
        let s2_rest = s2.into_body().collect().await.unwrap().to_bytes();
        assert!(s2_rest.windows(6).any(|w| w == b"chunk2"), "unrelated shared key continued");
    }

    #[tokio::test]
    async fn client_fixtures_preserve_supported_fields_streaming_and_explicit_model_without_midstream_switch() {
        let openai_sse = b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"}}]}\n\ndata: {\"choices\":[],\"usage\":{\"prompt_tokens\":4,\"completion_tokens\":1}}\n\ndata: [DONE]\n\n";
        let (port, seen) = fake_engine(openai_sse, "text/event-stream").await;
        let m = test_mux("stage5-fixtures");
        let fixture = json!({
            "model": "org/explicit-model",
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 0.2,
            "top_p": 0.9,
            "max_tokens": 64,
            "stop": ["END"],
            "seed": 42,
            "reasoning_effort": "medium",
            "response_format": {"type": "json_object"},
            "tools": [{"type": "function", "function": {"name": "edit", "parameters": {"type": "object"}}}],
            "tool_choice": "auto",
            "stream": true
        });
        let raw = Bytes::from(serde_json::to_vec(&fixture).unwrap());
        let (up_body, mode) = streamed("/v1/chat/completions", true, &raw);
        assert_eq!(mode, Mode::HideUsage);
        let (ct, out) = send(m, port, &up_body, mode).await;
        assert_eq!(ct.as_deref(), Some("text/event-stream"));
        assert!(!out.windows(5).any(|w| w == b"usage"), "usage hidden when client did not request it");
        let sent: Value = serde_json::from_slice(&seen.lock().unwrap()).unwrap();
        for key in ["model", "temperature", "top_p", "max_tokens", "stop", "seed", "reasoning_effort", "response_format", "tools", "tool_choice"] {
            assert_eq!(sent[key], fixture[key], "field {key} must be preserved");
        }

        let anth_ok = json!({
            "model": "org/explicit-model",
            "max_tokens": 2048,
            "system": "be brief",
            "thinking": {"type": "enabled", "budget_tokens": 1500},
            "tools": [{"name": "read", "input_schema": {"type": "object"}}],
            "messages": [{"role": "user", "content": "hi"}],
            "stream": true
        });
        let kept = prepare_body("/v1/messages", Bytes::from(serde_json::to_vec(&anth_ok).unwrap()));
        let kept_v: Value = serde_json::from_slice(&kept).unwrap();
        assert_eq!(kept_v["thinking"]["budget_tokens"], 1500);
        assert_eq!(kept_v["model"], "org/explicit-model");
        assert_eq!(kept_v["system"], "be brief");
        assert_eq!(kept_v["tools"], anth_ok["tools"]);

        let anth_low = json!({
            "model": "org/explicit-model",
            "max_tokens": 2048,
            "thinking": {"type": "enabled", "budget_tokens": 256},
            "messages": [{"role": "user", "content": "hi"}]
        });
        let raised: Value = serde_json::from_slice(&prepare_body("/v1/messages", Bytes::from(serde_json::to_vec(&anth_low).unwrap()))).unwrap();
        assert_eq!(raised["thinking"]["budget_tokens"], 1024);
        assert_eq!(raised["model"], "org/explicit-model");
    }

    fn tempfile_dir(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("goethe-mux-{name}-{}-{}", std::process::id(), SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[tokio::test]
    async fn local_trace_recording_honors_off_all_selected_key_and_off_again() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            let sse = b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hi\"}}]}

data: {\"choices\":[],\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":2}}

data: [DONE]

";
            while let Ok((stream, _)) = listener.accept().await {
                tokio::spawn(async move {
                    let svc = service_fn(move |_req: Request<Incoming>| async move {
                        Ok::<_, std::convert::Infallible>(
                            Response::builder()
                                .header(CONTENT_TYPE, "text/event-stream")
                                .body(Full::new(Bytes::from_static(sse)))
                                .unwrap(),
                        )
                    });
                    let _ = http1::Builder::new().serve_connection(TokioIo::new(stream), svc).await;
                });
            }
        });

        for label in ["fresh", "upgraded"] {
            let dir = tempfile_dir(&format!("trace-scope-{label}"));
            let con = db::open(&dir).unwrap();
            con.execute_batch(&format!(
                "INSERT INTO loaded_instances (instance_id, model_id, pid, pgid, internal_port, gpu_indices, allocated_vram_gb_per_gpu, mem_fraction_static, ctx_len, max_conc, status)
                 VALUES ('i-1', 'org/routed', 1, 1, {port}, '0', 1, 0.8, 4096, 8, 'RUNNING');"
            ))
            .unwrap();
            let key_a = security::create_key(&dir, "selected-key", None, None, None, false).unwrap();
            let key_b = security::create_key(&dir, "other-key", None, None, None, false).unwrap();
            if label == "upgraded" {
                con.execute("DELETE FROM goethe_settings WHERE key = 'trace'", []).unwrap();
            }
            let m = test_mux_at(&dir);
            let trace_dir = dir.join("trace-out");
            let count_sessions = || -> usize {
                let mut n = 0;
                let mut stack = vec![trace_dir.clone()];
                while let Some(d) = stack.pop() {
                    let Ok(entries) = std::fs::read_dir(&d) else { continue };
                    for e in entries.flatten() {
                        let p = e.path();
                        if p.is_dir() {
                            stack.push(p);
                        } else if p.file_name().is_some_and(|f| f.to_string_lossy().ends_with(".jsonl.gz")) {
                            n += 1;
                        }
                    }
                }
                n
            };
            let send_prompt = |key: &str, prompt: &str| {
                let req = Request::post("http://node/v1/chat/completions")
                    .header(AUTHORIZATION, format!("Bearer {key}"))
                    .body(Full::new(Bytes::from(format!(
                        r#"{{"model":"org/routed","stream":true,"messages":[{{"role":"user","content":"{prompt}"}}]}}"#
                    ))))
                    .unwrap();
                async move {
                    let resp = direct(m, req).await;
                    assert_eq!(resp.status(), StatusCode::OK);
                    let _ = resp.into_body().collect().await.unwrap();
                }
            };

            send_prompt(&key_a.1, "p-off-1").await;
            trace::flush(Duration::from_secs(2));
            assert_eq!(count_sessions(), 0, "{label}: off records nothing");

            trace::set(&dir, Some(true), &[], true, Some(trace_dir.to_str().unwrap()), None).unwrap();
            send_prompt(&key_a.1, "p-all-a").await;
            send_prompt(&key_b.1, "p-all-b").await;
            trace::flush(Duration::from_secs(2));
            let after_all = count_sessions();
            assert!(after_all >= 2, "{label}: all keys recorded both sessions, got {after_all}");

            trace::set(&dir, Some(false), &[], false, None, None).unwrap();
            trace::set(&dir, Some(false), std::slice::from_ref(&key_b.0), false, None, None).unwrap();
            trace::set(&dir, Some(true), std::slice::from_ref(&key_a.0), false, None, None).unwrap();
            send_prompt(&key_b.1, "p-excluded-b").await;
            trace::flush(Duration::from_secs(2));
            assert_eq!(count_sessions(), after_all, "{label}: excluded key produces no new session");

            send_prompt(&key_a.1, "p-selected-a").await;
            trace::flush(Duration::from_secs(2));
            let after_selected = count_sessions();
            assert!(after_selected > after_all, "{label}: selected key recorded");

            trace::set(&dir, Some(false), &[], false, None, None).unwrap();
            send_prompt(&key_a.1, "p-off-again-a").await;
            send_prompt(&key_b.1, "p-off-again-b").await;
            trace::flush(Duration::from_secs(2));
            assert_eq!(count_sessions(), after_selected, "{label}: disabling prevents new writes");
        }
    }
}
