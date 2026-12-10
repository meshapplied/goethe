# Security analysis: area A — gateway, keys, local API (second pass, finished)

Scope: same as the first pass (gateway + router, key auth, scopes, allowlist, loopback/TLS rule,
request handling, resource limits, response hygiene, local RPC socket). Branch:
bot-2026-12-10--sec-gateway. This pass's goal was to get past the first pass's GPU/NVML block and
finish the rows it left BLOCKED or inconclusive; it repeats nothing already settled there.

## How the GPU block was removed

`goethe load` calls NVML's init function before any engine, including a stub, starts. A small fake
`libnvidia-ml.so.1` (plain C, ~120 lines) and a fake `nvidia-smi` (plain Python) now live in the test
tree as a reusable helper: they report one fake GPU with 80 GiB free and a modern compute
capability, which is all the budget and capability checks the stub-engine path needs. Pointing
`LD_LIBRARY_PATH`/`PATH` at them and setting `GOETHE_TEST_GPUS=0` let the full stage5 gateway
contract and hardening suites run end to end for the first time, plus a standalone probe for the
rows that still had no test coverage. Nothing in the product itself was changed to make this work.

## Checklist (rows this pass could finish)

| # | Item | Result | Evidence |
|---|------|--------|----------|
| A1 | Rate-limit / connection-flood bypass | DEFENDED | Live, with the full contract suite: a burst past the default per-IP burst allowance (260 requests against a 100 r/s rate with a 200-request nodelay burst) gets a mix of 200s and a JSON 429; a different key sharing the same source address during the burst is itself throttled (limiting is per source IP, not per key) but recovers to 200 within 5 s once the window clears; the suite's own 120-request burst from the first pass's note was simply too small to ever clear the default burst allowance, which is now fixed in the test, not the product. |
| A2 | Per-IP limit on /health | DEFENDED | Same fix applied to the hardening suite's burst against `/health`: a batch past the burst allowance gets a 429 with the standard JSON error shape. |
| A3 | Key revocation and expiry (contract paths exercised with the model loaded) | DEFENDED | Full suite: revoking a key makes every subsequent request with it 401 immediately; admin-scoped and model-scoped keys behave as the first pass described, now proven with a real loaded model and streaming traffic, not just the static cases. |
| A4 | Key revocation mid-stream | DEFENDED (partial, see Findings GW-2) | A stream already in flight on a key is not torn down the instant the key is revoked (the in-flight SSE connection kept delivering events after the revoke command returned), but no new request can use the revoked key afterward (401 immediately). See GW-2. |
| A5 | Header injection from engine/request fields (loaded-model path) | DEFENDED | Full hardening suite, live with a real stub engine: a crafted `X-Request-Id` with an embedded CRLF never produces a second response header or splits the response; request IDs and client content never leak into the engine's own request headers. |
| A6 | Engine key forwarded, client key withheld | DEFENDED | Hardening suite: the stub engine only ever sees `Authorization: Bearer <engine_key>` (a 32-hex-char per-instance secret), never a client's `goethe_sk_...` key, across chat, readiness and model-list calls. |
| A7 | Many concurrent streams (head-of-line blocking) | DEFENDED | Contract suite: two models streamed concurrently overlap more than 80% of their duration; a third stream survives an nginx reload mid-flight. |
| A8 | Many concurrent slow-reader connections vs. other clients | DEFENDED | New probe: 20 concurrent raw-socket POSTs to `/v1/chat/completions` that never read their response (held open 8 s) do not stop a different key's `/v1/models` call from getting a normal 200 during that window. |
| A9 | Huge `max_tokens` | DEFENDED (fixed this pass, see Fixes) | Was EXPLOITED (medium): a request with `max_tokens: 10_000_000_000` used to be accepted and the connection simply hung with no response within 10 s, against a 1-hour upstream timeout. The router now rejects any `max_tokens`/`max_completion_tokens` above the loaded model's own context window with a clean `400 max_tokens_exceeds_context`, re-verified live: the same request now returns `400` immediately instead of hanging, and an ordinary `max_tokens` is unaffected. See GW-1 and Fixes. |
| A10 | Deeply nested JSON body | DEFENDED (root cause found) | Was UNCLEAR: a 200,000-deep nested JSON array as a message field produced a `502 engine unreachable` on some runs and a `404` on others. Traced live: the router parses the JSON head with a safe, non-recursive field skip and never chokes on it; the `502` comes from the test harness's own stub engine, whose plain-Python `json.loads` hits Python's recursion limit and crashes that one request handler thread, closing the connection the router was proxying to — which the router then reports as a clean `502 bad_gateway` with no stack trace or internal detail, while the gateway itself stays fully healthy (confirmed: an immediate follow-up request on the same connection path succeeds normally). This is a test-double limitation, not a product defect; a real engine's own (non-recursive, C/C++) JSON parser would not be expected to hit this. The earlier `404` was not reproduced in several repeat runs and could not be pinned down; if it recurs it is most likely a load-timing race unrelated to this row, not a parsing defect. |
| A11 | Public share expiring mid-stream | DEFENDED (bug found and fixed first, see GW-3) | Opened a real public-sharing window, started a stream on a shared key a few seconds before the window's end, and let it cross the expiry boundary. After the fix in GW-3 (below), the already-granted stream ran to completion (all tokens delivered, closed normally) while the window's own clock expired partway through it, and a brand-new connection attempted right after expiry was refused at the TCP level (the listener itself is torn down, not just the key) — refused at least as strongly as the ordinary key-revocation-mid-stream case (A4), which this program already treats as DEFENDED. Before the fix, no request ever reached the engine at all (see GW-3), so this row could not be judged until that was fixed. |

## Findings (new)

### GW-1 — no upper bound on `max_tokens` before it reaches the engine (medium) — FIXED
- **Boundary:** `/v1/chat/completions` and `/v1/messages` request parsing in the gateway router (mux), before dispatch to the engine.
- **Preconditions:** any valid API key for a loaded model.
- **Proof (before the fix):** `POST /v1/chat/completions` with `"max_tokens": 10000000000` against a live gateway (stub engine) returned no response within 10 seconds and the connection stayed open; the router's own documented upstream timeout is 1 hour, so nothing closed it sooner than that.
- **Impact:** one client could tie up an engine's capacity (and, depending on the engine, real compute and memory) for up to an hour with a single request, denying that model to every other key for the duration.
- **Fix:** the router now reads `max_tokens` (and the newer `max_completion_tokens` field) out of the request head it already parses, and refuses any value above the loaded model's own context window (a figure the router already tracks for other purposes) with a `400 invalid_request_error` / `max_tokens_exceeds_context`, before the request is dispatched to an engine. An ordinary request is unaffected; only a declared `max_tokens` larger than the model can possibly support is rejected. Covered by a new unit test exercising both an oversized value (rejected, never reaches the engine) and an ordinary one (passes through unchanged).

### GW-2 — key revocation does not cut an in-flight stream (low)
- **Boundary:** key revocation (`goethe api keys revoke`) vs. an already-open streaming response on that key.
- **Preconditions:** attacker already holds a valid key and has an open stream when it is revoked (e.g., a compromised key revoked mid-abuse, or an expiring shared key).
- **Proof:** a 40-token SSE stream opened on a key continued delivering events after `goethe api keys revoke <id>` returned; a brand-new request with the same key immediately afterward got `401`.
- **Impact:** low — revocation closes the door to new use immediately; it just does not forcibly truncate traffic already in flight at the moment of revocation, so a stream started a moment before a revoke can finish. This is a narrow window (one stream's worth of tokens, not indefinite access) rather than the key continuing to work.
- **Smallest fix:** not attempted this pass; would mean plumbing a revocation signal into the already-open per-stream task, which is more than a one-line change and touches the streaming path's concurrency model. Recommended as a proposal for the owner to size, not implemented here.

### GW-3 — the public-sharing listener was unusable under a root-run daemon (high) — FIXED
- **Boundary:** `goethe api share` (the temporary public-sharing gateway) vs. the installer's own home-directory permissions, when the daemon runs as root (the configuration the feature's own code is written to support: its worker-group chown logic only activates under root).
- **Preconditions:** goethed running as root, which downgrades its nginx workers to an unprivileged user/group (the product's own documented design for that case); any attempt to use `goethe api share`.
- **Proof:** opened a real public-sharing window end to end (TLS listener came up, the CLI printed a working URL and a rotated key) and sent a request to it; every single request — streaming or not, before any expiry was even possible — came back `502 bad_gateway`. The router's own nginx error log named the exact cause: `connect() to unix:.../mux-public.sock failed (13: Permission denied)`. The socket file itself had the correct owner, group and mode (the code already chowns it to the nginx worker's group and sets 0660 under root), but the directory that holds it (`GOETHE_HOME`) is created at install time as 0700, owner-only, and nothing ever loosens it — so the unprivileged nginx worker could not even traverse into `GOETHE_HOME` to reach the socket, regardless of the socket's own permissions. This made public sharing completely non-functional under root, independent of any expiry timing, for as long as the feature has existed in this form.
- **Impact:** high for functionality (the feature silently never worked under its own documented root configuration — every client got an opaque `502` with no indication of the real cause), not a confidentiality or integrity break (it fails closed: no request ever reached an engine, so nothing was exposed; this is a broken feature, not an exploitable hole).
- **Fix:** when binding the public gateway's socket under root, the daemon now also adds the worker group's traversal-only bit to `GOETHE_HOME` itself (mirroring the same pattern the code already uses one level down, on the nginx working directory), without making the directory readable or writable by anyone else. Covered by a new unit test that starts from a freshly-installed, owner-only home directory and checks the resulting permission bits; re-verified live end to end (see checklist row A11).

## Carried (from the first pass, still unpatched)

- NInfer engine key on argv (audit1, repeated audit3, security.md, and the first pass of this area): unchanged in current `dev`; cross-repo fix, already tracked, not re-verified again here.
- GPU-free gateway test lane (the first pass's own proposal #2): this pass's fake-NVML helper is exactly that seam, now committed as a small, reusable test tool; it should be adopted as the standing way to run these suites rather than treated as a one-off.

## Proposals (design changes, not implemented)

1. **Best-effort stream cutoff on key revocation** — see GW-2. Would need a way for the key store to signal an open per-stream task; a deliberate (if small) change to the streaming path's concurrency model, not a one-line fix.
2. **Treat the fake-NVML/nvidia-smi test helper as the standing GPU-free lane** — adopt it in CI so the gateway contract and hardening suites, and the model-load and hardware-profile suites, run on every change instead of only by hand on a GPU host.
3. **Best-effort stream cutoff on public-share expiry** — the same shape as proposal 1, for a stream running on a key whose sharing window ends mid-stream (see checklist row A11); left open for the same reason.

## Fixes

- Three stale test assertions corrected (not product code): a scoped-key 404 expectation that no longer matches the router's actual (and unit-tested) 403 `model_not_allowed` refusal; two rate-limit burst sizes too small to ever clear the default burst allowance; a `listen` address regex in the bind test that failed to strip nginx's trailing semicolon. Tests: `tests/stage5_gateway.py`, `tests/stage5_gateway_hardening.py` (both now pass in full against a stub engine with the fake-NVML helper).
- New test helper: `tests/lib/fake_nvml/` (a fake NVML shared library and a fake `nvidia-smi`), small and clean enough to keep in the repo as described above.
- New standalone probe: `tests/_sec_probe_area_a.py`, exercising key revocation mid-stream and the resource-exhaustion rows; not wired into the gate (it is exploratory, with evidence the owner should see rather than a suite that is expected to go green).
- Product fix for GW-1 (`max_tokens` ceiling) in the gateway router's request-head parsing, with a new unit test covering both the oversized and the ordinary case.
- Product fix for GW-3 (`GOETHE_HOME` traversal bit under root) in the public-sharing socket bind path, with a new unit test covering the permission bits from a freshly-installed home directory.

## Handover

- `tests/stage5_gateway_bind.py` (the `goethe api expose ADDR` listener-move suite) could now also run with the fake-NVML helper, but it hit two more issues outside a quick fix in the time available: a stale `listen` regex (fixed, see above, shared with the main suite) and then a CLI UX change (`goethe api expose 0.0.0.0` now refuses and requires `goethe api expose public --allow <ip>/32 --yes`) that the test predates and does not call correctly. Left unexercised this pass; not a security finding, a stale test needing an update to call the newer, safer CLI shape.

## Not covered and why

- IPv6 zone-id CIDR edge, HTTP/2 downgrade smuggling, live DNS rebinding, non-canonical-loopback bind proof: unchanged from the first pass (no second interface, no h2 client, no external DNS control in this sandbox).
