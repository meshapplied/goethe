# Security and data handling

Goethe serves models on the node. Choose the API endpoint based on which systems may process your request. Direct inference, managed routing, reporting, updates, sharing, optional traces, and third-party harnesses each have separate data paths.

## Inference transport

| API path | Deployment status | Where traffic is decrypted and processed |
| --- | --- | --- |
| Default local API (`http://127.0.0.1:8443/v1`) | Default on every node | Loopback HTTP. The client and node gateway handle the request on the same host. |
| Direct node HTTPS | Supported on any node (`goethe api expose`, `goethe api share`) | TLS ends at the node gateway for network addresses, including the node's time-limited public share. Verify the node's certificate with the client. |
| Layer 4 passthrough | Optional separate SNI edge; not deployed on hosted `*.api.goethe.sh` | The optional SNI edge relays encrypted traffic by hostname. TLS ends on the node. Confirm that the deployment actually provides it before relying on this path. |
| Hosted Layer 7 workspace router | Optional hosted service (`<slug>.api.goethe.sh` or verified custom domain) | Client TLS ends at `goethe-server`. It processes the request body and forwards the client's API key and request to a node over the node's outbound TLS connection. The node checks the key and serves the request. The router processes prompts, replies, and credentials in memory in transit, never records inference content, and has no setting to enable content recording. Its request records contain metadata only. |

Application-layer sealing is separate from inference transport. When a node is linked to a workspace with workspace encryption configured, selected private console fields (such as hostname, network addresses, gateway URLs, GPU identifiers, and key labels) and confidential arguments and results on supported remote command paths are sealed to the workspace key. Readable health, usage aggregates, allowlisted error codes, and hosted Layer 7 inference traffic are not covered by workspace encryption. See [command verification](../goethe/crates/proto/src/command.rs) and [heartbeat fields](../goethe/crates/core/src/snapshot.rs).

The default on-node path remains available without the console or the hosted router. Attached engines are additional destinations: an owner who attaches a private-network engine sends inference requests to that engine. See the [API and attach commands](cli.md).

## Deployment models

- **Hosted service (standard users).** MeshApplied operates the console and hosted Layer 7 router (`*.api.goethe.sh`). Direct node requests bypass the hosted router. Hosted Layer 7 terminates TLS and processes prompts, replies, and credentials in memory, stores request metadata only, never records inference content, and provides no setting to enable content recording. Local traces and in-session learning are off by default on every node and are stored only on that node if the node owner enables them.
- **Self-hosted enterprise deployment.** The customer operates the nodes, `goethe-server`, console, and storage on its own premises or cloud account. When inference stays on customer infrastructure, MeshApplied has no access to prompts or replies; the customer's own Layer 7 router processes them in transit. Optional server-side recording on self-hosted `goethe-server` (off by default, administrator-only, for customer post-training in customer-controlled storage) is planned and remains disabled on hosted deployments.

## Release and dev differences

Goethe `0.4.3` is the latest published release. Several security features exist on `dev` and are not yet in `0.4.3`:

- **Error reporting payload:** `0.4.3` uploads scrubbed free-text error detail alongside each error code. `dev` restricts uploads to error codes plus allowlisted metadata only, keeping free-text diagnostics in local `GOETHE_HOME/errors.log`.
- **Read-only security diagnostics:** `goethe doctor --security` (and `--json`), including local tracing scope and learning status, is on `dev` and not in `0.4.3`.

## Data flows and retention

| Path | Handling and retention in the current implementation | Evidence |
| --- | --- | --- |
| Direct inference | Default request handling keeps usage metadata, counts, and timings on the node without storing prompt or reply text. Local usage buckets are pruned at 48 hours for minutes and 90 days for hours. | [usage_log.rs](../goethe/crates/core/src/usage_log.rs) |
| Managed routing | The hosted Layer 7 router forwards requests and keys in transit to the node. Its routed request table retains time, routing and response metadata, token counts, and timings for 30 days. It excludes prompts, replies, and key secrets. | [console security guide](https://goethe.sh/docs/platform/security) |
| Reporting (linked heartbeat) | A linked node sends node health, installed and loaded models, key inventory without secrets, usage aggregates, feature counts, and error codes with allowlisted metadata when reporting is enabled. The cleanup migration applies a 92-day cutoff to node error and usage rows on ingest and prunes old rows on subsequent heartbeats. Daily model token totals have no time-based prune. Feature and console page-view counters have a 400-day cutoff. Legacy per-minute GPU and host history tables no longer receive writes or pruning. | [snapshot.rs](../goethe/crates/core/src/snapshot.rs) |
| Reporting (installer and unlinked errors) | The public `/api/errors` endpoint receives OS, architecture, and error rows with timestamp, code, version, component, and allowlisted metadata. The installer sends an empty detail field. It stores daily counts grouped by those fields and prunes days older than 92 days. No node or account identifier is included. Local `GOETHE_HOME/errors.log` is capped at 64 KB. Local CLI and daemon details are limited to 500 characters. | [install.sh](../goethe/cdn/install.sh), [errcode.rs](../goethe/crates/core/src/errcode.rs), [scrub.rs](../goethe/crates/core/src/scrub.rs) |
| Updates and downloads | `goethed` reads the published `VERSION` from `pkg.goethe.sh` at most once a day for update checks. Signed releases and kernel packs download from `pkg.goethe.sh` and `goethe.sh/packs/v2`. Linked pack downloads record node attribution and are pruned after 90 days. Model downloads go to Hugging Face (or `HF_ENDPOINT`). | [update.rs](../goethe/crates/core/src/update.rs), [packs.rs](../goethe/crates/core/src/packs.rs) |
| Sharing | `goethe api share` opens direct node HTTPS for explicit CIDRs and a time limit (non-admin keys only). Opening a public share queries `/api/ip` (or `GOETHE_PUBLIC_IP_URL`) to learn the node's public address. | [public_share.rs](../goethe/crates/core/src/public_share.rs), [cli.md](cli.md#goethe-api) |
| Optional traces | Off by default. When enabled for selected keys, traces store full prompts and replies locally on the node (folder `0700`, files `0600`) until removed. Default size cap is 20 GB (`--max-gb`); recording pauses below 10 GB free disk. Headers and raw client keys are never written. | [trace.rs](../goethe/crates/core/src/trace.rs), [traces.md](traces.md) |
| Third-party harness traffic | Coding agents and clients (such as OpenCode, Pi, Grok Build, Hermes, Claude Code, Codex, or SDK apps) manage their own outbound traffic, prompts, and telemetry outside Goethe. `goethe connect` issues one scoped, revocable, non-admin key per persistent harness with owner-only (`0600`) credential storage; `goethe launch` uses an ephemeral 24-hour key for session-only agents. | [harness.rs](../goethe/crates/core/src/harness.rs), [launch.rs](../goethe/crates/core/src/launch.rs), [cli.md](cli.md) |

Hosted retention values above are the cutoffs defined by the platform migrations. The linked-node purge depends on a later heartbeat, and historical rows whose tables are no longer maintained have no corresponding schedule.

Set `GOETHE_NO_ERROR_REPORTS=1` (in the process environment or `GOETHE_HOME/goethe.env`; either opt-out wins) to disable error uploads across the installer, unlinked CLI/daemon, and linked node heartbeats. Public reports include OS and architecture. The error records carry `t`, `code`, `v`, `component`, and an allowlisted `detail` (CLI subcommand name for `CMD_FAILED`, fixed restart note for `CRASH_RESTART`, key-version refusal prefix for `PRIVATE_KEY_UNTRUSTED`, empty otherwise); free-text diagnostics stay in local `GOETHE_HOME/errors.log` only. Use `goethe logout` to stop console heartbeats entirely. See [install.sh](../goethe/cdn/install.sh), [errcode.rs](../goethe/crates/core/src/errcode.rs), and [snapshot.rs](../goethe/crates/core/src/snapshot.rs).

## Custom model code (`auto_map`)

A model's `config.json` can map loading classes to Python shipped with the repository. For example, `AutoConfig` can refer to a custom configuration class. Enabling `--trust-remote-code` allows SGLang to execute repository code. Review it before opting in. The Hub preflight checks mappings for serving classes and ignores mappings for unrelated tasks. Catalog entries can explicitly declare the flag. See [install/mod.rs](../goethe/crates/core/src/install/mod.rs) and [registry.rs](../goethe/crates/core/src/registry.rs).

## Team setup and offboarding

1. Keep the node loopback-only unless remote clients need access. For network access, verify the certificate and limit source addresses. For a temporary public share, choose a non-admin key, an explicit model scope, source addresses, and an expiry. Ending a share or revoking a key refuses subsequent requests immediately and cuts active open streams (both idle requests waiting for upstream output and actively streaming responses) within 500 ms of the change reaching the enforcing gateway, cancelling upstream work and releasing capacity. Overload refusals return HTTP 503 with `Retry-After: 1` within 200 ms, and capacity after client disconnect is released within 500 ms. On managed paths, workspace key revocation propagates to the node on the next heartbeat reply before the 500 ms local cutoff. [API key and share commands](cli.md#goethe-api).
2. Give each person or service its own non-admin key with the required model scope and expiry. Create a node key with `goethe api keys create <name> --models <model> --expires 30d` or create a workspace key in the console for the required cluster and models. Keep the secret in the client credential store. The node stores a hash and checks each request. [Key handling](../goethe/crates/core/src/security.rs).
3. Link a node with `goethe login` only when the team needs console features. Configure workspace encryption and grant access after checking the member's key fingerprint. Workspace encryption seals selected private fields and names, including node addresses and key labels. It does not cover readable health, usage, or allowlisted error codes, or the hosted inference traffic. Confidential arguments and results use sealed command envelopes on the supported command paths. [Workspace encryption](https://goethe.sh/docs/platform/security) and [command verification](../goethe/crates/proto/src/command.rs).
4. Review pinned remote keys with `goethe remote trust`. Linked nodes accept signed typed actions by default, subject to the node's trust and policies. Supported typed actions: `status.read`, `models.catalog`, `doctor.read`, `logs.read`, `model.install`, `model.install.cancel`, `model.remove`, `model.load`, `model.unload`, `gpu.allow`, `gpu.deny`, `api.key.create`, `api.key.rotate`, `api.key.revoke`, `api.expose`, `api.allow`, `api.share`, `api.share.stop`, `goethe.update`, `goethe.update.rollback`, `trust.add`, `trust.remove`. Use `goethe remote off` to refuse console commands on the node. [Typed action catalog](../goethe/crates/core/src/client/exec.rs) and [remote controls](cli.md#goethe-remote).
5. When someone leaves, remove their workspace access, revoke keys they used, remove obsolete pinned remote keys, and rotate the workspace encryption key when prompted. Rotation protects data sealed after rotation. When retiring a node, unlink it locally and remove its console record if its retained analytics should also be deleted. [Console workspace management](https://goethe.sh/docs/platform/workspaces) and [node unlinking](cli.md#goethe-logout).

## Verify a release or kernel pack

### Release package

Use the official package's `SHA256SUMS` and `SHA256SUMS.sig` and a trusted copy of Goethe's public release keys. Obtain the public keys through the trusted project checkout or an already authenticated release, separate from the files being checked. The installer uses the same embedded trust roots. Extract the downloaded archive and set `package_dir` to its `cdn` directory. From the Goethe repository, verify the signature before checking the package files.

```bash
bash goethe/packaging/verify_release_sig.sh goethe/packaging/release_pub.pem \
  "$package_dir/SHA256SUMS.sig" "$package_dir/SHA256SUMS" &&
  (cd "$package_dir" && sha256sum --check SHA256SUMS)
```

[Installer signature verification](../goethe/cdn/install.sh) and [standalone release verifier](../goethe/packaging/verify_release_sig.sh).


### Kernel pack

Use a Goethe Engine version trusted to verify the pack. Download the [index](https://goethe.sh/packs/v2/index.json) and [detached signature](https://goethe.sh/packs/v2/index.sig). Verify the index, passing the newest previously trusted serial if one is known. A fresh verifier uses a serial floor of zero.

```bash
goethe-engine index verify --index index.json --sig index.sig --last-serial "${last_serial:-0}"
```

Choose a file and architecture from the verified index. Download the pack from `https://goethe.sh/packs/v2/pack/<file>`. Save that index entry's `sig` object as `<file>.sig`, then check the signed manifest and blob hashes. If the pack uses an external blob store, supply its local blobs with `--store`. Require the returned `manifest_sha256` to match the verified index entry. [Engine index and pack verifiers](https://github.com/meshapplied/goethe-engine#pack-verify) and [Goethe pack verification](../goethe/crates/core/src/packs.rs).

```bash
goethe-engine pack verify "$pack_file" --sig "$pack_file.sig" --arch "$pack_arch"
```
