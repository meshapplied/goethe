# Security and data handling

Goethe serves models on the node. Choose the API endpoint based on which systems may process your request. The console, hosted router, model sources, and third-party harnesses each have separate data paths.

## Inference transport

| API path | Where traffic is decrypted and processed |
| --- | --- |
| Default local API | Loopback HTTP. The client and node gateway handle the request on the same host. |
| Direct node HTTPS | TLS ends at the node gateway for network addresses, including the node's time-limited public share. Verify the node's certificate with the client. |
| Layer 4 passthrough | The optional SNI edge relays encrypted traffic. TLS ends on the node. This is separate code from the hosted workspace router. Check that the deployment actually provides it before relying on this path. |
| Hosted Layer 7 workspace router | Client TLS ends at `goethe-server`. It processes the request body and forwards the client's API key and request to a node over the node's outbound TLS connection. The node checks the key and serves the request. The router can read prompts, replies, and credentials in transit. Its request records contain metadata only. |

The default on-node path remains available without the console or the hosted router. Attached engines are additional destinations. An owner who attaches a private-network engine sends inference requests to that engine. Enable tracing only for the keys whose conversations may be stored locally. Harnesses started independently manage their own outbound traffic and telemetry. See the [API and attach commands](cli.md) and [trace scope and storage](traces.md).

## Reporting and retention

| Data | Handling in the current implementation |
| --- | --- |
| Node inference and usage | Default request handling keeps usage metadata, counts, and timings without storing prompt or reply text. Local usage buckets are pruned at 48 hours for minutes and 90 days for hours. Opt-in traces store conversation content on the node until it is removed. |
| Linked node heartbeat | The console receives node health, installed and loaded models, key inventory without secrets, usage aggregates, and scrubbed error rows. The cleanup migration applies a 92-day cutoff to node error and usage rows on ingest and prunes old rows on subsequent heartbeats. Daily model token totals have no time-based prune. Feature and console page-view counters have a 400-day cutoff. The cleanup migration stopped writes and pruning for the legacy per-minute GPU and host history tables. |
| Installer and unlinked error uploads | The public error endpoint receives OS, architecture, and error rows with timestamp, code, version, component, and scrubbed detail. It stores daily counts grouped by those error fields and prunes days older than 92 days. No node or account identifier is included in the reporting payload. |
| Hosted inference | The routed request table retains time, routing and response metadata, token counts, and timings for 30 days. It excludes prompts, replies, and key secrets. |
| Package, pack, and model downloads | The respective download host handles the requests. For linked pack downloads the platform records node attribution and prunes those download rows after 90 days. Model downloads go to the configured model source. |

These hosted retention values are the cutoffs defined by the platform migrations. The linked-node purge depends on a later heartbeat, and historical rows whose tables are no longer maintained have no corresponding schedule. See the [node usage rules](../goethe/crates/core/src/usage_log.rs), [heartbeat fields](../goethe/crates/core/src/snapshot.rs), and [console security guide](https://goethe.sh/docs/platform/security).

Set `GOETHE_NO_ERROR_REPORTS=1` for the installer and the unlinked process to disable their uploads. Local errors stay in `GOETHE_HOME/errors.log`. The current linked heartbeat still includes pending error rows. Use `goethe logout` to stop console heartbeats, and keep the opt-out set to stop the unlinked sender. See the [installer sender](../goethe/cdn/install.sh), [unlinked sender](../goethe/crates/core/src/errcode.rs), and [linked snapshot](../goethe/crates/core/src/snapshot.rs).

## Team setup and offboarding

1. Keep the node loopback-only unless remote clients need access. For network access, verify the certificate and limit source addresses. For a temporary public share, choose a non-admin key, an explicit model scope, source addresses, and an expiry. Ending a share or revoking a key applies to subsequent requests. Allow open streams to finish or close their connections when access needs to end immediately. [API key and share commands](cli.md#goethe-api).
2. Give each person or service its own non-admin key with the required model scope and expiry. Create a node key with `goethe api keys create <name> --models <model> --expires 30d` or create a workspace key in the console for the required cluster and models. Keep the secret in the client credential store. The node stores a hash and checks each request. [Key handling](../goethe/crates/core/src/security.rs).
3. Link a node with `goethe login` only when the team needs console features. Configure workspace encryption and grant access after checking the member's key fingerprint. Workspace encryption seals selected private fields and names, including node addresses and key labels. It does not cover readable health, usage, or scrubbed diagnostics, or the hosted inference traffic. Confidential arguments and results use sealed command envelopes on the supported command paths. [Workspace encryption](https://goethe.sh/docs/platform/security) and [command verification](../goethe/crates/proto/src/command.rs).
4. Review pinned remote keys with `goethe remote trust`. Linked nodes accept signed typed actions by default, subject to the node's trust and policies. The action catalog includes status, model, diagnostic and log reads, model and GPU operations, key, API exposure and share operations, updates, rollback, and trust changes. Use `goethe remote off` to refuse console commands on the node. [Typed action catalog](../goethe/crates/core/src/client/exec.rs) and [remote controls](cli.md#goethe-remote).
5. When someone leaves, remove their workspace access, revoke keys they used, remove obsolete pinned remote keys, and rotate the workspace encryption key when prompted. Rotation protects data sealed after rotation. When retiring a node, unlink it locally and remove its console record if its retained analytics should also be deleted. [Console workspace management](https://goethe.sh/docs/platform/workspaces) and [node unlinking](cli.md#goethe-logout).

## Verify a release, image, or kernel pack

### Release package

Use the official package's `SHA256SUMS` and `SHA256SUMS.sig` and a trusted copy of Goethe's public release keys. Obtain the public keys through the trusted project checkout or an already authenticated release, separate from the files being checked. The installer uses the same embedded trust roots. Extract the downloaded archive and set `package_dir` to its `cdn` directory. From the Goethe repository, verify the signature before checking the package files.

```bash
bash goethe/packaging/verify_release_sig.sh goethe/packaging/release_pub.pem \
  "$package_dir/SHA256SUMS.sig" "$package_dir/SHA256SUMS" &&
  (cd "$package_dir" && sha256sum --check SHA256SUMS)
```

[Installer signature verification](../goethe/cdn/install.sh) and [standalone release verifier](../goethe/packaging/verify_release_sig.sh).

### Container image

Where an image is published, use its immutable GHCR digest. Verify its Cosign signature against the Goethe publication workflow and the GitHub Actions OIDC issuer. Replace `<digest>` with the published digest, including its `sha256:` prefix, and use that same digest when pulling the image. An unavailable image or a failed verification does not establish a trusted image. [Image publication workflow](../.github/workflows/image.yml).

```bash
cosign verify 'ghcr.io/meshapplied/goethe@<digest>' \
  --certificate-identity-regexp '^https://github.com/meshapplied/goethe/\.github/workflows/image\.yml@refs/(heads/main|tags/v[0-9][^/]*)$' \
  --certificate-oidc-issuer https://token.actions.githubusercontent.com
```

### Kernel pack

Use a Goethe Engine version trusted to verify the pack. Download the [index](https://goethe.sh/packs/v2/index.json) and [detached signature](https://goethe.sh/packs/v2/index.sig). Verify the index, passing the newest previously trusted serial if one is known. A fresh verifier uses a serial floor of zero.

```bash
goethe-engine index verify --index index.json --sig index.sig --last-serial "${last_serial:-0}"
```

Choose a file and architecture from the verified index. Download the pack from `https://goethe.sh/packs/v2/pack/<file>`. Save that index entry's `sig` object as `<file>.sig`, then check the signed manifest and blob hashes. If the pack uses an external blob store, supply its local blobs with `--store`. Require the returned `manifest_sha256` to match the verified index entry. [Engine index and pack verifiers](https://github.com/meshapplied/goethe-engine#pack-verify) and [Goethe pack verification](../goethe/crates/core/src/packs.rs).

```bash
goethe-engine pack verify "$pack_file" --sig "$pack_file.sig" --arch "$pack_arch"
```
