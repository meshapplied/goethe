# Goethe: building, testing and the registry

This README is for working on Goethe itself: the Rust workspace (`goethe` CLI, `goethed` daemon, `goethe-core`, `goethe-proto`), the release build, the tests and the model registry. To install and use Goethe, see the [user guide](../docs/user-guide.md) and the [command reference](../docs/cli.md); the rules for a change are in [AGENTS.md](../AGENTS.md).

    cargo build --locked                       # goethe and goethed in target/debug
    cargo test --workspace --locked            # unit tests, no GPU
    cargo clippy --locked --all-targets -- -D warnings
    python3 tests/lint_style.py

## Building a release

    bash packaging/keygen.sh <dir>                                   # once: release.key and release_pub.pem
    GOETHE_SIGN_KEY=<dir>/release.key bash packaging/build_cdn.sh      # builds dist/cdn (needs docker, uv, zstd, rsync)

`build_cdn.sh` builds portable binaries in an Ubuntu 20.04 container (x86_64 and aarch64, or one with `--arch x86_64`) with the Rust toolchain pinned in `rust-toolchain.toml` (`rustup toolchain install 1.98.1` once), the patched SGLang wheel, hash-locked Python requirements, `VERSION`, `BUILDINFO` (SGLang fork commit and whether its tree was dirty), `SHA256SUMS` and its signature. Release builds set `GOETHE_RELEASE_PUB_FPR` to the expected public key fingerprint. `packaging/release_pub.pem` is the production public key (fingerprint `24afa2b3bddcaa4ec385f7640ec3c42b824446de0c0cac6d863ffa84ec4f473f`); local builds signed with a dev key set `GOETHE_RELEASE_PUB=<dev public key>` so the installer embeds that key instead (`--release` refuses the override). The SGLang source is upstream at the commit in `sglang/PIN` plus `sglang/goethe-marlin.patch`.

Releases come from GitHub, never from a laptop:
- Every pull request into `dev` or `main` runs `.github/workflows/ci.yml`: Rust build, tests and clippy, the style lint and the CPU gates (`gate.sh 0`, `stage6_integrity`). The container image check runs on a pull request that changes the image and nightly. `.github/workflows/macos.yml` (unit tests, clippy and the Apple Silicon package end to end) and `installer.yml` (the installer in a Rocky 9 VM) also run on every pull request; each reports one gate the rulesets require, and only pushes to `dev` and `main` save the caches the pull requests restore. The unsigned x86_64 package build (`package-smoke`) runs nightly and on manual runs.
- To release: `goethe/packaging/release.sh prepare X.Y.Z` opens the version bump PR from `main` (`goethe-core`, `goethe` and `goethed`, `Cargo.lock`, and the `## Unreleased` changelog section dated; `goethe-proto` keeps its own version and is bumped by hand when the wire contract changes); after it is merged, `goethe/packaging/release.sh tag X.Y.Z` tags that `main` commit and starts the release workflow. Approve the `merge` job when it waits (that is when the signing key is available). By hand: set the version in those three `Cargo.toml` files through a pull request, then push a tag `vX.Y.Z` on that `main` commit (or run the release workflow by hand on `main`).
- `.github/workflows/release.yml` then checks the commit is on `main` and the tag matches the version, reruns CI while it builds both architectures with `--release` unsigned (`GOETHE_ALLOW_UNSIGNED=1`, fingerprint check only). After approval on the `release` environment, the `merge` job signs with the environment secret `GOETHE_SIGN_KEY`, verifies the checksums and embedded key fingerprint, and the workflow installs the package in a clean Ubuntu 22.04 container.
- It then publishes the GitHub release and deploys the package tree to GitHub Pages, which serves it at `https://pkg.goethe.sh/` (DNS: `CNAME pkg -> meshapplied.github.io`). `https://goethe.sh/install` redirects there from the website.
- The container image is not part of a release. After the release is published, `.github/workflows/image.yml` (run by hand: `gh workflow run image.yml -f version=X.Y.Z`) builds it from the release's signed package (after checking its signature), each architecture on its own runner, runs `tests/image_smoke.sh` on both by digest, then pushes `ghcr.io/meshapplied/goethe:X.Y.Z`, `:X.Y` and `:latest` as one multi-arch index with an SBOM and provenance and signs its digest with cosign (keyless). `push=false` builds and smokes only. Pull requests that touch the image build it from their own binaries (`packaging/build_image_tree.sh`) and run the same smoke test.
- Existing installs then pick the release up with `goethe update`.

To install from a local release tree (testing before publishing):

    cd dist/cdn && python3 -m http.server 8080 --bind 127.0.0.1 &
    GOETHE_PKG_URL=http://127.0.0.1:8080 bash dist/cdn/install.sh

The installer (`cdn/install.sh`) checks the machine (glibc 2.30+ or macOS 14+ on Apple Silicon), verifies the signed `SHA256SUMS` with `openssl` and the downloaded `goethe` against it, then runs `goethe setup`, which places goethed and goethe's own nginx, writes `goethe.env` (only settings that differ from the defaults), links `goethe` and `goethed` onto PATH and offers `goethe doctor --fix` and the platform login. It installs no engine: the Python environment with SGLang, goethe-engine and llama.cpp each come with the first model that needs them. Releases are also served under `/v/<version>/`; `GOETHE_VERSION` pins one.

## Tests

    GOETHE_TEST_GPUS=<gpus> bash tests/gate.sh <0..6|all> [--only <file>]

The gate first builds, runs `cargo test` and clippy, and uses those fresh binaries. Each test runs in its own session with a timeout and may only clean up processes it started. A pending test, a timeout, or zero collected tests fail the run; skipped opt-in tests are listed. Opt-in: `GOETHE_TEST_REAL=1` (real engines on the GPUs in `GOETHE_TEST_GPUS`). The installer is tested in VMs (`tests/vm/run.sh`) and the package by `package-smoke` in CI.

What runs where:
- CI on every pull request: `cargo test`, clippy, `tests/lint_style.py`, shellcheck, `gate.sh 0` (stage 0 files, no GPU) and `gate.sh 6 --only stage6_integrity.py`.
- By hand: stages 1 to 5 with `gate.sh <n>` (stages 1 and 2 and the `*_hw.py` files of stage 4 need GPUs in `GOETHE_TEST_GPUS`), `tests/accept.sh`, `tests/trace/`, `tests/learn/` and `tests/net/run.sh`.
- `tests/mutants/run.sh` (nightly in CI) applies each patch in `tests/mutants/` and expects the named test to fail.

## Registry

Source of truth: `registry.src.json`. CI builds the registry from it (each entry measured from Hugging Face at its pinned revision, the source's fields over it) on every pull request and shows what changes against the registry served; on main, a change is signed after the release environment's approval and served at `https://pkg.goethe.sh/v1/registry.json` (override with `GOETHE_REGISTRY_URL`; `file://` works with a `.sig` beside it), without a goethe release. goethe fetches it signed, keeps the last one, and uses that copy offline. It describes models only; GPU count, TP, context and concurrency are computed per machine.

Required per entry: `id` (Hugging Face repo, owned by an organization), `supported_sm`, `static_vram_gb` (whole model), `kv_elems_per_token`, `max_ctx`, `num_attention_heads`, `num_kv_heads`.
Optional: `runtime` (`sglang`, `llama.cpp` or `goethe-engine`; SGLang when left out), `architecture` (`dense` or `moe`), `memory` (the memory spec measured from `config.json`; when present, `static_vram_gb` is the weights alone), `attention` (`gqa`, `mla`, `hybrid`), `extra_sglang_args`, `revision`, `gated`, `manual_download` (weights are published somewhere other than Hugging Face), `pack_only` (no plain runtime: on a GPU whose kernel pack variants do not run, install is refused before any download), `download_gb`, `description`, `family`, `license`, `released`, `modalities`. Entries may also set `env` and `pythonpath`.

Add a model to `registry.src.json` with its `id`, the 40-hex `revision` it was checked at, and only the fields that are not measured (`supported_sm`, `extra_sglang_args`, `description`, ...). A stated measured value is a correction that wins; the build refuses the whole registry when any entry fails. Gated repos cannot be measured without logging in, so their entries, and `manual_download` and GGUF entries, are written whole in the source with `"gated": true`. To build or check one locally (never shipped): `cargo run -p goethe-core --example registry -- build registry.src.json /tmp/registry.json`, or `-- validate file:///tmp/registry.json --online --check-sglang` against an installed SGLang. Entries with `"gated": true` or `"manual_download": true` are never recommended: `goethe models recommend` lists them as manual downloads with their fit, `goethe models` labels them, and `goethe install` explains where to put the files for `goethe models scan`.

`goethe models recommend` and `goethe models` judge fit with the plan `goethe load` would make on the live GPUs (shrinking context, then concurrency) plus the overhead learned from earlier loads, and say how much is missing when nothing fits.

### Entry checklist

A model in `registry.src.json` is supported only when all of these pass on every GPU generation in its `supported_sm`, for each tensor-parallel size it can split over:

1. **Flags are complete.** `extra_sglang_args` holds every engine flag the model needs, including the state dtype (`--mamba-ssm-dtype`) and speculative-decoding flags. Goethe sizes memory from these flags.
2. **Default loads work.** `goethe load <id>` and `goethe load <id> --gpu <one GPU>` reach RUNNING with no extra flags. A "reduced to fit" notice is fine; a failure is not.
3. **The plan matches the engine.** In the engine log, `max_total_num_tokens` is at least the planned KV tokens, and the allocated state is within 5% of the planned state. After the first load, Goethe learns less than 0.5 GB of extra weights.
4. **Unload and load again.** `goethe unload` followed at once by `goethe load` succeeds.
5. **First request.** The first request after RUNNING is answered at normal speed (Goethe warms the engine before RUNNING).
6. **Mixed load.** Under parallel requests of mixed lengths there is no 5xx and no 429, and prompts longer than the context get a clean 400.

## Defaults in the code

- NVFP4 layers use Marlin: SM86 for every batch size, SM120 up to 128 rows, stock W4A4 above. `GOETHE_MARLIN=0` restores stock behavior.
- `--tp` above 1 adds `--disable-custom-all-reduce`; set `custom_all_reduce = true` on the card to keep it.
- `--kv-cache-dtype` is passed only when the card sets one other than `auto`; the VRAM budget uses that dtype.
- Ports: mux on loopback 30000 (`GOETHE_MUX_PORT`), public 8443 (`GOETHE_PUBLIC_PORT`), engines 30001 to 30099 (`GOETHE_ENGINE_PORTS=lo-hi` to move them away from other software). Busy defaults fall back to a free port that is remembered.
- `--mem-fraction-static` is the budget divided by the free VRAM at launch, so several engines can share a GPU.
- `goethe unload` drains for up to `GOETHE_DRAIN_SECS` (default 120) seconds.

## Environment read by the code

The variables meant for users are in the [user guide](../docs/user-guide.md#environment-variables); these are the rest.

`GOETHE_HOME`, `GOETHE_SOCK`, `GOETHE_MUX_PORT`, `GOETHE_PUBLIC_PORT`, `GOETHE_ENGINE_PORTS`, `GOETHE_DRAIN_SECS`, `GOETHE_MAX_BODY_MB`, `GOETHE_MARLIN`, `GOETHE_PKG_URL`, `GOETHE_PKG_TOKEN` (private packages), `GOETHE_REGISTRY_URL`, `HF_ENDPOINT`, `HF_HUB_OFFLINE`, `NGINX_BIN`, `GOETHE_NO_LINK` (installer), `GOETHE_VERSION` (installer), `GOETHE_KEEP_PKG_URL=1` (installer, keeps a `file://` package host).

`$GOETHE_HOME/goethe.env` (written by the installer, `KEY=VALUE` lines) supplies `GOETHE_PKG_URL`, `GOETHE_REGISTRY_URL` and `GOETHE_PKG_TOKEN` when the environment does not set them (goethe reads no other keys from it); the systemd unit loads the same file.
