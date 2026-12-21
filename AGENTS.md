# AGENTS

How to work on Goethe with a coding agent: what is where, the rules a change must follow, and how to check it. Agents that operate an installed Goethe read `goethe/cdn/AGENTS.md` instead (it is compiled into the binary).

## Layout
- `goethe/crates/goethe`: the `goethe` CLI (commands, menu, `goethe ask`).
- `goethe/crates/goethed`: the daemon (engine supervisor, gateway mux, heartbeat).
- `goethe/crates/core`: the shared library (install, models, engines, packs, console link, doctor, usage and error logs).
- `goethe/crates/proto`: the wire contract between a node, the platform and the console (state events, signed commands, sealed secrets).
- `goethe/cdn`: `install.sh` (Linux, macOS, WSL) and `install.ps1` (Windows: enables WSL2, then runs `install.sh`; never duplicate install logic in PowerShell).
- `goethe/packaging`: release build, signing, container image, ask model build.
- `goethe/nginx`, `goethe/sglang`, `goethe/llama-cpp`, `goethe/goethe-engine`, `goethe/pyenv`: gateway templates, engine pins and patches, Python environment layers.
- `goethe/tests`: style lint, gates, end-to-end harness.
- `docs`: user guide, CLI reference (`cli.md`, written by hand; a test checks it names every command and flag), learn, traces, error codes (`errors.md`, generated).

## Rules
- Fail closed: allowlists, packs, the release key, public sharing and signed commands refuse when unsure. Silent success is a bug.
- Smallest change that fixes the real problem; no speculative frameworks or abstractions.
- Pure logic (fit, placement, budgets, key and share policy, pack and command checks) stays free of I/O and has unit tests; process spawning, nginx, Hugging Face, the database and menus are the shell around it.
- Pack and release signatures are trust anchors: the release key is compiled in and never read from the environment in a release build.
- Never store, log or print an API key secret; keys are kept as hashes and a secret is shown once.
- Prompts and replies are never written to disk unless the user turned tracing on for that key.
- Aim for modules of 400 to 500 lines. Many older files are far larger: do not grow them, and split one when a change gives the chance.
- Follow `goethe/tests/lint_style.py`: a header comment in every file, a one-line comment as the first line of each non-obvious function, no long dashes or emojis, no AI co-author trailers. CI runs it.
- Commit only when asked; never force-push `main` or `dev`.

## Check a change
- `cd goethe && cargo test --workspace --locked`
- `cd goethe && cargo clippy --workspace --locked --all-targets -- -D warnings`
- `cd goethe && python3 tests/lint_style.py`
- A single area: `cd goethe && cargo test -p goethe-core --lib -- <filter>`
- Trust decisions (release key, pack index serial): `cd goethe && cargo kani -p goethe-core` proves the harnesses in `crates/core/src/trust_proofs.rs` (install once: `cargo install --locked kani-verifier && cargo kani setup`).
- `bash goethe/tests/gate.sh 0` for the CPU gate (no GPU needed); stages 1, 2 and the hardware tests of stage 4 need GPUs in `GOETHE_TEST_GPUS`.
- After a CLI change, update `docs/cli.md` by hand; `cargo test -p goethe cli_md` fails on a command or flag it does not name.
- Add a test for each new rule and break the rule once to watch it fail.

## Pack index
- The signed index expires 90 days after each `publish.sh` run in goethe-packs; `goethe/tests/check_pack_index.py` (weekly in `pack-coverage.yml`) fails 30 days before. Re-sign: on the key machine run `./publish.sh` for the next pack build (it sets a new serial and `--expires` +90 days), merge the PR, and let CI publish. `index build` needs at least one `--pack`, so a refresh without a new pack build is not possible today.
- A `pack_only` model in `goethe/registry.src.json` lists only the compute capabilities some index entry's arch runs on (`sm_120a` is 12.0).
- `docs/support-matrix.md` is generated: `python3 goethe/packaging/gen_support_matrix.py INDEX_JSON GOETHE_PACKS/models`.
