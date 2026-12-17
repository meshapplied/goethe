# AGENTS

How to work on Goethe with a coding agent: what is where, the rules a change must follow, and how to check it.

## Layout
- The CLI crate: the `goethe` CLI (commands, menu, `goethe ask`).
- The daemon crate: the daemon (engine supervisor, gateway mux, heartbeat).
- The core crate: the shared library (install, models, engines, packs, console link, doctor, usage and error logs).
- The protocol crate: the wire contract between a node, the platform and the console (state events, signed commands, sealed secrets).
- The install scripts directory: the Linux/macOS/WSL install script and the Windows install script (enables WSL2, then runs the Linux install script; never duplicate install logic in PowerShell).
- The packaging directory: release build, signing, container image, ask model build.
- The gateway and engine directories: gateway templates, engine pins and patches, Python environment layers.
- The test suite directory: style lint, gates, end-to-end harness.
- The docs directory: user guide, CLI reference (generated from the CLI), learn, traces, registry.

## Rules
- Fail closed: allowlists, packs, the release key, public sharing and signed commands refuse when unsure. Silent success is a bug.
- Smallest change that fixes the real problem; no speculative frameworks or abstractions.
- Pure logic (fit, placement, budgets, key and share policy, pack and command checks) stays free of I/O and has unit tests; process spawning, nginx, Hugging Face, the database and menus are the shell around it.
- Pack and release signatures are trust anchors: the release key is compiled in and never read from the environment in a release build.
- Never store, log or print an API key secret; keys are kept as hashes and a secret is shown once.
- Prompts and replies are never written to disk unless the user turned tracing on for that key.
- Keep modules around 400 to 500 lines; split before a file grows further.
- Follow the style lint script: a header comment in every file, a one-line comment as the first line of each non-obvious function, no long dashes or emojis, no AI co-author trailers. CI runs it.
- Commit only when asked; never force-push `main` or `dev`.

## Check a change
- `cd goethe && cargo test --workspace --locked`
- `cd goethe && cargo clippy --workspace --locked --all-targets -- -D warnings`
- `cd goethe && python3 tests/lint_style.py`
- A single area: `cd goethe && cargo test -p goethe-core --lib -- <filter>`
- Trust decisions (release key, pack index serial): `cd goethe && cargo kani -p goethe-core` proves the trust proof harnesses (install once: `cargo install --locked kani-verifier && cargo kani setup`).
- `bash goethe/tests/gate.sh <n>` for a stage (no GPU needed).
- After a CLI change, update `docs/cli.md` by hand; `cargo test -p goethe cli_md` fails on a command or flag it does not name.
- Add a test for each new rule and break the rule once to watch it fail.
