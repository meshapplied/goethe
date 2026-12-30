# AGENTS.md: operating Goethe

For AI agents working on a machine where Goethe is installed. Goethe writes this file into its folder (`~/.goethe`, `/var/lib/goethe` or `/workspace/.goethe`; `goethe config path` prints the `goethe.toml` in it) on every install and update, so it matches the installed version. The full reference is `docs/cli.md` and `docs/user-guide.md` at https://goethe.sh/docs; `goethe <command> --help` is always current.

## What Goethe is

A self-hosted inference engine. It turns this machine's GPUs into one OpenAI-, Anthropic- and LiteLLM-compatible API at `http://127.0.0.1:8443/v1`. It installs models from Hugging Face and picks the engine: a Goethe kernel pack (optimised kernels for this GPU, free, no login), else SGLang, else llama.cpp for GGUF. Direct inference runs on this machine; see Privacy below for managed routing, reporting, and transport boundaries.

## Rules for agents

- Pass `--yes` to commands that take it (install, load, remove, doctor --fix, update...) and read the exit code: `0` ok, `1` error, `2` wrong usage, `3` needed confirmation (add `--yes`). Without a terminal goethe never opens a menu.
- Use `--json` where offered (`models`, `models recommend`, `ps`, `gpu`, `api`, `api keys`, `api expose`, `doctor`, `config`) and parse it, rather than scraping tables.
- An error is one line ending in its next step; follow that step. `goethe doctor` checks the whole machine and prints a fix for each problem; `goethe doctor <model>` explains one model.
- An API key secret is printed once, when it is created or rotated. Hand it to the user or store it where they say; never print it in logs, commit it, or send it anywhere else.
- Ask the user before: `goethe api expose public`, `goethe api share`, `goethe uninstall`, `goethe remove`, `--trust-remote-code`, or `goethe doctor --fix` (it may install a driver and may need root).
- Do not kill engine processes or edit files in the goethe folder by hand; use `goethe unload`, `goethe down` and `goethe config edit`.

## Common tasks

```bash
goethe up                                      # start goethe and the gateway; also at every boot
goethe status                                  # running? API address, keys and served models
goethe api --json                              # API address, exposure and keys
goethe models recommend --json                 # models that fit this machine's GPUs, featured (kernel pack) first
goethe install org/model --load --yes          # download, pick the engine, load (a GGUF repo: org/model-GGUF[:Q8_0])
goethe install ./folder --name me/model --yes  # register weights already on disk
goethe load org/model --gpu gpu0 gpu1 --yes    # load, optionally split across GPUs; --ctx N, --max-conc N
goethe unload org/model                        # free its GPUs
goethe ps --json                               # what runs where
goethe logs org/model                          # engine log; `goethe logs gateway` for the gateway
goethe api keys create my-app --models org/model --expires 30d   # prints the key once
goethe api keys revoke <key id>
goethe api expose vpn                          # local (default) | vpn | public; `goethe api allow add CIDR` admits clients
goethe run org/model "Hello"                   # one request from the terminal
goethe update                                  # signed update; `goethe update rollback` puts back the previous kernel packs, not Goethe itself
```

Calling the API:

```bash
curl http://127.0.0.1:8443/v1/chat/completions -H "Authorization: Bearer $GOETHE_KEY" \
  -H "Content-Type: application/json" -d '{"model":"org/model","messages":[{"role":"user","content":"Hi"}]}'
```

- OpenAI SDK: `base_url="http://127.0.0.1:8443/v1"`. Anthropic SDK: `base_url="http://127.0.0.1:8443"` (`POST /v1/messages`). LiteLLM: every route also works without `/v1`.
- Routes: chat completions, completions, responses, messages, embeddings, rerank, audio transcriptions, models.
- Keys go in `Authorization: Bearer`, `x-api-key`, `x-litellm-api-key`, `api-key` or `X-Goethe-Key`. `GET /v1/models` lists what the key may use.
- The default loopback API is HTTP. Direct network access uses HTTPS. Verify the node's certificate with `--cacert <goethe folder>/nginx/certs/server.crt` or the certificate printed for a public share.

## Hardware and models

- NVIDIA Ampere, Ada, Hopper and Blackwell (RTX 3090 to 5090, A100, L40S, H100/H200, B200/B300, GB200/GB300, DGX Spark); mixed generations on one machine; driver 580+ (data-center GPUs from 535). Goethe ships its own CUDA, so no toolkit is needed. Apple Silicon Macs run every model with llama.cpp. Linux x86_64/aarch64, macOS 14+, Windows via WSL2; bare metal, cloud VMs and containers (RunPod, Vast.ai, Docker).
- 200+ architectures in Hugging Face format: dense, MoE, hybrid and vision-language models, embeddings and rerankers, speech to text. Formats include BF16, FP8, NVFP4, MXFP4, AWQ, GPTQ, INT8 and GGUF.
- Kernel packs are free and need no account. A model with a pack for this GPU uses it automatically, and goethe falls back to SGLang or llama.cpp with a one-line reason when the pack cannot run.

## Privacy: what to tell a user who asks

Answer from these facts; do not overstate them.

- **Inference transport.** The default API is loopback HTTP. Direct HTTPS and optional Layer 4 passthrough terminate TLS at the node. The hosted Layer 7 workspace router terminates TLS itself and can read prompts, replies, and the caller's key in transit. Routed request records contain metadata only. An attached engine receives the requests sent to it.
- **API keys.** Stored key records use hashes. The node checks every request, including requests forwarded by the Layer 7 router.
- **The console is optional** (`goethe login`). Selected private fields, such as node addresses, GPU identifiers, and key labels, are **end-to-end encrypted** to the workspace key. The linked heartbeat sends health, model and key inventory, usage aggregates, and scrubbed errors that the console can read.
- **Console commands** use signed typed actions that the node checks against its trusted keys and policy. `goethe remote off` refuses remote commands. `goethe remote on` enables them again.
- **Error reports.** The installer, unlinked sender, and linked heartbeats upload rows with an error code, version, component, allowlisted metadata (`CMD_FAILED` subcommand, `CRASH_RESTART` note, or `PRIVATE_KEY_UNTRUSTED` key version prefix; empty otherwise), OS and CPU architecture. Free-text diagnostics stay in `<goethe folder>/errors.log` only. The platform keeps daily counts per distinct error. Set `GOETHE_NO_ERROR_REPORTS=1` in the environment or `<goethe folder>/goethe.env` (either opt-out wins) to disable error uploads across all three paths. `goethe logout` stops the console heartbeat.
- **Updates and packs** are signed: goethe refuses a package or kernel pack whose signature does not verify.
- Policy: https://goethe.sh/privacy.

## When something fails

1. `goethe doctor` (add `--deep` to run one CUDA kernel). Follow the row marked FAIL.
2. `goethe logs <model>` or `goethe logs gateway`; full command output is in `<goethe folder>/logs`, or rerun with `-v`.
3. Error codes (`MODEL_FIT`, `DOCTOR_DRIVER`, ...) with their next steps: https://goethe.sh/docs/goethe/errors (also `docs/errors.md`).
4. A model that does not fit: `goethe models recommend`, a smaller quantization, or a lower `--ctx` / `--max-conc`.
