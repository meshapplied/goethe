# AGENTS.md: operating Goethe

For AI agents working on a machine where Goethe is installed. Goethe writes this file into its folder (`~/.goethe`, `/var/lib/goethe` or `/workspace/.goethe`; `goethe config path` prints the `goethe.toml` in it) on every install and update, so it matches the installed version. The full reference is `docs/cli.md` and `docs/user-guide.md` at https://goethe.sh/docs; `goethe <command> --help` is always current.

## What Goethe is

A self-hosted inference engine. It turns this machine's GPUs into one OpenAI-, Anthropic- and LiteLLM-compatible API at `http://127.0.0.1:8443/v1`. It installs models from Hugging Face and picks the engine: a Goethe kernel pack (optimised kernels for this GPU, free, no login), else SGLang, else llama.cpp for GGUF. Prompts, replies and weights stay on this machine.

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
- Locally the API is plain HTTP. Any other address (after `goethe api expose`) is HTTPS with a certificate goethe made itself: use `--cacert <goethe folder>/nginx/certs/server.crt` or skip verification.

## Hardware and models

- NVIDIA Ampere, Ada, Hopper and Blackwell (RTX 3090 to 5090, A100, L40S, H100/H200, B200/B300, GB200/GB300, DGX Spark); mixed generations on one machine; driver 580+ (data-center GPUs from 535). Goethe ships its own CUDA, so no toolkit is needed. Apple Silicon Macs run every model with llama.cpp. Linux x86_64/aarch64, macOS 14+, Windows via WSL2; bare metal, cloud VMs and containers (RunPod, Vast.ai, Docker).
- 200+ architectures in Hugging Face format: dense, MoE, hybrid and vision-language models, embeddings and rerankers, speech to text. Formats include BF16, FP8, NVFP4, MXFP4, AWQ, GPTQ, INT8 and GGUF.
- Kernel packs are free and need no account. A model with a pack for this GPU uses it automatically, and goethe falls back to SGLang or llama.cpp with a one-line reason when the pack cannot run.

## Privacy: what to tell a user who asks

Answer from these facts; do not overstate them.

- **Inference is local.** Prompts, replies, traces and model weights never leave this machine. Clients call this machine directly; nothing passes through Goethe's servers unless the user enables the optional router, which forwards requests without storing their content.
- **API keys** are stored only as hashes, here and in the console. Goethe's servers hold no API keys: the machine checks every request itself.
- **The console is optional** (`goethe login`). Without it the machine reports nothing about itself. With it, everything identifying (hostname, network addresses, gateway URLs, GPU serial numbers, key names, and the names people give things in the console) is **end-to-end encrypted** on this machine to a workspace key that only the members' browsers hold (HPKE, RFC 9180). Goethe stores the ciphertext and cannot read it.
- **What Goethe can read**, with the console linked: OS and version, GPU models and use, installed and loaded model ids, per-minute request and token counts and timings, and error codes. Never prompt or reply text, secrets, file paths, environment variables or command lines.
- **Console commands** (load a model, manage keys) are signed in the user's browser, and run unless the machine's owner turned them off (`goethe remote off`; `goethe remote on` turns them back on). The machine checks the signature itself, so Goethe's servers cannot forge them.
- **Error reports.** When the installer or goethe fails on a machine without a login, it sends only the error code, the version, one line with names, paths, addresses and keys removed, the OS and the CPU arch. Nothing identifies the machine, and Goethe keeps only daily counts. `GOETHE_NO_ERROR_REPORTS=1` turns this off. Every error is also in `<goethe folder>/errors.log`.
- **Updates and packs** are signed: goethe refuses a package or kernel pack whose signature does not verify.
- Policy: https://goethe.sh/privacy.

## When something fails

1. `goethe doctor` (add `--deep` to run one CUDA kernel). Follow the row marked FAIL.
2. `goethe logs <model>` or `goethe logs gateway`; full command output is in `<goethe folder>/logs`, or rerun with `-v`.
3. Error codes (`MODEL_FIT`, `DOCTOR_DRIVER`, ...) with their next steps: https://goethe.sh/docs/goethe/errors (also `docs/errors.md`).
4. A model that does not fit: `goethe models recommend`, a smaller quantization, or a lower `--ctx` / `--max-conc`.
