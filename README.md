<h1 align="center">
  <img src="docs/assets/goethe-banner.svg" alt="Goethe" width="480">
</h1>

<p align="center">
  <img alt="NVIDIA driver 580 or newer (535 for data-center GPUs)" src="https://img.shields.io/badge/NVIDIA%20driver-%E2%89%A5%20580%20(535%20data%20center)-76B900?logo=nvidia&logoColor=white">
  <a href="docs/pack-coverage.md"><img alt="GPU architecture coverage" src="https://img.shields.io/badge/arch-coverage-76B900"></a>
  <img alt="Written in Rust" src="https://img.shields.io/badge/language-Rust-B7410E?logo=rust&logoColor=white">
  <a href="LICENSE"><img alt="Apache 2.0 license" src="https://img.shields.io/badge/license-Apache%202.0-blue"></a>
  <a href="https://github.com/meshapplied/goethe/actions/workflows/ci.yml"><img alt="CI status" src="https://github.com/meshapplied/goethe/actions/workflows/ci.yml/badge.svg?branch=main"></a>
  <br>
  <img alt="Linux" src="https://img.shields.io/badge/Linux-FCC624?logo=linux&logoColor=black">
  <img alt="macOS" src="https://img.shields.io/badge/macOS-000000?logo=apple&logoColor=white">
  <img alt="Windows via WSL" src="https://img.shields.io/badge/Windows%20(WSL)-0078D4?logo=data:image/svg%2bxml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCI+PHBhdGggZmlsbD0id2hpdGUiIGQ9Ik0wIDBoMTEuNHYxMS40SDB6TTEyLjYgMEgyNHYxMS40SDEyLjZ6TTAgMTIuNmgxMS40VjI0SDB6TTEyLjYgMTIuNkgyNFYyNEgxMi42eiIvPjwvc3ZnPg==">
  <br>
  <a href="https://goethe.sh/docs"><img alt="Documentation at goethe.sh/docs" src="https://img.shields.io/badge/docs-goethe.sh%2Fdocs-87D7FF?logo=readthedocs&logoColor=white"></a>
  <a href="https://discord.gg/fadnuFrm4"><img alt="Join us on Discord" src="https://img.shields.io/badge/Discord-join-5865F2?logo=discord&logoColor=white"></a>
</p>

<p align="center"><b>Run and share your models on your own infra in 3 steps.</b></p>

<p align="center">If Goethe is useful to you, a ⭐ on <a href="https://github.com/meshapplied/goethe">GitHub</a> helps others find it.</p>

Goethe turns a machine into your own API, compatible with OpenAI, Anthropic and LiteLLM clients. Install it, add a model, and point your apps, your team or your other machines at one address. Prompts, replies and weights stay on your machines; [what Goethe itself sends](docs/cli.md#console).

For Linux and MacOS systems run this command in the terminal:

```bash
curl -fsSL https://goethe.sh/install | bash
```

For Windows 10/11 (x64), run this in PowerShell:

```powershell
irm https://goethe.sh/install | iex
```

Then:

```bash
goethe          # interactive menu
goethe start    # quick setup: install a model, serve it and open the gateway
```

Anything that speaks the OpenAI, Anthropic or LiteLLM API can use it right away, all at the same address: the OpenAI and Anthropic SDKs, LiteLLM, LangChain, LlamaIndex, Open WebUI, coding agents such as Claude Code, Codex and OpenCode (set a base URL and a key), or plain `curl`.

```python
import httpx
from openai import OpenAI

client = OpenAI(
    base_url="https://<your-goethe-address>:8443/v1",
    api_key="goethe_sk_...",  # from goethe api keys create, shown once
    http_client=httpx.Client(verify=False),  # Goethe's own certificate; or verify="/path/to/server.crt"
)
reply = client.chat.completions.create(
    model="nvidia/Llama-3.1-8B-Instruct-NVFP4",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(reply.choices[0].message.content)
```

## Why Goethe

- **Easy to serve.** Every model you load is served at the same URL; a request picks its model by name.
- **Kernel packs.** Optimized kernels per model and GPU, checked on the GPU before they ship: today on RTX 50-series ([coverage](docs/pack-coverage.md)), more added model by model. Every other model runs on SGLang or llama.cpp, chosen for you.
- **Engines.** Goethe runs SGLang and llama.cpp and names the engine on every load; goethe-engine is the thin, general serving core we are building in the open for kernel packs.
- **Private by default.** Only this machine reaches the API until you allow other addresses, and every request needs a key. Keys are stored only as hashes; rate-limit, expire, scope, renew or revoke them at any time.
- **Measured.** `goethe metrics` shows requests, tokens, time to first token, decode speed and GPU use per model and key, kept on the machine.
- **Fits your network.** This machine only, a VPN, or a public IP. `goethe api expose` sets it.
- **Many models, many GPUs.** Run several models side by side, split large models across GPUs, and keep other GPU software running next to Goethe.
- **Always on.** Loaded models come back after a reboot or a crash.

## Where it runs

Your own workstations and servers, cloud GPU virtual machines, and GPU containers such as RunPod, Vast.ai and Docker: Linux on x86_64 or ARM64 (glibc 2.30 or newer), macOS 14+ on Apple Silicon, or Windows 10/11 via WSL2. See [where it runs](docs/user-guide.md#where-it-runs) and the [software requirements](docs/user-guide.md#software-requirements).

## GPU and CUDA compatibility

NVIDIA GPUs from Ampere (RTX 3090, A100) to Blackwell (RTX 5090, B200), with NVIDIA driver 580 or newer, or 535 or newer on data-center GPUs. Goethe ships its own CUDA runtime, so no CUDA toolkit is needed. The tables of GPUs and drivers are in the [hardware requirements](docs/user-guide.md#hardware-requirements).

Supported [model families and quantization formats](docs/user-guide.md#supported-models) are in the user guide. GGUF models (single GPU) and GGUF embedding models are served through llama.cpp.

## Known limits

- Gated models need the license accepted on Hugging Face and a read token (install with `--hf-token`).
- Optimized kernel packs install on every machine, logged in or not. If optimized kernels are not available for a given model, Goethe uses SGLang, otherwise llama.cpp; otherwise it says the model is not supported.
- If a model's kernel pack cannot run on your GPU, or the pack store cannot be reached, install or load says why in one line and serves the model with its plain runtime instead; `GOETHE_ALLOW_FALLBACK=0` makes that an error, and `--fallback` overrides it for one command. A pack index that fails its signature check is always refused.

## Documentation

- **[User guide](docs/user-guide.md):** install, add models, share the API, and troubleshooting.
- **[Command reference](docs/cli.md):** every `goethe` command and option.
- **Full documentation:** [goethe.sh/docs](https://goethe.sh/docs).

## Repository layout

| Path | What it is |
|------|------------|
| [`goethe/`](goethe/) | Goethe: the `goethe` command, the `goethed` service, the gateway, packaging and the installer |
| [`docs/`](docs/) | User guide, command reference |
| [`install.sh`](install.sh) | Builds Goethe from source; the normal install is `goethe.sh/install` above |
| [`AGENTS.md`](AGENTS.md) | Instructions for AI agents |

## License

Goethe is licensed under the [Apache License 2.0](LICENSE). The license of each model you serve still applies.

Goethe is built on third-party software, among them SGLang, llama.cpp, PyTorch, FlashInfer, Triton, Hugging Face Transformers, nginx and NVIDIA's CUDA libraries. [NOTICE](NOTICE) lists them with their licenses.
