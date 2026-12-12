# Error codes

Generated from the errcode module; do not edit by hand. Regenerate with `cargo test -p goethe-core --lib errcode::tests::write_docs_errors_md -- --ignored` after changing a code, then commit the diff.

| Code | Meaning | Next step |
| --- | --- | --- |
| `INSTALL_ARGS` | The installer got an argument it does not know or a bad value (such as --version). | Run install.sh with no arguments, or with a published version such as --version 0.3.23. |
| `INSTALL_OS` | This system is not supported: goethe runs on Linux, WSL2 and macOS 14 or newer. | Install on Linux, WSL2 or macOS 14 (Sonoma) or newer. |
| `INSTALL_ARCH` | This CPU is not supported: goethe needs x86_64 or aarch64 (Apple Silicon on a Mac). | Install on an x86_64 or aarch64 machine. |
| `INSTALL_GLIBC` | The C library is not glibc, or its version is too old. | Use a newer glibc distribution, or the container image. |
| `INSTALL_TOOLS` | A tool the installer needs (such as curl, tar or openssl) is missing. | Install the tools the error names with the package manager, then run the installer again. |
| `INSTALL_URL` | GOETHE_PKG_URL is not https://, file:// or a loopback http address. | Unset GOETHE_PKG_URL, or point it at an https:// or file:// package. |
| `INSTALL_NO_KEY` | This install.sh has no release key in it. | Use the installer from https://goethe.sh/install. |
| `INSTALL_DOWNLOAD` | A file of the package could not be downloaded. | Check access to pkg.goethe.sh (proxy, firewall) and run the installer again. |
| `INSTALL_SIGNATURE` | The package list is not signed by a Goethe release key, or a file does not match it; nothing was installed. | Do not run the files; install again from https://goethe.sh/install. Report it if it repeats. |
| `INSTALL_NO_BUILD` | This release has no goethe build for this platform. | Install on a supported platform (Linux x86_64 or aarch64, macOS on Apple Silicon). |
| `INSTALL_BINARY` | The downloaded goethe did not start on this machine. | Run the installer again; report it with the error text if it repeats. |
| `INSTALL_DOWNGRADE` | The package host offers a goethe release older than the installed one (or one that cannot be ordered against it); nothing was installed. | Run the installer again later; to install that release on purpose, pin it with --version VERSION or set GOETHE_ALLOW_DOWNGRADE=1. |
| `MODEL_DOWNLOAD` | A model file could not be downloaded or failed its checksum. | Check access to Hugging Face and retry; a gated repo needs a token from an account that was granted access (--hf-token or HF_TOKEN). |
| `MODEL_FILES` | The model has no usable files: no config.json, no weights, or a format goethe does not serve. | Check the model id and that its repo has config.json and .safetensors or .gguf weights. |
| `MODEL_FIT` | The model does not fit this machine's GPU memory or the requested context. | Pick a smaller model or quantization, or lower --ctx; goethe models recommend lists what fits. |
| `MODEL_PACK` | No kernel pack or runtime serves this model on this GPU. | Follow the error: another --engine, or a model with a pack for this GPU. |
| `MODEL_LOAD` | The engine did not load the model. | Read the engine log the error names; lower --ctx or --max-conc if it ran out of memory. |
| `ENV_DEPS` | A layer of goethe's Python environment could not be installed. | Check disk space and access to pkg.goethe.sh, then run the install again. |
| `ENV_FIX` | goethe doctor --fix could not apply a fix (driver, CUDA compatibility, compiler or ffmpeg). | Run the command it printed by hand, then run goethe doctor again. |
| `CMD_FAILED` | A command failed for a reason that has no code of its own. | Read the error text. |
| `DOCTOR_HARDWARE` | No GPU goethe can use was found. | Check the GPU is visible (nvidia-smi on Linux); models can still run on CPU with llama.cpp. |
| `DOCTOR_DRIVER` | The NVIDIA driver is missing, not loaded, or older than 580. | Run goethe doctor --fix, or install driver 580 or newer (on WSL, on Windows). |
| `DOCTOR_CONSOLE` | The console link has a problem: revoked, or the last heartbeat failed. | Run goethe login again, or check access to goethe.sh. |
| `DOCTOR_GLIBC` | The system glibc is too old for the engines. | Use a newer distribution, or the container image. |
| `DOCTOR_NGINX` | The gateway (nginx) is missing, failed its config test, or did not start. | Read the error, then run goethe up; goethe logs gateway shows nginx's own messages. |
| `DOCTOR_GOETHE_HOME` | The goethe folder is missing or cannot be written. | Check the owner and permissions of ~/.goethe (or GOETHE_HOME). |
| `DOCTOR_DISK` | Little disk space is left for models. | Free space, or remove models with goethe remove. |
| `DOCTOR_RAM` | Little host memory is free; engines need it while loading. | Stop other programs or unload models. |
| `DOCTOR_STATE_DB` | goethe's state database is on a network filesystem, or its filesystem cannot be read. | Set GOETHE_HOME to a folder on a local disk. |
| `DOCTOR_ENVIRONMENT` | How goethed is kept running here needs a look (container or no systemd). | Follow the goethe doctor row, for example add goethed to the container's start command. |
| `DOCTOR_CLOUD` | A cloud provider was detected; its port mapping decides who reaches the gateway. | Open or map the gateway port as the goethe doctor row says. |
| `DOCTOR_PY_ENV` | goethe's Python environment is incomplete. | Install a model again (goethe install MODEL); it restores the missing layer. |
| `DOCTOR_PORTS` | A port goethe needs is taken by another program. | Stop that program, or move goethe with GOETHE_MUX_PORT, GOETHE_PUBLIC_PORT or GOETHE_ENGINE_PORTS. |
| `DOCTOR_GOETHED` | goethed is not running. | Run goethe up. |
| `DOCTOR_GATEWAY` | Nothing answers on the gateway port. | Run goethe up; goethe logs gateway shows why it stopped. |
| `DOCTOR_NETWORK` | The gateway follows a network interface that has no address now, or its clients are not on the allowlist. | Reconnect the interface, or run goethe api expose again. |
| `DOCTOR_TLS` | The gateway's certificate is missing, unreadable or expired. | Run goethe up; goethe makes a new self-signed certificate when it is missing or its names changed. |
| `DOCTOR_HUGGINGFACE` | Hugging Face is not reachable from this machine. | Check DNS, proxy and firewall access to huggingface.co (or HF_ENDPOINT). |
| `DOCTOR_REGISTRY` | The signed model registry could not be fetched or verified. | Check access to pkg.goethe.sh and retry. |
| `DOCTOR_NVIDIA_DRIVER` | The NVIDIA driver is missing, not loaded, or older than 580. | Run goethe doctor --fix, or install driver 580 or newer (on WSL, on Windows). |
| `DOCTOR_COMPILER` | No working C++ compiler for the engines' just-in-time kernels. | Run goethe doctor --fix. |
| `DOCTOR_FFMPEG` | The ffmpeg libraries audio and video models need are missing. | Run goethe doctor --fix. |
| `DOCTOR_ASK_MODEL` | The model goethe ask uses is missing or damaged. | Run goethe update. |
| `DOCTOR_LLAMA_CPP` | The llama.cpp engine is missing or damaged. | Install a GGUF model again (goethe install MODEL); it downloads llama.cpp. |
| `REMOTE_ACTION_UNKNOWN` | This goethe does not run that action from the console. | Update goethe on the node. |
| `REMOTE_ARGS` | The node refused the command's arguments; something changed on the node itself. | Reload the console and send it again. |
| `REMOTE_WRONG_NODE` | The command was signed for another node or workspace, or this node is not linked. | Reload the console and send it again. |
| `REMOTE_SIG` | The command's signature did not verify on the node. | Send it again from the console, signed by a key pinned on this node. |
| `REMOTE_KEY_UNKNOWN` | The signer's key is not pinned on this node. | Pin it: link the node from that person's console session, or use a pairing from the console. |
| `REMOTE_KEY_CAP` | The signer's key is pinned with a lower capability than the action needs. | Have a person with the right capability send it. |
| `REMOTE_POLICY` | This node has not enabled this kind of command. | On the node, enable the command kind for remote use. |
| `REMOTE_EXPIRED` | The command expired before it reached the node, or the clocks disagree. | Check the clocks, then send it again. |
| `REMOTE_REPLAY` | A command id was used again with a different body; it was refused. | Send it again from the console (a new id). |
| `REMOTE_BUSY` | The node is already running a command of this kind. | Wait for it to finish. |
| `REMOTE_SEAL` | The node's sealing key could not be read or made, so sealed arguments and replies cannot be opened. | Check the goethe folder's disk space and permissions on the node. |
| `REMOTE_RESULT_DROPPED` | The result was too large to send back in full. | Ask for less, or run the command on the node. |
| `ASK_RAN` | goethe ask ran the suggested command. | None: a record. |
| `ASK_CHANGED` | The goethe ask suggestion was edited before it ran. | None: a record. |
| `ASK_DROPPED` | The goethe ask suggestion was not run. | None: a record. |
| `PRIVATE_KEY_UNTRUSTED` | The console offered a workspace encryption key not signed by a key pinned on this node, so private details are not sent. | Nothing leaks. Link the node again from a workspace owner's or admin's console session. |
| `CRASH_PANIC` | goethe or goethed stopped on an internal error. | Report it with goethe doctor --report. |
| `CRASH_RESTART` | goethed did not stop cleanly last time (killed, power loss, out of memory). | Check the system log for what stopped it. |
| `ENGINE_EXIT` | An engine exited while serving. | Read the engine log the error names; goethed restarts the model. |
| `ENGINE_OOM` | An engine ran out of memory: killed by the system (host memory) or a CUDA out-of-memory error (GPU memory). | Lower --ctx or --max-conc, or free host or GPU memory, then load the model again. |
| `ENGINE_TIMEOUT` | goethe-engine did not answer a pack or index check within its time limit and was stopped. | Run goethe doctor --deep to test the GPU and driver, then run the command again; report it with goethe doctor --report if it repeats. |
| `GATEWAY_UPSTREAM` | The gateway could not reach a model's engine. | Check goethe status; read the engine log if the model is not running. |
| `REMOTE_DB_OPEN` | The node's state database could not be opened for a console command. | Check disk space and permissions of the goethe folder, then send it again. |
| `REMOTE_STORAGE` | The command's outcome could not be saved on the node. | Check disk space and permissions of the goethe folder. |
| `REMOTE_INTERRUPTED` | goethed stopped before the command finished. | Check goethe status on the node, then send it again. |
| `REMOTE_ACTION_FAILED` | The action ran on the node and failed. | Read the error text; run the same command on the node to see it in full. |
| `REMOTE_SNAPSHOT` | The node could not build its status for the console. | Run goethe status on the node to see the error. |
| `UPDATE_FAILED` | goethe update did not finish; the binaries it replaced were rolled back. | Read the error, then run goethe update again (goethe update --check shows what would change). |
| `SHARE_OPEN` | Public sharing could not be opened. | Read the error: a free port, a non-admin key and allowed addresses are needed. |
| `DOCTOR_EXPOSURE` | The gateway's exposure settings (allowlist) could not be read. | Run goethe api expose to see the bind, port and allowlist; check the goethe folder's permissions. |
| `DOCTOR_CUDA` | The CUDA versions of the driver, the Python engines and llama.cpp could not be read. | Run goethe doctor --fix if the driver row fails; otherwise informational. |
| `DOCTOR_COMPLETION` | A loaded model did not answer a one-token request. | Read the engine log (goethe logs), then unload and load the model again. |
| `DOCTOR_CUDA_KERNEL` | One small CUDA operation failed in the engines' Python environment (goethe doctor --deep). | Run goethe doctor --fix if the driver row fails; otherwise install a model again (goethe install MODEL) to restore the engine layer. |
| `UPSTREAM_URL` | goethe attach got an address that is not plain http to this machine or a private network (loopback, 10/8, 172.16/12, 192.168/16, 100.64/10, fc00::/7). | Use the engine's plain http address on this machine or a private network; https and public addresses are not supported. |
| `UPSTREAM_DOWN` | An attached engine did not answer. | Start the engine again; goethe ps shows UP once it answers, with no new attach. |
| `UPSTREAM_KEY` | An attached engine asks for an API key. | Bind the engine to 127.0.0.1 without a key, or wait for upstream-key support. |
| `UPSTREAM_MODELS` | An engine did not list its models at /v1/models in the OpenAI shape, or listed none. | Load a model in the engine, then run goethe attach again. |
| `UPSTREAM_ROUTE` | An attached engine does not answer this API route (or any of the gateway's). | Use a route goethe attach listed for it, or serve the model with goethe install. |
| `UPSTREAM_CLASH` | The attach name, or a model id it would register, is already taken. | Attach under another name, or goethe detach the old one first. |
| `DOCTOR_ATTACHED` | An attached engine is down, or also listens on a network address without a key. | Start it again; bind it to 127.0.0.1 so only goethe reaches it. |
| `LAUNCH_MODEL` | goethe launch found no single loaded model to run on: none is loaded, several are, or the one named is not. | Load one with goethe load MODEL, or name a loaded model: goethe launch AGENT MODEL. |
| `LAUNCH_AGENT` | The agent or command goethe launch was asked to run is not on PATH or did not start. | Install the agent yourself (goethe does not), then run goethe launch again. |
