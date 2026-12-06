# Error codes

Generated from `crates/core/src/errcode.rs`; do not edit by hand. Regenerate with `cargo test -p goethe-core --lib errcode::tests::write_docs_errors_md -- --ignored` after changing a code, then commit the diff.

| Code | Meaning | Next step |
| --- | --- | --- |
| `INSTALL_ARGS` | The install script got arguments it does not understand. | Re-run install.sh with no extra flags, or check cdn/install.sh usage. |
| `INSTALL_OS` | This OS is not supported. | Install goethe on Linux, macOS or WSL. |
| `INSTALL_ARCH` | This CPU architecture is not supported. | Install goethe on an x86_64 or arm64 machine. |
| `INSTALL_GLIBC` | The system glibc is too old. | Upgrade the OS, or use the container image instead. |
| `INSTALL_TOOLS` | A required tool (curl, tar, etc.) is missing. | Install the missing tool and re-run install.sh. |
| `INSTALL_URL` | The install package URL is invalid. | Check GOETHE_PKG_URL, or drop it to use the default. |
| `INSTALL_NO_KEY` | No release key is compiled into this build. | Use an official release binary. |
| `INSTALL_DOWNLOAD` | The install package failed to download. | Check network access to the package CDN and retry. |
| `INSTALL_SIGNATURE` | The downloaded package's signature did not verify. | Do not run it; re-download from the official CDN and retry. |
| `INSTALL_NO_BUILD` | No prebuilt binary exists for this platform. | Build from source, or request a build for this platform. |
| `INSTALL_BINARY` | The installed binary failed to run. | Re-run install.sh; file a bug if it persists. |
| `MODEL_DOWNLOAD` | A model file failed to download. | Check network access to Hugging Face and retry; run goethe login if the repo is gated. |
| `MODEL_FILES` | The model's files are missing or malformed. | Check the model id and that its repo has config.json and weights. |
| `MODEL_FIT` | The model does not fit this hardware. | Pick a smaller model, quantization, or add GPUs; see goethe models recommend. |
| `MODEL_PACK` | No runnable pack matched this model and engine. | Pick a model with a pack for this engine, or run goethe login for gated packs. |
| `MODEL_LOAD` | The engine failed to load the model. | Check the engine log named in the error and retry; it may need more memory. |
| `ENV_DEPS` | A required Python or system dependency is missing. | Run goethe doctor --fix. |
| `ENV_FIX` | goethe doctor --fix failed to repair the environment. | Read the detail and fix it by hand, then re-run goethe doctor. |
| `CMD_FAILED` | A command failed for a reason not yet given its own code. | Read the detail in the error message. |
| `DOCTOR_HARDWARE` | No supported GPU or driver was found. | Install a supported NVIDIA driver, or run CPU-only workloads. |
| `DOCTOR_DRIVER` | No supported GPU or driver was found. | Install a supported NVIDIA driver, or run CPU-only workloads. |
| `DOCTOR_CONSOLE` | This node is not linked to the console. | Run goethe login. |
| `DOCTOR_GLIBC` | The system glibc is too old for an engine. | Upgrade the OS or use the container image. |
| `DOCTOR_NGINX` | nginx is missing or misconfigured. | Run goethe doctor --fix. |
| `DOCTOR_GOETHE_HOME` | The goethe home directory is missing or unwritable. | Check permissions on ~/.goethe (or GOETHE_HOME). |
| `DOCTOR_DISK` | Disk space is too low. | Free space in the goethe home, or point GOETHE_HOME elsewhere. |
| `DOCTOR_RAM` | System RAM is too low for any model. | Add RAM, or run on a bigger machine. |
| `DOCTOR_STATE_DB` | The local state database failed to open. | Back up and remove state.db in the goethe home, then restart goethed. |
| `DOCTOR_ENVIRONMENT` | The Python environment is broken. | Run goethe doctor --fix. |
| `DOCTOR_CLOUD` | A cloud-only limit was hit (ports, quota). | Check the cloud provider's firewall and quota. |
| `DOCTOR_PY_ENV` | The pinned Python environment layer is missing. | Run goethe doctor --fix to reinstall it. |
| `DOCTOR_PORTS` | A required port is already in use. | Free the port or stop the conflicting process. |
| `DOCTOR_GOETHED` | goethed is not running. | Run goethe up. |
| `DOCTOR_GATEWAY` | The gateway is not answering. | Check goethed logs and restart with goethe up. |
| `DOCTOR_NETWORK` | Outbound network access failed. | Check DNS and firewall rules for pkg.goethe.sh and huggingface.co. |
| `DOCTOR_TLS` | The TLS certificate is missing or invalid. | Run goethe doctor --fix to regenerate it. |
| `DOCTOR_HUGGINGFACE` | Hugging Face is unreachable or the token is invalid. | Run goethe login, or check HF_TOKEN. |
| `DOCTOR_REGISTRY` | The model registry could not be read. | Check network access to pkg.goethe.sh and retry. |
| `DOCTOR_NVIDIA_DRIVER` | No supported GPU or driver was found. | Install a supported NVIDIA driver, or run CPU-only workloads. |
| `DOCTOR_COMPILER` | No C/C++ compiler was found. | Install build-essential (or equivalent) for this OS. |
| `DOCTOR_FFMPEG` | ffmpeg is missing. | Install ffmpeg for audio or video models. |
| `DOCTOR_ASK_MODEL` | The ask model failed its check. | Run goethe doctor --fix, or reinstall with goethe install. |
| `DOCTOR_LLAMA_CPP` | The llama.cpp engine is missing or broken. | Run goethe doctor --fix to reinstall it. |
| `REMOTE_ACTION_UNKNOWN` | The console sent an action this node does not know. | Update goethe to the latest version. |
| `REMOTE_ARGS` | The console sent arguments this node rejected. | Check the command's arguments in the console. |
| `REMOTE_WRONG_NODE` | The signed command targets a different node. | Resend it to the right node. |
| `REMOTE_SIG` | The command's signature did not verify. | Re-issue it from the console; do not retry a tampered copy. |
| `REMOTE_KEY_UNKNOWN` | The signing key is not trusted by this node. | Re-link the console with goethe login. |
| `REMOTE_KEY_CAP` | The signing key lacks the capability for this action. | Use a key with the right capability. |
| `REMOTE_POLICY` | This node's policy refused the action. | Check the node's allowlist or admin settings. |
| `REMOTE_EXPIRED` | The signed command expired before it ran. | Re-issue it from the console. |
| `REMOTE_REPLAY` | The same command body was already seen. | No action needed; it was not run twice. |
| `REMOTE_BUSY` | Another copy of this command is already running. | Wait for it to finish, then retry. |
| `REMOTE_SEAL` | The reply could not be sealed for the console. | Re-issue the command. |
| `REMOTE_RESULT_DROPPED` | The result was too large to return in full. | Use goethe status locally for the full detail. |
| `ASK_RAN` | goethe ask ran a suggested command. | No action needed; informational. |
| `ASK_CHANGED` | goethe ask's suggestion was edited before running. | No action needed; informational. |
| `ASK_DROPPED` | goethe ask's suggestion was declined. | No action needed; informational. |
| `PRIVATE_KEY_UNTRUSTED` | A private key presented by the console link is not trusted. | Re-link with goethe login; do not trust an unexpected link. |
| `CRASH_PANIC` | The process panicked. | Check the detail and file a bug with the frames shown. |
| `CRASH_RESTART` | goethed did not stop cleanly last run. | Check system logs for what killed it (OOM killer, power loss). |
| `ENGINE_EXIT` | An engine process exited while serving. | Check the engine log path in the detail. |
| `ENGINE_OOM` | An engine process ran out of memory: SIGKILL (usually the kernel OOM killer, host RAM) or a CUDA out-of-memory error in its log (GPU memory). | Lower --ctx or --max-conc, or free GPU/host memory. |
| `GATEWAY_UPSTREAM` | The gateway could not reach the engine it was proxying to. | Check the engine is still running (goethe status) and its log. |
| `REMOTE_DB_OPEN` | The local state database could not be opened for a console command. | Check disk space and permissions on the goethe home, then retry. |
| `REMOTE_STORAGE` | The command's outcome could not be saved locally. | Check disk space in the goethe home. |
| `REMOTE_INTERRUPTED` | goethed stopped or restarted before this command finished. | Re-issue it from the console. |
| `REMOTE_ACTION_FAILED` | The requested action itself failed. | Read the detail in the error message. |
| `REMOTE_SNAPSHOT` | Building the status snapshot for the console failed. | Run goethe status locally to see the underlying error. |
| `UPDATE_FAILED` | goethe update failed. | Read the detail; retry, or run goethe update --check to see what changed. |
| `SHARE_OPEN` | Opening public sharing failed. | Read the detail; check the port and allowed addresses. |
| `DOCTOR_EXPOSURE` | The gateway's public exposure could not be read. | Run goethe api expose to see bind, port and allowlist. |
| `DOCTOR_CUDA` | CUDA versions used by the driver, the Python engine env and llama.cpp could not be read or disagree. | Run goethe doctor --fix, or reinstall the mismatched engine. |
| `DOCTOR_JIT` | A small CUDA op failed to run in the engine's Python environment (goethe doctor --deep). | Check the CUDA toolkit and driver match (goethe doctor --fix), or reinstall the engine layer. |
