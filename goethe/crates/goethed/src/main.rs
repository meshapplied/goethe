// goethed: the JSON-lines RPC server over GOETHE_SOCK, with the engine supervisor, the gateway mux, the console heartbeat and the learn curator.

mod heartbeat;
mod instance_lock;
mod curator;
mod mux;

use goethe_core::nginx;
use goethe_core::paths::{ensure_layout, goethe_home, goethe_sock};
use goethe_core::security;
use goethe_core::ports;
use goethe_core::settings;
use goethe_core::shutdown;
use goethe_core::supervisor::{self, LoadParams};
use serde::Deserialize;
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::time::Duration;
use tokio::net::UnixListener as TokioUnixListener;
use tokio::signal::unix::{signal, SignalKind};

fn check_settings_file(home: &std::path::Path) {
    // goethe.toml is read once at startup (no hot reload); bad values and unknown keys are reported, never fatal.
    let s = match settings::Settings::load(home) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("{e}");
            return;
        }
    };
    for w in &s.warnings {
        eprintln!("{w}");
    }
}

#[derive(Debug, Deserialize)]
struct Request {
    method: String,
    params: Value,
}

fn write_resp(stream: &mut UnixStream, ok: bool, code: i32, message: &str, error: &str, result: Value) {
    let resp = json!({
        "ok": ok,
        "code": code,
        "message": message,
        "error": error,
        "result": result,
    });
    let line = serde_json::to_string(&resp).unwrap_or_else(|_| "{}".to_string());
    let _ = stream.write_all(line.as_bytes());
    let _ = stream.write_all(b"\n");
}

fn dispatch(req: Request) -> (bool, i32, String, String, Value) {
    match req.method.as_str() {
        "load" => {
            let params: LoadParams = match serde_json::from_value(req.params) {
                Ok(p) => p,
                Err(e) => return (false, 1, String::new(), e.to_string(), Value::Null),
            };
            match supervisor::handle_load(params) {
                Ok((result, notice)) => (true, 0, notice, String::new(), result),
                Err((3, msg, result)) => (false, 3, msg, String::new(), result),
                Err((code, msg, result)) => (false, code, String::new(), msg, result),
            }
        }
        "unload" => {
            let all = req.params.get("all").and_then(|v| v.as_bool()).unwrap_or(false);
            let model_id = req
                .params
                .get("model_id")
                .and_then(|v| v.as_str())
                .map(String::from);
            let force = req
                .params
                .get("force")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let instance = req.params.get("instance_id").and_then(|v| v.as_str());
            let done = match instance {
                Some(id) => supervisor::handle_unload_instance(id, force),
                None => supervisor::handle_unload(model_id, all, force),
            };
            match done {
                Ok(v) => (true, 0, String::new(), String::new(), v),
                Err((code, msg)) => (false, code, String::new(), msg, Value::Null),
            }
        }
        "ps" => match supervisor::handle_ps() {
            Ok(v) => (true, 0, String::new(), String::new(), v),
            Err((code, msg)) => (false, code, String::new(), msg, Value::Null),
        },
        "platform_changed" => {
            goethe_core::client::link::notify(goethe_core::client::link::CHANGE_LINK);
            (true, 0, String::new(), String::new(), Value::Null)
        }
        "shutdown" => {
            if req.params.get("keep_engines").and_then(|v| v.as_bool()).unwrap_or(false) {
                shutdown::request_shutdown_keeping_engines();
            } else {
                shutdown::request_shutdown();
            }
            (true, 0, String::new(), String::new(), Value::Null)
        }
        other => (
            false,
            2,
            String::new(),
            format!("unknown method {other}"),
            Value::Null,
        ),
    }
}

fn blocking(stream: tokio::net::UnixStream) -> UnixStream {
    // tokio hands the socket over non-blocking: a request line not yet arrived would read as WouldBlock and drop the client.
    let stream = stream.into_std().expect("into_std");
    stream.set_nonblocking(false).expect("blocking goethe.sock stream");
    stream
}

const MAX_REQUEST_LINE: u64 = 4 << 20;

fn next_line(reader: &mut impl BufRead) -> Option<Result<String, String>> {
    // One request line of at most MAX_REQUEST_LINE bytes; None at the end of the stream, an error for a longer line (the connection is then closed).
    let mut buf = Vec::new();
    match std::io::Read::take(&mut *reader, MAX_REQUEST_LINE + 1).read_until(b'\n', &mut buf) {
        Ok(0) => None,
        Ok(_) if buf.len() as u64 > MAX_REQUEST_LINE => Some(Err(format!("request line over {} MB", MAX_REQUEST_LINE >> 20))),
        Ok(_) => Some(String::from_utf8(buf).map_err(|e| e.to_string())),
        Err(e) => Some(Err(e.to_string())),
    }
}

fn handle_client(stream: UnixStream) {
    let mut stream = stream;
    let mut reader = BufReader::new(stream.try_clone().expect("dup goethe.sock stream"));
    while let Some(line) = next_line(&mut reader) {
        let line = match line {
            Ok(l) => l,
            Err(e) => {
                write_resp(&mut stream, false, 1, "", &e, Value::Null);
                break;
            }
        };
        if line.trim().is_empty() {
            continue;
        }
        let req: Request = match serde_json::from_str(&line) {
            Ok(r) => r,
            Err(e) => {
                write_resp(&mut stream, false, 1, "", &e.to_string(), Value::Null);
                continue;
            }
        };
        let (ok, code, message, error, result) = dispatch(req);
        write_resp(&mut stream, ok, code, &message, &error, result);
    }
}

fn bind_socket(sock: &std::path::Path) -> TokioUnixListener {
    // Bind goethe.sock owner-only from the first instant: inside a fresh 0700 folder (a short name: macOS allows 104 bytes for a socket path), chmod 600, then renamed into place (a process-wide umask would race other threads' files); failing that, refuse to serve. The instance lock already cleared any stale file.
    use std::os::unix::fs::PermissionsExt;
    let parent = sock.parent().unwrap_or(std::path::Path::new("."));
    let _ = std::fs::create_dir_all(parent);
    let die = |e: String| -> ! {
        eprintln!("bind {}: {e}", sock.display());
        std::process::exit(1)
    };
    let dir = goethe_core::paths::private_dir_in(parent, ".s").unwrap_or_else(|e| die(e));
    let tmp = dir.join("s");
    let bound = UnixListener::bind(&tmp).and_then(|l| {
        std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600))?;
        std::fs::rename(&tmp, sock).map(|()| l)
    });
    let _ = std::fs::remove_dir_all(&dir);
    let std_listener = bound.unwrap_or_else(|e| die(e.to_string()));
    std_listener
        .set_nonblocking(true)
        .expect("nonblocking goethe.sock");
    TokioUnixListener::from_std(std_listener).expect("tokio unix listener")
}

#[tokio::main]
async fn main() {
    shutdown::clear_shutdown_flag();
    let _lock = instance_lock::InstanceLock::acquire().unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(1);
    });
    let home = goethe_home();
    let _ = ensure_layout(&home);
    goethe_core::errcode::set_component("daemon");
    goethe_core::errcode::install_panic_hook();
    goethe_core::errcode::daemon_started(&home);
    ports::ensure_service_ports(&home).unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(1);
    });
    check_settings_file(&home);
    match goethe_core::placement::ensure_hw_profile(&home) {
        Ok(true) => eprintln!("hardware profile written (missing or older than this boot)"),
        Ok(false) => {}
        Err(e) => eprintln!("hardware profile: {e}"),
    }
    let _ = supervisor::reconcile_on_start();
    security::sync_api_keys_conf(&home);
    let sock = goethe_sock();
    let listener = bind_socket(&sock);
    let mut mux = mux::spawn_mux().unwrap_or_else(|e| {
        eprintln!("{e}");
        let _ = std::fs::remove_file(&sock);
        std::process::exit(1);
    });
    let _ = nginx::ensure_running();
    if let Some(line) = nginx::format_gateway_line(&home) {
        eprintln!("{line}");
    }
    eprintln!("goethed listening on {}", sock.display());
    goethe_core::autostart::spawn_restore_background();
    goethe_core::engine_heal::spawn(&home);
    let stream = heartbeat::spawn(home.clone());
    if let Some(m) = mux::running() {
        tokio::spawn(goethe_core::client::connect::run(home.clone(), mux::gateway(m), stream));
    }
    goethe_core::usage_log::spawn(home.clone());
    let _ = goethe_core::log_rotation::run_rotation_pass(&home);
    let home_rot = home.clone();
    let mut sigterm = signal(SignalKind::terminate()).expect("install SIGTERM handler");
    let mut sigint = signal(SignalKind::interrupt()).expect("install SIGINT handler");
    let mut shutdown_tick = tokio::time::interval(Duration::from_millis(100));
    shutdown_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let mut watchdog_tick = tokio::time::interval(Duration::from_secs(5));
    watchdog_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let mut follow_tick = tokio::time::interval(Duration::from_secs(2));
    follow_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let mut log_rotate_tick = tokio::time::interval(Duration::from_secs(3600));
    log_rotate_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let mut exit_code = 0;
    loop {
        tokio::select! {
            _ = log_rotate_tick.tick() => {
                let h = home_rot.clone();
                tokio::task::spawn_blocking(move || {
                    let _ = goethe_core::log_rotation::run_rotation_pass(&h);
                    goethe_core::update::refresh_check(&h);
                });
            }
            _ = follow_tick.tick() => {
                let h = home_rot.clone();
                tokio::task::spawn_blocking(move || {
                    goethe_core::nginx::follow_interface(&h);
                    goethe_core::public_share::tick(&h);
                });
            }
            _ = watchdog_tick.tick() => {
                let h = home_rot.clone();
                tokio::task::spawn_blocking(move || {
                    supervisor::watchdog_tick();
                    goethe_core::proc_ident::reap_deferred();
                    if let Err(e) = goethe_core::nginx::ensure_gateway_running(&h) {
                        eprintln!("gateway check: {e}");
                    }
                });
            }
            res = listener.accept() => {
                match res {
                    Ok((stream, _)) => {
                        let stream = blocking(stream);
                        tokio::task::spawn_blocking(move || {
                            handle_client(stream);
                        });
                    }
                    Err(e) => eprintln!("accept error: {e}"),
                }
            }
            _ = &mut mux => {
                eprintln!("mux stopped; shutting goethed down");
                exit_code = 1;
                break;
            }
            _ = sigterm.recv() => break,
            _ = sigint.recv() => break,
            _ = shutdown_tick.tick() => {
                if shutdown::shutdown_requested() {
                    break;
                }
            }
        }
    }
    shutdown::request_shutdown();
    let keep = shutdown::keep_engines_requested();
    if keep {
        mux.abort();
        drain_mux(&home).await;
    }
    goethe_core::trace::flush(Duration::from_secs(5));
    goethe_core::learn::flush();
    goethe_core::usage_log::flush(&home);
    shutdown::shutdown_daemon(&home, &sock, keep);
    goethe_core::errcode::daemon_stopped(&home);
    std::process::exit(exit_code);
}

async fn drain_mux(home: &std::path::Path) {
    // Upgrade restart: the mux no longer accepts, so let requests already in flight finish for up to 30 s.
    let deadline = tokio::time::Instant::now() + Duration::from_secs(30);
    let waiting = goethe_core::inflight::total();
    if waiting > 0 {
        supervisor::append_goethed_log(home, &format!("keep_engines: draining {waiting} in-flight request(s)\n"));
    }
    while goethe_core::inflight::total() > 0 && tokio::time::Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn the_socket_is_owner_only() {
        // A folder made by another thread while goethed binds keeps its owner bits: no process-wide umask.
        use std::os::unix::fs::PermissionsExt;
        let (tmp, pid) = (std::env::temp_dir(), std::process::id());
        let (path, probe) = (tmp.join(format!("goethed-perm-{pid}.sock")), tmp.join(format!("goethed-umask-{pid}")));
        let _ = std::fs::remove_dir(&probe);
        let racer = std::thread::spawn({
            let probe = probe.clone();
            move || (0..2000).all(|_| std::fs::create_dir(&probe).and_then(|()| std::fs::metadata(&probe)).is_ok_and(|m| m.permissions().mode() & 0o700 == 0o700) && std::fs::remove_dir(&probe).is_ok())
        });
        for _ in 0..200 {
            let _ = std::fs::remove_file(&path);
            let _listener = bind_socket(&path);
            assert_eq!(std::fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o600);
        }
        assert!(racer.join().unwrap());
        let ours = format!(".s-{pid}-");
        assert!(std::fs::read_dir(&tmp).unwrap().flatten().all(|e| !e.file_name().to_string_lossy().starts_with(&ours)), "the bind folder is gone");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn request_lines_are_capped() {
        let mut ok = BufReader::new(&b"{\"method\":\"ps\"}\n\n"[..]);
        assert_eq!(next_line(&mut ok).unwrap().unwrap(), "{\"method\":\"ps\"}\n");
        assert_eq!(next_line(&mut ok).unwrap().unwrap(), "\n");
        assert!(next_line(&mut ok).is_none());
        let big = vec![b'x'; MAX_REQUEST_LINE as usize + 10];
        assert!(next_line(&mut BufReader::new(&big[..])).unwrap().unwrap_err().contains("over 4 MB"));
    }

    #[tokio::test]
    async fn a_request_that_arrives_after_accept_is_still_read() {
        let path = std::env::temp_dir().join(format!("goethed-test-{}.sock", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let listener = TokioUnixListener::bind(&path).unwrap();
        let mut client = std::os::unix::net::UnixStream::connect(&path).unwrap();
        let (stream, _) = listener.accept().await.unwrap();
        let server = std::thread::spawn(move || {
            let mut line = String::new();
            BufReader::new(blocking(stream)).read_line(&mut line).map(|_| line)
        });
        std::thread::sleep(std::time::Duration::from_millis(200));
        client.write_all(b"{\"method\":\"ps\"}\n").unwrap();
        assert_eq!(server.join().unwrap().unwrap(), "{\"method\":\"ps\"}\n");
        let _ = std::fs::remove_file(&path);
    }
}
