// Installed harness version checks and local gateway validation.

use super::Harness;
use crate::nginx;
use serde::Deserialize;
use std::io::Read;
use std::os::fd::AsRawFd;
use std::os::unix::process::CommandExt;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

pub fn parse_semver(text: &str) -> Option<(u64, u64, u64)> {
    // The first complete version token is parsed without accepting a date or other suffix as a version.
    text.split_whitespace().find_map(version_token)
}

fn version_token(token: &str) -> Option<(u64, u64, u64)> {
    let core = token
        .trim_start_matches(['v', 'V'])
        .split(['-', '+'])
        .next()?;
    let mut fields = core.split('.');
    let major = fields.next()?.parse().ok()?;
    let minor = fields.next()?.parse().ok()?;
    let patch = fields.next().map(str::parse).transpose().ok()?.unwrap_or(0);
    if fields.next().is_some() {
        return None;
    }
    Some((major, minor, patch))
}

const PROBE_TIMEOUT: Duration = Duration::from_secs(3);

pub fn probe_version(h: Harness) -> Result<String, String> {
    // A fixed deadline and bounded pipe reads are used even if a wrapper forks or floods stdout.
    let mut child = Command::new(h.bin())
        .arg("--version")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .process_group(0)
        .spawn()
        .map_err(|e| {
            format!(
                "{} ({}) could not be started: {e}",
                h.display_name(),
                h.bin()
            )
        })?;
    let result = (|| {
        let mut stdout = child.stdout.take().unwrap();
        let mut stderr = child.stderr.take().unwrap();
        for fd in [stdout.as_raw_fd(), stderr.as_raw_fd()] {
            if unsafe { libc::fcntl(fd, libc::F_SETFL, libc::O_NONBLOCK) } == -1 {
                return Err(std::io::Error::last_os_error().to_string());
            }
        }
        let start = Instant::now();
        let mut output = Vec::new();
        loop {
            let status = child.try_wait().map_err(|e| e.to_string())?;
            drain_version_output(&mut stdout, &mut output)?;
            drain_version_output(&mut stderr, &mut output)?;
            if let Some(status) = status {
                if !status.success() {
                    return Err(format!("{} --version failed with status {status}", h.bin()));
                }
                return supported_version(h, &String::from_utf8_lossy(&output));
            }
            if start.elapsed() >= PROBE_TIMEOUT {
                return Err(format!("{} --version timed out", h.bin()));
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    })();
    if child.try_wait().ok().flatten().is_none() {
        unsafe { libc::kill(-(child.id() as i32), libc::SIGKILL) };
        let _ = child.wait();
    }
    result
}

fn drain_version_output(mut pipe: impl Read, output: &mut Vec<u8>) -> Result<(), String> {
    // A noisy version command is rejected without echoing its output.
    let mut buf = [0; 4096];
    loop {
        match pipe.read(&mut buf) {
            Ok(0) => return Ok(()),
            Ok(n) if output.len() + n <= 16_384 => output.extend_from_slice(&buf[..n]),
            Ok(_) => return Err("harness --version output exceeded 16 KiB".into()),
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => return Ok(()),
            Err(e) => return Err(e.to_string()),
        }
    }
}

pub(super) fn supported_version(h: Harness, raw: &str) -> Result<String, String> {
    let banner = raw.lines().find_map(|line| {
        let line = line.trim();
        match h {
            Harness::Hermes => line
                .strip_prefix("Hermes Agent ")
                .or_else(|| line.strip_prefix("hermes ")),
            Harness::GrokBuild => line.strip_prefix("grok "),
            Harness::OpenCode => line.strip_prefix("opencode "),
            Harness::Pi => line.strip_prefix("pi "),
        }
    });
    let parsed = match banner {
        Some(banner) => banner.split_whitespace().next().and_then(version_token),
        None => raw.split_whitespace().next().and_then(version_token),
    };
    let (a, b, c) =
        parsed.ok_or_else(|| format!("could not parse {} version", h.display_name()))?;
    let (x, y, z) = h.min_version();
    if (a, b, c) < (x, y, z) {
        return Err(format!(
            "{} {a}.{b}.{c} is below minimum supported version {x}.{y}.{z}",
            h.display_name()
        ));
    }
    Ok(format!("{a}.{b}.{c}"))
}

pub fn local_endpoint(goethe_home: &Path) -> Result<String, String> {
    // The persistent client is pointed at the gateway's dedicated plain HTTP listener.
    let port = nginx::public_port_u16(goethe_home);
    if port == 0 {
        return Err("local API endpoint is unavailable (no gateway port configured)".into());
    }
    Ok(format!("http://127.0.0.1:{port}"))
}

pub(super) fn validate_endpoint(endpoint: &str) -> Result<(), String> {
    // A literal loopback socket address is required before any credential can be sent.
    if endpoint
        .strip_prefix("http://")
        .and_then(|host| host.parse::<std::net::SocketAddr>().ok())
        .is_some_and(|addr| addr.ip().is_loopback() && addr.port() != 0)
    {
        Ok(())
    } else {
        Err("local API endpoint is unavailable: a loopback HTTP address is required".into())
    }
}

fn agent() -> ureq::Agent {
    // Redirects and proxies are disabled so a bearer cannot be sent outside loopback.
    ureq::AgentBuilder::new()
        .redirects(0)
        .try_proxy_from_env(false)
        .timeout(PROBE_TIMEOUT)
        .build()
}

fn json<T: serde::de::DeserializeOwned>(response: ureq::Response) -> Result<T, String> {
    // A bounded response is decoded without leaking response content in errors.
    serde_json::from_reader(response.into_reader().take(2 * 1024 * 1024))
        .map_err(|_| "unexpected response from the local Goethe gateway".into())
}

pub(super) fn verify_gateway(endpoint: &str) -> Result<(), String> {
    // The public health route and Goethe's missing-key response are checked before a key is created.
    validate_endpoint(endpoint)?;
    let agent = agent();
    let fail = || {
        format!("Goethe gateway is unavailable at {endpoint}; start the local gateway and retry")
    };
    let health = agent
        .get(&format!("{endpoint}/health"))
        .call()
        .map_err(|_| fail())?;
    if json::<serde_json::Value>(health)?["status"] != "ok" {
        return Err(fail());
    }
    match agent.get(&format!("{endpoint}/v1/models")).call() {
        Err(ureq::Error::Status(401, response)) => {
            if json::<serde_json::Value>(response)?["error"]["code"] == "invalid_api_key" {
                Ok(())
            } else {
                Err(fail())
            }
        }
        _ => Err(fail()),
    }
}

pub(super) fn verify_models(
    endpoint: &str,
    token: &str,
    ids: &[String],
    aliases: &[String],
) -> Result<(), String> {
    // The new scoped credential is checked against the live model list before any client files are installed.
    #[derive(Deserialize)]
    struct Model {
        id: String,
        owned_by: String,
    }
    #[derive(Deserialize)]
    struct List {
        object: String,
        data: Vec<Model>,
    }

    validate_endpoint(endpoint)?;
    let response = agent()
        .get(&format!("{endpoint}/v1/models"))
        .set("Authorization", &format!("Bearer {token}"))
        .call()
        .map_err(|_| {
            "the local gateway refused model discovery with the harness key".to_string()
        })?;
    let list: List = json(response)?;
    if list.object != "list"
        || list
            .data
            .iter()
            .any(|m| m.owned_by != "goethe" || !(ids.contains(&m.id) || aliases.contains(&m.id)))
    {
        return Err("the local gateway returned models outside the approved harness scope".into());
    }
    if ids.iter().any(|id| !list.data.iter().any(|m| m.id == *id)) {
        return Err(
            "the local gateway is missing an approved model; check goethe ps and retry".into(),
        );
    }
    Ok(())
}
