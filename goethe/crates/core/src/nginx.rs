// Nginx gateway config generation and private instance control.

use crate::errcode::{coded, Code};
use crate::paths::goethe_home;
use std::io::Write;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, TcpListener, TcpStream};
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::os::unix::io::AsRawFd;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};
use std::{fs, io, thread};

const DEFAULT_MAX_BODY_MB: u64 = 10;
pub const UPSTREAM_TIMEOUT: Duration = Duration::from_secs(3600);
const RESPAWN_BACKOFF_MIN: Duration = Duration::from_secs(30);
const RESPAWN_BACKOFF_MAX: Duration = Duration::from_secs(600);

static GATEWAY_DOWN: OnceLock<Mutex<Option<String>>> = OnceLock::new();

fn down_slot() -> &'static Mutex<Option<String>> {
    GATEWAY_DOWN.get_or_init(|| Mutex::new(None))
}

fn set_gateway_down(reason: String) {
    if let Ok(mut g) = down_slot().lock() {
        let _ = g.replace(reason);
    }
}

fn clear_gateway_down() {
    if let Ok(mut g) = down_slot().lock() {
        let _ = g.take();
    }
}

fn gateway_down_reason() -> Option<String> {
    down_slot().lock().ok().and_then(|g| g.clone())
}

fn master_slot() -> MutexGuard<'static, Option<Child>> {
    static NGINX_MASTER: OnceLock<Mutex<Option<Child>>> = OnceLock::new();
    NGINX_MASTER
        .get_or_init(|| Mutex::new(None))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

pub fn nginx_bin(home: &Path) -> PathBuf {
    if let Ok(v) = std::env::var("NGINX_BIN") {
        let p = PathBuf::from(v);
        if p.is_file() {
            return p;
        }
    }
    let rootless = home.join("nginx-root/usr/sbin/nginx");
    if rootless.is_file() {
        return rootless;
    }
    let path_dirs = std::env::var("PATH").unwrap_or_default();
    let fixed = ["/usr/sbin", "/usr/local/sbin", "/usr/local/nginx/sbin", "/sbin"];
    for dir in path_dirs.split(':').chain(fixed) {
        let candidate = Path::new(dir).join("nginx");
        if candidate.is_file() {
            return candidate;
        }
    }
    PathBuf::from("nginx")
}

pub fn nginx_prefix(home: &Path) -> PathBuf {
    home.join("nginx")
}

pub fn tls_cert_path(home: &Path) -> PathBuf {
    nginx_prefix(home).join("certs/server.crt")
}

pub fn tls_key_path(home: &Path) -> PathBuf {
    nginx_prefix(home).join("certs/server.key")
}

pub fn write_private(path: &Path, data: &[u8]) -> Result<(), String> {
    crate::paths::write_private(path, data).map_err(|e| format!("write {}: {e}", path.display()))
}

pub(crate) fn private_dir(path: &Path, worker_traversable: bool) -> Result<(), String> {
    // Create or tighten a directory to 0700; 0711 under root so nginx workers can reach their temp dirs.
    fs::create_dir_all(path).map_err(|e| format!("mkdir {}: {e}", path.display()))?;
    let mode = if worker_traversable && unsafe { libc::geteuid() } == 0 { 0o711 } else { 0o700 };
    fs::set_permissions(path, fs::Permissions::from_mode(mode)).map_err(|e| format!("chmod {}: {e}", path.display()))
}

pub(crate) struct GatewayLock {
    _file: fs::File,
}

pub(crate) fn gateway_lock(home: &Path) -> Result<GatewayLock, String> {
    lock_gateway(home, true)?.ok_or_else(|| "gateway lock busy".to_string())
}

fn lock_gateway(home: &Path, wait: bool) -> Result<Option<GatewayLock>, String> {
    // flock(2) on nginx/.gateway.lock serializes config writes, reloads and spawns across goethe processes.
    let dir = nginx_prefix(home);
    private_dir(&dir, true)?;
    let file = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .mode(0o600)
        .open(dir.join(".gateway.lock"))
        .map_err(|e| format!("gateway lock: {e}"))?;
    let op = if wait { libc::LOCK_EX } else { libc::LOCK_EX | libc::LOCK_NB };
    loop {
        if unsafe { libc::flock(file.as_raw_fd(), op) } == 0 {
            return Ok(Some(GatewayLock { _file: file }));
        }
        let err = io::Error::last_os_error();
        match err.raw_os_error() {
            Some(libc::EINTR) => continue,
            Some(libc::EWOULDBLOCK) if !wait => return Ok(None),
            _ => return Err(coded(Code::DoctorNginx, format!("gateway lock: {err}"))),
        }
    }
}

fn persisted_port(home: &Path, name: &str) -> Option<u16> {
    fs::read_to_string(nginx_prefix(home).join(name))
        .ok()?
        .trim()
        .parse()
        .ok()
        .filter(|p| *p != 0)
}

pub fn persisted_mux_port(home: &Path) -> Result<u16, String> {
    persisted_port(home, "mux_port")
        .ok_or_else(|| "mux port is not persisted under nginx/mux_port; start goethed first".to_string())
}

pub fn public_port_u16(home: &Path) -> u16 {
    persisted_port(home, "public_port").unwrap_or(8443)
}

pub fn max_body_mb(home: &Path) -> u64 {
    persisted_port(home, "max_body_mb").map(u64::from).unwrap_or(DEFAULT_MAX_BODY_MB)
}

const DEFAULT_RATE_PER_IP: u64 = 100;
const DEFAULT_CONN_PER_IP: u64 = 512;

pub fn gateway_limit(home: &Path, name: &str, default: u64) -> u64 {
    persisted_port(home, name).map(u64::from).unwrap_or(default)
}

pub(crate) fn persist_named_limits(home: &Path, rows: &[(&str, &str, u64)], tag: &str) {
    // Write each GOETHE_* env (1-65535) or its default into nginx/<name>.
    for &(var, name, default) in rows {
        let value = std::env::var(var)
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|v| (1..=65535).contains(v))
            .unwrap_or(default);
        if let Err(e) = write_private(&nginx_prefix(home).join(name), format!("{value}\n").as_bytes()) {
            eprintln!("{tag}: {e}");
        }
    }
}

pub fn persist_gateway_limits(home: &Path) {
    // Daemon side: GOETHE_GATEWAY_RATE_PER_IP (requests/s, burst twice that) and GOETHE_GATEWAY_CONN_PER_IP for nginx.
    persist_named_limits(
        home,
        &[
            ("GOETHE_GATEWAY_RATE_PER_IP", "rate_per_ip", DEFAULT_RATE_PER_IP),
            ("GOETHE_GATEWAY_CONN_PER_IP", "conn_per_ip", DEFAULT_CONN_PER_IP),
        ],
        "goethe api expose",
    );
}

pub fn persist_max_body_mb(home: &Path) -> u64 {
    // Daemon side: GOETHE_MAX_BODY_MB (1-1024, default 10) becomes the body limit shared by nginx and the mux.
    let mb = std::env::var("GOETHE_MAX_BODY_MB")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|v| (1..=1024).contains(v))
        .unwrap_or(DEFAULT_MAX_BODY_MB);
    if let Err(e) = write_private(&nginx_prefix(home).join("max_body_mb"), format!("{mb}\n").as_bytes()) {
        eprintln!("goethe api expose: {e}");
    }
    mb
}

pub fn bind_interface(home: &Path) -> Option<String> {
    // The network interface the gateway follows, when it was configured by interface instead of by address.
    let con = crate::db::open(home).ok()?;
    Some(crate::db::setting(&con, "public_bind_interface")?.trim().to_string()).filter(|v| !v.is_empty())
}

pub fn interface_ipv4(name: &str) -> Option<Ipv4Addr> {
    crate::netif::primary_ipv4(&interface_addrs()?, name).map(|(ip, _)| ip)
}

pub fn bind_waiting(home: &Path) -> Option<String> {
    // The followed interface, when it has no IPv4 address and the gateway serves this machine only.
    bind_interface(home).filter(|name| interface_ipv4(name).is_none())
}

pub fn public_bind(home: &Path) -> String {
    // The address the gateway listens on now: the followed interface's address (loopback while it has none), or the stored one.
    if let Some(name) = bind_interface(home) {
        return interface_ipv4(&name).map_or_else(|| "127.0.0.1".to_string(), |ip| ip.to_string());
    }
    let stored = crate::db::open(home).ok().and_then(|con| crate::db::setting(&con, "public_bind"));
    stored.map(|v| v.trim().to_string()).filter(|v| !v.is_empty()).unwrap_or_else(|| "127.0.0.1".to_string())
}

pub fn set_public_bind(home: &Path, addr: &str) -> Result<String, String> {
    // Listen on one fixed address (and stop following an interface).
    let ip: IpAddr = addr
        .trim()
        .parse()
        .map_err(|_| format!("invalid address {addr:?}: use 0.0.0.0, 127.0.0.1 or an IP address of this host"))?;
    if !ip.is_unspecified() && !is_local_address(ip) {
        return Err(format!("{ip} is not an address of this host"));
    }
    change_bind(home, &BindSetting::Address(ip.to_string()))
}

pub fn set_public_bind_interface(home: &Path, name: &str) -> Result<String, String> {
    // Listen on an interface's address and follow it when it changes; the interface must have an IPv4 address now.
    let name = name.trim();
    if !crate::netif::valid_name(name) {
        return Err(format!("{name:?} is not a network interface name"));
    }
    if interface_ipv4(name).is_none() {
        return Err(format!("{name} has no IPv4 address on this host; connect that network first (ip -4 addr show {name})"));
    }
    change_bind(home, &BindSetting::Interface(name.to_string()))
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum BindSetting {
    Address(String),
    Interface(String),
}

fn bind_setting(home: &Path) -> BindSetting {
    match bind_interface(home) {
        Some(name) => BindSetting::Interface(name),
        None => BindSetting::Address(public_bind(home)),
    }
}

fn store_bind(home: &Path, setting: &BindSetting) -> Result<(), String> {
    // One transaction, so the address and the interface never disagree.
    let mut con = crate::db::open(home).map_err(|e| e.to_string())?;
    let tx = con.transaction().map_err(|e| e.to_string())?;
    let (key, value, other) = match setting {
        BindSetting::Address(v) => ("public_bind", v, "public_bind_interface"),
        BindSetting::Interface(v) => ("public_bind_interface", v, "public_bind"),
    };
    crate::db::set_setting(&tx, key, value).map_err(|e| e.to_string())?;
    tx.execute("DELETE FROM goethe_settings WHERE key = ?1", [other]).map_err(|e| e.to_string())?;
    tx.commit().map_err(|e| e.to_string())
}

fn change_bind(home: &Path, next: &BindSetting) -> Result<String, String> {
    // Persist the listen setting and apply it: hot reload when old and new sockets cannot clash, else a restart; a failed check restores the old setting.
    let lock = gateway_lock(home)?;
    let previous_setting = bind_setting(home);
    let previous = public_bind(home);
    store_bind(home, next)?;
    let ip: IpAddr = public_bind(home).parse().map_err(|_| "unreadable gateway address".to_string())?;
    let via = match next {
        BindSetting::Interface(name) => format!(" ({name}; follows its address)"),
        BindSetting::Address(_) => String::new(),
    };
    let Some(master) = verified_master(home) else {
        return Ok(format!("gateway bind set to {ip}{via}; it applies when goethed starts the gateway"));
    };
    let listening = || format!("gateway listens on {ip}{via} port {}", public_port_u16(home));
    let bin = proc_exe(master).filter(|p| p.is_file()).unwrap_or_else(|| nginx_bin(home));
    let prefix = nginx_prefix(home);
    let checked = write_configs(home, &bin).and_then(|_| nginx_test(home, &bin, &prefix, &prefix.join("nginx.conf")));
    if let Err(e) = checked {
        store_bind(home, &previous_setting)?;
        let _ = write_configs(home, &bin);
        return Err(coded(Code::DoctorNginx, format!("{e}; the gateway bind stays {previous}")));
    }
    if !binds_clash(&previous, ip) {
        let before = crate::sys::children(master);
        apply_locked(home).map_err(|e| format!("{e}; the bind {ip} applies when the gateway restarts"))?;
        if previous == ip.to_string() || crate::sys::children(master).iter().any(|p| !before.contains(p)) {
            return Ok(listening());
        }
    }
    log_gateway(home, &format!("restarting nginx to move the listener from {previous} to {ip}"));
    stop_master(home);
    drop(lock);
    let deadline = Instant::now() + Duration::from_secs(25);
    while Instant::now() < deadline {
        if verified_master(home).is_some() && gateway_listening(home) {
            return Ok(format!("{} (restarted)", listening()));
        }
        thread::sleep(Duration::from_millis(250));
    }
    Err(coded(
        Code::DoctorNginx,
        format!("the gateway did not come back on {ip} within 25 s; goethed restarts it (check goethe api expose and goethe logs gateway)"),
    ))
}

pub fn follow_interface(home: &Path) {
    // goethed, every few seconds: when the followed interface's address changed, appeared or went away, move the listener with a hot reload.
    let Some(name) = bind_interface(home) else { return };
    let want = public_bind(home);
    let listen_file = nginx_prefix(home).join("listen_ip");
    let have = fs::read_to_string(&listen_file).map(|s| s.trim().to_string()).unwrap_or_default();
    if want == have || verified_master(home).is_none() {
        return;
    }
    let Ok(Some(_lock)) = lock_gateway(home, false) else { return };
    let message = match (want.as_str(), have.as_str()) {
        ("127.0.0.1", _) => format!("{name} has no IPv4 address; the gateway listens on 127.0.0.1 only until it comes back"),
        (_, "127.0.0.1") => format!("{name} is up at {want}; the gateway listens there again"),
        _ => format!("{name} moved from {have} to {want}; the gateway follows"),
    };
    log_gateway(home, &message);
    let applied = apply_locked(home);
    let ip: Option<IpAddr> = want.parse().ok();
    let up = ip.is_some_and(|ip| TcpStream::connect_timeout(&SocketAddr::new(ip, public_port_u16(home)), Duration::from_millis(500)).is_ok());
    let answered = if up { Ok(()) } else { Err(format!("nothing answers on {want}")) };
    if let Err(e) = applied.and(answered) {
        let _ = fs::remove_file(&listen_file);
        log_gateway_error(home, &format!("could not move the gateway to {want}: {e}; retrying"));
    }
}

pub struct InterfaceAddr {
    pub name: String,
    pub ip: IpAddr,
    pub prefix: u8,
}

fn sockaddr_ip(sa: *const libc::sockaddr) -> Option<IpAddr> {
    // An IPv4 or IPv6 address out of a non-null sockaddr from getifaddrs, sized for the family it names; read unaligned, since only a sockaddr pointer is promised, not sockaddr_in or sockaddr_in6 alignment.
    if sa.is_null() {
        return None;
    }
    let family = i32::from(unsafe { sa.read_unaligned() }.sa_family);
    match family {
        libc::AF_INET => {
            let sin = unsafe { sa.cast::<libc::sockaddr_in>().read_unaligned() };
            Some(IpAddr::V4(Ipv4Addr::from(u32::from_be(sin.sin_addr.s_addr))))
        }
        libc::AF_INET6 => {
            let sin6 = unsafe { sa.cast::<libc::sockaddr_in6>().read_unaligned() };
            Some(IpAddr::V6(Ipv6Addr::from(sin6.sin6_addr.s6_addr)))
        }
        _ => None,
    }
}

pub fn interface_addrs() -> Option<Vec<InterfaceAddr>> {
    // Every address on this host's interfaces with its interface name and prefix length; None when getifaddrs fails.
    let mut ifap: *mut libc::ifaddrs = std::ptr::null_mut();
    if unsafe { libc::getifaddrs(&mut ifap) } != 0 {
        return None;
    }
    let mut out = Vec::new();
    let mut cur = ifap;
    while !cur.is_null() {
        let ifa = unsafe { &*cur };
        if let Some(ip) = sockaddr_ip(ifa.ifa_addr) {
            let prefix = match sockaddr_ip(ifa.ifa_netmask) {
                Some(IpAddr::V4(m)) => u32::from(m).count_ones() as u8,
                Some(IpAddr::V6(m)) => u128::from(m).count_ones() as u8,
                None => if ip.is_ipv4() { 32 } else { 128 },
            };
            let name = unsafe { std::ffi::CStr::from_ptr(ifa.ifa_name) }.to_string_lossy().into_owned();
            out.push(InterfaceAddr { name, ip, prefix });
        }
        cur = ifa.ifa_next;
    }
    unsafe { libc::freeifaddrs(ifap) };
    Some(out)
}

fn is_local_address(ip: IpAddr) -> bool {
    // An interface of this host carries the address; a bind test alone passes everything under ip_nonlocal_bind.
    match interface_addrs() {
        Some(addrs) => ip.is_loopback() || addrs.iter().any(|a| a.ip == ip),
        None => TcpListener::bind((ip, 0)).is_ok(),
    }
}

fn binds_clash(previous: &str, next: IpAddr) -> bool {
    // A wildcard listener and any other listener on the same port cannot coexist during a hot reload on Linux.
    previous.parse::<IpAddr>().map_or(true, |p| p != next && (p.is_unspecified() || next.is_unspecified()))
}

#[cfg(test)]
fn store_public_bind(home: &Path, value: &str) -> Result<(), String> {
    store_bind(home, &BindSetting::Address(value.to_string()))
}

pub fn gateway_connect_addr(home: &Path) -> SocketAddr {
    // Where local clients reach the gateway: loopback for a wildcard bind, else the bound address.
    let ip = match public_bind(home).parse::<IpAddr>() {
        Ok(IpAddr::V4(a)) if a.is_unspecified() => IpAddr::V4(Ipv4Addr::LOCALHOST),
        Ok(IpAddr::V6(a)) if a.is_unspecified() => IpAddr::V6(Ipv6Addr::LOCALHOST),
        Ok(ip) => ip,
        Err(_) => IpAddr::V4(Ipv4Addr::LOCALHOST),
    };
    SocketAddr::new(ip, public_port_u16(home))
}

pub(crate) fn quote(path: &Path) -> String {
    let s = path.display().to_string();
    format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\""))
}

pub(crate) fn nginx_version(bin: &Path) -> Option<(u32, u32, u32)> {
    let out = Command::new(bin).arg("-v").output().ok()?;
    let text = String::from_utf8_lossy(&out.stderr).to_string();
    let v = text.split("nginx/").nth(1)?.split_whitespace().next()?.to_string();
    let mut it = v.split('.').map(|p| p.parse::<u32>().ok());
    Some((it.next()??, it.next()??, it.next().flatten().unwrap_or(0)))
}

#[cfg(test)]
fn render_gateway(home: &Path, bin: &Path) -> Result<String, String> {
    let bind_raw = public_bind(home);
    let bind: IpAddr = bind_raw.parse().map_err(|_| format!("invalid public_bind setting {bind_raw:?}"))?;
    render_gateway_on(home, bin, bind)
}

pub(crate) fn scheme_for(addr: IpAddr) -> &'static str {
    // The scheme of a URL naming this address: plain HTTP on loopback, TLS on every other address (0.0.0.0 and :: included).
    if addr.to_canonical().is_loopback() { "http" } else { "https" }
}

pub fn gateway_scheme(home: &Path) -> &'static str {
    // The scheme local clients use at gateway_connect_addr; an unreadable bind connects on 127.0.0.1, plain HTTP.
    scheme_for(gateway_connect_addr(home).ip())
}

fn loopback_listens(bind: IpAddr, port: u16) -> String {
    // Plain listeners for this machine beside a non-loopback bind, so loopback is HTTP whatever the bind; a wildcard bind keeps one socket and nginx picks the listener by local address.
    let mut out = Vec::new();
    if bind != IpAddr::V4(Ipv4Addr::LOCALHOST) {
        out.push(format!("    listen 127.0.0.1:{port};"));
    }
    if bind == IpAddr::V6(Ipv6Addr::UNSPECIFIED) {
        out.push(format!("    listen [::1]:{port};"));
    }
    out.join("\n")
}

fn render_gateway_on(home: &Path, bin: &Path, bind: IpAddr) -> Result<String, String> {
    // Fill the template from the daemon's persisted ports only, never from this process's environment.
    let dir = nginx_prefix(home);
    let mux_port = persisted_mux_port(home)?;
    let port = public_port_u16(home);
    let listen = match bind {
        IpAddr::V4(a) => format!("{a}:{port}"),
        IpAddr::V6(a) => format!("[{a}]:{port}"),
    };
    let tls = scheme_for(bind) == "https";
    let ssl = if tls { " ssl" } else { "" };
    let modern_http2 = nginx_version(bin).is_some_and(|v| v >= (1, 25, 1));
    let http2 = if modern_http2 || !tls { "" } else { " http2" };
    let loopback = loopback_listens(bind, port);
    let ssl_block = if tls {
        format!(
            "    ssl_certificate {};\n    ssl_certificate_key {};\n    ssl_protocols TLSv1.2 TLSv1.3;\n    ssl_session_cache shared:goethe_tls:10m;\n    ssl_session_timeout 1h;\n",
            quote(&tls_cert_path(home)),
            quote(&tls_key_path(home)),
        )
    } else {
        String::new()
    };
    const TMPL: &str = include_str!("../../../nginx/goethe_gateway.conf.tmpl");
    let public = crate::public_share::nginx_block(home, modern_http2, max_body_mb(home));
    Ok(TMPL
        .replace("{{LISTEN}}", &listen)
        .replace("{{SSL}}", ssl)
        .replace("{{HTTP2_LISTEN}}", http2)
        .replace("{{LOOPBACK}}", &loopback)
        .replace("{{HTTP2_ON}}", if modern_http2 { "    http2 on;" } else { "" })
        .replace("{{SSL_BLOCK}}", &ssl_block)
        .replace("{{ALLOWLIST}}", &quote(&dir.join("allowlist.conf")))
        .replace("{{MAX_BODY_MB}}", &max_body_mb(home).to_string())
        .replace("{{RATE_PER_IP}}", &gateway_limit(home, "rate_per_ip", DEFAULT_RATE_PER_IP).to_string())
        .replace("{{BURST_PER_IP}}", &(2 * gateway_limit(home, "rate_per_ip", DEFAULT_RATE_PER_IP)).to_string())
        .replace("{{CONN_PER_IP}}", &gateway_limit(home, "conn_per_ip", DEFAULT_CONN_PER_IP).to_string())
        .replace("{{MUX_PORT}}", &mux_port.to_string())
        .replace("{{READ_TIMEOUT}}", &read_timeout_s().to_string())
        + &public)
}

pub(crate) fn read_timeout_s() -> u64 {
    // The mux waits UPSTREAM_TIMEOUT for an engine's first byte (a non-streamed 32768-token reply at 10 tokens/s fits); nginx a little longer, so the mux's own logged 504 answers.
    UPSTREAM_TIMEOUT.as_secs() + 10
}

fn write_configs(home: &Path, bin: &Path) -> Result<(), String> {
    // Render nginx.conf and the gateway include for this nginx binary; create the allowlist and key map once.
    let dir = nginx_prefix(home);
    private_dir(&dir, true)?;
    private_dir(&dir.join("logs"), true)?;
    crate::security::first_allowlist(home)?;
    let keys = dir.join("api_keys.conf");
    if !keys.is_file() {
        write_private(&keys, b"")?;
    }
    let san = san_extension(&tls_names());
    let san_file = dir.join("certs/sans.txt");
    let stale = fs::read_to_string(&san_file).map(|s| s.trim() != san).unwrap_or(true);
    ensure_tls(home, &san, stale)?;
    write_private(&san_file, san.as_bytes())?;
    let gateway = dir.join("goethe_gateway.conf");
    let bind_raw = public_bind(home);
    let bind: IpAddr = bind_raw.parse().map_err(|_| format!("invalid public_bind setting {bind_raw:?}"))?;
    write_private(&gateway, render_gateway_on(home, bin, bind)?.as_bytes())?;
    write_private(&dir.join("listen_ip"), format!("{bind}\n").as_bytes())?;
    let main_conf = format!(
        "{}pid nginx.pid;\nerror_log logs/error.log warn;\n\
         events {{ worker_connections 4096; }}\nhttp {{\n\
         client_body_temp_path logs/b;\n\
         proxy_temp_path logs/p;\n\
         fastcgi_temp_path logs/f;\n\
         uwsgi_temp_path logs/u;\n\
         scgi_temp_path logs/s;\n\
         access_log logs/access.log;\n\
         map_hash_bucket_size 128;\n\
         include {};\n}}\n",
        worker_user_line(unsafe { libc::geteuid() } == 0, nobody_group().as_deref()),
        quote(&gateway)
    );
    write_private(&dir.join("nginx.conf"), main_conf.as_bytes())?;
    let _ = fs::remove_file(dir.join("logs/a"));
    Ok(())
}

fn tls_names() -> Vec<String> {
    // Loopback, hostname, every interface IP, and GOETHE_TLS_NAMES (so --cacert to the bind address verifies).
    let mut names: Vec<String> = vec!["localhost".into(), "127.0.0.1".into(), "::1".into()];
    if let Ok(h) = fs::read_to_string("/etc/hostname") {
        let h = h.trim();
        if !h.is_empty() && h != "localhost" {
            names.push(h.to_string());
        }
    }
    if let Some(addrs) = interface_addrs() {
        for a in addrs {
            match a.ip {
                IpAddr::V4(v4) if v4.is_link_local() => {}
                IpAddr::V6(v6) if v6.is_unicast_link_local() => {}
                ip => names.push(ip.to_string()),
            }
        }
    }
    names.extend(std::env::var("GOETHE_TLS_NAMES").unwrap_or_default().split(',').map(|n| n.trim().to_string()));
    names.retain(|n| !n.is_empty());
    names.dedup();
    names
}

fn san_extension(names: &[String]) -> String {
    let entries: Vec<String> = names
        .iter()
        .map(|n| if n.parse::<IpAddr>().is_ok() { format!("IP:{n}") } else { format!("DNS:{n}") })
        .collect();
    format!("subjectAltName={}", entries.join(","))
}

pub(crate) fn self_signed(key: &Path, crt: &Path, ec: bool, days: u32, cn: &str, extensions: &[&str]) -> Result<(), String> {
    // A self-signed certificate from a config file, which OpenSSL and macOS's LibreSSL read alike; EC keys via ecparam.
    let cfg = crt.with_extension("cnf");
    let text = format!("[req]\nprompt = no\ndistinguished_name = dn\nx509_extensions = ext\n[dn]\nCN = {cn}\n[ext]\n{}\n", extensions.join("\n"));
    fs::write(&cfg, text).map_err(|e| e.to_string())?;
    let quiet = |c: &mut Command| c.stdout(Stdio::null()).stderr(Stdio::null()).status().is_ok_and(|s| s.success());
    let mut req = Command::new("openssl");
    req.args(["req", "-x509", "-config"]).arg(&cfg).args(["-days", &days.to_string(), "-nodes", "-out"]).arg(crt);
    let made = if ec {
        quiet(Command::new("openssl").args(["ecparam", "-genkey", "-name", "prime256v1", "-noout", "-out"]).arg(key))
            && quiet(req.arg("-key").arg(key))
    } else {
        quiet(req.args(["-newkey", "rsa:2048", "-keyout"]).arg(key))
    };
    let _ = fs::remove_file(&cfg);
    if !made {
        return Err(coded(Code::DoctorTls, "openssl could not create a self-signed certificate".to_string()));
    }
    fs::set_permissions(key, fs::Permissions::from_mode(0o600)).map_err(|e| e.to_string())
}

fn nobody_group() -> Option<String> {
    // The primary group of the nobody user by name: nogroup on Debian and Ubuntu, nobody on RHEL, Fedora and macOS.
    let user = std::ffi::CString::new("nobody").ok()?;
    let pw = unsafe { libc::getpwnam(user.as_ptr()) };
    if pw.is_null() {
        return None;
    }
    let gr = unsafe { libc::getgrgid((*pw).pw_gid) };
    (!gr.is_null()).then(|| unsafe { std::ffi::CStr::from_ptr((*gr).gr_name) }.to_string_lossy().into_owned())
}

pub(crate) fn worker_gid() -> Option<u32> {
    // The group a root master's workers run as (see worker_user_line); None when goethe is not root.
    if unsafe { libc::geteuid() } != 0 {
        return None;
    }
    let user = std::ffi::CString::new("nobody").ok()?;
    let pw = unsafe { libc::getpwnam(user.as_ptr()) };
    (!pw.is_null()).then(|| unsafe { (*pw).pw_gid })
}

fn worker_user_line(root: bool, group: Option<&str>) -> String {
    // A root master hands its workers to nobody; naming the group keeps goethe's own nginx off a group name its build machine had.
    match (root, group) {
        (true, Some(g)) => format!("user nobody {g};\n"),
        _ => String::new(),
    }
}

pub fn ensure_certs(home: &Path) -> Result<(), String> {
    // The gateway's self-signed certificate for this host's names; refreshed when the SAN list changes (new iface IP).
    let san = san_extension(&tls_names());
    let san_file = nginx_prefix(home).join("certs/sans.txt");
    let stale = fs::read_to_string(&san_file).map(|s| s.trim() != san).unwrap_or(true);
    ensure_tls(home, &san, stale)?;
    private_dir(&nginx_prefix(home).join("certs"), false)?;
    write_private(&san_file, format!("{san}\n").as_bytes())?;
    Ok(())
}

fn ensure_tls(home: &Path, san: &str, stale: bool) -> Result<(), String> {
    // Self-signed certificate on first use, or again when the names changed; the key is always 0600 in a 0700 directory.
    let cert_dir = nginx_prefix(home).join("certs");
    private_dir(&cert_dir, false)?;
    let crt = cert_dir.join("server.crt");
    let key = cert_dir.join("server.key");
    if stale || !(crt.is_file() && key.is_file()) {
        self_signed(&key, &crt, false, 365, "goethe-local", &[san])?;
    }
    fs::set_permissions(&key, fs::Permissions::from_mode(0o600)).map_err(|e| e.to_string())
}

pub fn format_gateway_line(home: &Path) -> Option<String> {
    // Only our own verified nginx counts; another service on the port must not look like the gateway.
    if gateway_down_reason().is_some() || verified_master(home).is_none() || !gateway_listening(home) {
        return None;
    }
    let waiting = bind_waiting(home).map(|n| format!(" (waiting for {n}; local clients only)")).unwrap_or_default();
    Some(format!("gateway: {}://{}{waiting}", gateway_scheme(home), gateway_connect_addr(home)))
}

fn gateway_listening(home: &Path) -> bool {
    TcpStream::connect_timeout(&gateway_connect_addr(home), Duration::from_millis(200)).is_ok()
}

pub fn log_gateway(home: &Path, msg: &str) {
    let _ = private_dir(&home.join("logs"), false);
    let path = home.join("logs/gateway.log");
    let ts = chrono::Local::now().format("%Y-%m-%dT%H:%M:%S");
    let line = format!("[{ts}] {msg}\n");
    if let Ok(mut f) = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
    {
        let _ = f.write_all(line.as_bytes());
    }
    eprintln!("goethe api expose: {msg}");
}

pub fn log_gateway_error(home: &Path, msg: &str) {
    log_gateway(home, &format!("ERROR: {msg}"));
}

fn nginx_test(home: &Path, bin: &Path, prefix: &Path, conf: &Path) -> Result<(), String> {
    let out = Command::new(bin)
        .arg("-t")
        .arg("-p")
        .arg(prefix)
        .arg("-c")
        .arg(conf)
        .output()
        .map_err(|e| format!("nginx -t exec failed: {e}"))?;
    if out.status.success() {
        return Ok(());
    }
    let detail = String::from_utf8_lossy(&out.stderr);
    log_gateway(home, &format!("nginx -t failed:\n{detail}"));
    Err(coded(Code::DoctorNginx, format!("nginx -t failed: {detail}")))
}

pub fn test_config(home: &Path) -> Result<(), String> {
    // nginx -t (by the binary that will load it) on the files as written; nothing to test before the first render.
    let bin = active_bin(home);
    let prefix = nginx_prefix(home);
    let conf = prefix.join("nginx.conf");
    if !bin.is_file() || !conf.is_file() {
        return Ok(());
    }
    nginx_test(home, &bin, &prefix, &conf)
}

fn wait_public_port(home: &Path, timeout: Duration) -> Result<(), String> {
    let addr = gateway_connect_addr(home);
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if TcpStream::connect_timeout(&addr, Duration::from_millis(100)).is_ok() {
            return Ok(());
        }
        thread::sleep(Duration::from_millis(50));
    }
    Err(coded(Code::DoctorNginx, format!("gateway did not listen on {addr} within {}s", timeout.as_secs())))
}

struct MasterRecord {
    pid: i32,
    start_ticks: u64,
    boot_id: String,
}

fn record_path(home: &Path) -> PathBuf {
    nginx_prefix(home).join("master.json")
}

fn read_record(home: &Path) -> Option<MasterRecord> {
    let v: serde_json::Value = serde_json::from_str(&fs::read_to_string(record_path(home)).ok()?).ok()?;
    Some(MasterRecord {
        pid: i32::try_from(v.get("pid")?.as_i64()?).ok()?,
        start_ticks: v.get("start_ticks")?.as_u64()?,
        boot_id: v.get("boot_id")?.as_str()?.to_string(),
    })
}

fn proc_stat(pid: i32) -> Option<(char, i32, u64)> {
    // (state, process group, start ticks) of a process.
    let st = crate::sys::stat(pid)?;
    let pgrp = unsafe { libc::getpgid(pid) };
    (pgrp > 0).then_some((st.state, pgrp, st.start_ticks))
}

fn proc_exe(pid: i32) -> Option<PathBuf> {
    // The executable without the " (deleted)" suffix an upgraded binary gets on Linux.
    let exe = crate::sys::exe(pid)?.to_string_lossy().to_string();
    Some(PathBuf::from(exe.strip_suffix(" (deleted)").unwrap_or(&exe)))
}

fn is_nginx_exe(pid: i32) -> bool {
    proc_exe(pid)
        .and_then(|p| p.file_name().map(|n| n.to_string_lossy().starts_with("nginx")))
        .unwrap_or(false)
}

fn active_bin(home: &Path) -> PathBuf {
    verified_master(home)
        .and_then(proc_exe)
        .filter(|p| p.is_file())
        .unwrap_or_else(|| nginx_bin(home))
}

fn cmdline_has_prefix(pid: i32, prefix: &Path) -> bool {
    let Some(argv) = crate::sys::argv(pid) else {
        return false;
    };
    let text = argv.join(" ");
    format!("{} ", text.trim_end()).contains(&format!(" -p {} ", prefix.display()))
}

fn verified_master(home: &Path) -> Option<i32> {
    // Our live master: nginx exe, "-p <our prefix>" in its cmdline, and start ticks matching master.json.
    let prefix = nginx_prefix(home);
    let record = read_record(home);
    let from_file = fs::read_to_string(prefix.join("nginx.pid"))
        .ok()
        .and_then(|t| t.trim().parse::<i32>().ok());
    let boot = crate::sys::boot_id();
    [from_file, record.as_ref().map(|r| r.pid)]
        .into_iter()
        .flatten()
        .filter(|p| *p > 1)
        .find(|&pid| {
            let Some((state, _, start)) = proc_stat(pid) else {
                return false;
            };
            state != 'Z'
                && is_nginx_exe(pid)
                && cmdline_has_prefix(pid, &prefix)
                && record
                    .as_ref()
                    .is_none_or(|r| r.pid != pid || (r.start_ticks == start && r.boot_id == boot))
        })
}

fn terminate(pids: &[i32], still_ours: impl Fn(i32) -> bool, grace: Duration) {
    // TERM, wait for exit, then KILL only what is still verifiably ours.
    for &pid in pids {
        unsafe {
            libc::kill(pid, libc::SIGTERM);
        }
    }
    let deadline = Instant::now() + grace;
    while Instant::now() < deadline && pids.iter().any(|&p| still_ours(p)) {
        thread::sleep(Duration::from_millis(50));
    }
    for &pid in pids {
        if still_ours(pid) {
            unsafe {
                libc::kill(pid, libc::SIGKILL);
            }
        }
    }
}

fn orphan_workers(rec: &MasterRecord) -> Vec<i32> {
    // Live nginx processes still in a dead master's process group, started after it during this boot.
    crate::sys::pids()
        .into_iter()
        .filter(|&pid| {
            proc_stat(pid).is_some_and(|(state, pgrp, start)| {
                state != 'Z' && pgrp == rec.pid && start >= rec.start_ticks
            }) && is_nginx_exe(pid)
        })
        .collect()
}

fn reap_orphans(home: &Path) {
    // Workers survive a SIGKILLed master and keep serving the old config on our port; stop them.
    let Some(rec) = read_record(home) else {
        return;
    };
    if rec.boot_id != crate::sys::boot_id() {
        let _ = fs::remove_file(record_path(home));
        return;
    }
    if verified_master(home) == Some(rec.pid) {
        return;
    }
    let orphans = orphan_workers(&rec);
    if !orphans.is_empty() {
        log_gateway(home, &format!("stopping orphaned nginx workers {orphans:?} of dead master {}", rec.pid));
        terminate(&orphans, |p| orphan_workers(&rec).contains(&p), Duration::from_secs(2));
    }
    if orphan_workers(&rec).is_empty() {
        let _ = fs::remove_file(record_path(home));
    }
}

fn child_alive() -> bool {
    master_slot()
        .as_mut()
        .is_some_and(|c| matches!(c.try_wait(), Ok(None)))
}

fn stop_master(home: &Path) {
    // SIGTERM is nginx's fast shutdown (the master stops its own workers); KILL what lingers, then clear orphans.
    let child = master_slot().as_ref().map(|c| c.id() as i32);
    let mut pids: Vec<i32> = verified_master(home).into_iter().collect();
    if let Some(c) = child.filter(|c| !pids.contains(c)) {
        pids.push(c);
    }
    if !pids.is_empty() {
        log_gateway(home, &format!("stopping nginx master {pids:?}"));
        let live = |p: i32| verified_master(home) == Some(p) || (Some(p) == child && child_alive());
        terminate(&pids, live, Duration::from_secs(2));
    }
    if let Some(mut old) = master_slot().take() {
        let _ = old.wait();
    }
    reap_orphans(home);
}

fn spawn_private(home: &Path) -> Result<(), String> {
    // Fresh master from written configs: stop any old master and orphans, nginx -t, spawn, record identity.
    stop_master(home);
    let bin = nginx_bin(home);
    if !bin.is_file() {
        let msg = format!(
            "nginx binary not found at {}; install nginx or set NGINX_BIN",
            bin.display()
        );
        log_gateway(home, &msg);
        return Err(msg);
    }
    let prefix = nginx_prefix(home);
    let conf = prefix.join("nginx.conf");
    let _ = fs::remove_file(prefix.join("nginx.pid"));
    nginx_test(home, &bin, &prefix, &conf)?;
    let _ = private_dir(&home.join("logs"), false);
    let err_log = home.join("logs/nginx-stderr.log");
    let err_file = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&err_log)
        .map_err(|e| e.to_string())?;
    let mut cmd = Command::new(&bin);
    cmd.arg("-p")
        .arg(&prefix)
        .arg("-c")
        .arg(&conf)
        .arg("-g")
        .arg("daemon off;")
        .stdout(Stdio::null())
        .stderr(Stdio::from(err_file));
    unsafe {
        cmd.pre_exec(|| {
            libc::setpgid(0, 0);
            Ok(())
        });
    }
    let child = cmd.spawn().map_err(|e| {
        let msg = format!("nginx spawn failed: {e}");
        log_gateway(home, &msg);
        msg
    })?;
    let pid = child.id() as i32;
    let start_ticks = proc_stat(pid).map(|s| s.2).unwrap_or(0);
    master_slot().replace(child);
    let record = serde_json::json!({"pid": pid, "start_ticks": start_ticks, "boot_id": crate::sys::boot_id()});
    write_private(&record_path(home), record.to_string().as_bytes())?;
    let deadline = Instant::now() + Duration::from_secs(4);
    while verified_master(home) != Some(pid) && Instant::now() < deadline && child_alive() {
        thread::sleep(Duration::from_millis(50));
    }
    if verified_master(home) != Some(pid) {
        let bytes = fs::read(&err_log).unwrap_or_default();
        let tail = String::from_utf8_lossy(&bytes[bytes.len().saturating_sub(4096)..]);
        let msg = format!("nginx exited before writing its pid; stderr tail:\n{tail}");
        log_gateway(home, &msg);
        return Err(msg);
    }
    wait_public_port(home, Duration::from_secs(10)).inspect_err(|e| {
        log_gateway(home, e);
    })?;
    log_gateway(
        home,
        &format!("listening on {} (master pid {pid})", gateway_connect_addr(home)),
    );
    clear_gateway_down();
    Ok(())
}

fn wait_reloaded(master: i32, before: &[i32]) {
    // nginx lets old workers accept for ~100 ms after SIGHUP; wait until each is gone or titled "shutting down".
    if before.is_empty() {
        thread::sleep(Duration::from_millis(250));
        return;
    }
    let retired = |pid: &i32| {
        crate::sys::argv(*pid).is_none_or(|a| a.is_empty() || a.join(" ").contains("shutting down"))
    };
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        if crate::sys::children(master).iter().any(|p| !before.contains(p)) && before.iter().all(retired) {
            return;
        }
        thread::sleep(Duration::from_millis(10));
    }
}

pub fn apply_locked(home: &Path) -> Result<(), String> {
    // Re-render configs and hot-reload our verified master; the caller holds the gateway lock.
    let Some(pid) = verified_master(home) else {
        let why = gateway_down_reason().unwrap_or_else(|| "nginx is not running".to_string());
        return Err(coded(Code::DoctorNginx, format!("gateway is down: {why}")));
    };
    let bin = proc_exe(pid).filter(|p| p.is_file()).unwrap_or_else(|| nginx_bin(home));
    write_configs(home, &bin)?;
    nginx_test(home, &bin, &nginx_prefix(home), &nginx_prefix(home).join("nginx.conf"))?;
    let before = crate::sys::children(pid);
    if unsafe { libc::kill(pid, libc::SIGHUP) } != 0 {
        return Err(coded(Code::DoctorNginx, format!("gateway is down: reload signal failed: {}", io::Error::last_os_error())));
    }
    wait_reloaded(pid, &before);
    Ok(())
}

pub fn reload(home: &Path) -> Result<(), String> {
    let _lock = gateway_lock(home)?;
    apply_locked(home)
}

pub fn reopen_logs(home: &Path) -> bool {
    verified_master(home).is_some_and(|pid| unsafe { libc::kill(pid, libc::SIGUSR1) } == 0)
}

pub fn stop(home: &Path) {
    stop_master(home);
    let _ = fs::remove_file(record_path(home));
}

fn rendered(home: &Path) -> Vec<Option<Vec<u8>>> {
    let dir = nginx_prefix(home);
    ["nginx.conf", "goethe_gateway.conf"].iter().map(|f| fs::read(dir.join(f)).ok()).collect()
}

fn same_binary(pid: i32, bin: &Path) -> bool {
    // Whether a running master executes this very file: the same inode, which a swapped (renamed over) binary no longer is.
    use std::os::unix::fs::MetadataExt;
    match (fs::metadata(format!("/proc/{pid}/exe")), fs::metadata(bin)) {
        (Ok(a), Ok(b)) => a.dev() == b.dev() && a.ino() == b.ino(),
        _ => !cfg!(target_os = "linux"),
    }
}

pub(crate) fn restart_adopted(binary_same: bool, config_changed: bool) -> bool {
    // A master left by an older goethed is restarted, not reloaded, when it runs another nginx binary or its config was rendered by another template: an old binary may refuse the new config on reload and keep serving the old one.
    !binary_same || config_changed
}

fn start_locked(home: &Path) -> Result<(), String> {
    // Render configs, then hot-reload a verified live master (ours, or one a previous goethed left) whose binary and config are current, restart one that is not, or spawn one.
    let before = rendered(home);
    let bin = nginx_bin(home);
    write_configs(home, &bin)?;
    if let Some(pid) = verified_master(home) {
        let (binary_same, changed) = (same_binary(pid, &bin), rendered(home) != before);
        if !restart_adopted(binary_same, changed) {
            return apply_locked(home);
        }
        let why = if binary_same { "its config was rendered by another goethe" } else { "it runs another nginx binary" };
        log_gateway(home, &format!("restarting the nginx master {pid} left by the previous goethed: {why}"));
        eprintln!("gateway: restarting nginx ({why})");
    }
    spawn_private(home)
}

pub fn master_running(home: &Path) -> bool {
    verified_master(home).is_some()
}

pub fn stop_left_gateway(home: &Path) -> bool {
    // With no goethed running, stop a verified nginx master that a previous goethed left serving.
    if verified_master(home).is_none() {
        return false;
    }
    stop(home);
    true
}

pub fn ensure_running() -> Result<(), String> {
    // Daemon start: bring the gateway up; a failure marks it down instead of aborting goethed.
    let home = goethe_home();
    match gateway_lock(&home).and_then(|_lock| start_locked(&home)) {
        Ok(()) => clear_gateway_down(),
        Err(e) => {
            log_gateway_error(&home, &e);
            set_gateway_down(e);
        }
    }
    Ok(())
}

pub fn ensure_gateway_running(home: &Path) -> Result<(), String> {
    // Watchdog hook: respawn nginx when our master died, with backoff; skips while another process holds the lock.
    static NEXT_TRY: Mutex<Option<(Instant, Duration)>> = Mutex::new(None);
    if verified_master(home).is_some() {
        return Ok(());
    }
    let down = || gateway_down_reason().unwrap_or_else(|| "nginx is not running".to_string());
    let mut next = NEXT_TRY.lock().unwrap_or_else(|e| e.into_inner());
    if next.is_some_and(|(at, _)| Instant::now() < at) {
        return Err(coded(Code::DoctorNginx, format!("gateway is down: {}", down())));
    }
    let Some(_lock) = lock_gateway(home, false)? else {
        return Ok(());
    };
    if verified_master(home).is_some() {
        return Ok(());
    }
    log_gateway(home, "nginx master is not running; respawning");
    let result = write_configs(home, &nginx_bin(home)).and_then(|()| spawn_private(home));
    match &result {
        Ok(()) => *next = None,
        Err(e) => {
            log_gateway_error(home, e);
            set_gateway_down(e.clone());
            let delay = next.map_or(RESPAWN_BACKOFF_MIN, |(_, d)| (d * 2).min(RESPAWN_BACKOFF_MAX));
            next.replace((Instant::now() + delay, delay));
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sockaddr_ip_reads_ipv4_and_ipv6_at_any_alignment() {
        // getifaddrs only promises a sockaddr pointer, not the alignment of the sockaddr_in or sockaddr_in6 behind it.
        let mut v4: libc::sockaddr_in = unsafe { std::mem::zeroed() };
        v4.sin_family = libc::AF_INET as libc::sa_family_t;
        v4.sin_addr.s_addr = u32::from(Ipv4Addr::new(192, 0, 2, 1)).to_be();
        let mut v6: libc::sockaddr_in6 = unsafe { std::mem::zeroed() };
        v6.sin6_family = libc::AF_INET6 as libc::sa_family_t;
        v6.sin6_addr.s6_addr = "2001:db8::1".parse::<Ipv6Addr>().unwrap().octets();
        let mut buf = [0u8; 64];
        for at in [0, 1, 2, 3] {
            let p = buf[at..].as_mut_ptr();
            unsafe { p.cast::<libc::sockaddr_in>().write_unaligned(v4) };
            assert_eq!(sockaddr_ip(p.cast()), Some(IpAddr::V4(Ipv4Addr::new(192, 0, 2, 1))), "offset {at}");
            unsafe { p.cast::<libc::sockaddr_in6>().write_unaligned(v6) };
            assert_eq!(sockaddr_ip(p.cast()), Some("2001:db8::1".parse().unwrap()), "offset {at}");
        }
        assert_eq!(sockaddr_ip(std::ptr::null()), None);
    }

    #[test]
    fn an_adopted_master_is_restarted_when_its_binary_or_config_is_not_current() {
        assert!(!restart_adopted(true, false), "same binary, same config: reload");
        assert!(restart_adopted(false, false), "a swapped binary");
        assert!(restart_adopted(true, true), "an older template's config");
        if cfg!(target_os = "linux") {
            assert!(same_binary(std::process::id() as i32, &std::env::current_exe().unwrap()));
            assert!(!same_binary(std::process::id() as i32, Path::new("/bin/sh")));
        }
    }

    #[test]
    fn a_root_nginx_names_the_group_of_nobody_on_this_machine() {
        assert_eq!(worker_user_line(true, Some("nogroup")), "user nobody nogroup;\n");
        assert_eq!(worker_user_line(true, Some("nobody")), "user nobody nobody;\n");
        assert_eq!(worker_user_line(false, Some("nogroup")), "", "a user's nginx runs as that user");
        assert_eq!(worker_user_line(true, None), "");
        assert!(nobody_group().is_some_and(|g| !g.is_empty()), "this machine has a nobody user");
    }

    #[test]
    fn render_uses_persisted_ports_and_quotes_paths() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        fs::create_dir_all(home.join("nginx")).unwrap();
        let bin = Path::new("/nonexistent/nginx");
        assert!(render_gateway(home, bin).unwrap_err().contains("mux port"), "no persisted mux port, no config");
        fs::write(home.join("nginx/mux_port"), "30123\n").unwrap();
        fs::write(home.join("nginx/public_port"), "18444\n").unwrap();
        let conf = render_gateway(home, bin).unwrap();
        assert!(conf.contains("server 127.0.0.1:30123;"));
        assert!(conf.contains("listen 127.0.0.1:18444;") && !conf.contains("ssl"), "loopback is plain HTTP: {conf}");
        assert!(!conf.contains(" http2"), "an old nginx reads http2 on a plain listener as HTTP/2 only: {conf}");
        store_public_bind(home, "0.0.0.0").unwrap();
        let open = render_gateway(home, bin).unwrap();
        assert!(open.contains("listen 0.0.0.0:18444 ssl http2;") && open.contains("ssl_certificate "), "every other address keeps TLS: {open}");
        assert!(open.contains("    listen 127.0.0.1:18444;\n"), "loopback stays plain beside a wildcard bind: {open}");
        store_public_bind(home, "127.0.0.1").unwrap();
        assert!(conf.contains(&format!("include \"{}\";", home.join("nginx/allowlist.conf").display())));
        assert!(conf.contains("client_max_body_size 10m;"));
        assert!(conf.contains("deny all;") && conf.contains("goethe api allow add <address>"), "a denied address is told how to allow it");
        assert!(!conf.contains("{{"), "unfilled placeholder");
        assert!(!conf.contains(":30000"));
        let wait = |conf: &str| conf.split("proxy_read_timeout ").nth(1).and_then(|t| t.split('s').next()).and_then(|t| t.parse::<u64>().ok());
        assert!(wait(&conf).is_some_and(|w| w > UPSTREAM_TIMEOUT.as_secs()), "nginx outwaits the mux, so the mux answers a silent engine");
        let public = include_str!("../../../nginx/goethe_public.conf.tmpl").replace("{{READ_TIMEOUT}}", &read_timeout_s().to_string());
        assert_eq!(wait(&public), wait(&conf), "the public gateway waits as long");
    }

    #[test]
    fn private_writes_are_atomic_and_0600() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("x.conf");
        write_private(&p, b"one").unwrap();
        write_private(&p, b"two").unwrap();
        assert_eq!(fs::read_to_string(&p).unwrap(), "two");
        assert_eq!(fs::metadata(&p).unwrap().permissions().mode() & 0o777, 0o600);
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1, "no temp files left behind");
        private_dir(&dir.path().join("d"), true).unwrap();
        let mode = fs::metadata(dir.path().join("d")).unwrap().permissions().mode() & 0o777;
        assert!(mode == 0o700 || mode == 0o711);
    }

    static REAL_NGINX: Mutex<()> = Mutex::new(());

    #[test]
    fn respawn_reaps_workers_of_a_killed_master() {
        let Some(bin) = std::env::var_os("NGINX_BIN").map(PathBuf::from).filter(|p| p.is_file()) else {
            return;
        };
        let _serial = REAL_NGINX.lock().unwrap_or_else(|e| e.into_inner());
        let free = || std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        fs::create_dir_all(home.join("nginx")).unwrap();
        fs::write(home.join("nginx/mux_port"), format!("{}\n", free())).unwrap();
        fs::write(home.join("nginx/public_port"), format!("{}\n", free())).unwrap();
        write_configs(home, &bin).unwrap();
        spawn_private(home).unwrap();
        let master = verified_master(home).expect("our master is verified");
        let workers = crate::sys::children(master);
        assert!(!workers.is_empty());
        unsafe {
            libc::kill(master, libc::SIGKILL);
        }
        let deadline = Instant::now() + Duration::from_secs(5);
        while verified_master(home).is_some() && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(20));
        }
        assert!(workers.iter().all(|&w| proc_stat(w).is_some_and(|s| s.0 != 'Z')), "workers outlive the master");
        ensure_gateway_running(home).unwrap();
        let respawned = verified_master(home).expect("respawned master");
        assert_ne!(respawned, master);
        assert!(workers.iter().all(|&w| proc_stat(w).is_none_or(|s| s.0 == 'Z')), "orphans were stopped");
        assert!(gateway_listening(home));
        stop(home);
        assert_eq!(verified_master(home), None);
    }

    #[test]
    fn bind_is_validated_and_persisted() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        assert!(set_public_bind(home, "nope").unwrap_err().contains("invalid address"));
        assert!(set_public_bind(home, "192.0.2.77").unwrap_err().contains("not an address of this host"));
        assert!(is_local_address(IpAddr::V4(Ipv4Addr::LOCALHOST)) && is_local_address("127.0.0.2".parse().unwrap()));
        assert!(set_public_bind(home, "0.0.0.0").unwrap().contains("applies when goethed starts"));
        assert_eq!(public_bind(home), "0.0.0.0");
        assert_eq!(gateway_connect_addr(home), "127.0.0.1:8443".parse::<SocketAddr>().unwrap());
        set_public_bind(home, "::").unwrap();
        assert_eq!(gateway_connect_addr(home), "[::1]:8443".parse::<SocketAddr>().unwrap());
        let ip = |s: &str| s.parse::<IpAddr>().unwrap();
        assert!(binds_clash("127.0.0.1", ip("0.0.0.0")));
        assert!(binds_clash("0.0.0.0", ip("127.0.0.1")));
        assert!(!binds_clash("0.0.0.0", ip("0.0.0.0")));
        assert!(!binds_clash("127.0.0.1", ip("127.0.0.2")));
    }

    #[test]
    fn bind_change_between_addresses_hot_reloads() {
        let Some(bin) = std::env::var_os("NGINX_BIN").map(PathBuf::from).filter(|p| p.is_file()) else {
            return;
        };
        let _serial = REAL_NGINX.lock().unwrap_or_else(|e| e.into_inner());
        let free = || std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        let port = free();
        fs::create_dir_all(home.join("nginx")).unwrap();
        fs::write(home.join("nginx/mux_port"), format!("{}\n", free())).unwrap();
        fs::write(home.join("nginx/public_port"), format!("{port}\n")).unwrap();
        write_configs(home, &bin).unwrap();
        spawn_private(home).unwrap();
        let master = verified_master(home).expect("our master is verified");
        let msg = set_public_bind(home, "127.0.0.2").unwrap();
        assert!(msg.contains(&format!("listens on 127.0.0.2 port {port}")), "{msg}");
        assert_eq!(verified_master(home), Some(master), "a hot reload keeps the master");
        let conf = fs::read_to_string(home.join("nginx/goethe_gateway.conf")).unwrap();
        assert!(conf.contains(&format!("listen 127.0.0.2:{port}")) && !conf.contains("ssl"), "127.0.0.2 is loopback-range, plain HTTP: {conf}");
        assert!(TcpStream::connect(("127.0.0.2", port)).is_ok());
        assert!(TcpStream::connect(("127.0.0.1", port)).is_ok());
        assert!(conf.contains(&format!("listen 127.0.0.1:{port}")), "{conf}");
        assert_eq!(format_gateway_line(home), Some(format!("gateway: http://127.0.0.2:{port}")));
        stop(home);
        assert_eq!(verified_master(home), None);
    }

    #[test]
    fn an_interface_bind_follows_its_address_and_waits_on_loopback() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        fs::create_dir_all(home.join("nginx")).unwrap();
        fs::write(home.join("nginx/mux_port"), "30000\n").unwrap();
        fs::write(home.join("nginx/public_port"), "8443\n").unwrap();
        assert!(set_public_bind_interface(home, "wg 0").unwrap_err().contains("not a network interface name"));
        assert!(set_public_bind_interface(home, "nosuchif9").unwrap_err().contains("has no IPv4 address"));
        assert_eq!(bind_interface(home), None, "a refused interface changes nothing");
        store_bind(home, &BindSetting::Interface("nosuchif9".into())).unwrap();
        assert_eq!(bind_interface(home).as_deref(), Some("nosuchif9"));
        assert_eq!(public_bind(home), "127.0.0.1", "no address yet: loopback only");
        assert_eq!(bind_waiting(home).as_deref(), Some("nosuchif9"));
        let conf = render_gateway(home, Path::new("/bin/false")).unwrap();
        assert!(conf.contains("listen 127.0.0.1:8443") && !conf.contains("listen 0.0.0.0"), "{conf}");
        assert_eq!(bind_setting(home), BindSetting::Interface("nosuchif9".into()));
        store_public_bind(home, "0.0.0.0").unwrap();
        assert_eq!((bind_interface(home), public_bind(home)), (None, "0.0.0.0".to_string()), "an address replaces the interface");
        assert_eq!(bind_waiting(home), None);
        store_bind(home, &BindSetting::Interface("lo".into())).unwrap();
        assert_eq!(public_bind(home), "127.0.0.1", "loopback addresses are never a network to follow");
    }

    #[test]
    fn scheme_for_is_http_on_loopback_and_https_otherwise() {
        let loopback = ["127.0.0.1", "127.0.0.2", "127.255.255.255", "::1"];
        for addr in loopback {
            assert_eq!(scheme_for(addr.parse().unwrap()), "http", "{addr} is loopback");
        }
        let non_loopback = ["0.0.0.0", "::", "100.64.1.7", "192.168.1.5", "8.8.8.8", "2001:db8::1"];
        for addr in non_loopback {
            assert_eq!(scheme_for(addr.parse().unwrap()), "https", "{addr} is not loopback and must stay TLS");
        }
    }

    #[test]
    fn gateway_scheme_follows_the_address_local_clients_connect_to() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        fs::create_dir_all(home.join("nginx")).unwrap();
        assert_eq!(gateway_scheme(home), "http", "default bind is loopback");
        store_public_bind(home, "0.0.0.0").unwrap();
        assert_eq!(gateway_scheme(home), "http", "a wildcard bind is reached on 127.0.0.1, which is plain");
        store_public_bind(home, "192.168.1.5").unwrap();
        assert_eq!(gateway_scheme(home), "https");
    }

    #[test]
    fn loopback_is_plain_beside_every_other_bind() {
        assert_eq!(loopback_listens("127.0.0.1".parse().unwrap(), 8443), "");
        assert_eq!(loopback_listens("127.0.0.2".parse().unwrap(), 8443), "    listen 127.0.0.1:8443;");
        assert_eq!(loopback_listens("0.0.0.0".parse().unwrap(), 8443), "    listen 127.0.0.1:8443;");
        assert_eq!(loopback_listens("192.168.1.5".parse().unwrap(), 8443), "    listen 127.0.0.1:8443;");
        assert_eq!(loopback_listens("::".parse().unwrap(), 8443), "    listen 127.0.0.1:8443;\n    listen [::1]:8443;");
    }

    #[test]
    fn a_vpn_address_keeps_a_loopback_listen() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        fs::create_dir_all(home.join("nginx")).unwrap();
        fs::write(home.join("nginx/mux_port"), "30000\n").unwrap();
        fs::write(home.join("nginx/public_port"), "8443\n").unwrap();
        store_public_bind(home, "100.64.1.7").unwrap();
        let conf = render_gateway(home, Path::new("/bin/false")).unwrap();
        assert!(conf.contains("listen 100.64.1.7:8443"), "{conf}");
        assert!(conf.contains("listen 127.0.0.1:8443"), "{conf}");
    }

    #[test]
    fn foreign_processes_are_never_verified() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        fs::create_dir_all(home.join("nginx")).unwrap();
        fs::write(home.join("nginx/nginx.pid"), format!("{}\n", std::process::id())).unwrap();
        assert_eq!(verified_master(home), None, "the test runner is not our nginx");
        fs::write(home.join("nginx/nginx.pid"), "1\n").unwrap();
        assert_eq!(verified_master(home), None);
        assert!(!cmdline_has_prefix(std::process::id() as i32, &home.join("nginx")));
        let (state, pgrp, start) = proc_stat(std::process::id() as i32).unwrap();
        assert!(state != 'Z' && pgrp > 0 && start > 0);
    }

    #[tokio::test]
    async fn gateway_tls_accepts_its_certificate_and_rejects_wrong_hosts_and_untrusted_peers() {
        use std::sync::Arc;
        use tokio_rustls::rustls::{self, pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer, ServerName}};
        let dir = tempfile::tempdir().unwrap();
        let other = tempfile::tempdir().unwrap();
        ensure_certs(dir.path()).unwrap();
        self_signed(&other.path().join("k"), &other.path().join("c"), true, 1, "other", &["subjectAltName=DNS:localhost"]).unwrap();
        let der = |args: &[&str], path: &Path| {
            let out = Command::new("openssl").args(args).arg(path).output().unwrap();
            assert!(out.status.success());
            out.stdout
        };
        let cert = CertificateDer::from(der(&["x509", "-outform", "DER", "-in"], &tls_cert_path(dir.path())));
        let untrusted = CertificateDer::from(der(&["x509", "-outform", "DER", "-in"], &other.path().join("c")));
        let key = PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(der(&["pkcs8", "-topk8", "-nocrypt", "-outform", "DER", "-in"], &tls_key_path(dir.path()))));
        let server = Arc::new(rustls::ServerConfig::builder().with_no_client_auth().with_single_cert(vec![cert.clone()], key).unwrap());
        for (trusted, name, accepted) in [
            (Some(cert.clone()), "localhost", true),
            (Some(cert.clone()), "127.0.0.1", true),
            (Some(cert.clone()), "::1", true),
            (Some(cert.clone()), "wrong.example", false),
            (Some(cert.clone()), "192.0.2.1", false),
            (Some(untrusted), "localhost", false),
            (None, "localhost", false),
        ] {
            let mut roots = rustls::RootCertStore::empty();
            if let Some(c) = trusted {
                roots.add(c).unwrap();
            } else {
                roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
            }
            let client = Arc::new(rustls::ClientConfig::builder().with_root_certificates(roots).with_no_client_auth());
            let (a, b) = tokio::io::duplex(65536);
            let server = server.clone();
            let task = tokio::spawn(async move {
                let _ = tokio_rustls::TlsAcceptor::from(server).accept(b).await;
            });
            let result = tokio::time::timeout(std::time::Duration::from_secs(10),
                tokio_rustls::TlsConnector::from(client).connect(ServerName::try_from(name.to_string()).unwrap(), a)).await.unwrap();
            assert_eq!(result.is_ok(), accepted, "{name}: {:?}", result.as_ref().err());
            drop(result);
            task.abort();
        }
    }

    #[test]
    fn the_certificate_names_loopback_and_accepts_extra_hosts() {
        let san = san_extension(&["localhost".to_string(), "127.0.0.1".to_string(), "::1".to_string(), "box".to_string()]);
        assert_eq!(san, "subjectAltName=DNS:localhost,IP:127.0.0.1,IP:::1,DNS:box");
        let names = tls_names();
        assert!(names.contains(&"localhost".to_string()) && names.contains(&"127.0.0.1".to_string()));
        assert!(names.iter().all(|n| !n.trim().is_empty()));
        if let Some(addrs) = interface_addrs() {
            for a in addrs {
                match a.ip {
                    IpAddr::V4(v4) if v4.is_link_local() => {}
                    IpAddr::V6(v6) if v6.is_unicast_link_local() => {}
                    ip => assert!(names.contains(&ip.to_string()), "missing iface IP {ip} in {names:?}"),
                }
            }
        }
        std::env::set_var("GOETHE_TLS_NAMES", "pod-8443.proxy.runpod.net, ,");
        assert!(tls_names().contains(&"pod-8443.proxy.runpod.net".to_string()), "blank entries dropped");
        std::env::remove_var("GOETHE_TLS_NAMES");
    }
}
