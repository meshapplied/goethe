// StateSnapshot (goethe.snapshot.v1) for the platform heartbeat, built from local state only and free of secrets.

use crate::client::link::clean_text;
use goethe_proto::{NodePrivate, PrivateApi, PrivateGateway, PrivateGpu};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::Path;

const MAX_INSTALLED: usize = 512;
const MAX_APIS: usize = 256;
const MAX_LOADED: usize = 128;
const MAX_ADDRESSES: usize = 64;
const MAX_GPUS: usize = 64;
const LIVE_STATUSES: &str = "('STARTING', 'RUNNING', 'RESTARTING', 'DRAINING', 'STOPPING')";

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct StateSnapshot {
    pub schema: u32,
    pub sent_at: String,
    pub reason: String,
    pub node: Node,
    pub network: Network,
    pub gpus: Vec<Gpu>,
    pub models: Models,
    pub apis: Vec<Api>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<crate::usage_log::Report>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub errors: Vec<crate::errcode::Event>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub remote: Option<goethe_proto::Remote>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub directory: Option<Directory>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub features: BTreeMap<String, u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub private: Option<goethe_proto::Envelope>,
    #[serde(skip)]
    pub node_private: NodePrivate,
}

#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
pub struct Directory {
    pub entry_b64: String,
    pub sig_b64: String,
    pub seq: u64,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct Node {
    pub goethe_version: String,
    pub os: String,
    pub kernel: String,
    pub uptime_s: u64,
    pub environment: Environment,
    pub daemon: Daemon,
    pub install_channel: String,
    pub cpu_class: Option<String>,
    pub driver: Option<String>,
    pub cuda: Option<String>,
}

#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
pub struct Environment {
    pub kind: String,
    pub cloud: Option<String>,
    pub container: Option<String>,
    pub virt: Option<String>,
    pub form_factor: Option<String>,
}

#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
pub struct Daemon {
    pub started_at: String,
    pub gateway_running: bool,
}

pub use goethe_proto::PrivateAddress as Address;

#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
pub struct Network {
    pub scopes: Vec<String>,
    pub gateway: Gateway,
}

#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
pub struct Gateway {
    pub port: u16,
    pub waiting: bool,
    pub(crate) public: Option<PublicGateway>,
}

#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
pub(crate) struct PublicGateway {
    pub port: u16,
    pub until: String,
}

#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
pub struct Gpu {
    pub index: u32,
    #[serde(skip)]
    pub uuid: Option<String>,
    #[serde(skip)]
    pub pci_bus_id: Option<String>,
    pub name: String,
    pub sm: String,
    pub backend: String,
    pub arch: Option<String>,
    pub memory: String,
    pub system_memory_mb: Option<u64>,
    pub vram_total_mb: u64,
    pub vram_used_mb: u64,
    pub vram_goethe_mb: u64,
    pub vram_foreign_mb: u64,
    pub mem_util_pct: Option<u32>,
    pub allowed: bool,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct Models {
    pub installed: Vec<Installed>,
    pub loaded: Vec<Loaded>,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct Installed {
    pub id: String,
    pub custom: bool,
    pub disk_gb: f64,
    pub runtime: String,
}

#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
pub struct Api {
    pub id: String,
    #[serde(skip)]
    pub name: String,
    pub prefix: String,
    pub models: Option<Vec<String>>,
    pub expires: Option<String>,
    pub admin: bool,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct Loaded {
    pub instance_id: String,
    pub model_id: String,
    pub custom: bool,
    pub runtime_version: Option<String>,
    pub load_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kv_cache_pct: Option<f64>,
    pub gpus: Vec<u32>,
    pub tp_size: u32,
    pub ctx: u64,
    pub max_conc: u64,
    pub status: String,
    pub port: u16,
    pub in_flight: u64,
}

pub struct Collector {
    pub daemon_started_at: String,
    reporting_env: Option<String>,
}

impl Collector {
    pub fn new(daemon_started_at: String) -> Collector {
        Collector { daemon_started_at, reporting_env: std::env::var(crate::errcode::REPORTS_OFF).ok() }
    }

    #[cfg(test)]
    pub(crate) fn fixture(daemon_started_at: String) -> Collector {
        Collector { daemon_started_at, reporting_env: None }
    }

    pub fn build(&mut self, home: &Path, reason: &str, reported_public_ip: Option<&str>) -> StateSnapshot {
        // Every part is best effort: one that cannot be read comes out empty instead of failing the heartbeat. The hostname, key names, addresses, gateway URL and bind, and GPU ids go only into the sealed `private` envelope.
        let root = crate::host::sysroot();
        let read = |rel: &str| std::fs::read_to_string(root.join(rel)).unwrap_or_default();
        let con = crate::db::open(home).ok();
        let creds = crate::client::link::load_credentials(home).ok().flatten();
        let gateway_running = crate::nginx::format_gateway_line(home).is_some();
        let found = addresses();
        let open = public_open(&crate::nginx::public_bind(home), gateway_running, crate::public_share::active(home).is_some(), &found);
        let public_ip = if open { public_ip(&found, reported_public_ip) } else { None };
        let addresses = if open { found } else { found.into_iter().filter(|a| a.scope != "public").collect() };
        let (gateway, private_gateway) = gateway(home, &addresses, public_ip.as_deref());
        let profile = crate::hw::load_hardware_state(home).ok();
        let host = profile.as_ref().and_then(|p| p.host.as_ref());
        let catalog = crate::registry::catalog_ids(home);
        let models = match &con {
            Some(c) => {
                let installed = self.installed(c, home, catalog.as_ref());
                let loaded = loaded(c, home, &installed, catalog.as_ref());
                Models { installed, loaded }
            }
            None => Models { installed: Vec::new(), loaded: Vec::new() },
        };
        let gpus = con.as_ref().map(|c| gpus(c, home, profile.as_ref())).unwrap_or_default();
        let scopes: BTreeSet<String> = addresses.iter().map(|a| a.scope.clone()).collect();
        let apis = con.as_ref().map(apis).unwrap_or_default();
        let mut snap = StateSnapshot {
            schema: 1,
            sent_at: now_rfc3339(),
            reason: reason.to_string(),
            node: Node {
                goethe_version: env!("CARGO_PKG_VERSION").to_string(),
                os: clean_text(&os_name(&read), 128),
                kernel: clean_text(&kernel_release(&read), 128),
                uptime_s: uptime(&read),
                environment: environment(&root),
                daemon: Daemon {
                    started_at: self.daemon_started_at.clone(),
                    gateway_running,
                },
                install_channel: install_channel(&crate::update::pkg_base_url_in(home), env!("CARGO_PKG_VERSION"), cfg!(debug_assertions)).to_string(),
                cpu_class: host.map(|h| clean_text(&h.cpu.model, 128)).filter(|m| !m.is_empty()),
                driver: host.and_then(|h| h.nvidia_driver.as_deref()).map(|v| clean_text(v, 32)).filter(|v| !v.is_empty()),
                cuda: host.and_then(|h| h.cuda_driver.as_deref()).map(|v| clean_text(v, 32)).filter(|v| !v.is_empty()),
            },
            node_private: NodePrivate {
                hostname: crate::client::link::hostname(),
                addresses: addresses.clone(),
                gateway: private_gateway,
                gpus: gpus.iter().map(|g| PrivateGpu { index: g.index, uuid: g.uuid.clone(), pci_bus_id: g.pci_bus_id.clone() }).collect(),
                apis: apis.iter().map(|a| PrivateApi { id: a.id.clone(), name: a.name.clone() }).collect(),
            },
            network: Network { scopes: scopes.into_iter().collect(), gateway },
            gpus,
            models,
            apis,
            usage: con.as_ref().and_then(crate::usage_log::report),
            errors: if crate::errcode::reports_off_with_env(home, self.reporting_env.as_deref()) { Vec::new() } else { con.as_ref().map(|c| crate::errcode::pending(home, &crate::errcode::sent_to(c))).unwrap_or_default() },
            remote: creds.as_ref().map(|_| crate::client::remote::status(home)),
            directory: creds.as_ref().and_then(|c| crate::client::seal_key::directory_field(home, &c.node_id, &c.workspace.id)),
            features: con.as_ref().map(crate::features::pending).unwrap_or_default(),
            private: None,
        };
        if let Some(c) = &creds {
            crate::client::private::seal(home, &c.node_id, &c.workspace.id, &mut snap);
        }
        snap
    }

    fn installed(&mut self, con: &rusqlite::Connection, home: &Path, catalog: Option<&HashSet<String>>) -> Vec<Installed> {
        // Id, whether it is the user's own model, the same size goethe models shows in its DISK column, and the runtime from the model card.
        let rows: Vec<(String, String)> = con
            .prepare("SELECT model_id, local_path FROM installed_models ORDER BY model_id")
            .and_then(|mut s| s.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?.collect())
            .unwrap_or_default();
        let disk = crate::models::disk_gb_by_model(con);
        rows.iter()
            .take(MAX_INSTALLED)
            .map(|(id, local)| {
                let dir = home.join(local);
                let disk_gb = disk.get(id).map(|gb| (gb.max(0.0) * 10.0).round() / 10.0).unwrap_or(0.0);
        let runtime = std::fs::read_to_string(dir.join("goethe_card.toml"))
                    .ok()
                    .and_then(|t| toml::from_str::<toml::Value>(&t).ok())
                    .and_then(|c| c.get("runtime").and_then(|v| v.as_str()).map(str::to_string))
                    .map(|r| clean_text(&r, 32))
                    .filter(|r| !r.is_empty())
                    .unwrap_or_else(|| "sglang".to_string());
                Installed { id: clean_text(id, 200), custom: custom(id, catalog), disk_gb, runtime }
            })
            .collect()
    }
}

fn custom(id: &str, catalog: Option<&HashSet<String>>) -> bool {
    // Not a catalog model: a folder or repo of the user's own. Without a verified catalog to compare, every model counts as custom.
    catalog.is_none_or(|c| !c.contains(id))
}

fn install_channel(pkg_url: &str, version: &str, debug_build: bool) -> &'static str {
    // local for a debug build or a package tree on this machine, dev for a prerelease or another package host, else stable.
    if debug_build || pkg_url.starts_with("file://") || pkg_url.starts_with("http://") {
        "local"
    } else if version.contains('-') || pkg_url.trim_end_matches('/') != crate::update::DEFAULT_PKG_URL {
        "dev"
    } else {
        "stable"
    }
}

fn runtime_version(home: &Path, runtime: &str) -> Option<String> {
    // The engine version this node runs a model on: the installed Python package, or the llama.cpp release goethe pins.
    let v = match runtime {
        "goethe-engine" => crate::pyenv::engine_installed(home),
        "sglang" => crate::pyenv::site_packages(home).and_then(|site| crate::pyenv::dist_version(&site, "sglang")),
        "llama.cpp" => Some(crate::engines::llama_cpp::TAG.to_string()),
        _ => None,
    };
    v.map(|v| clean_text(&v, 32)).filter(|v| !v.is_empty())
}

fn public_open(bind: &str, gateway_running: bool, sharing: bool, addresses: &[Address]) -> bool {
    // The public address is reported only while clients can reach it: a public share, or the gateway on every interface or on a public address.
    sharing || (gateway_running && (matches!(bind, "0.0.0.0" | "::") || addresses.iter().any(|a| a.ip == bind && a.scope == "public")))
}

pub fn public_ip(addresses: &[Address], reported: Option<&str>) -> Option<String> {
    // A public IPv4 on an interface first, else the address the platform saw in its last heartbeat reply; never a third party.
    if let Some(a) = addresses.iter().find(|a| a.scope == "public" && a.ip.parse::<Ipv4Addr>().is_ok()) {
        return Some(a.ip.clone());
    }
    reported.and_then(|r| r.parse::<IpAddr>().ok()).filter(|ip| scope_of(*ip, false) == "public").map(|ip| ip.to_string())
}

pub fn now_rfc3339() -> String {
    chrono::Utc::now().format("%Y-%m-%dT%H:%M:%SZ").to_string()
}

#[cfg_attr(target_os = "macos", allow(dead_code))]
fn parse_uptime(text: &str) -> u64 {
    text.split_whitespace().next().and_then(|s| s.parse::<f64>().ok()).map(|f| f.max(0.0) as u64).unwrap_or(0)
}

pub fn scope_of(ip: IpAddr, tunnel: bool) -> &'static str {
    // loopback, vpn (tunnel interfaces, CGNAT 100.64/10 and Tailscale's fd7a:115c:a1e0::/48), private, else public.
    if ip.is_loopback() {
        return "loopback";
    }
    match ip {
        IpAddr::V4(v4) => {
            let o = v4.octets();
            if tunnel || (o[0] == 100 && (64..128).contains(&o[1])) {
                "vpn"
            } else if v4.is_private() || v4.is_link_local() {
                "private"
            } else {
                "public"
            }
        }
        IpAddr::V6(v6) => {
            let s = v6.segments();
            if tunnel || (s[0] == 0xfd7a && s[1] == 0x115c && s[2] == 0xa1e0) {
                "vpn"
            } else if (s[0] & 0xfe00) == 0xfc00 || (s[0] & 0xffc0) == 0xfe80 {
                "private"
            } else {
                "public"
            }
        }
    }
}

fn addresses() -> Vec<Address> {
    // Addresses on this host's interfaces without link-local ones and container or VM bridges.
    let routes = crate::netif::routes();
    let ifaces = crate::netif::interfaces(&routes);
    let bridges: HashSet<&str> = ifaces.iter().filter(|i| i.virtual_bridge).map(|i| i.name.as_str()).collect();
    let mut out: Vec<Address> = Vec::new();
    for a in crate::nginx::interface_addrs().unwrap_or_default() {
        let link_local = match a.ip {
            IpAddr::V4(v4) => v4.is_link_local() || v4.is_unspecified(),
            IpAddr::V6(v6) => (v6.segments()[0] & 0xffc0) == 0xfe80 || v6.is_unspecified(),
        };
        if link_local || bridges.contains(a.name.as_str()) || !crate::netif::valid_name(&a.name) {
            continue;
        }
        let tunnel = a.name != "lo" && crate::netif::is_tunnel(&a.name);
        let ip = a.ip.to_string();
        if out.iter().any(|o| o.ip == ip && o.interface == a.name) {
            continue;
        }
        out.push(Address { scope: scope_of(a.ip, tunnel).to_string(), ip, interface: a.name, tunnel });
        if out.len() >= MAX_ADDRESSES {
            break;
        }
    }
    out
}

fn gateway(home: &Path, addresses: &[Address], public_ip: Option<&str>) -> (Gateway, PrivateGateway) {
    // The gateway's port and state in clear; where clients reach it (the bound address, or the best one for a wildcard bind) and the public URL sealed.
    let bind = crate::nginx::public_bind(home);
    let port = crate::nginx::public_port_u16(home);
    let share = crate::public_share::active(home);
    let plain = Gateway {
        port,
        waiting: crate::nginx::bind_waiting(home).is_some(),
        public: share.as_ref().map(|p| PublicGateway {
            port: p.port,
            until: chrono::DateTime::from_timestamp(p.until, 0).map(|d| d.to_rfc3339_opts(chrono::SecondsFormat::Secs, true)).unwrap_or_default(),
        }),
    };
    let private = PrivateGateway {
        url: gateway_url(&bind, port, addresses),
        interface: crate::nginx::bind_interface(home),
        bind,
        public_url: share.and_then(|p| public_ip.and_then(|ip| ip.parse::<Ipv4Addr>().ok()).map(|ip| format!("https://{ip}:{}/v1", p.port))),
    };
    (plain, private)
}

fn gateway_url(bind: &str, port: u16, addresses: &[Address]) -> String {
    let rank = |s: &str| ["vpn", "private", "public"].iter().position(|x| *x == s);
    let ip = match bind.parse::<IpAddr>() {
        Ok(ip) if ip.is_unspecified() => addresses
            .iter()
            .filter(|a| a.ip.parse::<Ipv4Addr>().is_ok())
            .filter_map(|a| rank(&a.scope).map(|r| (r, a)))
            .min_by_key(|(r, _)| *r)
            .and_then(|(_, a)| a.ip.parse().ok())
            .unwrap_or(IpAddr::V4(Ipv4Addr::LOCALHOST)),
        Ok(ip) => ip,
        Err(_) => IpAddr::V4(Ipv4Addr::LOCALHOST),
    };
    let scheme = crate::nginx::scheme_for(ip);
    format!("{scheme}://{}/v1", SocketAddr::new(ip, port))
}

pub fn environment(root: &Path) -> Environment {
    let env = crate::host::probe_environment(0);
    let dmi = |f: &str| std::fs::read_to_string(root.join("sys/class/dmi/id").join(f)).map(|s| s.trim().to_string()).unwrap_or_default();
    let hypervisor = std::fs::read_to_string(root.join("proc/cpuinfo"))
        .unwrap_or_default()
        .lines()
        .any(|l| l.starts_with("flags") && l.split_whitespace().any(|f| f == "hypervisor"));
    let mut out = classify_environment(env.container.as_deref(), &env.cloud, &dmi("sys_vendor"), &dmi("product_name"), hypervisor);
    out.form_factor = form_factor();
    out
}

fn form_factor() -> Option<String> {
    // laptop or desktop on a Mac (a battery means a MacBook); other hosts send none.
    #[cfg(target_os = "macos")]
    return crate::apple::form_factor().map(str::to_string);
    #[cfg(not(target_os = "macos"))]
    None
}

fn classify_environment(container: Option<&str>, cloud: &str, vendor: &str, product: &str, hypervisor: bool) -> Environment {
    // kind from container, cloud and virtualization markers; container kubernetes is reported as k8s.
    let all = format!("{vendor} {product}").to_ascii_lowercase();
    let virt = if all.contains("kvm") || all.contains("qemu") || vendor == "Amazon EC2" || product == "Google Compute Engine" {
        Some("kvm")
    } else if all.contains("vmware") {
        Some("vmware")
    } else if vendor == "Microsoft Corporation" && product == "Virtual Machine" {
        Some("hyperv")
    } else if all.contains("xen") || all.contains("hvm domu") {
        Some("xen")
    } else if all.contains("virtualbox") {
        Some("virtualbox")
    } else if hypervisor {
        Some("unknown")
    } else {
        None
    };
    let cloud = (!cloud.is_empty() && cloud != "none").then(|| clean_text(cloud, 32));
    let container = container.map(|c| if c == "kubernetes" { "k8s".to_string() } else { clean_text(c, 32) });
    let kind = match (&container, &cloud, virt) {
        (Some(_), _, _) => "container",
        (None, Some(_), Some(_)) => "cloud_vm",
        (None, None, Some(_)) => "vm",
        _ => "bare_metal",
    };
    Environment { kind: kind.to_string(), cloud, container, virt: virt.map(str::to_string), form_factor: None }
}

fn gpus(con: &rusqlite::Connection, home: &Path, profile: Option<&crate::hw::HardwareState>) -> Vec<Gpu> {
    // gpu_policy::list_rows (live usage) joined with the profile (UUID, unified memory) and NVML PCI bus ids; empty when the GPU does not answer.
    let Ok(rows) = crate::gpu_policy::list_rows(con, home) else {
        return Vec::new();
    };
    let nvml = if cfg!(target_os = "macos") { None } else { crate::nvidia_driver::nvml().ok() };
    let system_mb = crate::sys::memory().total_kb / 1024;
    rows.into_iter()
        .take(MAX_GPUS)
        .map(|r| {
            let pci = nvml
                .as_ref()
                .and_then(|n| n.device_by_index(r.index).ok())
                .and_then(|d| d.pci_info().ok())
                .map(|p| short_bus_id(&p.bus_id));
            gpu_entry(&r, profile.and_then(|p| p.gpus.iter().find(|g| g.index == r.index)), pci, system_mb)
        })
        .collect()
}

fn gpu_entry(r: &crate::gpu_policy::GpuListRow, state: Option<&crate::hw::GpuState>, pci: Option<String>, system_mb: u64) -> Gpu {
    // One GPU as the platform shows it: what kind it is, and only the identifiers and numbers that kind has.
    use crate::gpu_kind::{Backend, arch_label, is_unified};
    let backend = Backend::of(&r.compute_capability);
    let unified = backend == Backend::Metal || state.is_some_and(is_unified);
    let uuid = state.map(|g| clean_text(&g.uuid, 64)).filter(|u| backend != Backend::Metal && !u.is_empty());
    Gpu {
        index: r.index,
        uuid,
        pci_bus_id: pci.filter(|p| !p.is_empty()),
        name: clean_text(&r.name, 128),
        sm: platform_sm(&r.compute_capability),
        backend: backend.id().to_string(),
        arch: arch_label(&r.compute_capability).map(|a| clean_text(&a, 32)),
        memory: if unified { "unified" } else { "dedicated" }.to_string(),
        system_memory_mb: unified.then_some(system_mb).filter(|&mb| mb > 0),
        vram_total_mb: r.vram_total_mb,
        vram_used_mb: r.managed_mb + r.foreign_mb,
        vram_goethe_mb: r.managed_mb,
        vram_foreign_mb: r.foreign_mb,
        mem_util_pct: r.memory_util_percent,
        allowed: r.status == "ALLOWED",
    }
}

fn os_name(read: &dyn Fn(&str) -> String) -> String {
    #[cfg(target_os = "macos")]
    {
        let _ = read;
        format!("macOS {}", crate::sys::sysctl_text("kern.osproductversion").unwrap_or_default())
    }
    #[cfg(not(target_os = "macos"))]
    crate::host::os_release_name(&read("etc/os-release"))
}

fn kernel_release(read: &dyn Fn(&str) -> String) -> String {
    #[cfg(target_os = "macos")]
    {
        let _ = read;
        crate::sys::sysctl_text("kern.osrelease").unwrap_or_default()
    }
    #[cfg(not(target_os = "macos"))]
    read("proc/sys/kernel/osrelease")
}

fn uptime(read: &dyn Fn(&str) -> String) -> u64 {
    // Seconds since boot: /proc/uptime, or on macOS now minus kern.boottime.
    #[cfg(target_os = "macos")]
    {
        let _ = read;
        let now = crate::sys::unix_secs();
        crate::sys::boot_epoch().map_or(0, |boot| u64::try_from(now - boot).unwrap_or(0))
    }
    #[cfg(not(target_os = "macos"))]
    parse_uptime(&read("proc/uptime"))
}

fn platform_sm(cc: &str) -> String {
    // The platform takes NVIDIA capabilities like 12.0; a Mac's "metal" goes as empty, which it reads as none.
    if cc.chars().all(|c| c.is_ascii_digit() || c == '.') { clean_text(cc, 8) } else { String::new() }
}

fn short_bus_id(raw: &str) -> String {
    // NVML's 00000000:01:00.0 in the usual 0000:01:00.0 form, lowercase.
    let s = clean_text(raw, 32).to_ascii_lowercase();
    match s.split_once(':') {
        Some((domain, rest)) if domain.len() == 8 && domain.starts_with("0000") => format!("{}:{rest}", &domain[4..]),
        _ => s,
    }
}

fn loaded(con: &rusqlite::Connection, home: &Path, installed: &[Installed], catalog: Option<&HashSet<String>>) -> Vec<Loaded> {
    // Live instances only (tombstones stay local); engine keys and command lines are never read. The KV cache use is the last gauge the platform stream polled, never a new probe.
    let sql = format!(
        "SELECT instance_id, model_id, gpu_indices, ctx_len, max_conc, status, internal_port, load_ms FROM loaded_instances WHERE status IN {LIVE_STATUSES} ORDER BY rowid"
    );
    type Row = (String, String, String, i64, i64, String, i64, Option<i64>);
    let rows: Vec<Row> = con
        .prepare(&sql)
        .and_then(|mut s| s.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?, r.get(5)?, r.get(6)?, r.get(7)?)))?.collect())
        .unwrap_or_default();
    let mut versions: BTreeMap<String, Option<String>> = BTreeMap::new();
    rows.into_iter()
        .take(MAX_LOADED)
        .map(|(id, model, gpus, ctx, conc, status, port, load_ms)| {
            let gpus: Vec<u32> = gpus.split(',').filter_map(|g| g.trim().parse().ok()).collect();
            let runtime = installed.iter().find(|i| i.id == model).map_or("sglang", |i| i.runtime.as_str());
            let runtime_version = versions.entry(runtime.to_string()).or_insert_with(|| runtime_version(home, runtime)).clone();
            Loaded {
                custom: custom(&model, catalog),
                runtime_version,
                load_ms: load_ms.and_then(|ms| u64::try_from(ms).ok()),
                kv_cache_pct: crate::client::kv_cache_pct(&id),
                in_flight: crate::inflight::instance_count(&id) as u64,
                instance_id: clean_text(&id, 128),
                model_id: clean_text(&model, 200),
                tp_size: gpus.len().max(1) as u32,
                gpus,
                ctx: ctx.max(0) as u64,
                max_conc: conc.max(0) as u64,
                status: clean_text(&status, 16),
                port: u16::try_from(port).unwrap_or(0),
            }
        })
        .collect()
}

fn apis(con: &rusqlite::Connection) -> Vec<Api> {
    // Inventory only: id, name, prefix, scope, expiry. The raw token never leaves the node.
    con.prepare("SELECT key_id, name, raw_prefix, model_scope, expires_at, is_admin FROM api_keys ORDER BY created_at")
        .and_then(|mut s| {
            s.query_map([], |r| {
                let scope: Option<String> = r.get(3)?;
                Ok(Api {
                    id: clean_text(&r.get::<_, String>(0)?, 64),
                    name: clean_text(&r.get::<_, String>(1)?, 64),
                    prefix: clean_text(&r.get::<_, Option<String>>(2)?.unwrap_or_default(), 32),
                    models: scope
                        .map(|m| m.split(',').map(str::trim).filter(|x| !x.is_empty()).map(|x| clean_text(x, 200)).collect::<Vec<_>>())
                        .filter(|m| !m.is_empty()),
                    expires: r.get::<_, Option<String>>(4)?.map(|e| clean_text(&e, 40)).filter(|e| !e.is_empty()),
                    admin: r.get::<_, i64>(5)? != 0,
                })
            })?
            .collect()
        })
        .map(|mut v: Vec<Api>| {
            v.truncate(MAX_APIS);
            v
        })
        .unwrap_or_default()
}

pub fn encode(s: &StateSnapshot) -> Result<Vec<u8>, String> {
    encode_sent(s).map(|(data, _)| data)
}

pub fn encode_sent(s: &StateSnapshot) -> Result<(Vec<u8>, Option<i64>), String> {
    // JSON within the 256 KB limit, and the end of the usage rows it still carries; an oversize snapshot drops installed models first, then halves the usage rows (older minutes kept, so the cursor still moves), then everything but the node.
    let mut s = s.clone();
    let mut stripped = false;
    loop {
        let data = serde_json::to_vec(&s).map_err(|e| e.to_string())?;
        if data.len() <= crate::client::api::MAX_SNAPSHOT_BYTES {
            return Ok((data, s.usage.as_ref().map(|u| u.to)));
        }
        if !s.models.installed.is_empty() {
            s.models.installed.clear();
        } else if let Some(u) = s.usage.as_mut() {
            if !u.halve() {
                s.usage = None;
            }
        } else if !stripped {
            stripped = true;
            s.private = None;
            s.models.loaded.clear();
            s.gpus.clear();
            s.apis.clear();
        } else {
            return Err("the snapshot does not fit in 256 KB".to_string());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v4(s: &str) -> IpAddr {
        s.parse().unwrap()
    }

    #[test]
    fn scopes_are_classified() {
        assert_eq!(scope_of(v4("127.0.0.1"), false), "loopback");
        assert_eq!(scope_of(v4("::1"), false), "loopback");
        assert_eq!(scope_of(v4("100.64.1.9"), false), "vpn");
        assert_eq!(scope_of(v4("10.8.0.2"), true), "vpn");
        assert_eq!(scope_of(v4("fd7a:115c:a1e0::1"), false), "vpn");
        assert_eq!(scope_of(v4("192.168.1.5"), false), "private");
        assert_eq!(scope_of(v4("172.16.0.1"), false), "private");
        assert_eq!(scope_of(v4("fd00::1"), false), "private");
        assert_eq!(scope_of(v4("203.0.113.5"), false), "public");
        assert_eq!(scope_of(v4("100.128.0.1"), false), "public");
        assert_eq!(scope_of(v4("2001:db8::1"), false), "public");
    }

    #[test]
    fn environments_are_classified() {
        let k = |c: Option<&str>, cloud: &str, v: &str, p: &str, h: bool| classify_environment(c, cloud, v, p, h);
        assert_eq!(k(None, "none", "Supermicro", "X13", false).kind, "bare_metal");
        let e = k(Some("kubernetes"), "runpod", "", "", true);
        assert_eq!((e.kind.as_str(), e.container.as_deref(), e.cloud.as_deref()), ("container", Some("k8s"), Some("runpod")));
        let e = k(None, "aws", "Amazon EC2", "g6.xlarge", true);
        assert_eq!((e.kind.as_str(), e.virt.as_deref()), ("cloud_vm", Some("kvm")));
        let e = k(None, "none", "QEMU", "Standard PC (Q35 + ICH9, 2009)", true);
        assert_eq!((e.kind.as_str(), e.virt.as_deref(), e.cloud), ("vm", Some("kvm"), None));
        assert_eq!(k(None, "lambda", "Lambda", "Vector", false).kind, "bare_metal");
    }

    #[test]
    fn gateway_url_picks_a_reachable_address_for_a_wildcard_bind() {
        let a = |ip: &str, scope: &str| Address { ip: ip.into(), interface: "x".into(), scope: scope.into(), tunnel: false };
        let addrs = vec![a("127.0.0.1", "loopback"), a("203.0.113.5", "public"), a("192.168.1.5", "private"), a("100.64.1.9", "vpn")];
        assert_eq!(gateway_url("0.0.0.0", 8080, &addrs), "https://100.64.1.9:8080/v1");
        assert_eq!(gateway_url("10.0.0.2", 8080, &addrs), "https://10.0.0.2:8080/v1");
        assert_eq!(gateway_url("0.0.0.0", 8080, &[]), "http://127.0.0.1:8080/v1", "a wildcard bind still serves loopback in plain HTTP");
        assert_eq!(gateway_url("::1", 8443, &[]), "http://[::1]:8443/v1", "loopback is plain HTTP");
        assert_eq!(gateway_url("127.0.0.1", 8443, &addrs), "http://127.0.0.1:8443/v1");
        assert_eq!(gateway_url("not an address", 8443, &[]), "http://127.0.0.1:8443/v1", "the URL's scheme follows the address it names");
        assert_eq!(short_bus_id("00000000:01:00.0"), "0000:01:00.0");
        assert_eq!(public_ip(&addrs, Some("198.51.100.9")).as_deref(), Some("203.0.113.5"), "an interface address wins");
        let private = vec![a("192.168.1.5", "private")];
        assert_eq!(public_ip(&private, Some("198.51.100.9")).as_deref(), Some("198.51.100.9"));
        assert_eq!(public_ip(&private, None), None, "null until the first reply");
        assert_eq!(public_ip(&private, Some("10.0.0.1")), None);
        assert_eq!(parse_uptime("12345.67 999.0\n"), 12345);
    }

    fn free_text_free(v: &serde_json::Value) {
        // The plain (unsealed) part holds numbers, enums, versions, ids, product names (OS, GPU, CPU, model) and scrubbed error text; the hostname, key names and any other text fail.
        const NAMES: &[&str] = &["os", "kernel", "name", "arch", "cpu_class", "model_id", "id", "models", "model"];
        const TOKENS: &[&str] = &[
            "sent_at", "reason", "goethe_version", "kind", "cloud", "container", "virt", "form_factor", "started_at", "install_channel", "driver",
            "cuda", "scopes", "until", "sm", "backend", "memory", "runtime", "instance_id", "status", "runtime_version", "prefix", "expires",
            "engine", "variant", "api_key_id", "user_id", "modality", "network_path", "finish_reason", "context_length_bucket", "code", "v",
            "key_id", "public_key", "added_by", "cap", "entry_b64", "sig_b64", "ws", "scope", "ref", "enc", "ct", "component", "actions",
        ];
        let host = crate::client::link::hostname();
        assert!(!serde_json::to_string(v).unwrap().contains(&format!("\"{host}\"")), "the hostname is class P");
        assert!(v["apis"].as_array().is_none_or(|a| a.iter().all(|k| k.get("name").is_none())), "key names are class P");
        fn walk(v: &serde_json::Value, key: &str, path: &str) {
            match v {
                serde_json::Value::Object(m) => m.iter().for_each(|(k, x)| {
                    if path == ".features" {
                        assert!(goethe_proto::FEATURES.contains(&k.as_str()), "feature {k}");
                    }
                    walk(x, k, &format!("{path}.{k}"))
                }),
                serde_json::Value::Array(a) => a.iter().for_each(|x| walk(x, key, path)),
                serde_json::Value::String(text) if key == "detail" && path == ".errors.detail" => assert_eq!(&crate::scrub::scrub(text), text, "{path} is scrubbed"),
                serde_json::Value::String(text) if NAMES.contains(&key) && key != "name" || (key == "name" && path == ".gpus.name") => {
                    assert!(!text.contains('\n'), "{path}: {text}")
                }
                serde_json::Value::String(text) => {
                    assert!(TOKENS.contains(&key), "{path} carries text and is not a known class A field: {text}");
                    let parts: Vec<&str> = if key == "ref" { text.split('\n').collect() } else { vec![text] };
                    assert!(parts.iter().all(|p| !p.chars().any(char::is_whitespace)), "{path} is free text: {text}");
                }
                _ => {}
            }
        }
        walk(v, "", "");
    }

    fn linked(home: &std::path::Path) -> goethe_proto::SealKey {
        // A linked home holding an accepted workspace key record; the WDK private key, which a node never has, opens what it sealed.
        use crate::client::link::{save_credentials, Credentials, Secret, Workspace};
        let creds = Credentials {
            platform_url: "https://console.example".into(),
            node_id: "n1".into(),
            workspace: Workspace { id: "w1".into(), name: "Lab".into() },
            token: Secret::new("mesh_node_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"),
            linked_at: "t".into(),
        };
        save_credentials(home, &creds).unwrap();
        let pk = goethe_proto::testkit::Passkey::new("k1");
        crate::client::remote::pin(home, pk.trust("u1", goethe_proto::Kind::Trust), "login").unwrap();
        let wdk = goethe_proto::SealKey::generate();
        let rec = crate::client::private::tests::record(&pk, "w1", 1, "u1", &wdk);
        assert_eq!(crate::client::private::receive(home, "w1", &rec), crate::client::private::Received::Accepted(1));
        wdk
    }

    #[test]
    fn private_fields_travel_only_sealed_to_the_workspace_key() {
        let (_dir, home) = seeded_home();
        let wdk = linked(&home);
        let s = Collector::fixture(String::new()).build(&home, "interval", None);
        let v: serde_json::Value = serde_json::from_slice(&encode(&s).unwrap()).unwrap();
        free_text_free(&v);
        let env: goethe_proto::Envelope = serde_json::from_value(v["private"].clone()).unwrap();
        assert_eq!((env.kind.as_str(), env.ws.as_str(), env.ver, env.reference.as_str()), ("node", "w1", 1, "n1"));
        let node: goethe_proto::NodePrivate = serde_json::from_slice(&goethe_proto::open_private(&wdk, &env).unwrap()).unwrap();
        assert_eq!(node, s.node_private);
        assert!(node.gateway.url.starts_with("http://127.0.0.1:"), "a loopback gateway is plain HTTP: {}", node.gateway.url);
        assert_eq!((node.hostname, node.apis.len(), node.apis[0].name.as_str()), (crate::client::link::hostname(), 1, "app"), "names travel sealed");
        assert_eq!(v["errors"][0]["detail"], "", "free-text error detail stays local and is not uploaded");
        let text = serde_json::to_string(&v).unwrap();
        for gone in ["\"hostname\"", "\"uuid\"", "\"pci_bus_id\"", "\"public_ip\"", "\"addresses\"", "\"bind\"", "\"url\"", "10.1.2.3"] {
            assert!(!text.contains(gone), "{gone} in clear: {text}");
        }
        crate::client::link::remove_credentials(&home).unwrap();
        crate::client::link::save_credentials(&home, &crate::client::link::Credentials {
            platform_url: "https://console.example".into(),
            node_id: "n1".into(),
            workspace: crate::client::link::Workspace { id: "w2".into(), name: "Other".into() },
            token: crate::client::link::Secret::new("mesh_node_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"),
            linked_at: "t".into(),
        })
        .unwrap();
        let other = Collector::fixture(String::new()).build(&home, "interval", None);
        assert!(other.private.is_none(), "never sealed to another workspace's key");
    }

    #[test]
    fn the_install_channel_comes_from_the_build_and_the_package_host() {
        assert_eq!(install_channel("https://pkg.goethe.sh", "0.3.9", false), "stable");
        assert_eq!(install_channel("https://pkg.goethe.sh/", "0.3.9", false), "stable");
        assert_eq!(install_channel("https://pkg.goethe.sh", "0.4.0-rc.1", false), "dev");
        assert_eq!(install_channel("https://pkg.example.org", "0.3.9", false), "dev");
        assert_eq!(install_channel("file:///srv/cdn", "0.3.9", false), "local");
        assert_eq!(install_channel("http://127.0.0.1:8999", "0.3.9", false), "local");
        assert_eq!(install_channel("https://pkg.goethe.sh", "0.3.9", true), "local");
        let catalog: HashSet<String> = ["org/m".to_string()].into();
        assert!(!custom("org/m", Some(&catalog)) && custom("me/finetune", Some(&catalog)) && custom("org/m", None));
    }

    fn seeded_home() -> (tempfile::TempDir, std::path::PathBuf) {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path().join("secret-home-path");
        std::fs::create_dir_all(home.join("models/org__m")).unwrap();
        std::fs::write(home.join("models/org__m/goethe_card.toml"), "runtime = \"ninfer\"\n").unwrap();
        std::fs::write(home.join("models/org__m/w.safetensors"), vec![0u8; 4096]).unwrap();
        let con = crate::db::open(&home).unwrap();
        con.execute(
            "INSERT INTO installed_models (model_id, local_path, architecture, static_vram_gb, kv_bytes_per_token, default_ctx, default_max_conc, default_tp)
             VALUES ('org/m', 'models/org__m', 'X', 15.27, 1, 4096, 4, 1)",
            [],
        )
        .unwrap();
        con.execute(
            "INSERT INTO loaded_instances (instance_id, model_id, pid, pgid, internal_port, gpu_indices, allocated_vram_gb_per_gpu,
             mem_fraction_static, ctx_len, max_conc, status, slot_key, extra_sglang_args, engine_key, load_ms)
             VALUES ('inst-1', 'org/m', 4242, 4242, 30001, '3', 9.0, 0.8, 100000, 4, 'RUNNING', 'org/m', '[\"--api-key\",\"sk-engine-SECRET\"]', 'ek-ENGINE-SECRET', 2500)",
            [],
        )
        .unwrap();
        con.execute(
            "INSERT INTO loaded_instances (instance_id, model_id, pid, pgid, internal_port, gpu_indices, allocated_vram_gb_per_gpu,
             mem_fraction_static, ctx_len, max_conc, status) VALUES ('inst-0', 'org/m', 0, 0, 30002, '2', 9.0, 0.8, 1, 1, 'FAILED')",
            [],
        )
        .unwrap();
        con.execute(
            "INSERT INTO api_keys (key_id, name, token_hash, raw_prefix, token, model_scope, expires_at) VALUES ('k1', 'app', 'HASH-SECRET-abc', 'gk_pre', 'gk_live_TOKEN-SECRET', 'org/m, org/n', '2027-01-31')",
            [],
        )
        .unwrap();
        std::fs::write(home.join("errors.log"), "1700000000\tMODEL_LOAD\t0.3.9\tengine exited on 10.1.2.3 in /srv/secret-home-path/x\n").unwrap();
        crate::features::command(&home, "load");
        (dir, home)
    }

    #[test]
    fn snapshot_has_the_contract_shape_and_no_secrets() {
        let (_dir, home) = seeded_home();
        let mut c = Collector::fixture("2026-11-11T10:00:00Z".into());
        let s = c.build(&home, "start", None);
        let full = String::from_utf8(encode(&s).unwrap()).unwrap();
        let v: serde_json::Value = serde_json::from_str(&full).unwrap();
        assert_eq!(
            v["apis"],
            serde_json::json!([{"id": "k1", "prefix": "gk_pre", "models": ["org/m", "org/n"], "expires": "2027-01-31", "admin": false}]),
            "apis list inventory only; no secret field"
        );
        assert!(v["apis"][0].get("secret").is_none(), "apis[].secret must not be serialized");
        let text = full;
        for secret in [
            "SECRET",
            "sk-engine",
            "ek-ENGINE",
            "gk_live",
            "gk_live_TOKEN-SECRET",
            "HASH-SECRET-abc",
            "HASH",
            "secret-home-path",
            "4242",
            "mesh_node_",
            "--api-key",
            "safetensors",
            "goethe_card",
        ] {
            assert!(!text.contains(secret), "{secret} leaked into {text}");
        }
        assert!(!text.contains("\"secret\""), "secret key must not appear in the heartbeat JSON: {text}");
        let home_str = home.to_string_lossy().to_string();
        assert!(!text.contains(&home_str));
        assert_eq!(v["schema"], 1);
        assert_eq!(v["reason"], "start");
        assert!(v["node"].get("hostname").is_none(), "the hostname is private, sealed only");
        for key in ["goethe_version", "os", "kernel", "uptime_s", "environment", "daemon"] {
            assert!(v["node"].get(key).is_some(), "node.{key}");
        }
        for key in ["kind", "cloud", "container", "virt", "form_factor"] {
            assert!(v["node"]["environment"].get(key).is_some(), "environment.{key}");
        }
        for key in ["install_channel", "cpu_class", "driver", "cuda"] {
            assert!(v["node"].get(key).is_some(), "node.{key}");
        }
        let expected_channel = install_channel(&crate::update::pkg_base_url_in(&home), env!("CARGO_PKG_VERSION"), cfg!(debug_assertions));
        assert_eq!(v["node"]["install_channel"], expected_channel, "channel matches active build profile and isolated home");
        let gw = &v["network"]["gateway"];
        assert!(gw["port"].is_u64() && gw["waiting"].is_boolean() && gw.get("public").is_some(), "{gw}");
        let network_keys: Vec<&String> = v["network"].as_object().unwrap().keys().collect();
        assert_eq!(network_keys, ["gateway", "scopes"], "addresses, public_ip, url, bind and interface are sealed, not sent");
        assert_eq!(gw.as_object().unwrap().len(), 3);
        assert_eq!(v["models"]["installed"], serde_json::json!([{"id": "org/m", "custom": true, "disk_gb": 15.3, "runtime": "ninfer"}]));
        assert_eq!(
            v["models"]["loaded"],
            serde_json::json!([{"instance_id": "inst-1", "model_id": "org/m", "custom": true, "runtime_version": null, "load_ms": 2500, "gpus": [3], "tp_size": 1, "ctx": 100000, "max_conc": 4, "status": "RUNNING", "port": 30001, "in_flight": 0}]),
            "tombstones stay local"
        );
        assert_eq!(v["errors"][0]["component"], "cli");
        assert!(v.get("private").is_none());
        assert_eq!(v["features"], serde_json::json!({"cli.load": 1}));
        free_text_free(&v);
        assert!(v["gpus"].is_array());
        let all_keys = |v: &serde_json::Value| -> Vec<String> {
            fn walk(v: &serde_json::Value, out: &mut Vec<String>) {
                match v {
                    serde_json::Value::Object(m) => m.iter().for_each(|(k, x)| {
                        out.push(k.clone());
                        walk(x, out)
                    }),
                    serde_json::Value::Array(a) => a.iter().for_each(|x| walk(x, out)),
                    _ => {}
                }
            }
            let mut out = Vec::new();
            walk(v, &mut out);
            out
        };
        for k in all_keys(&v) {
            assert!(!["token", "key", "api_key", "engine_key", "token_hash", "path", "local_path", "env", "pid", "args"].contains(&k.as_str()), "field {k}");
        }
    }

    #[test]
    fn the_public_address_is_reported_only_while_the_gateway_is_open_to_it() {
        let a = |ip: &str, scope: &str| Address { ip: ip.into(), interface: "x".into(), scope: scope.into(), tunnel: false };
        let addrs = vec![a("127.0.0.1", "loopback"), a("203.0.113.5", "public"), a("100.64.1.9", "vpn")];
        assert!(!public_open("127.0.0.1", true, false, &addrs), "local");
        assert!(!public_open("100.64.1.9", true, false, &addrs), "vpn");
        assert!(!public_open("0.0.0.0", false, false, &addrs), "gateway stopped");
        assert!(public_open("0.0.0.0", true, false, &addrs), "every interface");
        assert!(public_open("203.0.113.5", true, false, &addrs), "a public address");
        assert!(public_open("127.0.0.1", false, true, &addrs), "a public share");
        let (_dir, home) = seeded_home();
        let snap = Collector::fixture(String::new()).build(&home, "interval", Some("198.51.100.9"));
        assert_eq!(snap.node_private.gateway.public_url, None);
        assert!(snap.node_private.addresses.iter().all(|a| a.scope != "public") && !snap.network.scopes.iter().any(|s| s == "public"));
    }

    #[test]
    fn an_open_public_gateway_is_reported_with_its_end() {
        let (_dir, home) = seeded_home();
        let mut c = Collector::fixture(String::new());
        assert_eq!(c.build(&home, "interval", None).network.gateway.public, None);
        let until = crate::sys::unix_secs() + 3600;
        std::fs::create_dir_all(home.join("nginx")).unwrap();
        let state = serde_json::json!({"open": true, "until": until, "port": 8444, "keys": ["k1"], "allow": []});
        std::fs::write(home.join("nginx/public_share.json"), state.to_string()).unwrap();
        let open = c.build(&home, "interval", Some("198.51.100.9"));
        assert!(open.node_private.gateway.public_url.as_deref().is_some_and(|u| u.ends_with(":8444/v1")), "the share's URL is sealed, never sent in clear");
        let p = open.network.gateway.public.unwrap();
        assert_eq!(p.port, 8444);
        assert_eq!(chrono::DateTime::parse_from_rfc3339(&p.until).unwrap().timestamp(), until);
        let state = serde_json::json!({"open": false, "until": until, "port": 8444, "keys": ["k1"], "allow": []});
        std::fs::write(home.join("nginx/public_share.json"), state.to_string()).unwrap();
        assert_eq!(c.build(&home, "interval", None).network.gateway.public, None, "closed");
    }

    #[test]
    fn a_symlinked_model_reports_the_size_goethe_models_shows() {
        let (_dir, home) = seeded_home();
        let elsewhere = tempfile::tempdir().unwrap();
        std::fs::rename(home.join("models/org__m"), elsewhere.path().join("m")).unwrap();
        std::os::unix::fs::symlink(elsewhere.path().join("m"), home.join("models/org__m")).unwrap();
        let s = Collector::fixture(String::new()).build(&home, "interval", None);
        let con = crate::db::open(&home).unwrap();
        let listed = crate::models::disk_gb_by_model(&con)["org/m"];
        assert_eq!(format!("{:.1}", s.models.installed[0].disk_gb), format!("{listed:.1}"));
        assert_eq!(s.models.installed[0].runtime, "ninfer", "the card is read through the link");
    }

    #[test]
    fn an_oversize_snapshot_sheds_installed_models_first() {
        let (_dir, home) = seeded_home();
        let mut s = Collector::fixture(String::new()).build(&home, "interval", None);
        let one = s.models.installed[0].clone();
        s.models.installed = vec![Installed { id: "x".repeat(200), ..one }; 2000];
        let data = encode(&s).unwrap();
        assert!(data.len() <= crate::client::api::MAX_SNAPSHOT_BYTES);
        let v: serde_json::Value = serde_json::from_slice(&data).unwrap();
        assert_eq!(v["models"]["installed"], serde_json::json!([]));
        assert_eq!(v["models"]["loaded"].as_array().unwrap().len(), 1);
    }

    #[test]
    fn an_oversize_usage_report_is_sent_in_older_halves_so_the_cursor_moves() {
        let (_dir, home) = seeded_home();
        let mut s = Collector::fixture(String::new()).build(&home, "interval", None);
        let stats = crate::usage_log::Requests { latency_hist: vec![1; 12], ttft_hist: vec![1; 12], ..Default::default() };
        let models = (0..400)
            .map(|i| crate::usage_log::ModelRow { t: 60 * (i / 4), model: format!("{}{i}", "m".repeat(400)), stats: stats.clone() })
            .collect();
        s.usage = Some(crate::usage_log::Report { from: 0, to: 6000, bounds_ms: vec![], models, requests: vec![], gpus: vec![], host: vec![] });
        let (data, to) = encode_sent(&s).unwrap();
        assert!(data.len() <= crate::client::api::MAX_SNAPSHOT_BYTES);
        let v: serde_json::Value = serde_json::from_slice(&data).unwrap();
        let sent = v["usage"]["models"].as_array().unwrap();
        let to = to.expect("some usage rows still go");
        assert!(to < 6000 && !sent.is_empty() && sent.iter().all(|r| r["t"].as_i64().unwrap() < to));
        assert_eq!(sent.len(), 4 * (to / 60) as usize, "every minute before the cursor is sent whole");
    }

    #[test]
    fn each_gpu_kind_sends_what_it_has() {
        let row = |cc: &str| crate::gpu_policy::GpuListRow {
            index: 0,
            name: "G".into(),
            compute_capability: cc.into(),
            vram_total_mb: 10_000,
            managed_mb: 100,
            foreign_mb: 200,
            status: "ALLOWED".into(),
            processes: Vec::new(),
            memory_util_percent: Some(5),
        };
        let state = |cc: &str, uuid: &str, unified: bool| crate::hw::GpuState {
            index: 0,
            uuid: uuid.into(),
            name: "G".into(),
            compute_capability: cc.into(),
            vram_total_mb: 10_000,
            vram_used_mb: 300,
            vram_free_mb: 9_700,
            pcie_gen: 0,
            pcie_width: 0,
            pcie_gen_max: 0,
            pcie_width_max: 0,
            running_processes: Vec::new(),
            unified_memory: unified,
            numa_node: None,
        };
        let entry = gpu_entry(&row("12.0"), Some(&state("12.0", "GPU-1", false)), Some("0000:01:00.0".into()), 64_000);
        assert_eq!((entry.uuid.as_deref(), entry.pci_bus_id.as_deref()), (Some("GPU-1"), Some("0000:01:00.0")), "kept for the sealed envelope");
        let card = serde_json::to_value(entry).unwrap();
        assert!(card.get("uuid").is_none() && card.get("pci_bus_id").is_none(), "never in clear");
        assert_eq!(card["backend"], "cuda");
        assert_eq!(card["arch"], "SM 12.0");
        assert_eq!(card["sm"], "12.0");
        assert_eq!(card["memory"], "dedicated");
        assert!(card["system_memory_mb"].is_null());
        let mac_entry = gpu_entry(&row("metal"), Some(&state("metal", crate::apple::GPU_UUID, false)), None, 16_384);
        assert!(mac_entry.uuid.is_none() && mac_entry.pci_bus_id.is_none(), "no made-up identifiers");
        let mac = serde_json::to_value(mac_entry).unwrap();
        assert_eq!(mac["backend"], "metal");
        assert_eq!(mac["arch"], "Metal");
        assert_eq!(mac["sm"], "");
        assert_eq!(mac["memory"], "unified");
        assert_eq!(mac["system_memory_mb"], 16_384);
        let spark_entry = gpu_entry(&row("12.1"), Some(&state("12.1", "GPU-2", true)), Some(String::new()), 128_000);
        assert!(spark_entry.pci_bus_id.is_none());
        let spark = serde_json::to_value(spark_entry).unwrap();
        assert_eq!((spark["backend"].as_str(), spark["memory"].as_str()), (Some("cuda"), Some("unified")));
        let odd = serde_json::to_value(gpu_entry(&row("?"), None, None, 0)).unwrap();
        assert_eq!(odd["backend"], "unknown");
        assert!(odd["arch"].is_null() && odd["system_memory_mb"].is_null());
    }

    #[test]
    fn a_mac_gpu_sends_no_capability() {
        assert_eq!(platform_sm("12.0"), "12.0");
        assert_eq!(platform_sm("metal"), "");
    }

    #[test]
    fn snapshot_omits_errors_when_reports_off_in_home() {
        let dir = tempfile::tempdir().unwrap();
        let _ = crate::db::open(dir.path()).unwrap();
        crate::errcode::record_at(dir.path(), crate::errcode::Code::CmdFailed, "synthetic failure");
        let mut c = Collector::fixture("2026-12-30T00:00:00Z".into());
        let with_reports = c.build(dir.path(), "interval", None);
        assert_eq!(with_reports.errors.len(), 1);
        std::fs::write(dir.path().join("goethe.env"), "GOETHE_NO_ERROR_REPORTS=1\n").unwrap();
        let without_reports = c.build(dir.path(), "interval", None);
        assert!(without_reports.errors.is_empty());
    }
}
