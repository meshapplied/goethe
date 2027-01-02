// goethe api: keys, expose, allow, share and the gateway address, and what each prints.

use crate::*;

pub(crate) fn do_keys(k: KeyArgs) -> Result<(), String> {
    // goethe api keys create NAME | rotate ID | revoke ID…: nothing lists them, or opens the menu on a terminal.
    match k.cmd {
        Some(KeyCommands::Create { name, expires, rpm, models, admin, raw }) => {
            if name.trim().is_empty() {
                usage("name the key: goethe api keys create my-app");
            }
            if let Some(Err(e)) = models.as_deref().map(security::model_scope_list) {
                usage(e);
            }
            security::key_create(&name, true, rpm, expires.as_deref(), models.as_deref(), admin)
                .map(|token| print!("{}", key_secret_stdout(&token, &security::key_id_of(&token).unwrap_or_else(|| "?".into()), &name, raw, false)))
        }
        Some(KeyCommands::Rotate { id, raw, overlap }) => {
            let name = security::key_list_detailed()?.iter().find(|r| r.get("id").and_then(Value::as_str) == Some(id.as_str())).and_then(|r| r.get("name").and_then(Value::as_str).map(str::to_string));
            let Some(name) = name else { return Err(format!("key {id} not found; goethe api keys lists the ids")) };
            if let Some(seconds) = overlap {
                goethe_core::key_lifecycle::rotate(&goethe_home(), &id, Some(seconds)).map(|(token, until)| {
                    let when = until.unwrap_or_default();
                    let text = key_secret_stdout(&token, &id, &name, raw, true);
                    if raw {
                        print!("{text}");
                    } else {
                        print!("{}", text.replacen(" The old secret no longer works.", &format!(" The old secret works until {when}; goethe api keys end-overlap {id} ends it sooner."), 1));
                    }
                })
            } else {
                security::key_rotate(&id).map(|token| print!("{}", key_secret_stdout(&token, &id, &name, raw, true)))
            }
        }
        Some(KeyCommands::EndOverlap { ids }) => each(ids, |id| goethe_core::key_lifecycle::end_overlap(&goethe_home(), &id).map(|()| println!("No overlap remains for key {id}"))),
        Some(KeyCommands::Audit { output }) => goethe_core::key_lifecycle::export_audit(&goethe_home(), &output)
            .map(|n| println!("Exported {n} audit events to {}", output.display())),
        Some(KeyCommands::Revoke { ids }) => each(ids, |id| security::key_revoke(&id).map(|()| println!("Revoked key {id}"))),
        None if !k.json && std::io::IsTerminal::is_terminal(&std::io::stdin()) && std::io::IsTerminal::is_terminal(&std::io::stdout()) => {
            goethe_core::keys_menu::run()
        }
        None => security::key_list_detailed().map(|rows| {
            if k.json {
                println!("{}", serde_json::to_string_pretty(&rows).unwrap_or_else(|_| "[]".into()));
            } else {
                print!("{}", key_list_text(&rows));
            }
        }),
    }
}

pub(crate) fn do_allow(a: AllowArgs) -> Result<(), String> {
    // goethe api allow add|remove CIDR…: nothing lists the allowed clients.
    match a.cmd {
        Some(AllowCommands::Add { cidrs, note }) => each(cidrs, |cidr| {
            security::allowlist_add(&cidr, note.as_deref()).map(|()| println!("Allowed {}", security::canonical_cidr(&cidr).unwrap_or(cidr)))
        }),
        Some(AllowCommands::Remove { cidrs }) => each(cidrs, |cidr| {
            security::allowlist_remove(&cidr).map(|()| println!("Removed {}", security::canonical_cidr(&cidr).unwrap_or(cidr)))
        }),
        None => security::allowlist_list().map(|rows| print!("{}", allowlist_text(&rows))),
    }
}

pub(crate) fn do_expose(e: ExposeArgs) -> Result<(), String> {
    // goethe api expose: the status; local, vpn or public runs the access setup; an address or interface is listened on directly.
    use goethe_core::configure::{run_api, ApiOpts, Mode};
    let ExposeArgs { target, json, cmd } = e;
    let base = |mode| ApiOpts { mode: Some(mode), vpn_ip: None, interface: None, allow: Vec::new(), yes: false, dangerously_allow_all_inbound: false };
    match (cmd, target) {
        (Some(ExposeCommands::Local { yes }), _) => run_api(ApiOpts { yes, ..base(Mode::Local) }),
        (Some(ExposeCommands::Vpn { interface, ip, allow, yes }), _) => run_api(ApiOpts { vpn_ip: ip, interface, allow, yes, ..base(Mode::Vpn) }),
        (Some(ExposeCommands::Public { allow, yes, dangerously_allow_all_inbound }), _) => {
            run_api(ApiOpts { allow, yes, dangerously_allow_all_inbound, ..base(Mode::Public) })
        }
        (None, Some(addr)) => do_gateway_bind(&addr),
        (None, None) => do_gateway_status(json),
    }
}

pub(crate) fn rpm_text(rpm: i64) -> String {
    if rpm <= 0 {
        "unlimited".to_string()
    } else {
        rpm.to_string()
    }
}

pub(crate) fn key_secret_stdout(token: &str, id: &str, name: &str, raw: bool, renewed: bool) -> String {
    // --raw prints exactly the token; otherwise the token once, its name and id, and a store-it-now note.
    if raw {
        return format!("{token}\n");
    }
    let (head, old) = if renewed { ("New secret", " The old secret no longer works.") } else { ("API key", "") };
    format!("{head} for {name} (id {id}):\n\n\t{token}\n\nStore it now: Goethe keeps only its hash and cannot show it again.{old} If it is lost, goethe api keys rotate {id} makes a new one.\n")
}

pub(crate) fn create_first_key() -> String {
    goethe_core::term::commands("Create your first API key:", &["goethe api keys create my-app"])
}

pub(crate) fn key_list_text(rows: &[Value]) -> String {
    // One row per key with its limits and today's use, or how to create the first one.
    if rows.is_empty() {
        return create_first_key();
    }
    let field = |r: &Value, k: &str| r.get(k).and_then(Value::as_str).unwrap_or("").to_string();
    let mut table = goethe_core::term::Table::new(&["NAME", "KEY ID", "ADMIN", "RPM", "EXPIRES", "MODELS", "TODAY"]);
    for r in rows {
        let admin = r.get("admin").and_then(Value::as_bool).unwrap_or(false);
        let today = format!(
            "{} req, {} tok",
            r.get("requests_today").and_then(Value::as_i64).unwrap_or(0),
            r.get("tokens_today").and_then(Value::as_i64).unwrap_or(0)
        );
        let models = field(r, "models");
        table.row(vec![
            field(r, "name"),
            field(r, "id"),
            if admin { "yes" } else { "no" }.to_string(),
            rpm_text(r.get("rpm").and_then(Value::as_i64).unwrap_or(0)),
            Some(field(r, "expires")).filter(|e| !e.is_empty()).unwrap_or_else(|| "never".to_string()),
            if models.is_empty() { "all".to_string() } else { models },
            today,
        ]);
    }
    table.render()
}

pub(crate) fn api_keys_text(rows: &[Value]) -> String {
    // Each key's first characters with its name, admin and expiry; the secret itself is shown only when it is made.
    if rows.is_empty() {
        return create_first_key();
    }
    let field = |r: &Value, k: &str| r.get(k).and_then(Value::as_str).unwrap_or("").to_string();
    let mut table = goethe_core::term::Table::new(&["NAME", "API KEY", "ADMIN", "EXPIRES"]);
    for r in rows {
        let admin = r.get("admin").and_then(Value::as_bool).unwrap_or(false);
        let key = match field(r, "prefix") {
            p if p.is_empty() => "-".to_string(),
            p => format!("{p}..."),
        };
        table.row(vec![
            field(r, "name"),
            key,
            if admin { "yes" } else { "no" }.to_string(),
            Some(field(r, "expires")).filter(|e| !e.is_empty()).unwrap_or_else(|| "never".to_string()),
        ]);
    }
    table.render()
}

pub(crate) fn allowlist_text(rows: &[String]) -> String {
    // The allowed client ranges, or why an empty list refuses everyone and how to add a client.
    if rows.is_empty() {
        return goethe_core::term::commands(
            "No client may reach the gateway yet. Allow one with:",
            &["goethe api allow add <client-ip>/32"],
        );
    }
    let mut table = goethe_core::term::Table::new(&["ALLOWED CLIENTS"]);
    for cidr in rows {
        table.row(vec![cidr.clone()]);
    }
    table.render()
}

pub(crate) fn empty_allowlist_text() -> String {
    goethe_core::term::commands(
        "The allowlist is empty, so every client is refused. Allow one with:",
        &["goethe api allow add <client-ip>/32"],
    )
}

pub(crate) fn do_gateway_bind(addr: &str) -> Result<(), String> {
    // An address or interface; unspecified binds go through expose public with its guards.
    let home = goethe_home();
    ensure_layout(&home).map_err(|e| format!("layout: {e}"))?;
    let loopback = match addr.trim().parse::<std::net::IpAddr>() {
        Ok(ip) if ip.is_unspecified() => usage(
            "listening on every address needs: goethe api expose public --allow <their-ip>/32 --yes",
        ),
        Ok(ip) => {
            println!("{}", nginx::set_public_bind(&home, &ip.to_string())?);
            ip.is_loopback()
        }
        Err(_) if goethe_core::netif::valid_name(addr.trim()) => {
            println!("{}", nginx::set_public_bind_interface(&home, addr.trim())?);
            false
        }
        Err(_) => usage(format!(
            "invalid address {addr:?}: use 127.0.0.1, an IP address of this host or an interface name"
        )),
    };
    if !loopback && security::allowlist_list()?.is_empty() {
        print!("\n{}", empty_allowlist_text());
    }
    Ok(())
}

pub(crate) fn do_gateway_status(json: bool) -> Result<(), String> {
    // Bind, port, local URL, whether our nginx serves, allowlist size and provider endpoint hints.
    let home = goethe_home();
    let bind = nginx::public_bind(&home);
    let interface = nginx::bind_interface(&home);
    let waiting = nginx::bind_waiting(&home).is_some();
    let port = nginx::public_port_u16(&home);
    let url = format!("{}://{}", nginx::gateway_scheme(&home), nginx::gateway_connect_addr(&home));
    let running = nginx::format_gateway_line(&home).is_some();
    let allowlist = security::allowlist_list()?.len();
    let endpoints = goethe_core::host::probe_environment(port).public_endpoints;
    if json {
        let row = json!({"bind": bind, "interface": interface, "waiting": waiting, "port": port, "url": url, "running": running,
            "allowlist_entries": allowlist, "endpoints": endpoints});
        println!("{row}");
        return Ok(());
    }
    let bind_line = match (&interface, waiting) {
        (Some(n), true) => format!("127.0.0.1 (waiting for {n}: it has no IPv4 address, so only this host can connect)"),
        (Some(n), false) => format!("{bind} (follows {n})"),
        (None, _) => bind,
    };
    print!("{}", gateway_status_text(&bind_line, port, &url, running, allowlist, &endpoints));
    Ok(())
}

pub(crate) fn gateway_status_text(bind: &str, port: u16, url: &str, running: bool, allowlist: usize, endpoints: &[String]) -> String {
    // Bind and who can reach it, port, local URL, state, allowlist size, then provider endpoint hints.
    let loopback = bind.split_whitespace().next().and_then(|b| b.parse::<std::net::IpAddr>().ok()).is_none_or(|ip| ip.is_loopback());
    let scope = if loopback {
        "this host only; `goethe api expose vpn` or `goethe api expose public` accepts remote clients"
    } else {
        "remote clients reach it when allowlisted"
    };
    let state = if running { "running" } else { "not running (goethed starts it; see goethe logs gateway)" };
    let list = match allowlist {
        0 => "empty, every client is refused (goethe api allow add <client-ip>/32)".to_string(),
        n => format!("{n} entr{}", if n == 1 { "y" } else { "ies" }),
    };
    let mut out = format!("bind: {bind} ({scope})\nport: {port}\nurl: {url}\nstate: {state}\nallowlist: {list}\n");
    for e in endpoints {
        out.push_str(&format!("endpoint: {e}\n"));
    }
    out
}

pub(crate) fn do_share(
    public: &str,
    keys: &[String],
    allow: &[String],
    dangerously_allow_all_inbound: bool,
    port: Option<u16>,
) -> Result<(), String> {
    // goethe api share <duration> | stop | (status).
    use goethe_core::public_share as share;
    let home = goethe_home();
    match public {
        "stop" => {
            if !keys.is_empty() {
                for k in keys {
                    match share::stop_key(&home, k)? {
                        true => println!("{k} is no longer shared; the public gateway stays open for the other keys, if any."),
                        false => println!("{k} is not shared on the public gateway."),
                    }
                }
                return Ok(());
            }
            match share::shutdown(&home)? {
                true => println!("Public gateway closed. The keys stay as they are and keep working on the normal API address."),
                false => println!("The public gateway is not open."),
            }
            Ok(())
        }
        "status" => {
            if !keys.is_empty() || !allow.is_empty() || port.is_some() {
                usage("give a duration to open the public gateway, such as goethe api share 5h --key my-app --allow <their-ip>/32");
            }
            match share::active(&home) {
                Some(s) => {
                    let ip = goethe_core::client::link::lookup_public_ip(&home).map(|i| i.to_string()).unwrap_or_else(|_| "<public IP>".into());
                    println!("Public gateway: open until {} ({} left)", share::local_time(s.until), left(s.until - goethe_core::sys::unix_secs()));
                    println!("URL:  https://{}/v1", host_port(&ip, s.port));
                    for (name, g) in share::shared(&home) {
                        let from = if g.allow.is_empty() { "no addresses (unreachable)".to_string() } else { g.allow.join(", ") };
                        println!("Key:  {name} until {} ({} left), from {from}", share::local_time(g.until), left(g.until - goethe_core::sys::unix_secs()));
                    }
                    println!("\nStop one key with: goethe api share stop --key <name>; close it with: goethe api share stop");
                }
                None => println!("The public gateway is closed. Open it with: goethe api share 5h --key <name> --allow <their-ip>/32"),
            }
            Ok(())
        }
        dur => {
            let secs = share::parse_duration(dur)?;
            let o = share::open(
                &home,
                share::OpenArgs {
                    secs,
                    keys,
                    allow,
                    port,
                    dangerously_allow_all_inbound,
                },
            )
            .map_err(|e| goethe_core::errcode::coded(goethe_core::errcode::Code::ShareOpen, e))?;
            let ip = o.public_ip.map(|i| i.to_string()).unwrap_or_else(|| "<public IP>".into());
            let url = format!("https://{}/v1", host_port(&ip, o.share.port));
            println!("Shared until {} ({}); the public gateway is open until {}\n", share::local_time(goethe_core::sys::unix_secs() + secs), left(secs), share::local_time(o.share.until));
            println!("URL:  {url}");
            for k in &o.keys {
                let models = k.models.as_deref().filter(|m| !m.is_empty()).unwrap_or("every model");
                match k.token.as_deref() {
                    Some(token) => println!("Key:  {} {token}  models: {models}", k.name),
                    None => println!("Key:  {} (id {}, secret unchanged)  models: {models}", k.name, k.id),
                }
            }
            let clients: Vec<String> = o.share.allow.clone();
            if clients.iter().any(|c| c.ends_with("/0")) {
                println!("Only these clients: every address (--dangerously-allow-all-inbound)");
            } else if !clients.is_empty() {
                println!("Only these clients: {}", clients.join(", "));
            }
            println!("\nTLS:  self-signed for this address. Send {} with the key (it holds no secret); the recipient", o.cert.display());
            println!("      verifies the gateway with it.");
            if let Some(f) = &o.fingerprint {
                println!("      SHA-256 fingerprint: {f}");
            }
            let model = o.keys.first().and_then(|k| k.models.as_deref()).and_then(|m| m.split(',').next()).map(str::trim).filter(|m| !m.is_empty()).unwrap_or("<model_name>");
            println!("\n{}", goethe_core::api_schema::snippet(&url, model, "<the key above>", Some("public.crt")));
            for w in &o.warnings {
                println!("\nnote: {w}");
            }
            println!("\nIf nobody can connect, forward TCP port {} to this machine or allow it in the cloud firewall.", o.share.port);
            println!("Close it early with: goethe api share stop");
            Ok(())
        }
    }
}

pub(crate) fn host_port(ip: &str, port: u16) -> String {
    if ip.contains(':') { format!("[{ip}]:{port}") } else { format!("{ip}:{port}") }
}

pub(crate) fn left(secs: i64) -> String {
    let s = secs.max(0);
    match (s / 86_400, s % 86_400 / 3600, s % 3600 / 60) {
        (0, 0, m) => format!("{m}m"),
        (0, h, m) => format!("{h}h {m}m"),
        (d, h, _) => format!("{d}d {h}h"),
    }
}

pub(crate) fn do_api(json: bool) -> Result<(), String> {
    // The endpoint, the models it serves, the keys that may call it, and one curl command to try it.
    let home = goethe_home();
    let api = format!("{}://{}/v1", nginx::gateway_scheme(&home), nginx::gateway_connect_addr(&home));
    let (ps, models) = served_models();
    let keys = security::key_list_detailed()?;
    if json {
        let list: Vec<Value> = models
            .iter()
            .map(|(id, st, g)| json!({"model": id, "status": served_state(st), "instances": st.len(), "gpus": g}))
            .collect();
        println!("{}", json!({"api": api, "schemas": ["openai", "anthropic", "litellm"], "goethed_running": ps, "keys": keys, "models": list}));
        return Ok(());
    }
    use goethe_core::term::{commands, paint, Color};
    println!("API endpoint: {api}");
    println!("SSL_CERT_FILE={}", cert_path());
    println!("Accepts: OpenAI, Anthropic (/v1/messages) and LiteLLM (routes with or without /v1, x-litellm-api-key)");
    for e in goethe_core::host::probe_environment(nginx::public_port_u16(&home)).public_endpoints {
        println!("Public endpoint: {e}");
    }
    println!("\n{}\n{}", paint("API keys", Color::Bold), api_keys_text(&keys));
    if security::allowlist_list()?.is_empty() {
        println!("{}", empty_allowlist_text());
    }
    print!("{}", commands("Query the API:", &[&curl_example(&api)]));
    Ok(())
}

pub(crate) fn cert_path() -> String {
    goethe_home().join("nginx/certs/server.crt").display().to_string()
}

pub(crate) fn curl_example(api: &str) -> String {
    let cacert = if api.starts_with("https://") { format!("--cacert {} ", cert_path()) } else { String::new() };
    format!(
        "curl {cacert}{api}/chat/completions -H \"Authorization: Bearer <your_bearer_token>\" -H \"Content-Type: application/json\" \
         -d '{{\"model\": \"<model_name>\", \"messages\": [{{\"role\": \"user\", \"content\": \"Hello!\"}}]}}'",
    )
}
