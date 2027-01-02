// goethe up, status, gpu and remote: the daemon, the served models, the GPU policy and the console switch.

use crate::*;

pub(crate) fn do_remote(cmd: Option<RemoteCommands>) -> Result<(), String> {
    // goethe remote on|off and trust list|add|remove edit GOETHE_HOME/remote.json; nothing, or status, shows it.
    use goethe_core::client::remote;
    let home = goethe_home();
    let now = goethe_core::sys::unix_ms();
    let told = |on: bool| {
        goethe_core::client::link::poke_daemon();
        println!("{}", if on { "Remote commands: on. This node runs console commands signed by a pinned key whose cap covers them." } else { "Remote commands: off. This node refuses every console command (goethe remote on turns them on)." });
    };
    match cmd {
        Some(RemoteCommands::On) => remote::set_enabled(&home, true).map(|()| told(true)),
        Some(RemoteCommands::Off) => remote::set_enabled(&home, false).map(|()| told(false)),
        Some(RemoteCommands::Trust(TrustArgs { cmd: Some(TrustCommands::Add { pairing }) })) => remote::add_pairing(&home, &pairing, now).map(|t| println!("Pinned {}", remote::key_line(&t))),
        Some(RemoteCommands::Trust(TrustArgs { cmd: Some(TrustCommands::Remove { key_id }) })) => remote::unpin(&home, &key_id, remote::LOCAL, now).map(|t| println!("Removed {}", remote::key_line(&t))),
        Some(RemoteCommands::Trust(_)) => remote::load(&home).map(|s| print!("{}", remote::trust_text(&s.trust))),
        Some(RemoteCommands::Offboard { user_id, revoke, apply }) => goethe_core::client::offboard::run(&home, &user_id, &revoke, apply).and_then(|report| {
            if apply {
                goethe_core::client::link::poke_daemon();
            }
            println!("{}", serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?);
            Ok(())
        }),
        Some(RemoteCommands::Reseal) => goethe_core::client::seal_key::reseal(&home).map(|_| {
            goethe_core::client::link::poke_daemon();
            println!("Replaced the console result sealing key; the next heartbeat carries the new directory entry.")
        }),
        Some(RemoteCommands::Status) | None => remote::status_text(&home).map(|t| print!("{t}")),
    }
}

pub(crate) fn rpc_daemon_err(e: String) -> String {
    goethe_core::paths::daemon_err(e)
}

pub(crate) fn do_gpu_list(json: bool) -> Result<(), String> {
    // JSON once, or the table redrawn every half second on a terminal until q.
    let home = goethe_home();
    ensure_layout(&home).map_err(|e| format!("layout: {e}"))?;
    if json {
        let con = db::open(&home).map_err(|e| e.to_string())?;
        let rows = gpu_policy::list_rows(&con, &home)?;
        println!("{}", serde_json::to_string_pretty(&rows).map_err(|e| e.to_string())?);
        return Ok(());
    }
    goethe_core::status_view::run_gpus()
}

pub(crate) fn do_gpu_deny(id: u32) -> Result<(), String> {
    let home = goethe_home();
    ensure_layout(&home).map_err(|e| format!("layout: {e}"))?;
    gpu_policy::validate_gpu_index(&home, id)?;
    let con = db::open(&home).map_err(|e| e.to_string())?;
    gpu_policy::set_denied(&con, id, true)?;
    println!("gpu{id} denied: new models will not be placed on it");
    let running = gpu_policy::instances_on_gpu(&con, id)?;
    if !running.is_empty() {
        println!(
            "{} instance(s) keep running on gpu{id}",
            running.len()
        );
    }
    Ok(())
}

pub(crate) fn do_gpu_allow(id: u32) -> Result<(), String> {
    let home = goethe_home();
    ensure_layout(&home).map_err(|e| format!("layout: {e}"))?;
    gpu_policy::validate_gpu_index(&home, id)?;
    let con = db::open(&home).map_err(|e| e.to_string())?;
    gpu_policy::set_denied(&con, id, false)?;
    println!("gpu{id} allowed");
    Ok(())
}

pub(crate) fn do_up(boot: bool) -> Result<(), String> {
    // Start goethed, give the gateway a few seconds to listen, then show the same summary as goethe status.
    goethe_core::service::run_up(boot)?;
    let home = goethe_home();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(15);
    while nginx::format_gateway_line(&home).is_none() && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(200));
    }
    do_status()
}

pub(crate) fn do_status() -> Result<(), String> {
    // Running or not; when running, the API address and the keys clients can use.
    let home = goethe_home();
    if !goethe_core::service::goethed_running() {
        print!("{}", status_text(None, &[]));
        print_platform_lines(&home, false);
        return Ok(());
    }
    let api = match nginx::format_gateway_line(&home) {
        Some(_) => match nginx::bind_waiting(&home) {
            Some(n) => format!("{}://{}/v1 (waiting for {n}; only this machine can connect until it has an address)", nginx::gateway_scheme(&home), nginx::gateway_connect_addr(&home)),
            None => format!("{}://{}/v1", nginx::gateway_scheme(&home), nginx::gateway_connect_addr(&home)),
        },
        None => "not listening yet (goethe logs gateway shows why)".to_string(),
    };
    let keys: Vec<(String, String)> = security::key_list_detailed()?
        .iter()
        .map(|r| {
            let field = |k: &str| r.get(k).and_then(Value::as_str).unwrap_or("").to_string();
            (field("name"), field("id"))
        })
        .collect();
    print!("{}", status_text(Some(&api), &keys));
    let (answered, models) = served_models();
    print!("\n{}", models_text(answered, &models));
    if let Some(line) = goethe_core::public_share::status_line(&home) {
        println!("\n{line}");
    }
    if let Some(line) = goethe_core::update::cached_line(&home) {
        println!("\n{}", goethe_core::term::paint(&line, goethe_core::term::Color::Gray));
    }
    print_platform_lines(&home, true);
    Ok(())
}

pub(crate) fn print_platform_lines(home: &std::path::Path, running: bool) {
    // The platform link and the last heartbeat, after the rest of goethe status.
    println!("{}", goethe_core::client::login::status_lines(home, running).join("\n"));
}

pub(crate) fn status_text(api: Option<&str>, keys: &[(String, String)]) -> String {
    // goethe up and goethe status: the state word in color, the API, and its keys or how to create one.
    use goethe_core::term::{paint, Color, Table};
    let Some(api) = api else {
        return format!("goethe: {} (goethe up starts it)\n", paint("not running", Color::Red));
    };
    let mut out = format!("goethe: {}\nAPI: {api}\n", paint("running", Color::Green));
    if keys.is_empty() {
        out.push_str("keys: none, create one with: goethe api keys create my-app\n");
    } else {
        let mut table = Table::new(&["API KEY NAME", "KEY ID"]);
        for (name, id) in keys {
            table.row(vec![name.clone(), id.clone()]);
        }
        out.push_str(&table.render());
    }
    out
}

pub(crate) type ServedModel = (String, Vec<String>, Vec<String>);

pub(crate) fn served_state(statuses: &[String]) -> String {
    // A served model's status: RUNNING when any instance runs, else its first instance's.
    if statuses.iter().any(|x| x == "RUNNING") { "RUNNING".to_string() } else { statuses.first().cloned().unwrap_or_default() }
}

pub(crate) fn served_models() -> (bool, Vec<ServedModel>) {
    // Whether goethed answered, and each served model with the status and GPUs of its instances.
    let ps = rpc::call("ps", json!(null)).ok().filter(|r| r.code == 0);
    let rows: Vec<Value> = ps.as_ref().and_then(|r| serde_json::from_str(r.stdout.trim()).ok()).unwrap_or_default();
    let mut models: Vec<ServedModel> = Vec::new();
    for row in &rows {
        let id = row.get("model_id").and_then(Value::as_str).unwrap_or("").to_string();
        let status = row.get("status").and_then(Value::as_str).unwrap_or("").to_string();
        let gpus = ps_gpus_csv(row).split(',').filter(|g| !g.is_empty()).map(|g| format!("gpu{g}")).collect::<Vec<_>>().join(",");
        match models.iter_mut().find(|m| m.0 == id) {
            Some(m) => {
                m.1.push(status);
                m.2.push(gpus);
            }
            None => models.push((id, vec![status], vec![gpus])),
        }
    }
    (ps.is_some(), models)
}

pub(crate) fn models_text(running: bool, models: &[ServedModel]) -> String {
    // The models part of goethe status: one row per served model, or what to do when there are none.
    use goethe_core::term::Table;
    if !running {
        return String::new();
    }
    if models.is_empty() {
        return format!("{}\n", no_models_text());
    }
    let mut table = Table::new(&["MODEL", "STATUS", "INSTANCES", "GPUS"]);
    for (id, st, g) in models {
        table.row(vec![id.clone(), goethe_core::term::status(&served_state(st)), st.len().to_string(), g.join(" ")]);
    }
    table.render()
}
