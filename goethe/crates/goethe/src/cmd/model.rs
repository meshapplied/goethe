// goethe install, load, unload, ps, launch and models alias: picking the model a word names, and what each prints.

use crate::*;

pub(crate) fn pick_model(
    query: &str,
    hits: Vec<String>,
    what: &str,
    allow_fuzzy: bool,
) -> Result<Option<String>, String> {
    // One match is used (a fuzzy one refused unless allow_fuzzy); several are offered in a menu on a terminal and listed otherwise; none is None.
    match hits.len() {
        0 => Ok(None),
        1 => {
            if hits[0] != query {
                if !allow_fuzzy {
                    return Err(format!("{query} matches {what} {} only by a fuzzy match; refused without a terminal or with --json: name it exactly", hits[0]));
                }
                eprintln!("using {what} {}", hits[0]);
            }
            Ok(hits.into_iter().next())
        }
        _ if std::io::IsTerminal::is_terminal(&std::io::stdin())
            && std::io::IsTerminal::is_terminal(&std::io::stderr()) =>
        {
            eprintln!("{query} matches {} {what}s; which one?", hits.len());
            match goethe_core::term::select(&hits, 0)? {
                Some(i) => Ok(Some(hits[i].clone())),
                None => Err("cancelled".to_string()),
            }
        }
        _ => Err(format!(
            "{query} matches several {what}s: {}; name one of them",
            hits.join(", ")
        )),
    }
}

pub(crate) fn installed_id(id: &str, strict: bool, json: bool) -> String {
    // The installed model the user meant: exact id, any case, folder name or exact alias, else every model whose id has all the words; strict callers stop when nothing matches.
    let home = goethe_home();
    let exact = (validate_model_id(id).is_ok()).then(|| models::resolve_installed_id(&home, id));
    let near = match exact {
        Some(Ok(found)) => {
            if found != id {
                eprintln!("using installed model {found}");
            }
            return found;
        }
        Some(Err(e)) => Some(e),
        None => None,
    };
    let aliases = alias::list().unwrap_or_default();
    if let Some((_, target)) = aliases.iter().find(|(a, _)| a == id) {
        eprintln!("using installed model {target} (alias {id})");
        return target.clone();
    }
    let near = aliases.iter().find(|(a, _)| a.eq_ignore_ascii_case(id)).map(|(a, _)| format!("no installed model or alias is {id}; aliases match case exactly: did you mean {a}?")).or(near);
    let allow_fuzzy = !json
        && std::io::IsTerminal::is_terminal(&std::io::stdin())
        && std::io::IsTerminal::is_terminal(&std::io::stderr());
    match pick_model(
        id,
        models::word_matches(id, &models::installed_ids(&home)),
        "installed model",
        allow_fuzzy,
    ) {
        Ok(Some(found)) => found,
        Ok(None) if strict => {
            eprintln!(
                "{}",
                near.unwrap_or_else(|| format!(
                    "no installed model matches {id} (goethe models lists them)"
                ))
            );
            std::process::exit(1);
        }
        Ok(None) => id.to_string(),
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(2);
        }
    }
}

pub(crate) fn exact_installed(
    id: &str,
    installed: &[String],
    aliases: &[(String, String)],
) -> Result<String, String> {
    // A destructive command without a question (--yes) takes only an exact installed id or alias; a near match is named, never acted on.
    if installed.iter().any(|m| m == id) {
        return Ok(id.to_string());
    }
    if let Some((_, target)) = aliases.iter().find(|(a, _)| a == id) {
        return Ok(target.clone());
    }
    let near = models::word_matches(id, installed);
    Err(match near.is_empty() {
        true => format!("{id} is not an installed model id or alias (goethe models lists them)"),
        false => format!(
            "with --yes, name the model exactly; {id} matches {}",
            near.join(", ")
        ),
    })
}

pub(crate) fn quant_suffix(query: &str) -> (String, Option<String>) {
    // `model:QUANT` (Hugging Face style): the model, and the quant after the last ':'; a folder named with a ':' stays whole.
    match query.rsplit_once(':') {
        Some((m, q)) if !std::path::Path::new(query).is_dir() => {
            (m.to_string(), Some(q.to_string()).filter(|q| !q.is_empty()))
        }
        _ => (query.to_string(), None),
    }
}

pub(crate) fn install_target(query: &str) -> String {
    // A local folder or an org/name id as given; otherwise words from a catalog or installed model's name.
    if std::path::Path::new(query).is_dir()
        || query.starts_with(['.', '/', '~'])
        || validate_model_id(query).is_ok()
    {
        return query.to_string();
    }
    let mut ids = models::installed_ids(&goethe_home());
    if let Ok(reg) = goethe_core::registry::fetch(&goethe_core::registry::registry_url()) {
        ids.extend(reg.models.into_iter().map(|m| m.id));
    }
    let allow_fuzzy = std::io::IsTerminal::is_terminal(&std::io::stdin())
        && std::io::IsTerminal::is_terminal(&std::io::stderr());
    match pick_model(query, models::word_matches(query, &ids), "catalog model", allow_fuzzy) {
        Ok(Some(id)) => id,
        Ok(None) => usage(format!("no catalog model matches {query}; give a Hugging Face id such as org/name (goethe models lists the catalog)")),
        Err(e) => usage(e),
    }
}

pub(crate) fn checked_id(id: &str) -> &str {
    if let Err(e) = validate_model_id(id) {
        usage(e);
    }
    id
}

pub(crate) fn do_alias(a: AliasArgs) -> Result<(), String> {
    // goethe models alias set ALIAS MODEL | remove ALIAS…: nothing lists them.
    match a.cmd {
        Some(AliasCommands::Set { alias, model }) => {
            let attached = goethe_core::db::open(&goethe_home())
                .is_ok_and(|c| goethe_core::attach::is_attached(&c, &model));
            let model = if attached {
                model
            } else {
                installed_id(&model, true, false)
            };
            alias::set(&alias, &model).map(|()| println!("Alias {alias} now points to {model}"))
        }
        Some(AliasCommands::Remove { aliases }) => each(aliases, |x| {
            alias::remove(&x).map(|()| println!("Removed alias {x}"))
        }),
        None => alias::list().map(|rows| print!("{}", alias_text(&rows))),
    }
}

pub(crate) struct DoLoadArgs {
    pub(crate) model_id: String,
    pub(crate) gpus: Option<String>,
    pub(crate) ctx: Option<u64>,
    pub(crate) max_conc: Option<u64>,
    pub(crate) tp: Option<u64>,
    pub(crate) ep: Option<u64>,
    pub(crate) numerics: Option<String>,
    pub(crate) mem_fraction: Option<f64>,
    pub(crate) yes: bool,
    pub(crate) replica: bool,
    pub(crate) fallback: bool,
    pub(crate) extra: Vec<String>,
    pub(crate) no_wait: bool,
    pub(crate) json: bool,
}

pub(crate) fn do_load(args: DoLoadArgs) -> Result<(), String> {
    // Validate locally, warn about host RAM for offloading cards, then load with the foreign-process prompt.
    checked_id(&args.model_id);
    if let Err(e) = config::validate_limits(&goethe_home(), &args.model_id, args.ctx, args.max_conc)
    {
        usage(e);
    }
    if let (Some(ep), Some(tp)) = (args.ep, args.tp) {
        if tp % ep != 0 {
            usage(format!("--tp {tp} is not divisible by --ep {ep}"));
        }
    }
    if let Some(msg) = goethe_core::sglang_infer::reserved_flag_error(&args.extra) {
        usage(msg);
    }
    if let Some(Err(e)) = args.mem_fraction.map(goethe_proto::MemFraction::try_from) {
        return Err(goethe_core::errcode::coded(
            goethe_core::errcode::Code::ModelLoad,
            e,
        ));
    }
    if let Some(warning) = models::host_ram_warning(&goethe_home(), &args.model_id) {
        eprintln!("{warning}");
    }
    let mut extra = args.extra;
    if let Some(ep) = args.ep {
        if ep > 1 {
            extra.push("--ep-size".to_string());
            extra.push(ep.to_string());
        }
    }
    let params = json!({
        "model_id": args.model_id,
        "gpus": args.gpus,
        "ctx": args.ctx,
        "max_conc": args.max_conc,
        "tp": args.tp,
        "numerics": args.numerics,
        "mem_fraction": args.mem_fraction,
        "force": args.yes,
        "yes": args.yes,
        "replica": args.replica,
        "fallback": args.fallback,
        "extra_sglang_args": extra,
        "async_finish": true,
    });
    install::run_load(params, args.no_wait, args.json)?;
    if !args.json {
        print!("{}", client_snippet_text(&args.model_id));
    }
    Ok(())
}

pub(crate) fn client_snippet_text(model: &str) -> String {
    // Every way to call the loaded model from this machine, after goethe load; no network lookup, the key is a placeholder.
    let home = goethe_home();
    let base = format!(
        "{}://{}/v1",
        nginx::gateway_scheme(&home),
        nginx::gateway_connect_addr(&home)
    );
    format!(
        "\n{}\n",
        goethe_core::api_schema::snippet(&base, model, "<your_api_key>", Some(&cert_path()))
    )
}

pub(crate) fn alias_text(rows: &[(String, String)]) -> String {
    if rows.is_empty() {
        return goethe_core::term::commands(
            "No aliases yet. Set one with:",
            &["goethe models alias set <alias> <model>"],
        );
    }
    let mut table = goethe_core::term::Table::new(&["ALIAS", "MODEL", "TYPE"]);
    for (a, m) in rows {
        let kind = if goethe_core::alias::is_pattern(a) {
            "pattern"
        } else {
            "exact"
        };
        table.row(vec![a.clone(), m.clone(), kind.to_string()]);
    }
    table.render()
}

pub(crate) fn do_unload(model_id: Option<&str>, force: bool) -> Result<(), String> {
    // Unload one model (or all), then confirm how many instances stopped; a model goethe knows nothing about exits 1.
    let (live, known) = unload_counts(model_id);
    let reply = rpc::call(
        "unload",
        json!({"model_id": model_id, "all": model_id.is_none(), "force": force}),
    )
    .map_err(rpc_daemon_err)?;
    if reply.code != 0 {
        eprintln!("{}", reply.stderr);
        std::process::exit(reply.code);
    }
    let what = model_id.unwrap_or("all models");
    match (live, known) {
        (_, 0) if model_id.is_some() => Err(format!(
            "{what} is not loaded; goethe ps lists loaded models"
        )),
        (_, 0) => {
            println!("nothing was loaded");
            Ok(())
        }
        (0, _) => {
            println!("unloaded {what} (no running instance; it will not be restored)");
            Ok(())
        }
        (n, _) => {
            println!(
                "unloaded {what} ({n} instance{})",
                if n == 1 { "" } else { "s" }
            );
            Ok(())
        }
    }
}

pub(crate) fn unload_counts(model_id: Option<&str>) -> (i64, i64) {
    // Live instances, and every instance or desired row, for one model or all, read before the unload.
    let home = goethe_home();
    if !home.join("state.db").is_file() {
        return (0, 0);
    }
    let Ok(con) = db::open(&home) else {
        return (0, 0);
    };
    let count = |sql: &str| {
        con.query_row(sql, [model_id], |r| r.get::<_, i64>(0))
            .unwrap_or(0)
    };
    let only = "(?1 IS NULL OR model_id = ?1)";
    let live = count(&format!(
        "SELECT COUNT(*) FROM loaded_instances WHERE status IN ('STARTING', 'RUNNING', 'RESTARTING') AND {only}"
    ));
    let rows = count(&format!(
        "SELECT COUNT(*) FROM loaded_instances WHERE {only}"
    )) + count(&format!("SELECT COUNT(*) FROM desired_loads WHERE {only}"));
    (live, rows)
}

pub(crate) fn ps_gpus_csv(row: &Value) -> String {
    row.get("gpu_indices")
        .and_then(|v| v.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|x| x.as_u64())
                .map(|n| n.to_string())
                .collect::<Vec<_>>()
                .join(",")
        })
        .unwrap_or_default()
}

pub(crate) fn ps_status(row: &Value, now: i64) -> String {
    // RESTARTING rows (crash backoff) show the coming attempt and the seconds until it.
    let status = row.get("status").and_then(|v| v.as_str()).unwrap_or("");
    if status != "RESTARTING" {
        return status.to_string();
    }
    let attempt = row.get("restarts").and_then(|v| v.as_i64()).unwrap_or(0) + 1;
    match row.get("next_attempt_at").and_then(|v| v.as_i64()) {
        Some(at) => format!(
            "RESTARTING (attempt {attempt}, next in {}s)",
            (at - now).max(0)
        ),
        None => format!("RESTARTING (attempt {attempt})"),
    }
}

pub(crate) fn print_ps_table(rows: &[Value]) {
    // Loaded instances as an aligned table with colored status, or a hint when nothing is loaded.
    if rows.is_empty() {
        print!("{}", no_models_text());
        return;
    }
    let now = goethe_core::sys::unix_secs();
    let mut table = goethe_core::term::Table::new(&[
        "INSTANCE",
        "MODEL",
        "RUNTIME",
        "SLOT",
        "STATUS",
        "GPUS",
        "PORT",
        "VRAM_GB",
        "RESTARTS",
        "IN_FLIGHT",
        "TOK_PER_S",
    ]);
    for row in rows {
        let inst = row
            .get("instance_id")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let model = row.get("model_id").and_then(|v| v.as_str()).unwrap_or("");
        let runtime = row.get("runtime").and_then(|v| v.as_str()).unwrap_or("-");
        let slot = row.get("slot_key").and_then(|v| v.as_str()).unwrap_or("");
        let status = ps_status(row, now);
        let gpus = ps_gpus_csv(row);
        let port = row
            .get("internal_port")
            .and_then(|v| v.as_i64())
            .unwrap_or(0);
        let vram = row
            .get("allocated_vram_gb_per_gpu")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);
        let restarts = row.get("restarts").and_then(|v| v.as_i64()).unwrap_or(0);
        let inflight = row.get("in_flight").and_then(|v| v.as_u64()).unwrap_or(0);
        let tps = row
            .get("tokens_per_s_1m")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);
        table.row(vec![
            inst.to_string(),
            model.to_string(),
            runtime.to_string(),
            slot.to_string(),
            goethe_core::term::status(&status),
            gpus,
            port.to_string(),
            format!("{vram:.2}"),
            restarts.to_string(),
            inflight.to_string(),
            format!("{tps:.1}"),
        ]);
    }
    table.print();
}

pub(crate) fn no_models_text() -> String {
    goethe_core::term::commands(
        "No models loaded. Pick one and load it:",
        &["goethe models", "goethe load <model-id>"],
    )
}

pub(crate) fn do_launch(
    words: Vec<String>,
    keep_traffic: bool,
    rest: Vec<String>,
) -> Result<(), String> {
    // goethe launch [AGENT] [MODEL] [-- ARGS]: the shell around core::launch; every refusal is typed and exits 2.
    use goethe_core::errcode::{coded, Code};
    use goethe_core::launch;
    let refuse = |code: Code, msg: String| -> ! { usage(coded(code, msg)) };
    let (agent, asked) = match words.first().and_then(|w| launch::agent(w)) {
        Some(a) => (a, words.get(1)),
        None if rest.is_empty() && words.is_empty() => usage("name an agent (claude, codex or opencode), or a command after --: goethe launch claude"),
        None if rest.is_empty() => usage(format!("{} is not an agent (claude, codex, opencode); to run a command on a model: goethe launch MODEL -- COMMAND", words[0])),
        None if words.len() > 1 => usage("the generic form takes at most one MODEL before --"),
        None => (&launch::GENERIC, words.first()),
    };
    let home = goethe_home();
    rpc::call("ps", json!(null)).map_err(rpc_daemon_err)?;
    let loaded = launch::loaded(&home);
    let asked = asked.map(|m| installed_id(m, true, true));
    let who = if agent.bin.is_empty() {
        "MODEL -- COMMAND".to_string()
    } else {
        format!("{} MODEL", agent.name)
    };
    let terminal = std::io::IsTerminal::is_terminal(&std::io::stdin())
        && std::io::IsTerminal::is_terminal(&std::io::stderr());
    let asked = match (&asked, loaded.len() > 1 && terminal) {
        (None, true) => {
            let names: Vec<String> = loaded.iter().map(|s| s.model.clone()).collect();
            Some(
                goethe_core::term::select(&names, 0)?
                    .map(|i| names[i].clone())
                    .ok_or("cancelled")?,
            )
        }
        _ => asked,
    };
    let served = launch::pick(&loaded, asked.as_deref(), &who)
        .unwrap_or_else(|e| refuse(Code::LaunchModel, e));
    let root = format!(
        "{}://{}",
        nginx::gateway_scheme(&home),
        nginx::gateway_connect_addr(&home)
    );
    let cert = (root.starts_with("https")).then(cert_path);
    let gw = launch::Gateway {
        root: &root,
        cert: cert.as_deref(),
    };
    let code =
        launch::run(&home, agent, &rest, &gw, &served, keep_traffic).unwrap_or_else(|e| usage(e));
    std::process::exit(code)
}

pub(crate) fn do_ps(json: bool) -> Result<(), String> {
    let reply = rpc::call("ps", json!(null)).map_err(rpc_daemon_err)?;
    if reply.code != 0 {
        eprintln!("{}", reply.stderr);
        std::process::exit(reply.code as i32);
    }
    let Ok(Value::Array(mut rows)) = serde_json::from_str(reply.stdout.trim()) else {
        return Err(
            "goethed answered ps with something that is not a list of instances".to_string(),
        );
    };
    rows.extend(goethe_core::attach::ps_rows(&goethe_home()));
    if json {
        println!("{}", Value::Array(rows));
    } else {
        print_ps_table(&rows);
    }
    Ok(())
}

pub(crate) fn do_connect(
    harness_name: Option<String>,
    models: Vec<String>,
    json: bool,
) -> Result<(), String> {
    use goethe_core::harness::{self, Harness};
    let home = goethe_home();
    let user_home = std::env::var_os("HOME")
        .map(std::path::PathBuf::from)
        .ok_or("HOME is not set")?;
    let Some(name) = harness_name else {
        let detected = harness::detect_all(&home);
        if json {
            println!(
                "{}",
                serde_json::to_string_pretty(&detected).map_err(|e| e.to_string())?
            );
            return Ok(());
        }
        println!("Supported harnesses (persistent config):");
        for d in &detected {
            println!("  {:<10} {:<12} {}", d.harness, d.name, d.detail);
        }
        println!("Session-only harnesses: claude, codex (run: goethe launch <agent>)");
        println!("Connect one with: goethe connect <opencode|pi|grok|hermes>");
        return Ok(());
    };
    let h = Harness::parse(&name)?;
    rpc::call("ps", json!(null)).map_err(rpc_daemon_err)?;
    let req = if models.is_empty() {
        None
    } else {
        Some(models.as_slice())
    };
    let out = harness::connect(&home, &user_home, h, req, None, None, None)?;
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&out).map_err(|e| e.to_string())?
        );
        return Ok(());
    }
    println!(
        "Connected {} (v{}) to {}",
        h.display_name(),
        out.version,
        out.endpoint
    );
    println!(
        "  Key ID:  {} ({})",
        out.key_id,
        if out.reused_key { "reused" } else { "created" }
    );
    println!("  Models:  {}", out.models.join(", "));
    for s in &out.skipped_models {
        println!(
            "  Skipped: {} (context {} < minimum {} for {})",
            s.model,
            s.context,
            s.min_context,
            h.display_name()
        );
    }
    println!("  Config:  {}", out.config_path);
    println!("  Creds:   {}", out.cred_path);
    Ok(())
}

pub(crate) fn do_disconnect(harness_name: String, json: bool) -> Result<(), String> {
    use goethe_core::harness::{self, Harness};
    let home = goethe_home();
    let user_home = std::env::var_os("HOME")
        .map(std::path::PathBuf::from)
        .ok_or("HOME is not set")?;
    let h = Harness::parse(&harness_name)?;
    let out = harness::disconnect(&home, &user_home, h)?;
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&out).map_err(|e| e.to_string())?
        );
        return Ok(());
    }
    println!(
        "Disconnected {} (key {} {})",
        h.display_name(),
        out.key_id,
        if out.key_revoked {
            "revoked"
        } else {
            "already absent"
        }
    );
    println!("  Config:  {}", out.config_path);
    if !out.removed_entries.is_empty() {
        println!("  Removed: {}", out.removed_entries.join(", "));
    }
    Ok(())
}
