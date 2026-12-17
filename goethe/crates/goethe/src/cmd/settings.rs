// goethe config, learn and trace: what each changes and prints.

use crate::*;

pub(crate) fn do_config_path() -> Result<(), String> {
    // One line, the file's path whether or not it exists yet: scriptable with $(goethe config path).
    println!("{}", settings::path(&goethe_home()).display());
    Ok(())
}

pub(crate) fn config_show_text(s: &Settings) -> String {
    let field = |label: &str, value: Option<String>, source: Source| {
        format!("{label}: {} ({})", value.unwrap_or_else(|| "unset".to_string()), source.label())
    };
    [
        field("api.port", s.api_port.value.map(|v| v.to_string()), s.api_port.source),
    ]
    .join("\n")
}

pub(crate) fn do_config_show(json: bool) -> Result<(), String> {
    let home = goethe_home();
    let s = Settings::load(&home)?;
    for w in &s.warnings {
        eprintln!("{w}");
    }
    if json {
        let field = |value: Option<String>, source: Source| serde_json::json!({"value": value, "source": source.label()});
        println!(
            "{}",
            serde_json::json!({
                "api": {
                    "port": field(s.api_port.value.map(|v| v.to_string()), s.api_port.source),
                },
                "path": settings::path(&home).display().to_string(),
            })
        );
    } else {
        println!("{}", config_show_text(&s));
    }
    Ok(())
}

pub(crate) fn do_config_edit() -> Result<(), String> {
    // Creates the commented template on first use, then hands the file to $EDITOR (default: vi).
    let path = settings::ensure_template(&goethe_home())?;
    let editor = std::env::var("EDITOR").unwrap_or_else(|_| "vi".to_string());
    let status = std::process::Command::new(&editor)
        .arg(&path)
        .status()
        .map_err(|e| format!("could not run {editor} {}: {e}", path.display()))?;
    if !status.success() {
        return Err(format!("{editor} exited with {status}"));
    }
    let s = Settings::load(&goethe_home())?;
    for w in &s.warnings {
        eprintln!("{w}");
    }
    println!("saved {}", path.display());
    Ok(())
}

pub(crate) fn do_learn(action: Option<&str>, models: &[String], print: Option<&str>, json: bool) -> Result<(), String> {
    let home = goethe_home();
    ensure_layout(&home).map_err(|e| format!("layout: {e}"))?;
    if let Some(session) = print {
        println!("{}", learn::print_session(&home, session, json)?);
        return Ok(());
    }
    if let Some(a @ ("on" | "off")) = action {
        let small = learn::set(&home, a == "on", models)?;
        for (id, ctx) in &small {
            eprintln!("Warning: {id} has a context of {ctx} tokens. Under {} tokens, learning can cause more compactions and use more input tokens (docs/learn.md).", learn::SMALL_CONTEXT);
        }
        if a == "on" && !json {
            eprintln!("Notes hold text from your sessions; only your user can read the folder. Updates are extra model calls, which no API key is charged for.");
        }
    }
    let st = learn::status(&home)?;
    if json {
        println!("{}", serde_json::to_string_pretty(&st).unwrap_or_default());
    } else {
        print!("{}", learn_text(&st));
    }
    Ok(())
}

pub(crate) fn learn_text(st: &Value) -> String {
    let mut out = String::new();
    for (name, value) in learn::status_rows(st) {
        out.push_str(&format!("{name:<9}{value}\n"));
    }
    for row in st["recent"].as_array().into_iter().flatten() {
        out.push_str(&format!("  {}  {} entries, {} compactions, {}\n", row["session"].as_str().unwrap_or(""), row["entries"], row["compactions"], row["updated_at"].as_str().unwrap_or("")));
    }
    if st["on"].as_bool() != Some(true) {
        out.push_str(&goethe_core::term::commands("Turn it on with:", &["goethe learn on"]));
    }
    out
}

pub(crate) fn do_trace(action: Option<&str>, keys: &[String], all_keys: bool, dir: Option<&str>, max_gb: Option<f64>, json: bool) -> Result<(), String> {
    let home = goethe_home();
    ensure_layout(&home).map_err(|e| format!("layout: {e}"))?;
    match action {
        Some(a @ ("on" | "off")) => {
            trace::set(&home, Some(a == "on"), keys, all_keys, dir, max_gb)?;
            if a == "on" && !json {
                eprintln!("Traces hold whole prompts and replies, including anything secret clients send; only your user can read the folder.");
            }
        }
        _ if dir.is_some() || max_gb.is_some() => trace::set(&home, None, keys, false, dir, max_gb)?,
        _ => {}
    }
    let st = trace::status(&home)?;
    if json {
        println!("{}", serde_json::to_string_pretty(&st).unwrap_or_default());
    } else {
        print!("{}", trace_text(&st));
    }
    Ok(())
}

pub(crate) fn trace_text(st: &Value) -> String {
    let names = |v: &Value| -> String {
        v.as_array()
            .into_iter()
            .flatten()
            .map(|k| match k["name"].as_str().filter(|n| !n.is_empty()) {
                Some(n) => format!("{n} ({})", k["id"].as_str().unwrap_or("")),
                None => k["id"].as_str().unwrap_or("").to_string(),
            })
            .collect::<Vec<_>>()
            .join(", ")
    };
    let scope = if st["all_keys"].as_bool().unwrap_or(false) {
        match names(&st["except"]) {
            e if e.is_empty() => "every API key".to_string(),
            e => format!("every API key except {e}"),
        }
    } else {
        match names(&st["keys"]) {
            k if k.is_empty() => String::new(),
            k => format!("only {k}"),
        }
    };
    let recording = if st["recording"].as_bool().unwrap_or(false) {
        format!("on, {scope}")
    } else {
        let why = st["stopped"].as_str().map(|w| format!(", turned off automatically: {w}")).unwrap_or_default();
        let resumes = if scope.is_empty() { String::new() } else { format!("; on resumes {scope}") };
        format!("off{why}{resumes}")
    };
    let mut rows = vec![("Recording", recording), ("Folder", st["dir"].as_str().unwrap_or("").to_string())];
    let free = st["free_bytes"].as_u64().map(|b| format!(", {} free on the disk", trace::human_bytes(b))).unwrap_or_default();
    rows.push(("Size", format!("{} of a {} GB limit{free}", trace::human_bytes(st["bytes"].as_u64().unwrap_or(0)), st["max_gb"])));
    let count = |v: &Value, word: &str| match v.as_u64().unwrap_or(0) {
        1 => format!("1 {word}"),
        n => format!("{n} {word}s"),
    };
    rows.push((
        "Sessions",
        format!("{}, {}, {}", count(&st["sessions"], "session"), count(&st["turns"], "turn"), count(&st["models"], "model version")),
    ));
    if let Some(t) = st["last_turn_at"].as_str() {
        rows.push(("Last turn", t.to_string()));
    }
    if let Some(p) = st["paused"].as_str().filter(|_| st["recording"].as_bool().unwrap_or(false)) {
        rows.push(("Paused", format!("{p}; recording resumes when space is freed")));
    }
    let d = &st["dropped"];
    let dropped: u64 = ["queue_full", "paused", "errors"].iter().filter_map(|k| d[*k].as_u64()).sum();
    if dropped > 0 {
        rows.push(("Dropped", format!("{dropped} (queue full {}, while paused {}, write errors {})", d["queue_full"], d["paused"], d["errors"])));
    }
    let mut out: String = rows.iter().map(|(k, v)| format!("{k:<11} {v}\n")).collect();
    if st["stopped"].is_string() {
        let more = format!("goethe trace on --max-gb {}", (st["max_gb"].as_f64().unwrap_or(trace::DEFAULT_MAX_GB) * 2.0).ceil());
        out.push_str(&goethe_core::term::commands("Raise the limit and turn it back on, or delete traces first:", &[&more]));
    } else if !st["recording"].as_bool().unwrap_or(false) {
        out.push_str(&goethe_core::term::commands("Turn it on with:", &["goethe trace on"]));
    }
    out
}
