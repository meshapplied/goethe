// goethe CLI entrypoint: parse the command line (cli.rs), refuse what a container image or a missing --yes rules out, and hand each command to cmd/ or goethe-core.

mod ask;
mod cli;
mod cmd;
mod complete;
mod container;
mod help;
mod spec;
use clap::{CommandFactory, Parser, Subcommand};
use cli::*;
use cmd::{api::*, model::*, settings::*, system::*};
use goethe_core::alias;
use goethe_core::config::{self, ConfigOpts};
use goethe_core::db;
use goethe_core::gpu_policy;
use goethe_core::hw;
use goethe_core::install::{self, InstallOpts};
use goethe_core::learn;
use goethe_core::models;
use goethe_core::nginx;
use goethe_core::paths::{ensure_layout, goethe_home, validate_model_id};
use goethe_core::recommend;
use goethe_core::rpc;
use goethe_core::security;
use goethe_core::settings::{self, Settings, Source};
use goethe_core::shutdown;
use goethe_core::trace;
use help::*;
use serde_json::{json, Value};
use spec::{
    ArgMeta, CmdMeta,
    Fact::{Daemon, Gpu, Installed, Key, Loaded},
};

use goethe_core::chooser::{CTX_MAX, MAX_CONC};

fn usage(msg: impl std::fmt::Display) -> ! {
    eprintln!("error: {msg}");
    std::process::exit(2);
}

fn each<T>(items: Vec<T>, act: impl Fn(T) -> Result<(), String>) -> Result<(), String> {
    // Apply one action to every value given; all are tried, and the errors are reported together.
    let errors: Vec<String> = items
        .into_iter()
        .filter_map(|item| act(item).err())
        .collect();
    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors.join("\n"))
    }
}

fn parse_gpu_name(raw: &str) -> Result<u32, String> {
    // "gpu2", as goethe gpu lists it; a bare index is accepted too.
    let t = raw.trim().to_ascii_lowercase();
    t.strip_prefix("gpu")
        .unwrap_or(&t)
        .parse()
        .map_err(|_| format!("{raw} is not a GPU name like gpu2 (goethe gpu lists them)"))
}

fn print_version() {
    // The version; on a terminal also whether a newer one is published, with the command to get it.
    println!("{}", goethe_core::build_info::version_line());
    if std::io::IsTerminal::is_terminal(&std::io::stdout()) {
        if let Some(newer) = goethe_core::update::newer_published() {
            println!(
                "\nUpdate available: goethe {newer}\n\n{}",
                goethe_core::term::command("goethe update")
            );
        }
    }
}

fn ask_cli_validate(argv: &[String]) -> Result<(), clap::Error> {
    // Ask checks every command it plans by parsing it exactly as goethe would.
    Cli::try_parse_from(argv).map(|_| ())
}

fn home_screen() -> Result<(), String> {
    // goethe alone on a terminal: the main menu, with the same Ask as goethe ask.
    goethe_core::menu::run(goethe_core::menu::MenuHooks {
        ask: ask::menu_driver(Cli::command(), ask_cli_validate),
    })
}

fn opt_gpus(gpu: Vec<u32>) -> Option<Vec<u32>> {
    (!gpu.is_empty()).then_some(gpu)
}

fn extras_given(args: &[String]) -> bool {
    // Whether the command line has a `--`, so `goethe load m --save --` (no flags after it) clears the stored engine flags.
    args.iter().any(|a| a == "--")
}

fn main() {
    goethe_core::errcode::set_component("cli");
    goethe_core::errcode::install_panic_hook();
    clap_complete::CompleteEnv::with_factory(|| spec::with_completers(Cli::command()))
        .bin("goethe")
        .complete();
    let args: Vec<String> = std::env::args().collect();
    if args.len() == 2 && (args[1] == "--version" || args[1] == "-V") {
        print_version();
        return;
    }
    if args.len() == 2 && args[1] == "--build-info" {
        println!("{}", goethe_core::build_info::build_line());
        return;
    }
    if args.len() == 1
        && std::io::IsTerminal::is_terminal(&std::io::stdin())
        && std::io::IsTerminal::is_terminal(&std::io::stdout())
    {
        if let Err(e) = home_screen() {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
        return;
    }
    if args.len() == 1 || (args.len() == 2 && matches!(args[1].as_str(), "-h" | "--help" | "help"))
    {
        print!("{}", top_help(&goethe_core::onboard::suggested(true)));
        return;
    }
    if args.len() >= 2 && matches!(args[1].as_str(), "ask" | "?") {
        goethe_core::features::command(&goethe_core::paths::goethe_home(), "ask");
        let code = ask::run(&args, Cli::command(), ask_cli_validate);
        if code != 0 {
            std::process::exit(code);
        }
        return;
    }
    let matches = Cli::command()
        .try_get_matches_from(&args)
        .unwrap_or_else(|e| e.exit());
    let cli =
        <Cli as clap::FromArgMatches>::from_arg_matches(&matches).unwrap_or_else(|e| e.exit());
    if cli.version {
        print_version();
        return;
    }
    if !matches!(cli.command, Commands::Doctor { security: true, .. }) {
        if let Some(name) = matches.subcommand_name() {
            goethe_core::features::command(&goethe_core::paths::goethe_home(), name);
        }
    }
    goethe_core::step::set_verbose(cli.verbose);
    goethe_core::step::begin(
        &goethe_core::paths::goethe_home(),
        args.iter()
            .skip(1)
            .find(|a| !a.starts_with('-'))
            .map_or("goethe", String::as_str),
    );
    let terminal = std::io::IsTerminal::is_terminal(&std::io::stdout())
        && std::io::IsTerminal::is_terminal(&std::io::stderr());
    let quiet = matches!(
        cli.command,
        Commands::Install { .. }
            | Commands::Remove { .. }
            | Commands::Run { .. }
            | Commands::Load {
                json: false,
                dry_run: false,
                ..
            }
    );
    goethe_core::step::set_compact(terminal && quiet);
    if let Some(why) = image_refusal(&cli.command, goethe_core::paths::image().as_deref()) {
        fail(why.to_string());
    }
    let result = match cli.command {
        Commands::Container { check } => std::process::exit(container::run(check)),
        Commands::Start => goethe_core::menu::start(),
        Commands::Up { no_boot } => do_up(!no_boot),
        Commands::Down {
            keep_engines: false,
        } => shutdown::run_down(),
        Commands::Down { keep_engines: true } => {
            goethe_core::service::stop_keeping_engines().map(|(before, kept)| {
                if before > 0 {
                    println!("{}", goethe_core::service::kept_text(before, kept));
                }
            })
        }
        Commands::Status => do_status(),
        Commands::Metrics => goethe_core::menu::metrics(),
        Commands::Ps { json } => do_ps(json),
        Commands::Install {
            model,
            load,
            gpu,
            ctx,
            max_conc,
            no_wait,
            force,
            trust_remote_code,
            yes,
            hf_token,
            name,
            copy,
            fallback,
            engine,
            dry_run,
            extra,
        } => {
            if hf_token {
                let token = goethe_core::term::ask_secret("Hugging Face token:")
                    .unwrap_or_else(|e| usage(e));
                let account = goethe_core::hf::whoami(&token).unwrap_or_else(|e| usage(e));
                eprintln!("token accepted for {account}");
                goethe_core::hf::set_token(Some(token));
            }
            let (query, mut quant) = quant_suffix(&model.join(" "));
            let model_id = install_target(&query);
            if let Some(q) = quant.take_if(|_| std::path::Path::new(&model_id).is_dir()) {
                eprintln!("note: {model_id} is a local folder; :{q} is ignored");
            }
            if let Some(n) = name.as_deref() {
                checked_id(n);
            }
            if let Some(msg) = goethe_core::sglang_infer::reserved_flag_error(&extra) {
                usage(msg);
            }
            install::run(InstallOpts {
                model_id,
                ctx,
                max_conc,
                tp: None,
                gpus: opt_gpus(gpu),
                load,
                force,
                no_verify: false,
                name,
                copy_local: copy,
                sglang_args: extra,
                no_wait,
                trust_remote_code,
                yes,
                reset: force,
                quant,
                fallback,
                engine,
                dry_run,
            })
        }
        Commands::Remove {
            model,
            yes,
            force,
            traces,
        } => {
            let traces = traces.map(|t| t == "delete");
            let aliases = alias::list().unwrap_or_default();
            each(model, |id| {
                if !aliases.iter().any(|(a, _)| *a == id) {
                    checked_id(&id);
                }
                let id = if yes {
                    exact_installed(&id, &models::installed_ids(&goethe_home()), &aliases)?
                } else {
                    installed_id(&id, false, false)
                };
                models::run_remove(&id, yes, force, traces)
            })
        }
        Commands::Load {
            model,
            gpu,
            tp,
            ctx,
            max_conc,
            ep,
            numerics,
            mem_fraction,
            save,
            dry_run,
            yes,
            replica,
            fallback,
            no_wait,
            json,
            extra,
        } => {
            let model_id = installed_id(&model.join(" "), true, json);
            let tp = if gpu.is_empty() {
                tp
            } else {
                Some(gpu.len() as u64)
            };
            let saved = save.then(|| {
                if let Some(msg) = goethe_core::sglang_infer::reserved_flag_error(&extra) {
                    usage(msg);
                }
                if let Err(e) = config::validate_limits(&goethe_home(), &model_id, ctx, max_conc) {
                    usage(e);
                }
                config::run(ConfigOpts {
                    model_id: model_id.clone(),
                    ctx,
                    max_conc,
                    tp: (!gpu.is_empty()).then_some(gpu.len() as u64),
                    gpus: opt_gpus(gpu.clone()),
                    sglang_args: extra.clone(),
                    clear_sglang_args: extras_given(&args),
                })
            });
            match (saved, dry_run) {
                (Some(Err(e)), _) => Err(e),
                (_, true) => hw::run_pick_gpus(hw::PickArgs {
                    tp,
                    model: Some(checked_id(&model_id)),
                    ctx,
                    max_conc,
                    gpus: &gpu,
                }),
                _ => do_load(DoLoadArgs {
                    model_id,
                    gpus: opt_gpus(gpu)
                        .map(|v| v.iter().map(u32::to_string).collect::<Vec<_>>().join(",")),
                    ctx,
                    max_conc,
                    tp,
                    ep,
                    numerics,
                    mem_fraction,
                    yes,
                    replica,
                    fallback,
                    extra: if save { Vec::new() } else { extra },
                    no_wait,
                    json,
                }),
            }
        }
        Commands::Unload { model, all, force } => match (model.is_empty(), all) {
            (true, _) => do_unload(None, force),
            _ => each(model, |id| {
                do_unload(Some(&installed_id(&id, false, false)), force)
            }),
        },
        Commands::Attach { name, url } => {
            goethe_core::attach::attach(&goethe_home(), &name, &url).map(|text| print!("{text}"))
        }
        Commands::Detach { name } => goethe_core::attach::detach(&goethe_home(), &name)
            .map(|ids| println!("Detached {name}: {}", ids.join(", "))),
        Commands::Launch {
            words,
            keep_agent_traffic,
            rest,
        } => do_launch(words, keep_agent_traffic, rest),
        Commands::Connect {
            harness,
            models,
            json,
        } => do_connect(harness, models, json),
        Commands::Disconnect { harness, json } => do_disconnect(harness, json),
        Commands::Run {
            args,
            keep,
            plain,
            thinking,
        } => goethe_core::run::run(
            &args,
            goethe_core::run::Opts {
                keep,
                plain,
                thinking,
            },
        ),
        Commands::Models {
            json,
            installed,
            available,
            all,
            cmd: None,
        } => models::run_list(json, installed, available, all),
        Commands::Models {
            cmd: Some(ModelsCommands::Recommend { json }),
            ..
        } => recommend::run(json),
        Commands::Models {
            cmd: Some(ModelsCommands::Scan { dir, yes, json }),
            ..
        } => goethe_core::scan::run(goethe_core::scan::ScanOpts { yes, json, dir }),
        Commands::Models {
            cmd: Some(ModelsCommands::Alias(a)),
            ..
        } => do_alias(a),
        Commands::Logs {
            target,
            follow,
            lines,
        } => {
            let target = target.join(" ");
            match target.as_str() {
                "goethed" | "daemon" => {
                    goethe_core::logs::run_logs(goethe_core::logs::LogTarget::Daemon, follow, lines)
                }
                "gateway" => goethe_core::logs::run_logs(
                    goethe_core::logs::LogTarget::Gateway,
                    follow,
                    lines,
                ),
                t => {
                    let t = if t.starts_with("inst-") {
                        t.to_string()
                    } else {
                        installed_id(t, false, false)
                    };
                    goethe_core::logs::run_logs(
                        goethe_core::logs::LogTarget::Model(&t),
                        follow,
                        lines,
                    )
                }
            }
        }
        Commands::Api { json, cmd: None } => do_api(json),
        Commands::Api {
            cmd: Some(ApiCommands::Keys(k)),
            ..
        } => do_keys(k),
        Commands::Api {
            cmd: Some(ApiCommands::Expose(e)),
            ..
        } => do_expose(e),
        Commands::Api {
            cmd: Some(ApiCommands::Allow(a)),
            ..
        } => do_allow(a),
        Commands::Api {
            cmd: Some(ApiCommands::Domain(DomainArgs { cmd })),
            ..
        } => match cmd {
            Some(DomainCommands::Check { domain }) => {
                goethe_core::domain::check(&domain).map(|text| print!("{text}"))
            }
            None => goethe_core::domain::explain().map(|text| print!("{text}")),
        },
        Commands::Api {
            cmd:
                Some(ApiCommands::Share(ShareArgs {
                    cmd: Some(ShareCommands::Stop { key }),
                    ..
                })),
            ..
        } => do_share("stop", &key, &[], false, None),
        Commands::Api {
            cmd:
                Some(ApiCommands::Share(ShareArgs {
                    duration,
                    key,
                    allow,
                    dangerously_allow_all_inbound,
                    port,
                    cmd: None,
                })),
            ..
        } => do_share(
            duration.as_deref().unwrap_or("status"),
            &key,
            &allow,
            dangerously_allow_all_inbound,
            port,
        ),
        Commands::Config { cmd, json } => match cmd {
            Some(ConfigCommands::Path) => do_config_path(),
            Some(ConfigCommands::Status) | None => do_config_show(json),
            Some(ConfigCommands::Edit) => do_config_edit(),
        },
        Commands::Learn(LearnArgs { print, json, cmd }) => {
            let (action, model) = match cmd {
                Some(LearnCommands::On(s)) => (Some("on"), s.model),
                Some(LearnCommands::Off(s)) => (Some("off"), s.model),
                Some(LearnCommands::Status) | None => (None, Vec::new()),
            };
            do_learn(action, &model, print.as_deref(), json)
        }
        Commands::Trace(TraceArgs {
            dir,
            max_gb,
            json,
            cmd,
        }) => {
            let (action, key, all_keys) = match cmd {
                Some(TraceCommands::On { key, all_keys }) => (Some("on"), key, all_keys),
                Some(TraceCommands::Off { key }) => (Some("off"), key, false),
                Some(TraceCommands::Status) if dir.is_some() || max_gb.is_some() => usage("goethe trace status only shows; change the folder or the size with goethe trace --dir PATH or --max-gb GB"),
                Some(TraceCommands::Status) | None => (None, Vec::new(), false),
            };
            do_trace(action, &key, all_keys, dir.as_deref(), max_gb, json)
        }
        Commands::Gpu { json, cmd } => match cmd {
            Some(GpuCommands::Allow { gpus }) => each(gpus, do_gpu_allow),
            Some(GpuCommands::Deny { gpus }) => each(gpus, do_gpu_deny),
            None => do_gpu_list(json),
        },
        Commands::Doctor {
            explain: Some(code),
            ..
        } => match goethe_core::errcode::explain(&code) {
            Some(text) => {
                println!("{text}");
                Ok(())
            }
            None => Err(format!("{code} is not a known error code")),
        },
        Commands::Doctor { report: true, .. } => {
            println!("{}", goethe_core::doctor::report(&goethe_home()));
            Ok(())
        }
        Commands::Doctor {
            security: true,
            json,
            ..
        } => goethe_core::doctor_security::run(&goethe_home(), json),
        Commands::Doctor { snapshot: true, .. } => {
            let snap = goethe_core::snapshot::Collector::new(goethe_core::snapshot::now_rfc3339())
                .build(&goethe_home(), "interval", None);
            goethe_core::snapshot::encode(&snap)
                .map(|data| println!("{}", String::from_utf8_lossy(&data)))
        }
        Commands::Doctor { fix: true, yes, .. } => goethe_core::fix::run(yes),
        Commands::Doctor {
            model: Some(model),
            deep,
            json,
            ..
        } => goethe_core::doctor::run_model(&model, deep, json),
        Commands::Doctor {
            public,
            hardware,
            json,
            deep,
            ..
        } => match hardware {
            true => hw::run_profile(json),
            false => goethe_core::doctor::run(json, public, deep),
        },
        Commands::Update { flags, cmd } => match cmd {
            Some(UpdateCommands::Rollback) => goethe_core::pack_update::run_rollback(),
            _ => {
                let engine = cmd.is_some();
                let UpdateFlags {
                    check,
                    yes,
                    allow_downgrade,
                } = match cmd {
                    Some(UpdateCommands::Engine { check, yes }) => UpdateFlags {
                        check,
                        yes,
                        allow_downgrade: false,
                    },
                    _ => flags,
                };
                let update = goethe_core::update::run(goethe_core::update::UpdateOpts {
                    check_only: check,
                    engine,
                    yes,
                    allow_downgrade,
                });
                let packs = if goethe_core::update::packs_done() {
                    Ok(())
                } else {
                    goethe_core::pack_update::run_all(check)
                };
                match (update, packs) {
                    (Err(a), Err(b)) => Err(goethe_core::errcode::coded(
                        goethe_core::errcode::Code::UpdateFailed,
                        format!("{a}; {b}"),
                    )),
                    (Err(e), Ok(())) | (Ok(()), Err(e)) => Err(goethe_core::errcode::coded(
                        goethe_core::errcode::Code::UpdateFailed,
                        e,
                    )),
                    (Ok(()), Ok(())) => Ok(()),
                }
            }
        },
        Commands::Uninstall { keep_models, yes } => {
            goethe_core::uninstall::run(goethe_core::uninstall::UninstallOpts { keep_models, yes })
        }
        Commands::Login {
            platform_url,
            authkey,
            lifetime,
        } => {
            let linked = goethe_core::client::login::is_linked(&goethe_home());
            let login = if linked && lifetime.is_some() {
                Ok(())
            } else {
                goethe_core::client::login::login(platform_url.as_deref(), authkey.as_deref())
            };
            match (login, lifetime) {
                (Ok(()), Some(l)) if goethe_core::client::login::is_linked(&goethe_home()) => {
                    goethe_core::client::login::token_lifetime(&l)
                }
                (r, _) => r,
            }
        }
        Commands::Logout => goethe_core::client::login::logout(),
        Commands::Remote { cmd } => do_remote(cmd),
        Commands::Setup {
            pkg_url,
            from,
            keep_file_url,
            platform_url,
            no_link,
            allow_downgrade,
        } => goethe_core::setup::run(goethe_core::setup::Opts {
            pkg: pkg_url
                .or_else(|| {
                    std::env::var("GOETHE_PKG_URL")
                        .ok()
                        .filter(|v| !v.is_empty())
                })
                .unwrap_or_else(|| goethe_core::setup::DEFAULT_PKG_URL.to_string()),
            from,
            keep_file_url,
            platform_url,
            no_link,
            allow_downgrade,
        }),
        Commands::Receipt { cmd: None } => Err("usage: goethe receipt verify FILE".to_string()),
        Commands::Receipt {
            cmd: Some(ReceiptCommands::Verify { file, index, sig }),
        } => {
            let ix = index.as_deref().zip(sig.as_deref());
            match goethe_core::receipt::verify_file(&goethe_home(), &file, ix) {
                Ok(facts) => {
                    facts.iter().for_each(|f| println!("ok: {f}"));
                    println!("The receipt is unsigned: this shows it fits a published pack, not that this engine wrote it.");
                    Ok(())
                }
                Err(bad) => Err(format!("receipt not verified:\n  {}", bad.join("\n  "))),
            }
        }
        Commands::Completion { shell, cmd } => {
            let action = cmd.map(|c| match c {
                CompletionCommands::Install => "install",
                CompletionCommands::Remove => "remove",
                CompletionCommands::Status => "status",
            });
            complete::run(action, shell.as_deref())
        }
    };
    if let Err(msg) = &result {
        record_uncoded(&args, msg);
    }
    if goethe_core::errcode::recorded() {
        let home = goethe_home();
        if goethe_core::client::login::is_linked(&home) {
            goethe_core::client::link::poke_daemon();
        } else {
            goethe_core::errcode::report_unlinked(&home);
        }
    }
    if let Err(msg) = result {
        fail(msg)
    }
}

fn record_uncoded(args: &[String], msg: &str) {
    // A failure no site coded itself still gets a row; it names the command only, because the message can hold what the user typed.
    if !goethe_core::errcode::recorded() && !goethe_core::host::needs_yes(msg) {
        let cmd = args
            .iter()
            .skip(1)
            .find(|a| !a.starts_with('-'))
            .map_or("goethe", String::as_str);
        goethe_core::errcode::record(goethe_core::errcode::Code::CmdFailed, cmd);
    }
}

fn image_refusal(cmd: &Commands, image: Option<&str>) -> Option<&'static str> {
    // In the container image these would replace or stop what the image provides; each says what to do instead.
    image?;
    match cmd {
        Commands::Update { .. } => Some("this goethe comes with its container image: pull a newer ghcr.io/meshapplied/goethe tag and recreate the container"),
        Commands::Uninstall { .. } => Some("this goethe runs in a container: remove the container and its /workspace volume instead"),
        Commands::Up { .. } | Commands::Down { .. } => Some("goethed is this container's main process: start or stop the container instead"),
        Commands::Setup { .. } => Some("the container image sets itself up when it starts"),
        Commands::Completion { cmd: Some(CompletionCommands::Install), .. } => Some("tab completion is not installed in the container; run goethe commands with docker exec"),
        _ => None,
    }
}

fn fail(msg: String) -> ! {
    // Exit 3 when the only thing missing is --yes, else 1.
    eprintln!("{msg}");
    std::process::exit(if goethe_core::host::needs_yes(&msg) {
        3
    } else {
        1
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_fuzzy_single_match_is_refused_without_allow_fuzzy() {
        let hits = vec!["org/model-27b".to_string()];
        assert_eq!(
            pick_model("27b", hits.clone(), "installed model", true).unwrap(),
            Some("org/model-27b".to_string())
        );
        let err = pick_model("27b", hits, "installed model", false).unwrap_err();
        assert!(
            err.contains("fuzzy") && err.contains("org/model-27b"),
            "{err}"
        );
    }

    #[test]
    fn an_exact_single_match_is_never_refused() {
        let hits = vec!["org/model-27b".to_string()];
        assert_eq!(
            pick_model("org/model-27b", hits, "installed model", false).unwrap(),
            Some("org/model-27b".to_string())
        );
    }

    #[test]
    fn every_top_level_command_has_a_feature_counter() {
        // cli.<command> for each top-level command and ask, and no counter for a command that is gone.
        let mut names: Vec<String> = Cli::command()
            .get_subcommands()
            .map(|c| c.get_name().to_string())
            .filter(|n| n != "help")
            .collect();
        names.push("ask".into());
        names.sort();
        let mut listed: Vec<String> = goethe_proto::FEATURES
            .iter()
            .filter_map(|f| f.strip_prefix("cli."))
            .map(str::to_string)
            .collect();
        listed.sort();
        assert_eq!(names, listed);
    }

    #[test]
    fn remove_with_yes_needs_an_exact_id_or_alias() {
        let ids = vec!["org/Qwen-27B".to_string(), "org/Qwen-8B".to_string()];
        let aliases = vec![("fast".to_string(), "org/Qwen-8B".to_string())];
        assert_eq!(
            exact_installed("org/Qwen-27B", &ids, &aliases).unwrap(),
            "org/Qwen-27B"
        );
        assert_eq!(
            exact_installed("fast", &ids, &aliases).unwrap(),
            "org/Qwen-8B"
        );
        let e = exact_installed("qwen 27b", &ids, &aliases).unwrap_err();
        assert!(
            e.contains("name the model exactly") && e.contains("org/Qwen-27B"),
            "{e}"
        );
        assert!(
            exact_installed("org/qwen-27b", &ids, &aliases).is_err(),
            "case must match too"
        );
        assert!(exact_installed("FAST", &ids, &aliases).is_err());
        assert!(exact_installed("llama", &ids, &aliases)
            .unwrap_err()
            .contains("not an installed model"));
    }

    #[test]
    fn a_quant_suffix_is_split_off_the_model() {
        assert_eq!(
            quant_suffix("org/m-GGUF:Q8_0"),
            ("org/m-GGUF".to_string(), Some("Q8_0".to_string()))
        );
        assert_eq!(
            quant_suffix("qwen 8b:q4_k_m"),
            ("qwen 8b".to_string(), Some("q4_k_m".to_string()))
        );
        assert_eq!(quant_suffix("org/m"), ("org/m".to_string(), None));
        assert_eq!(quant_suffix("org/m:"), ("org/m".to_string(), None));
        let odd = std::env::temp_dir().join(format!("goethe-test-{}-m:v2", std::process::id()));
        std::fs::create_dir_all(&odd).unwrap();
        assert_eq!(
            quant_suffix(odd.to_str().unwrap()),
            (odd.to_str().unwrap().to_string(), None),
            "a folder named with a ':'"
        );
        let _ = std::fs::remove_dir(&odd);
    }

    #[test]
    fn curl_example_skips_the_cert_flag_on_plain_http() {
        assert!(
            curl_example("http://127.0.0.1:8443/v1")
                .starts_with("curl http://127.0.0.1:8443/v1/chat/completions"),
            "loopback is plain HTTP, no cert flag needed"
        );
        assert!(
            curl_example("https://10.0.0.2:8443/v1").starts_with("curl --cacert "),
            "a TLS endpoint still needs the cert flag"
        );
    }

    #[test]
    fn gateway_status_explains_scope_and_allowlist() {
        let local = gateway_status_text("127.0.0.1", 8443, "https://127.0.0.1:8443", true, 0, &[]);
        assert!(
            local.starts_with("bind: 127.0.0.1 (this host only; `goethe api expose vpn`"),
            "{local}"
        );
        assert!(
            local.contains("port: 8443\nurl: https://127.0.0.1:8443\nstate: running\n"),
            "{local}"
        );
        assert!(
            local.contains("allowlist: empty, every client is refused (goethe api allow add"),
            "{local}"
        );
        let open = gateway_status_text(
            "0.0.0.0",
            9443,
            "https://127.0.0.1:9443",
            false,
            2,
            &["tcp://1.2.3.4:4000 -> port 9443".into()],
        );
        assert!(
            open.contains("bind: 0.0.0.0 (remote clients reach it when allowlisted)"),
            "{open}"
        );
        assert!(open.contains("state: not running"), "{open}");
        assert!(
            open.contains("allowlist: 2 entries\nendpoint: tcp://1.2.3.4:4000 -> port 9443\n"),
            "{open}"
        );
    }

    #[test]
    fn status_says_running_with_the_api_and_keys_or_how_to_start() {
        let stopped = status_text(None, &[]);
        assert!(
            stopped.starts_with("goethe: ") && stopped.contains("not running"),
            "{stopped}"
        );
        assert!(stopped.ends_with("(goethe up starts it)\n"), "{stopped}");
        let fresh = status_text(Some("https://10.0.0.2:8443/v1"), &[]);
        assert!(fresh.contains("running\nAPI: https://10.0.0.2:8443/v1\nkeys: none, create one with: goethe api keys create my-app\n"), "{fresh}");
        assert_eq!(fresh.lines().count(), 3, "{fresh}");
        let keyed = status_text(
            Some("https://h/v1"),
            &[("ops".into(), "a1b2c3d4e5f6".into())],
        );
        assert!(
            keyed.contains("ops")
                && keyed.contains("a1b2c3d4e5f6")
                && !keyed.contains("Create your first"),
            "{keyed}"
        );
    }

    #[test]
    fn empty_lists_say_how_to_add_the_first_entry() {
        assert!(key_list_text(&[])
            .ends_with("Create your first API key:\n\n\t→ goethe api keys create my-app\n"));
        assert!(allowlist_text(&[]).ends_with("\t→ goethe api allow add <client-ip>/32\n"));
        assert!(alias_text(&[]).ends_with("\t→ goethe models alias set <alias> <model>\n"));
    }

    #[test]
    fn in_the_container_image_commands_that_replace_or_stop_it_refuse() {
        // update, uninstall, up, down, setup and completion install would fight the image; everything else runs as on a machine.
        for refused in [
            &["update"][..],
            &["update", "engine"],
            &["uninstall"],
            &["up"],
            &["down"],
            &["setup"],
            &["completion", "install"],
        ] {
            let cli = parse(refused).unwrap();
            assert!(
                image_refusal(&cli.command, Some("0.3.5")).is_some(),
                "{refused:?}"
            );
            assert!(
                image_refusal(&cli.command, None).is_none(),
                "{refused:?} runs on a machine"
            );
        }
        for allowed in [
            &["status"][..],
            &["install", "org/m"],
            &["api", "keys", "create", "app"],
            &["completion", "status"],
            &["container", "--check"],
        ] {
            assert!(
                image_refusal(&parse(allowed).unwrap().command, Some("0.3.5")).is_none(),
                "{allowed:?}"
            );
        }
    }

    fn parse(v: &[&str]) -> Result<Cli, clap::Error> {
        Cli::try_parse_from(std::iter::once("goethe").chain(v.iter().copied()))
    }

    #[test]
    fn actions_are_subcommands_and_flags_only_change_how() {
        // Each action is a subcommand with the values it needs; flags only change how it runs.
        use clap::CommandFactory;
        Cli::command().debug_assert();
        assert!(matches!(
            parse(&[
                "api",
                "keys",
                "create",
                "ops",
                "--expires",
                "30d",
                "--admin"
            ])
            .unwrap()
            .command,
            Commands::Api {
                cmd: Some(ApiCommands::Keys(KeyArgs {
                    cmd: Some(KeyCommands::Create { admin: true, .. }),
                    ..
                })),
                ..
            }
        ));
        let Commands::Api {
            cmd:
                Some(ApiCommands::Keys(KeyArgs {
                    cmd: Some(KeyCommands::Revoke { ids }),
                    ..
                })),
            ..
        } = parse(&["api", "keys", "revoke", "a1", "b2"])
            .unwrap()
            .command
        else {
            panic!()
        };
        assert_eq!(ids, ["a1", "b2"]);
        assert!(
            parse(&["api", "keys", "a1"]).is_err(),
            "a value needs its action"
        );
        let Commands::Gpu {
            cmd: Some(GpuCommands::Deny { gpus }),
            ..
        } = parse(&["gpu", "deny", "gpu0", "gpu1"]).unwrap().command
        else {
            panic!()
        };
        assert_eq!(gpus, [0, 1]);
        assert!(parse(&["gpu", "gpu2"]).is_err() && parse(&["gpu", "--allow", "gpu2"]).is_err());
        assert!(parse(&[
            "api",
            "allow",
            "add",
            "10.0.0.1/32",
            "10.0.0.2/32",
            "--note",
            "office"
        ])
        .is_ok());
        assert!(
            parse(&["api", "domain", "check", "api.example.com"]).is_ok()
                && parse(&["api", "domain", "add", "x.y"]).is_err()
        );
        assert!(
            parse(&["api", "expose", "vpn", "--interface", "wg0"]).is_ok()
                && parse(&["api", "expose", "wg0"]).is_ok()
        );
        assert!(matches!(
            parse(&["api", "share", "5h", "--key", "a,b"])
                .unwrap()
                .command,
            Commands::Api {
                cmd: Some(ApiCommands::Share(ShareArgs {
                    duration: Some(_),
                    cmd: None,
                    ..
                })),
                ..
            }
        ));
        let Commands::Api {
            cmd: Some(ApiCommands::Share(s)),
            ..
        } = parse(&[
            "api",
            "share",
            "5h",
            "--key",
            "my-app",
            "--dangerously-allow-all-inbound",
        ])
        .unwrap()
        .command
        else {
            panic!()
        };
        assert!(s.dangerously_allow_all_inbound && s.allow.is_empty());
        for stop in ["stop", "shutdown", "close", "off"] {
            assert!(
                matches!(
                    parse(&["api", "share", stop, "--key", "a"])
                        .unwrap()
                        .command,
                    Commands::Api {
                        cmd: Some(ApiCommands::Share(ShareArgs {
                            cmd: Some(ShareCommands::Stop { .. }),
                            ..
                        })),
                        ..
                    }
                ),
                "{stop}"
            );
        }
        assert!(
            parse(&["models", "alias", "set", "fast", "org/m"]).is_ok()
                && parse(&["models", "scan", "mydir"]).is_ok()
        );
        assert!(
            parse(&["models", "--json", "scan"]).is_err()
                && parse(&["api", "--json", "keys"]).is_err()
        );
        assert!(
            parse(&["learn", "on", "--model", "m"]).is_ok()
                && parse(&["learn", "on", "--json"]).is_ok()
                && parse(&["learn", "--json"]).is_ok()
        );
        assert!(
            parse(&["trace", "on", "--all-keys"]).is_ok()
                && parse(&["trace", "--max-gb", "100"]).is_ok()
                && parse(&["trace", "on", "--dir", "/d"]).is_ok()
        );
        assert!(matches!(
            parse(&["update", "engine", "--yes"]).unwrap().command,
            Commands::Update {
                cmd: Some(UpdateCommands::Engine { .. }),
                ..
            }
        ));
        assert!(parse(&["update", "--engine"]).is_err() && parse(&["update", "ternary"]).is_err());
        assert!(matches!(
            parse(&["completion", "install", "--shell", "zsh"])
                .unwrap()
                .command,
            Commands::Completion {
                shell: Some(_),
                cmd: Some(CompletionCommands::Install)
            }
        ));
        assert!(matches!(
            parse(&["doctor", "--hardware"]).unwrap().command,
            Commands::Doctor { hardware: true, .. }
        ));
        assert!(
            matches!(parse(&["doctor", "--explain", "MODEL_FIT"]).unwrap().command, Commands::Doctor { explain: Some(c), .. } if c == "MODEL_FIT")
        );
        assert!(parse(&["login", "--lifetime", "30d"]).is_ok());
    }

    #[test]
    fn an_action_without_the_value_it_needs_is_refused_by_clap() {
        // These used to reach a runtime check, or (domain check) ran something else.
        for missing in [
            &["api", "keys", "create"][..],
            &["api", "keys", "revoke"],
            &["api", "allow", "add"],
            &["api", "allow", "remove"],
            &["api", "domain", "check"],
            &["gpu", "allow"],
            &["gpu", "deny"],
            &["models", "alias", "set", "fast"],
            &["models", "alias", "remove"],
        ] {
            let err = parse(missing)
                .err()
                .unwrap_or_else(|| panic!("{missing:?} parsed"));
            assert_eq!(
                err.kind(),
                clap::error::ErrorKind::MissingRequiredArgument,
                "{missing:?}"
            );
        }
        for wrong in [
            &["api", "keys", "create", "a", "b"][..],
            &["api", "keys", "--rpm", "5"],
            &["api", "allow", "remove", "1.2.3.4", "--note", "x"],
            &["learn", "--model", "m"],
            &["learn", "status", "--model", "m"],
            &["trace", "off", "--all-keys"],
            &["trace", "--key", "a"],
            &["update", "rollback", "--check"],
            &["update", "--check", "rollback"],
            &["update", "engine", "--allow-downgrade"],
            &["update", "--yes", "engine"],
            &["gpu", "--json", "deny", "gpu2"],
            &["api", "keys", "--json", "create", "x"],
            &["api", "share", "stop", "--allow", "1.2.3.4"],
            &["api", "expose", "local", "--interface", "wg0"],
        ] {
            assert!(parse(wrong).is_err(), "{wrong:?} should be refused");
        }
    }

    #[test]
    fn the_help_shows_every_command_with_an_example_that_parses() {
        use clap::CommandFactory;
        let text = top_help("org/m");
        for c in Cli::command()
            .get_subcommands()
            .filter(|c| !c.is_hide_set())
        {
            assert!(
                text.contains(&format!("goethe {}", c.get_name())),
                "{} is missing from goethe help",
                c.get_name()
            );
        }
        assert!(
            !text.contains("(experimental)"),
            "--help shows no experimental command"
        );
        assert!(
            !text.contains("goethe remote"),
            "goethe remote stays out of --help until goethe-server is deployed"
        );
        for (_, rows) in HELP_SECTIONS {
            for (cmd, _) in *rows {
                if is_ask(cmd) {
                    continue;
                }
                let words: Vec<&str> = cmd
                    .split_whitespace()
                    .skip(1)
                    .map(|w| match w {
                        "MODEL" => "org/m",
                        "FOLDER" => "f",
                        "KEY_ID" => "a1",
                        "DOMAIN" => "a.example.com",
                        w => w,
                    })
                    .collect();
                if !words.is_empty() {
                    assert!(parse(&words).is_ok(), "{cmd} does not parse");
                }
            }
        }
    }

    #[test]
    fn old_forms_are_gone() {
        for old in [
            &["serve", "--public", "5h"][..],
            &["hw", "profile"],
            &["key"],
            &["allowlist"],
            &["gateway"],
            &["domain"],
            &["recommend"],
            &["scan"],
            &["config", "org/m"],
            &["alias"],
            &["configure", "api"],
            &["get", "api"],
            &["service", "status"],
            &["token-lifetime", "30d"],
            &["api", "manage"],
            &["api", "configure"],
            &["api", "gateway"],
            &["api", "allowlist"],
            &["api", "learn"],
            &["api", "trace"],
            &["models", "config", "org/m"],
            &["logs", "--daemon"],
            &["load", "--model", "org/m"],
            &["load", "org/m", "--gpus", "2"],
            &["load", "org/m", "--force"],
            &["install", "org/m", "--sglang-arg", "--x"],
            &["install", "org/m", "--no-load"],
            &["install", "org/m", "--no-verify"],
            &["remove", "org/m", "--keep-traces"],
            &["doctor", "--probe-public"],
            &["uninstall", "--purge-models"],
        ] {
            assert!(parse(old).is_err(), "{old:?} should no longer parse");
        }
    }

    #[test]
    fn models_are_words_and_gpus_are_names() {
        assert!(parse(&["load", "org/m", "--gpu", "gpu2", "gpu3"]).is_ok());
        assert!(parse(&["load", "org/m", "--gpu", "gpu2,gpu3", "--ctx", "4096"]).is_ok());
        assert!(
            parse(&["load", "org/m", "--ctx", "16777216", "--max-conc", "4096"]).is_ok(),
            "the maxima themselves are accepted"
        );
        assert!(
            parse(&["load", "org/m", "--numerics", "tolerance"]).is_ok()
                && parse(&["load", "org/m", "--numerics", "fast"]).is_err()
        );
        assert!(
            parse(&["load", "org/m", "--mem-fraction", "0.9"]).is_ok()
                && parse(&["load", "org/m", "--mem-fraction", "most"]).is_err()
        );
        for bad in [
            ["--ctx", "0"],
            ["--ctx", "16777217"],
            ["--max-conc", "0"],
            ["--max-conc", "18446744073709551615"],
        ] {
            assert!(
                parse(&["load", "org/m", bad[0], bad[1]]).is_err(),
                "{bad:?}"
            );
            assert!(
                parse(&["install", "org/m", bad[0], bad[1]]).is_err(),
                "{bad:?}"
            );
        }
        assert!(parse(&["load", "org/m", "--gpu", "gpux"]).is_err());
        for zero in [
            &["load", "org/m", "--tp", "0"][..],
            &["load", "org/m", "--ep", "0"],
            &["api", "keys", "create", "a", "--rpm=-1"],
        ] {
            assert!(parse(zero).is_err(), "{zero:?} should be refused");
        }
        assert!(
            parse(&["load", "org/m", "--tp", "2", "--ep", "2"]).is_ok()
                && parse(&["api", "keys", "create", "a", "--rpm", "0"]).is_ok()
        );
        assert!(
            parse(&["load", "org/m", "--gpu", "gpu2", "--tp", "2"]).is_err(),
            "the GPUs given are the split"
        );
        let Commands::Load { model, extra, .. } = parse(&[
            "load",
            "qwen",
            "27b",
            "--ctx",
            "4096",
            "--",
            "--chunked-prefill-size",
            "8",
        ])
        .unwrap()
        .command
        else {
            panic!()
        };
        assert_eq!(
            (model.join(" "), extra),
            (
                "qwen 27b".to_string(),
                vec!["--chunked-prefill-size".to_string(), "8".to_string()]
            ),
            "words are the model, -- starts engine flags"
        );
        let Commands::Install { extra, .. } =
            parse(&["install", "org/m", "--load", "--", "--x", "1"])
                .unwrap()
                .command
        else {
            panic!()
        };
        assert_eq!(extra, ["--x", "1"]);
        assert!(
            parse(&["load"]).is_err()
                && parse(&["install"]).is_err()
                && parse(&["remove"]).is_err()
                && parse(&["unload"]).is_err()
        );
        let Commands::Unload { model, .. } =
            parse(&["unload", "qwen-27b", "org/b"]).unwrap().command
        else {
            panic!()
        };
        assert_eq!(
            model,
            ["qwen-27b", "org/b"],
            "unload and remove take one model per argument"
        );
        assert!(
            parse(&["unload", "org/a", "--all"]).is_err() && parse(&["unload", "--all"]).is_ok()
        );
        assert!(matches!(
            parse(&["remove", "org/m", "--traces", "delete"])
                .unwrap()
                .command,
            Commands::Remove {
                traces: Some(_),
                ..
            }
        ));
        assert!(parse(&["logs", "gateway", "-f"]).is_ok() && parse(&["logs"]).is_err());
        assert_eq!(parse_gpu_name("gpu3"), Ok(3));
        assert_eq!(parse_gpu_name("GPU0"), Ok(0));
        assert!(parse_gpu_name("gpux").is_err());
        assert!(
            extras_given(&["goethe".into(), "load".into(), "m".into(), "--".into()])
                && !extras_given(&["goethe".into(), "load".into()])
        );
    }

    #[test]
    fn restarting_rows_show_attempt_and_wait() {
        let row = json!({"status": "RESTARTING", "restarts": 2, "next_attempt_at": 1_000_030});
        assert_eq!(
            ps_status(&row, 1_000_000),
            "RESTARTING (attempt 3, next in 30s)"
        );
        assert_eq!(
            ps_status(&row, 1_000_090),
            "RESTARTING (attempt 3, next in 0s)"
        );
        assert_eq!(
            ps_status(&json!({"status": "RESTARTING", "restarts": 0}), 0),
            "RESTARTING (attempt 1)"
        );
        assert_eq!(
            ps_status(&json!({"status": "RUNNING", "restarts": 4}), 0),
            "RUNNING"
        );
    }

    #[test]
    fn key_create_raw_is_only_the_token() {
        let token = "goethe_sk_0123456789abcdef0123456789abcdef";
        assert_eq!(
            key_secret_stdout(token, "a1b2c3d4e5f6", "ops", true, false),
            format!("{token}\n")
        );
        let human = key_secret_stdout(token, "a1b2c3d4e5f6", "ops", false, false);
        assert!(human.contains(token));
        assert!(
            human.starts_with("API key for ops (id a1b2c3d4e5f6):\n\n\t"),
            "{human}"
        );
        assert_eq!(rpm_text(0), "unlimited");
        assert_eq!(rpm_text(120), "120");
        assert!(
            human.contains("cannot show it again")
                && human.contains("goethe api keys rotate a1b2c3d4e5f6"),
            "{human}"
        );
        assert_eq!(human.matches(token).count(), 1);
        let renewed = key_secret_stdout(token, "a1b2c3d4e5f6", "ops", false, true);
        assert!(
            renewed.starts_with("New secret for ops (id a1b2c3d4e5f6):")
                && renewed.contains("old secret no longer works"),
            "{renewed}"
        );
    }
}
