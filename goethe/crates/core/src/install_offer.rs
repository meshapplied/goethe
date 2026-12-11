// Pack offer and decision before download, for every machine, logged in or not.

use super::{fallback_allowed, model_dir, read_card_table, InstallOpts, PackChoice, PackDecision, PACK_SKIPPED};
use crate::hf;
use std::io::IsTerminal;
use std::path::Path;

pub(super) type Looked = Result<Option<(String, crate::packs::Plan)>, String>;

pub(super) struct OfferDeps<'a> {

    pub(super) src: Result<crate::packs::Source, String>,
    pub(super) archs: Vec<String>,
    pub(super) index: &'a dyn Fn() -> Option<Vec<u8>>,
    pub(super) ensure_engine: &'a dyn Fn() -> Result<(), String>,
    pub(super) by_structure: &'a dyn Fn(&crate::packs::Source) -> Looked,
    pub(super) may_match: &'a dyn Fn(&[u8]) -> bool,
}

pub(super) fn structure_offer(home: &Path, opts: &InstallOpts, dir: &Path) -> Result<Option<PackChoice>, String> {
    // Weights no pack names (a fine-tune, another repo or a folder of the same architecture): the pack whose structure they have, if taken. See offer_for.
    let archs = crate::packs::local_archs(home);
    let run = crate::packs::python_runner(home);
    let deps = OfferDeps {
        src: crate::packs::Source::of(home),
        index: &|| crate::packs::catalog(home),
        ensure_engine: &|| crate::pyenv::ensure(home, crate::pyenv::Layer::Engine),
        by_structure: &|src| crate::packs::by_structure(home, dir, &archs, &src.broker(), &run),
        may_match: &|index| {
            let gguf_arch = crate::engines::llama_cpp::gguf_paths(dir).into_iter().find(|p| p.file_name().is_some_and(|n| crate::engines::llama_cpp::is_model_gguf(&n.to_string_lossy()))).and_then(|p| crate::engines::llama_cpp::architecture(&p));
            let config_archs = if gguf_arch.is_some() { Vec::new() } else { crate::model_facts::read_config(dir).map(|c| crate::scan::architectures(&c)).unwrap_or_default() };
            let pack_archs = |repo: &str, rev: &str| hf::fetch_config_json(repo, rev).map(|c| crate::scan::architectures(&c)).unwrap_or_default();
            crate::packs::may_match(index, &archs, gguf_arch.as_deref(), &config_archs, &pack_archs)
        },
        archs: archs.clone(),
    };
    offer_for(opts, deps)
}

pub(super) fn offer_for(opts: &InstallOpts, deps: OfferDeps) -> Result<Option<PackChoice>, String> {
    // No GPU a pack is built for, or no pack for this machine's GPUs at all: the plain runtime, as before. With packs for these GPUs: the engine layer is installed first when missing (the pack lookup runs in it), and a lookup that fails stops with its reason and the --fallback hint (or, with --fallback, says so and goes on); weights that match no pack structure say so in one line.
    if deps.archs.is_empty() {
        return Ok(None);
    }
    let src = match deps.src {
        Ok(s) => s,
        Err(e) => {
            crate::step::note(&format!("note: the pack store address is not usable ({e}), so these weights are not checked for optimised kernels"));
            return Ok(None);
        }
    };
    let miss = |why: String| -> Result<Option<PackChoice>, String> {
        crate::step::note(&format!("note: {why}; using the plain runtime"));
        Ok(None)
    };
    let Some(index) = (deps.index)() else {
        crate::step::note("note: the kernel pack index is not reachable, so these weights are not checked for optimised kernels");
        return Ok(None);
    };
    if crate::packs::offers_any(&index, &deps.archs).is_empty() {
        return Ok(None);
    }
    if !(deps.may_match)(&index) {
        crate::step::say("no optimised kernel pack has the structure of these weights; using the plain runtime");
        return Ok(None);
    }
    if let Err(e) = (deps.ensure_engine)() {
        return miss(format!("optimised kernels exist for this GPU but goethe-engine could not be installed to look for them: {e}"));
    }
    let plan = match (deps.by_structure)(&src) {
        Ok(Some((_, plan))) => plan,
        Ok(None) => {
            crate::step::say("no optimised kernel pack has the structure of these weights; using the plain runtime");
            return Ok(None);
        }
        Err(e) => return miss(format!("looking for optimised kernels for these weights failed: {e}")),
    };
    let what = format!("optimised kernels available for these weights (same structure as {})", plan.entry.offer.hf_repo);
    if opts.yes || !std::io::stdin().is_terminal() || !std::io::stderr().is_terminal() {
        crate::step::say(&what);
    } else if !crate::term::ask(&format!("{what}; install them? [Y/n]"), "y").is_ok_and(|a| a.to_ascii_lowercase().starts_with('y')) {
        return Ok(None);
    }
    super::pulling(super::GOETHE_KERNELS);
    Ok(Some(PackChoice { offer: plan.entry.offer.clone(), src, plan: Some(plan) }))
}


pub(super) fn stale_skip(card: Option<&toml::Table>, force: bool, allow: bool) -> Option<String> {
    // The pack_skipped note of a card, when an explicit fallback is on and the pack is not being forced.
    card?.get(PACK_SKIPPED).and_then(|v| v.as_str()).filter(|_| allow && !force).map(String::from)
}

pub(super) fn pack_decision(home: &Path, opts: &InstallOpts) -> Result<PackDecision, String> {
    // A pack in the platform's index for this model and a local GPU: used, logged in or not. A pack skipped earlier by an explicit fallback stays skipped while the fallback is on, unless --force; without the opt-in the pack is tried again and fails loudly.
    if let Some(why) = stale_skip(read_card_table(&model_dir(home, &opts.model_id)).as_ref(), opts.force, fallback_allowed(opts.fallback)) {
        crate::step::note(&format!("note: skipping the kernel pack: {why} (--force tries it again)"));
        return Ok(PackDecision::Declined);
    }
    let Some(index) = crate::packs::catalog(home) else { return Ok(PackDecision::None) };
    let archs = crate::packs::local_archs(home);
    let engine = crate::packs::pack_engine_version(home);
    let Some(offer) = crate::packs::offers_for(&index, &opts.model_id, &archs, &engine).into_iter().next() else {
        let theirs = crate::packs::pack_archs(&index, &opts.model_id);
        if let Some(note) = crate::packs::engine_too_old_at(&index, &opts.model_id, &archs, &engine) {
            crate::step::note(&note);
        } else if !theirs.is_empty() && !theirs.iter().any(|a| archs.contains(a)) {
            crate::step::note(&format!("note: kernel packs for {} exist for {} only, not for this machine's GPUs ({})", opts.model_id, theirs.join(", "), archs.join(", ")));
        }
        return Ok(PackDecision::None);
    };
    let src = crate::packs::Source::of(home)?;
    Ok(PackDecision::Use(Box::new(PackChoice { offer, src, plan: None })))
}

