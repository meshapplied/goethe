// Shared pre-transfer install preflight: pin revision, validate runtime files and custom code, and run the Rust chooser fit check.

use super::{engine_pin, pack_fit, pins_plain, InstallOpts};
use crate::hf;
use crate::messages::NOTHING_DOWNLOADED;
use crate::model_facts::GIB;
use crate::registry::RegistryModel;
use serde_json::Value;
use std::collections::BTreeSet;
use std::path::Path;

const UNSUPPORTED_WEIGHT_EXTS: [&str; 8] = [
    ".bin", ".pth", ".pt", ".onnx", ".ckpt", ".h5", ".msgpack", ".gguf",
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SelectedRuntime {
    GoetheEngine { arch: String, format: String },
    Sglang,
    LlamaCpp { files: Vec<String> },
}

#[derive(Debug, Clone, PartialEq)]
pub struct FitSummary {
    pub peak_vram_gb: f64,
    pub free_vram_gb: f64,
    pub ctx: u64,
    pub max_conc: u64,
    pub gpus: Vec<u32>,
    pub tp: usize,
    pub assumptions: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PreflightDecision {
    pub model_id: String,
    pub pinned_revision: String,
    pub runtime: SelectedRuntime,
    pub selected_files: Vec<String>,
    pub additional_disk_bytes: u64,
    pub engine_layer_bytes: u64,
    pub fit: Option<FitSummary>,
    pub fallback_note: Option<String>,
    pub custom_code_opt_in: bool,
}

impl PreflightDecision {
    pub fn summary(&self) -> String {
        // Human-readable preflight summary shared by plan (--dry-run) and install confirmation.
        let rev = self.pinned_revision.get(..12).unwrap_or(&self.pinned_revision);
        let rt = match &self.runtime {
            SelectedRuntime::GoetheEngine { arch, format } => {
                format!("goethe-engine ({format}, {arch})")
            }
            SelectedRuntime::Sglang => "SGLang (safetensors)".to_string(),
            SelectedRuntime::LlamaCpp { .. } => {
                if cfg!(target_os = "macos") {
                    "llama.cpp on Metal (gguf)".to_string()
                } else {
                    "llama.cpp (gguf)".to_string()
                }
            }
        };
        let disk_gb = self.additional_disk_bytes as f64 / GIB;
        let engine_part = if self.engine_layer_bytes > 0 {
            format!(
                " (incl. {:.1} GB engine layer)",
                self.engine_layer_bytes as f64 / GIB
            )
        } else {
            String::new()
        };
        let fit_part = match &self.fit {
            Some(f) => format!(
                ", est. peak VRAM {:.1}/{:.1} GB, ctx {}, {} concurrent",
                f.peak_vram_gb, f.free_vram_gb, f.ctx, f.max_conc
            ),
            None => String::new(),
        };
        let code_part = if self.custom_code_opt_in {
            ", custom code opt-in (--trust-remote-code)"
        } else {
            ""
        };
        let fb_part = self
            .fallback_note
            .as_deref()
            .map_or(String::new(), |n| format!(", {n}"));
        format!(
            "{}@{rev}: {rt}, +{disk_gb:.1} GB disk{engine_part}{fit_part}{code_part}{fb_part}",
            self.model_id
        )
    }
}

pub struct PreflightInput<'a> {
    pub model_id: &'a str,
    pub requested_revision: Option<&'a str>,
    pub pre: &'a hf::ModelPreflight,
    pub config: Option<&'a Value>,
    pub index_files: Option<&'a [String]>,
    pub selected_gguf: Option<&'a [String]>,
    pub entry: Option<&'a RegistryModel>,
    pub opts: &'a InstallOpts,
    pub sglang_support: &'a crate::scan::SglangInfo,
    pub local_dir: &'a Path,
    pub engine_layer_gb: f64,
    pub fit_view: Option<&'a crate::recommend::View>,
    pub llama_ready: Result<(), String>,
    pub fallback_note: Option<String>,
}

pub fn pinned_revision(pre: &hf::ModelPreflight, requested: Option<&str>) -> String {
    // Pin to the exact commit SHA reported by preflight when present, else the requested ref or main.
    pre.sha
        .clone()
        .filter(|s| !s.is_empty())
        .or_else(|| requested.map(String::from))
        .unwrap_or_else(|| "main".to_string())
}

pub fn index_shard_files(index: &Value) -> Result<Vec<String>, String> {
    // Every selected shard must be a safetensors file within the model directory.
    let map = index.get("weight_map").and_then(Value::as_object).filter(|m| !m.is_empty())
        .ok_or("model.safetensors.index.json has no non-empty weight_map")?;
    let mut files = BTreeSet::new();
    for value in map.values() {
        let name = value.as_str().filter(|n| n.ends_with(".safetensors"))
            .ok_or("unsupported shard in model.safetensors.index.json")?;
        crate::model_facts::shard_path(Path::new("."), name)?;
        files.insert(name.to_string());
    }
    Ok(files.into_iter().collect())
}

fn catalog_trusts_remote_code(entry: Option<&RegistryModel>) -> bool {
    entry
        .is_some_and(|e| crate::sglang_infer::has_flag(&e.extra_sglang_args, "--trust-remote-code"))
}

fn unsupported_weight_exts(siblings: &[hf::HfSibling]) -> Vec<&'static str> {
    let mut found = Vec::new();
    for ext in UNSUPPORTED_WEIGHT_EXTS {
        if siblings.iter().any(|s| s.rfilename.ends_with(ext)) {
            found.push(ext);
        }
    }
    found
}

pub fn evaluate(input: &PreflightInput<'_>) -> Result<PreflightDecision, String> {
    // Pure pre-transfer decision shared by install --dry-run (plan) and install.
    let id = input.model_id;
    let pinned = pinned_revision(input.pre, input.requested_revision);
    let engine_layer_bytes = (input.engine_layer_gb * GIB) as u64;
    let names: Vec<&str> = input
        .pre
        .siblings
        .iter()
        .map(|s| s.rfilename.as_str())
        .collect();
    let has_gguf = names
        .iter()
        .any(|n| crate::engines::llama_cpp::is_model_gguf(n));
    let select_gguf = |why_sglang: &str| -> Result<PreflightDecision, String> {
        engine_pin(
            input
                .opts
                .engine
                .as_deref()
                .filter(|_| pins_plain(input.opts)),
            crate::engines::llama_cpp::ENGINE.id,
        )
        .map_err(|e| {
            crate::errcode::coded(
                crate::errcode::Code::ModelFiles,
                format!("{id}: {e}; {NOTHING_DOWNLOADED}"),
            )
        })?;
        if let Some(why) = crate::install_gguf::llama_cpp_refusal(input.pre) {
            return Err(format!(
                "{id} is not supported: {why_sglang}{why}; {NOTHING_DOWNLOADED}"
            ));
        }
        let files = match input.selected_gguf {
            Some(files) if files.iter().all(|f| names.contains(&f.as_str())) => files.to_vec(),
            Some(_) => return Err(format!("{id}: selected GGUF files changed during preflight; {NOTHING_DOWNLOADED}")),
            None => crate::engines::llama_cpp::pick_gguf(&names, input.opts.quant.as_deref())
                .map_err(|e| format!("{id}: {e}; {NOTHING_DOWNLOADED}"))?,
        };
        if let Err(why) = &input.llama_ready {
            return Err(format!(
                "{id} is not supported: {why_sglang}{why}; {NOTHING_DOWNLOADED}"
            ));
        }
        let selected_files: Vec<String> = hf::selected_files(&input.pre.siblings, Some(&files))
            .into_iter()
            .map(|s| s.rfilename.clone())
            .collect();
        let additional_disk_bytes =
            hf::additional_bytes(&input.pre.siblings, Some(&files), input.local_dir)
                + engine_layer_bytes;
        Ok(PreflightDecision {
            model_id: id.to_string(),
            pinned_revision: pinned.clone(),
            runtime: SelectedRuntime::LlamaCpp { files },
            selected_files,
            additional_disk_bytes,
            engine_layer_bytes,
            fit: None,
            fallback_note: input.fallback_note.clone(),
            custom_code_opt_in: false,
        })
    };
    if input.selected_gguf.is_some() || input.opts.quant.is_some() || (input.config.is_none() && has_gguf) {
        return select_gguf(if input.config.is_some() {
            ""
        } else {
            "it ships GGUF files only, which SGLang does not serve; "
        });
    }
    let Some(cfg) = input.config else {
        return Err(format!(
            "{id} is not supported: missing config.json and no GGUF weights; {NOTHING_DOWNLOADED}"
        ));
    };
    if input.entry.is_none() {
        if let Err(why) = crate::scan::sglang_serves(input.sglang_support, cfg) {
            if has_gguf && !pins_plain(input.opts) {
                return select_gguf(&format!("{why}; "));
            }
            return Err(format!(
                "{id} is not supported: {why}; {NOTHING_DOWNLOADED}"
            ));
        }
    }
    let selected = hf::selected_files(&input.pre.siblings, None);
    let st_files: Vec<&hf::HfSibling> = selected
        .iter()
        .copied()
        .filter(|s| s.rfilename.ends_with(".safetensors"))
        .collect();
    if st_files.is_empty() {
        if has_gguf && !pins_plain(input.opts) {
            return select_gguf("no .safetensors weights for SGLang; ");
        }
        let exts = unsupported_weight_exts(&input.pre.siblings);
        if !exts.is_empty() {
            return Err(crate::errcode::coded(
                crate::errcode::Code::ModelFiles,
                format!("{id}: unsupported weight format ({}); SGLang requires .safetensors; {NOTHING_DOWNLOADED}", exts.join(", ")),
            ));
        }
        return Err(crate::errcode::coded(
            crate::errcode::Code::ModelFiles,
            format!("{id}: repository has no .safetensors weight files at revision {pinned}; {NOTHING_DOWNLOADED}"),
        ));
    }
    if let Some(shards) = input.index_files {
        if let Some(missing) = shards
            .iter()
            .find(|f| !st_files.iter().any(|s| &s.rfilename == *f))
        {
            return Err(crate::errcode::coded(
                crate::errcode::Code::ModelFiles,
                format!("{id}: model.safetensors.index.json references missing shard {missing}; {NOTHING_DOWNLOADED}"),
            ));
        }
    }
    let wants_code = crate::sglang_infer::wants_remote_code(cfg);
    let trusted = input.opts.trust_remote_code || catalog_trusts_remote_code(input.entry);
    if wants_code && !trusted {
        return Err(crate::errcode::coded(
            crate::errcode::Code::ModelFiles,
            format!("{id}: config.json ships custom code (auto_map); review the repository code, then re-run with --trust-remote-code; {NOTHING_DOWNLOADED}"),
        ));
    }
    let weight_bytes: u64 = st_files.iter().map(|s| s.size).sum();
    let additional_disk_bytes =
        hf::additional_bytes(&input.pre.siblings, None, input.local_dir) + engine_layer_bytes;
    let fit = match input.fit_view.filter(|v| !v.gpus.is_empty()) {
        Some(view) => {
            let (chooser_in, pinned_tp) =
                pack_fit::plain_input(cfg, input.entry, input.opts, weight_bytes, input.local_dir)?;
            let fitted = view
                .fit_as(
                    id,
                    &chooser_in,
                    pinned_tp,
                    crate::engines::sglang::SGLANG.id,
                )
                .map_err(|why| {
                    format!("{id} does not fit the allowed GPUs, so {NOTHING_DOWNLOADED}: {why}")
                })?;
            let free_vram_gb = fitted
                .gpus
                .iter()
                .filter_map(|g| view.gpus.iter().find(|x| x.index == *g))
                .map(|g| g.free_vram_mb as f64 / 1024.0)
                .fold(f64::INFINITY, f64::min);
            Some(FitSummary {
                peak_vram_gb: fitted.need.total(),
                free_vram_gb,
                ctx: fitted.ctx,
                max_conc: fitted.max_conc,
                gpus: fitted.gpus,
                tp: fitted.tp,
                assumptions:
                    "weights + KV cache + SGLang overhead from config.json and Rust chooser"
                        .to_string(),
            })
        }
        None => None,
    };
    Ok(PreflightDecision {
        model_id: id.to_string(),
        pinned_revision: pinned,
        runtime: SelectedRuntime::Sglang,
        selected_files: selected.into_iter().map(|s| s.rfilename.clone()).collect(),
        additional_disk_bytes,
        engine_layer_bytes,
        fit,
        fallback_note: input.fallback_note.clone(),
        custom_code_opt_in: wants_code && trusted,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hf::{HfSibling, ModelPreflight};
    use crate::hw::{GpuState, HardwareState};
    use crate::recommend::View;
    use crate::scan::SglangInfo;
    use serde_json::json;
    use std::collections::BTreeSet;

    fn sib(name: &str, size: u64) -> HfSibling {
        HfSibling {
            rfilename: name.to_string(),
            size,
            lfs_sha256: None,
        }
    }

    fn support() -> SglangInfo {
        SglangInfo {
            archs: BTreeSet::from(["LlamaForCausalLM".to_string()]),
            quants: BTreeSet::from(["fp8".to_string()]),
            bundled: true,
            key: String::new(),
        }
    }

    fn llama_cfg(auto_map: bool) -> Value {
        let mut cfg = json!({
            "architectures": ["LlamaForCausalLM"],
            "hidden_size": 4096,
            "num_hidden_layers": 32,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "max_position_embeddings": 8192,
            "torch_dtype": "bfloat16"
        });
        if auto_map {
            cfg["auto_map"] = json!({"AutoModelForCausalLM": "modeling_custom.CustomForCausalLM"});
        }
        cfg
    }

    fn gpu_view(home: &Path, vram_mb: u64) -> View {
        let hw = HardwareState {
            profiled_at: "t".to_string(),
            driver: "580.0".to_string(),
            gpus: vec![GpuState {
                index: 0,
                uuid: "GPU-0".to_string(),
                name: "Test GPU".to_string(),
                compute_capability: "12.0".to_string(),
                vram_total_mb: vram_mb,
                vram_used_mb: 0,
                vram_free_mb: vram_mb,
                pcie_gen: 5,
                pcie_width: 16,
                pcie_gen_max: 5,
                pcie_width_max: 16,
                running_processes: Vec::new(),
                unified_memory: false,
                numa_node: None,
            }],
            links: Vec::new(),
            unavailable: Vec::new(),
            host: None,
            environment: None,
        };
        View::capacity(home, hw)
    }
    #[test]
    fn unsupported_weight_format_is_refused_before_transfer() {
        let tmp = tempfile::tempdir().unwrap();
        let pre = ModelPreflight {
            gated: false,
            siblings: vec![
                sib("config.json", 512),
                sib("pytorch_model.bin", 4 << 30),
                sib("model.onnx", 2 << 30),
            ],
            sha: Some("abc123def456".to_string()),
            base_models: Vec::new(),
            gguf_arch: None,
        };
        let cfg = llama_cfg(false);
        let opts = InstallOpts {
            model_id: "org/bin-only".into(),
            ..Default::default()
        };
        let err = evaluate(&PreflightInput {
            model_id: "org/bin-only",
            requested_revision: None,
            pre: &pre,
            config: Some(&cfg),
            selected_gguf: None,
            index_files: None,
            entry: None,
            opts: &opts,
            sglang_support: &support(),
            local_dir: tmp.path(),
            engine_layer_gb: 0.0,
            fit_view: None,
            llama_ready: Ok(()),
            fallback_note: None,
        })
        .unwrap_err();
        assert!(
            err.contains("unsupported weight format")
                && err.contains(".bin")
                && err.contains(NOTHING_DOWNLOADED),
            "{err}"
        );
    }

    #[test]
    fn auto_map_is_refused_by_default_and_allowed_with_opt_in() {
        let tmp = tempfile::tempdir().unwrap();
        let pre = ModelPreflight {
            gated: false,
            siblings: vec![sib("config.json", 512), sib("model.safetensors", 8 << 30)],
            sha: Some("deadbeef1234".to_string()),
            base_models: Vec::new(),
            gguf_arch: None,
        };
        let cfg = llama_cfg(true);
        let default_opts = InstallOpts {
            model_id: "org/custom".into(),
            ..Default::default()
        };
        let err = evaluate(&PreflightInput {
            model_id: "org/custom",
            requested_revision: None,
            pre: &pre,
            config: Some(&cfg),
            selected_gguf: None,
            index_files: None,
            entry: None,
            opts: &default_opts,
            sglang_support: &support(),
            local_dir: tmp.path(),
            engine_layer_gb: 0.0,
            fit_view: None,
            llama_ready: Ok(()),
            fallback_note: None,
        })
        .unwrap_err();
        assert!(
            err.contains("auto_map")
                && err.contains("--trust-remote-code")
                && err.contains(NOTHING_DOWNLOADED),
            "{err}"
        );

        let opt_in = InstallOpts {
            model_id: "org/custom".into(),
            trust_remote_code: true,
            ..Default::default()
        };
        let ok = evaluate(&PreflightInput {
            model_id: "org/custom",
            requested_revision: None,
            pre: &pre,
            config: Some(&cfg),
            selected_gguf: None,
            index_files: None,
            entry: None,
            opts: &opt_in,
            sglang_support: &support(),
            local_dir: tmp.path(),
            engine_layer_gb: 0.0,
            fit_view: None,
            llama_ready: Ok(()),
            fallback_note: None,
        })
        .unwrap();
        assert!(ok.custom_code_opt_in);
        assert_eq!(ok.pinned_revision, "deadbeef1234");
    }

    #[test]
    fn supported_model_with_unused_extra_files_installs_and_excludes_unused_weights() {
        let tmp = tempfile::tempdir().unwrap();
        let pre = ModelPreflight {
            gated: false,
            siblings: vec![
                sib("config.json", 512),
                sib("model.safetensors", 8 << 30),
                sib("README.md", 1024),
                sib("original/consolidated.00.pth", 8 << 30),
                sib("pytorch_model.bin", 8 << 30),
                sib("eval.onnx", 2 << 30),
            ],
            sha: Some("cafebabe5678".to_string()),
            base_models: Vec::new(),
            gguf_arch: None,
        };
        let cfg = llama_cfg(false);
        let opts = InstallOpts {
            model_id: "org/mixed".into(),
            ..Default::default()
        };
        let dec = evaluate(&PreflightInput {
            model_id: "org/mixed",
            requested_revision: None,
            pre: &pre,
            config: Some(&cfg),
            selected_gguf: None,
            index_files: None,
            entry: None,
            opts: &opts,
            sglang_support: &support(),
            local_dir: tmp.path(),
            engine_layer_gb: 0.0,
            fit_view: None,
            llama_ready: Ok(()),
            fallback_note: None,
        })
        .unwrap();
        assert_eq!(dec.runtime, SelectedRuntime::Sglang);
        assert!(dec
            .selected_files
            .contains(&"model.safetensors".to_string()));
        assert!(!dec
            .selected_files
            .iter()
            .any(|f| f.ends_with(".bin") || f.ends_with(".pth") || f.ends_with(".onnx")));
    }

    #[test]
    fn invalid_shard_references_are_refused() {
        for bad in [serde_json::json!({}), serde_json::json!({"weight_map":{}}), serde_json::json!({"weight_map":{"a":"../other.safetensors"}}),
                    serde_json::json!({"weight_map":{"a":"weights.bin"}}), serde_json::json!({"weight_map":{"a":42}})] {
            assert!(index_shard_files(&bad).is_err());
        }
    }

    #[test]
    fn missing_index_shard_is_refused_before_transfer() {
        let tmp = tempfile::tempdir().unwrap();
        let pre = ModelPreflight {
            gated: false,
            siblings: vec![
                sib("config.json", 512),
                sib("model-00001-of-00002.safetensors", 4 << 30),
            ],
            sha: Some("112233445566".to_string()),
            base_models: Vec::new(),
            gguf_arch: None,
        };
        let cfg = llama_cfg(false);
        let shards = vec![
            "model-00001-of-00002.safetensors".to_string(),
            "model-00002-of-00002.safetensors".to_string(),
        ];
        let opts = InstallOpts {
            model_id: "org/sharded".into(),
            ..Default::default()
        };
        let err = evaluate(&PreflightInput {
            model_id: "org/sharded",
            requested_revision: None,
            pre: &pre,
            config: Some(&cfg),
            selected_gguf: None,
            index_files: Some(&shards),
            entry: None,
            opts: &opts,
            sglang_support: &support(),
            local_dir: tmp.path(),
            engine_layer_gb: 0.0,
            fit_view: None,
            llama_ready: Ok(()),
            fallback_note: None,
        })
        .unwrap_err();
        assert!(
            err.contains("missing shard model-00002-of-00002.safetensors")
                && err.contains(NOTHING_DOWNLOADED),
            "{err}"
        );
    }

    #[test]
    fn plan_and_install_agree_on_pinned_revision_runtime_and_chooser_fit() {
        let home = tempfile::tempdir().unwrap();
        let pre = ModelPreflight {
            gated: false,
            siblings: vec![sib("config.json", 512), sib("model.safetensors", 8 << 30)],
            sha: Some("9988776655443322".to_string()),
            base_models: Vec::new(),
            gguf_arch: None,
        };
        let cfg = llama_cfg(false);
        let view = gpu_view(home.path(), 24 * 1024);
        let plan_opts = InstallOpts {
            model_id: "org/llama-8b".into(),
            dry_run: true,
            ..Default::default()
        };
        let install_opts = InstallOpts {
            model_id: "org/llama-8b".into(),
            dry_run: false,
            ..Default::default()
        };
        let run = |opts: &InstallOpts, v: &View| {
            evaluate(&PreflightInput {
                model_id: "org/llama-8b",
                requested_revision: None,
                pre: &pre,
                config: Some(&cfg),
                selected_gguf: None,
                index_files: None,
                entry: None,
                opts,
                sglang_support: &support(),
                local_dir: home.path(),
                engine_layer_gb: 1.5,
                fit_view: Some(v),
                llama_ready: Ok(()),
                fallback_note: Some("fallback to SGLang".to_string()),
            })
        };
        let planned = run(&plan_opts, &view).unwrap();
        let installed = run(&install_opts, &view).unwrap();
        assert_eq!(planned, installed);
        assert_eq!(planned.pinned_revision, "9988776655443322");
        let fit = planned.fit.as_ref().unwrap();
        assert!(fit.peak_vram_gb > 8.0 && fit.peak_vram_gb <= 24.0);
        assert!(
            planned.summary().contains("est. peak VRAM")
                && planned.summary().contains("fallback to SGLang")
        );

        let tiny = gpu_view(home.path(), 4 * 1024);
        assert_eq!(
            run(&plan_opts, &tiny).unwrap_err(),
            run(&install_opts, &tiny).unwrap_err()
        );
    }

    #[test]
    fn gguf_selection_and_engine_pin_refusal_work_before_transfer() {
        let tmp = tempfile::tempdir().unwrap();
        let pre = ModelPreflight {
            gated: false,
            siblings: vec![sib("m-Q4_K_M.gguf", 4 << 30), sib("README.md", 256)],
            sha: Some("aabbccddeeff".to_string()),
            base_models: Vec::new(),
            gguf_arch: Some("llama".to_string()),
        };
        let opts = InstallOpts {
            model_id: "org/m-GGUF".into(),
            fallback: true,
            ..Default::default()
        };
        let dec = evaluate(&PreflightInput {
            model_id: "org/m-GGUF",
            requested_revision: None,
            pre: &pre,
            config: None,
            selected_gguf: None,
            index_files: None,
            entry: None,
            opts: &opts,
            sglang_support: &support(),
            local_dir: tmp.path(),
            engine_layer_gb: 0.0,
            fit_view: None,
            llama_ready: Ok(()),
            fallback_note: Some("fallback enabled".to_string()),
        })
        .unwrap();
        assert_eq!(
            dec.runtime,
            SelectedRuntime::LlamaCpp {
                files: vec!["m-Q4_K_M.gguf".to_string()]
            }
        );

        let pinned = InstallOpts {
            model_id: "org/m-GGUF".into(),
            engine: Some("sglang".into()),
            ..Default::default()
        };
        let err = evaluate(&PreflightInput {
            model_id: "org/m-GGUF",
            requested_revision: None,
            pre: &pre,
            config: None,
            selected_gguf: None,
            index_files: None,
            entry: None,
            opts: &pinned,
            sglang_support: &support(),
            local_dir: tmp.path(),
            engine_layer_gb: 0.0,
            fit_view: None,
            llama_ready: Ok(()),
            fallback_note: None,
        })
        .unwrap_err();
        assert!(
            err.contains("--engine") && err.contains(NOTHING_DOWNLOADED),
            "{err}"
        );
    }
}
