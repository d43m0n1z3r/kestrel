//! kestrel — entrypoint, clap dispatch, deterministic exit codes (`SPEC.md` §6.H).
//! 0 = OK · 1 = runtime · 2 = invalid args · 3 = degraded · 4 = unreachable · 5 = OOM
//!
//! The binary is a thin dispatch layer; everything lives in the `kestrel` lib.

use clap::Parser;
use kestrel::cli::{Cli, Command};
use kestrel::error::KestrelResult;
use kestrel::model::Snapshot;
use kestrel::{cli, config, error, hw, model, ops, parsers, providers, reconcile, ui};

#[cfg(feature = "daemon")]
use kestrel::daemon;

#[cfg(feature = "proxy")]
use kestrel::proxy;

fn main() {
    // Restore default SIGPIPE handling: `kestrel ls | head` should exit 0
    // (141) silently instead of panicking on EPIPE. Rust ignores SIGPIPE by
    // default, which turns every pipe consumer's early exit into a panic.
    #[cfg(unix)]
    unsafe {
        libc::signal(libc::SIGPIPE, libc::SIG_DFL);
    }

    // Secret hygiene: tracing goes to stderr only if RUST_LOG is set; never logs env/key material.
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn")),
        )
        .with_writer(std::io::stderr)
        .init();

    let cli = Cli::parse();
    let code = match run(cli) {
        Ok(code) => code,
        Err(e) => {
            eprintln!("kestrel: {e}");
            e.exit_code()
        }
    };
    std::process::exit(code as i32);
}

/// Run a command, returning the process exit code.
fn run(cli: Cli) -> KestrelResult<u8> {
    let cfg = config::Config::load();
    let out = &cli.output;
    let is_snippet = matches!(cli.command, Command::Snippet { .. });

    match cli.command {
        Command::Status => cmd_status(out),
        Command::Top { interval } => {
            // Blocking TUI — run inside tokio.
            let rt = tokio::runtime::Runtime::new().map_err(|e| error::KestrelError::Runtime(e.to_string()))?;
            rt.block_on(ui::run(interval.0))?;
            Ok(0)
        }
        Command::Ls { filters } => cmd_ls(&cfg, &filters, out),
        Command::Inspect { model } => cmd_inspect(&model, out),
        Command::Providers => cmd_providers(&cfg, out),
        Command::Hw => cmd_hw(out),
        Command::Fit { model, ctx, kv_quant, parallel } => {
            cmd_fit(&model, ctx, &kv_quant, parallel, out).map(|code| code)
        }
        Command::Load { model, provider, ctx, gpu, ttl, parallel } => {
            // `--gpu`/`--parallel` are honored by providers exposing placement
            // flags (llama.cpp `-ngl`); Ollama auto-manages placement.
            if gpu != "auto" {
                eprintln!(
                    "note: --gpu {gpu} has no effect on this provider ({}); placement is managed server-side",
                    provider.as_deref().unwrap_or("detected provider")
                );
            }
            let _ = parallel;
            let msg = rt()?.block_on(ops::lifecycle::load_model(&cfg, provider.as_deref(), &model, ttl.as_deref(), ctx))?;
            println!("{msg}");
            Ok(0)
        }
        Command::Unload { model, provider, all } => {
            let rt = rt()?;
            if all {
                let n = rt.block_on(ops::lifecycle::unload_all())?;
                println!("unloaded {n} model(s)");
                return Ok(0);
            }
            let Some(model) = model else {
                return Err(error::KestrelError::InvalidArgument(
                    "unload needs a <model> or --all".into(),
                ));
            };
            let n = rt.block_on(ops::lifecycle::unload_model(&cfg, &model, provider.as_deref()))?;
            println!("unloaded {n} instance(s) matching `{model}`");
            Ok(0)
        }
        Command::Free { keep, force } => {
            // `--force` accepted for CLI symmetry; eviction already honors
            // graceful unload + --keep (see free_reclaim).
            let _ = force;
            let rt = rt()?;
            let (vram, n, elapsed) =
                rt.block_on(ops::lifecycle::free_reclaim(keep.as_deref()))?;
            println!(
                "Reclaimed ~{:.1} GB VRAM in {:.1}s ({n} model(s) evicted)",
                vram as f64 / 1e9,
                elapsed.as_secs_f64()
            );
            Ok(0)
        }
        Command::Service(service) => {
            let (verb, provider) = match service {
                cli::ServiceCmd::Start { provider } => ("start", provider),
                cli::ServiceCmd::Stop { provider } => ("stop", provider),
                cli::ServiceCmd::Restart { provider } => ("restart", provider),
            };
            ops::lifecycle::service_control(&provider, verb)?;
            Ok(0)
        }
        Command::Profile { action } => match action {
            cli::ProfileAction::List => {
                if cfg.profiles.is_empty() {
                    println!("no profiles configured ({})", config::Config::path().display());
                } else {
                    for (name, p) in &cfg.profiles {
                        println!("{name}: {} model(s), unload_others={}", p.models.len(), p.unload_others);
                    }
                }
                Ok(0)
            }
            cli::ProfileAction::Apply { name } => {
                let profile = cfg.profiles.get(&name).ok_or_else(|| {
                    error::KestrelError::InvalidArgument(format!(
                        "unknown profile `{name}` — configure [profiles.{name}] in {}",
                        config::Config::path().display()
                    ))
                })?;
                let rt = rt()?;
                rt.block_on(async {
                    if profile.unload_others {
                        let n = ops::lifecycle::unload_all().await?;
                        println!("unloaded {n} conflicting model(s)");
                    }
                    for m in &profile.models {
                        match ops::lifecycle::load_model(
                            &cfg,
                            m.provider.as_deref(),
                            &m.model,
                            m.ttl.as_deref(),
                            m.ctx,
                        )
                        .await
                        {
                            Ok(msg) => println!("  ✓ {msg}"),
                            Err(e) => {
                                println!("  ✕ {}: {e}", m.model);
                                return Err(e);
                            }
                        }
                    }
                    Ok(())
                })?;
                println!("profile `{name}` applied");
                Ok(0)
            }
        }
        Command::Pull { r#ref } => {
            // Known provider prefixes route to their adapter; ollama tags
            // (which contain colons: `qwen2.5:0.5b`) fall through to ollama.
            const KNOWN: [&str; 6] = ["vllm", "sglang", "lmstudio", "localai", "llama_cpp", "llama-cpp"];
            let (provider, target) = if let Some(rest) = r#ref.strip_prefix("ollama:") {
                ("ollama", rest.to_string())
            } else if let Some(rest) = r#ref.strip_prefix("hf:") {
                ("hf", rest.to_string())
            } else if let Some((prefix, _)) = r#ref.split_once(':') {
                if KNOWN.contains(&prefix) {
                    return Err(error::KestrelError::UnsupportedByProvider(format!(
                        "pull from `{prefix}`: not implemented (supported: ollama, hf via ollama)"
                    )));
                }
                ("ollama", r#ref.clone())
            } else {
                ("ollama", r#ref.clone())
            };
            // hf:<repo> rides ollama's hf.co pull support — same path the
            // TUI Hub uses (kestrel pull hf:ggml-org/gemma-3-1b-it-GGUF).
            let tag = match provider {
                "hf" => format!("hf.co/{target}"),
                _ => target.clone(),
            };
            let rt = rt()?;
            let use_progress = std::io::IsTerminal::is_terminal(&std::io::stderr());
            let total = if use_progress {
                rt.block_on(ops::lifecycle::pull_ollama_progress(&cfg, &tag, &|msg| {
                    eprint!("\r\x1b[2Kkestrel: pull {tag} — {msg}");
                }))?
            } else {
                rt.block_on(ops::lifecycle::pull_ollama_progress(&cfg, &tag, &|_| {}))?
            };
            if use_progress {
                eprintln!();
            }
            println!("pulled `{tag}` ({})", ops::storage::human_bytes(total));
            Ok(0)
        }
        Command::Import { path, provider } => {
            let p = std::path::Path::new(&path);
            if !p.exists() {
                return Err(error::KestrelError::InvalidArgument(format!(
                    "`{path}` does not exist"
                )));
            }
            let asset = parse_model_file(p)?;
            println!(
                "validated `{}`: {} · {} · {} · integrity {:?}",
                asset.display_name,
                kestrel::model::format_label(asset.format),
                asset.quantization.as_deref().unwrap_or("unknown quant"),
                ops::storage::human_bytes(asset.apparent_bytes),
                asset.integrity_status
            );
            match provider.as_deref() {
                Some("ollama") | Some("hf") => Err(error::KestrelError::UnsupportedByProvider(format!(
                    "import into `{}` requires a provider-specific registration flow (ollama: `ollama create` with a Modelfile)",
                    provider.unwrap()
                ))),
                Some(other) => Err(error::KestrelError::UnsupportedByProvider(format!(
                    "import into `{other}`: not implemented"
                ))),
                None => {
                    println!(
                        "not registered with any provider store — add its directory to [scan].extra_dirs in {} to make it visible to `ls`",
                        config::Config::path().display()
                    );
                    Ok(0)
                }
            }
        }
        Command::Disk => {
            let report = ops::storage::run()?;
            println!("{}", report.summary);
            for (i, group) in report.reclaim.duplicate_groups.iter().take(20).enumerate() {
                println!("  duplicate group #{}:", i + 1);
                for p in group {
                    println!("    {}", p.display());
                }
            }
            for p in report.stale_files.iter().take(20) {
                println!("  stale (>{}d): {}", cfg.general.stale_days, p.display());
            }
            Ok(0)
        }
        Command::Dedupe { link, dry_run, yes } => {
            let roots = ops::storage::default_roots(&cfg);
            let groups = ops::storage::find_exact_duplicates(&roots)?;
            if groups.is_empty() {
                println!("no exact duplicates found across {} root(s)", roots.len());
                return Ok(0);
            }
            let managed = ops::storage::managed_roots(&cfg);
            let mut total_reclaimable = 0u64;
            for group in &groups {
                for p in group {
                    let size = std::fs::metadata(p).map(|m| m.len()).unwrap_or(0);
                    println!("  {:>10}  {}", size, p.display());
                }
                total_reclaimable += (group.len().saturating_sub(1)) as u64
                    * std::fs::metadata(&group[0]).map(|m| m.len()).unwrap_or(0);
            }
            println!(
                "{} duplicate group(s) · {} reclaimable",
                groups.len(),
                ops::storage::human_bytes(total_reclaimable)
            );
            if !link {
                return Ok(0);
            }
            // SPEC §6.E: preview is the default; --yes is the confirmation.
            let effective_dry = dry_run || !yes;
            if effective_dry {
                println!(
                    "dry-run: nothing linked (apply with: dedupe --link --yes)"
                );
                return Ok(0);
            }
            let mut reclaimed = 0u64;
            for group in &groups {
                match ops::storage::hardlink_group(group, &managed) {
                    Ok(n) => reclaimed += n,
                    Err(e) => eprintln!("  skipped group: {e}"),
                }
            }
            println!("linked · reclaimed {}", ops::storage::human_bytes(reclaimed));
            Ok(0)
        }
        Command::Rm { model, dry_run, yes } => {
            // SPEC §6.E: preview is the default; --yes is the confirmation.
            let effective_dry = dry_run || !yes;
            let rt = rt()?;
            rt.block_on(cmd_rm(&cfg, &model, effective_dry, yes))
        }
        Command::Ping { provider } => {
            let rt = rt()?;
            rt.block_on(cmd_ping(&cfg, provider.as_deref()))
        }
        Command::Bench { model, suite } => {
            // `--suite` selects prompt suites; the standard suite is the only
            // one implemented (SPEC §6.F single fixed prompt ×3 runs).
            let _ = suite;
            let rt = rt()?;
            rt.block_on(cmd_bench(&cfg, &model))
        }
        Command::Compare { models } => {
            if models.len() < 2 {
                return Err(error::KestrelError::InvalidArgument(
                    "compare needs at least 2 models".into(),
                ));
            }
            let rt = rt()?;
            rt.block_on(cmd_compare(&cfg, &models))
        }
        Command::Logs { target, follow, lines } => {
            let report = ops::logs::tail(target.as_deref(), follow, lines.unwrap_or(100))?;
            println!("{}", report.summary);
            for line in &report.lines {
                println!("[{:?}] {}", line.class, line.text);
            }
            Ok(0)
        }
        Command::Doctor => cmd_doctor(out),
        Command::Hub { action } => rt()?.block_on(cmd_hub(out, action)),
        Command::Suggest { limit } => rt()?.block_on(cmd_suggest(out, limit)),
        Command::Env { model } | Command::Snippet { model } => {
            let rt = rt()?;
            let report = rt.block_on(ops::snippet::for_model(&cfg, &model))?;
            println!("{}", report.summary);
            if let Some(env) = report.fields.get("env") {
                println!("\n# env exports\n{env}");
            }
            if is_snippet {
                if let Some(curl) = report.fields.get("curl") {
                    println!("\n# curl\n{curl}");
                }
                if let Some(py) = report.fields.get("python") {
                    println!("\n# python\n{py}");
                }
            }
            Ok(0)
        }
        Command::Completions { shell } => {
            use clap_complete::generate;
            let mut cmd = <Cli as clap::CommandFactory>::command();
            generate(shell, &mut cmd, "kestrel", &mut std::io::stdout());
            Ok(0)
        }
        Command::Config(action) => {
            match action {
                cli::ConfigCmd::Init => {
                    let path = config::Config::path();
                    if path.exists() {
                        eprintln!("config already exists: {}", path.display());
                        return Ok(1);
                    }
                    if let Some(parent) = path.parent() {
                        std::fs::create_dir_all(parent)?;
                    }
                    std::fs::write(&path, config::Config::starter_toml())?;
                    println!("wrote {}", path.display());
                    Ok(0)
                }
                cli::ConfigCmd::Edit => {
                    let path = config::Config::path();
                    if !path.exists() {
                        std::fs::create_dir_all(path.parent().unwrap())?;
                        std::fs::write(&path, config::Config::starter_toml())?;
                    }
                    let editor = std::env::var("EDITOR").unwrap_or_else(|_| "vi".into());
                    let status = std::process::Command::new(editor).arg(&path).status()?;
                    Ok(if status.success() { 0 } else { 1 })
                }
            }
        }
        #[cfg(feature = "daemon")]
        Command::Daemon { action } => match action {
            cli::DaemonAction::Start => {
                let status = daemon::start()?;
                println!("daemon started (db: {} · retention {}d)", status.db_path, status.retention_days);
                Ok(0)
            }
            cli::DaemonAction::Stop => {
                daemon::stop()?;
                println!("daemon stopped");
                Ok(0)
            }
            cli::DaemonAction::Status => {
                let status = daemon::status()?;
                println!(
                    "daemon: {} · db: {} · samples: {} · retention: {}d",
                    if status.running { "running" } else { "not running" },
                    status.db_path,
                    status.samples,
                    status.retention_days
                );
                Ok(0)
            }
        },
        #[cfg(feature = "daemon")]
        Command::DaemonRun => {
            // Detached collector body — blocks until `daemon stop` SIGTERMs it.
            daemon::collect_loop()?;
            Ok(0)
        }
        #[cfg(feature = "proxy")]
        Command::Proxy { action } => match action {
            cli::ProxyAction::Start { port, ttl } => {
                let ttl_secs = ops::lifecycle::parse_ttl(&ttl)?;
                let rt = rt()?;
                rt.block_on(async {
                    proxy::start(port, std::time::Duration::from_secs(ttl_secs)).await?;
                    Ok::<(), error::KestrelError>(())
                })?;
                Ok(0)
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Command implementations (phase-1: read-only truth via provider scans)
// ---------------------------------------------------------------------------

/// Tokio runtime helper (control commands block on it; scans parallelize
/// internally via JoinSet).
fn rt() -> KestrelResult<tokio::runtime::Runtime> {
    tokio::runtime::Runtime::new().map_err(|e| error::KestrelError::Runtime(e.to_string()))
}

/// Parse a model file for inspect/fit/compare with human-readable failures:
/// directories and empty/truncated files get actionable messages instead of
/// raw io errors ("failed to fill whole buffer"). Also fills the sampled
/// content hash (3-chunk BLAKE3) for a complete canonical id.
fn parse_model_file(path: &std::path::Path) -> KestrelResult<model::ModelAsset> {
    if path.is_dir() {
        return Err(error::KestrelError::InvalidArgument(format!(
            "`{}` is a directory — pass the model file itself (.gguf / .safetensors)",
            path.display()
        )));
    }
    let mut asset = match parsers::parse_any(path) {
        Ok(a) => a,
        Err(e) => {
            let msg = e.to_string();
            if msg.contains("failed to fill whole buffer") || msg.contains("Is a directory") {
                return Err(error::KestrelError::InvalidArgument(format!(
                    "`{}` is empty or truncated — not a recognizable model file",
                    path.display()
                )));
            }
            return Err(e);
        }
    };
    if asset.content_hash.is_none() {
        if let Ok(h) = ops::storage::sample_hash(path) {
            let quant = asset.quantization.clone();
            let family = asset.family.clone();
            asset.content_hash = Some(h.clone());
            asset.canonical_id = model::canonical_id(asset.format, family.as_deref(), quant.as_deref(), Some(&h));
        }
    }
    Ok(asset)
}

/// Scan all providers, reconcile, print snapshot in the requested mode.
///
/// Performance (SPEC §2 `< 50 ms` one-shot): all adapter scans run
/// concurrently via JoinSet — total wall time is the slowest adapter, not
/// the sum. Output order stays registry order (stable --json diffs).
async fn collect_snapshot(cfg: &config::Config) -> KestrelResult<Snapshot> {
    let t0 = std::time::Instant::now();
    let reg = providers::registry(cfg);

    // Hardware telemetry runs concurrently with the provider scans (lean
    // path: NVML+RAM only — full disk/PID attribution is `kestrel hw`'s job).
    // Failure degrades to an empty host (never crashes the snapshot).
    let hw_task = tokio::spawn(async {
        let t = std::time::Instant::now();
        let collector = hw::collector();
        let r = collector.collect_lean().await;
        if std::env::var_os("KESTREL_TIMING").is_some() {
            eprintln!("[timing] hw lean: {:?}", t.elapsed());
        }
        r
    });

    // One task per adapter; results land back in registry order.
    let mut set = tokio::task::JoinSet::new();
    for (idx, adapter) in reg.iter().enumerate() {
        let adapter = adapter.clone();
        set.spawn(async move {
            let t = std::time::Instant::now();
            let r = adapter.scan().await;
            if std::env::var_os("KESTREL_TIMING").is_some() {
                eprintln!("[timing] adapter {}: {:?}", adapter.id(), t.elapsed());
            }
            (idx, r)
        });
    }

    let mut slots: Vec<Option<crate::providers::ProviderScan>> = Vec::with_capacity(reg.len());
    slots.resize_with(reg.len(), || None);
    let mut warnings = Vec::new();
    while let Some(joined) = set.join_next().await {
        match joined {
            Ok((idx, Ok(scan))) => slots[idx] = Some(scan),
            Ok((idx, Err(e))) => warnings.push(format!("{}: {e}", reg[idx].id())),
            Err(join_err) => warnings.push(format!("task: {join_err}")),
        }
    }

    let host = match hw_task.await {
        Ok(Ok(snap)) => snap.host,
        Ok(Err(e)) => {
            warnings.push(format!("hw: {e}"));
            model::HostInfo::default()
        }
        Err(join_err) => {
            warnings.push(format!("hw task: {join_err}"));
            model::HostInfo::default()
        }
    };
    if std::env::var_os("KESTREL_TIMING").is_some() {
        eprintln!("[timing] after joins: {:?}", t0.elapsed());
    }

    let mut providers_out = Vec::new();
    let mut models = Vec::new();
    let mut loaded = Vec::new();
    for slot in slots.into_iter().flatten() {
        if let Some(p) = slot.provider {
            providers_out.push(p);
        }
        models.extend(slot.assets);
        loaded.extend(slot.loaded);
    }

    let report = reconcile::reconcile(models, loaded);

    if std::env::var_os("KESTREL_TIMING").is_some() {
        eprintln!("[timing] collect_snapshot total: {:?}", t0.elapsed());
    }

    Ok(Snapshot {
        schema_version: model::SCHEMA_VERSION.into(),
        generated_at: chrono::Utc::now(),
        host,
        providers: providers_out,
        models: report.models,
        loaded: report.loaded,
        warnings,
    })
}

fn cmd_status(out: &cli::OutputOpts) -> KestrelResult<u8> {
    let cfg = config::Config::load();
    let rt = rt()?;
    let snap = rt.block_on(collect_snapshot(&cfg))?;

    let degraded = !snap.warnings.is_empty();
    if out.compact {
        // ● 2 loaded | 14.2/24 GB | 48 t/s | 1 warn
        let vram_total: u64 = snap.host.gpus.iter().map(|g| g.vram_total_bytes).sum();
        let vram_used: u64 = snap.host.gpus.iter().map(|g| g.vram_used_bytes).sum();
        // Idle instances can report -0.0 tok/s; never print a negative zero.
        let tps: f64 = snap.loaded.iter().filter_map(|l| l.gen_tps).sum();
        let tps = if tps == 0.0 { 0.0 } else { tps };
        println!(
            "{} {} loaded | {:.1}/{:.1} GB | {:.0} t/s | {} warn",
            if snap.loaded.is_empty() { "○" } else { "●" },
            snap.loaded.len(),
            vram_used as f64 / 1e9,
            vram_total as f64 / 1e9,
            tps,
            snap.warnings.len()
        );
        return Ok(if degraded { 3 } else { 0 });
    }
    if out.jsonl {
        // Streaming JSON lines: the snapshot envelope is one record.
        println!("{}", serde_json::to_string(&snap)?);
        return Ok(if degraded { 3 } else { 0 });
    }
    if out.csv {
        // (section, key, value) summary rows.
        println!("section,key,value");
        println!("host,os,{}", snap.host.os);
        for g in &snap.host.gpus {
            println!("gpu{},name,{}", g.index, ui::format::csv_escape(&g.name));
            println!("gpu{},vram_used_bytes,{}", g.index, g.vram_used_bytes);
            println!("gpu{},vram_total_bytes,{}", g.index, g.vram_total_bytes);
        }
        println!("ram,used_bytes,{}", snap.host.ram_used_bytes);
        println!("ram,total_bytes,{}", snap.host.ram_total_bytes);
        println!("inventory,models,{}", snap.models.len());
        println!("inventory,loaded,{}", snap.loaded.len());
        println!("inventory,providers,{}", snap.providers.len());
        for w in &snap.warnings {
            println!("warning,text,{}", ui::format::csv_escape(w));
        }
        return Ok(if degraded { 3 } else { 0 });
    }
    if out.json {
        println!("{}", serde_json::to_string_pretty(&snap)?);
    } else {
        ui::format::print_status_table(&snap);
    }
    Ok(if degraded { 3 } else { 0 })
}

fn cmd_ls(
    cfg: &config::Config,
    filters: &cli::LsFilters,
    out: &cli::OutputOpts,
) -> KestrelResult<u8> {
    let rt = rt()?;
    let snap = rt.block_on(collect_snapshot(cfg))?;
    let models = apply_ls_filters(&snap.models, &snap.loaded, filters);
    if out.json_mode() {
        if out.jsonl {
            // One model record per line (streaming).
            for m in &models {
                println!("{}", serde_json::to_string(m)?);
            }
        } else {
            println!("{}", serde_json::to_string_pretty(&models)?);
        }
        return Ok(0);
    }
    if out.csv {
        ui::format::print_csv_models(&models);
        return Ok(0);
    }
    match filters.group_by.as_deref() {
        Some("provider") | Some("family") | Some("quant") | Some("drive") => {
            let key_fn: Box<dyn Fn(&model::ModelAsset) -> String> = match filters.group_by.as_deref()
            {
                Some("provider") => Box::new(|m: &model::ModelAsset| {
                    m.provider_refs
                        .first()
                        .map(|r| r.provider_id.clone())
                        .unwrap_or_else(|| "none".into())
                }),
                Some("family") => Box::new(|m: &model::ModelAsset| {
                    m.family.clone().unwrap_or_else(|| "unknown".into())
                }),
                Some("drive") => Box::new(|m: &model::ModelAsset| {
                    drive_of(m.storage_paths.first().map(|p| p.as_path()))
                }),
                _ => Box::new(|m: &model::ModelAsset| {
                    m.quantization.clone().unwrap_or_else(|| "unknown".into())
                }),
            };
            let mut groups: std::collections::BTreeMap<String, (usize, u64)> =
                std::collections::BTreeMap::new();
            for m in &models {
                let e = groups.entry(key_fn(m)).or_default();
                e.0 += 1;
                e.1 += m.apparent_bytes;
            }
            println!("{:<20} {:>8} {:>12}", "GROUP", "COUNT", "SIZE");
            for (k, (count, bytes)) in &groups {
                println!("{:<20} {:>8} {:>12}", k, count, ui::format::fmt_bytes(*bytes));
            }
        }
        _ => ui::format::print_models_table(&models),
    }
    Ok(0)
}

/// `ls` multi-facet filtering (SPEC §6.A). Pragmatic subset: every flag with a
/// clear disk/live meaning; unknown values exclude rather than error (ls is a
/// filter, not a validator).
fn apply_ls_filters(
    models: &[model::ModelAsset],
    loaded: &[model::LoadedInstance],
    filters: &cli::LsFilters,
) -> Vec<model::ModelAsset> {
    let is_loaded = |m: &model::ModelAsset| {
        loaded.iter().any(|l| {
            l.model_asset_id.as_deref() == Some(m.canonical_id.as_str())
                || l.instance_id.to_lowercase().contains(&m.display_name.to_lowercase())
        })
    };

    let mut out: Vec<model::ModelAsset> = models
        .iter()
        .filter(|m| {
            if let Some(p) = &filters.provider {
                if !m.provider_refs.iter().any(|r| r.provider_id.contains(p)) {
                    return false;
                }
            }
            if let Some(st) = filters.state.as_deref() {
                let hit = match st {
                    "loaded" => is_loaded(m),
                    "disk" => true,
                    "orphan" => m.provider_refs.is_empty(),
                    "corrupt" => matches!(
                        m.integrity_status,
                        model::IntegrityStatus::Corrupt | model::IntegrityStatus::MissingShard
                    ),
                    "duplicate" => m.dedupe_group_id.is_some(),
                    _ => true,
                };
                if !hit {
                    return false;
                }
            }
            if let Some(f) = &filters.format {
                if !crate::model::format_label(m.format).contains(&f.to_lowercase()) {
                    return false;
                }
            }
            if let Some(q) = &filters.quant {
                if !m
                    .quantization
                    .as_deref()
                    .is_some_and(|mq| mq.to_uppercase().contains(&q.to_uppercase()))
                {
                    return false;
                }
            }
            if let Some(mo) = &filters.modality {
                if !m
                    .modalities
                    .iter()
                    .any(|x| format!("{x:?}").to_lowercase().contains(&mo.to_lowercase()))
                {
                    return false;
                }
            }
            if let Some(cap) = &filters.capability {
                if !m
                    .capabilities
                    .iter()
                    .any(|x| format!("{x:?}").to_lowercase().contains(&cap.to_lowercase()))
                {
                    return false;
                }
            }
            if let Some(min) = &filters.min_size {
                if m.apparent_bytes < min.0 {
                    return false;
                }
            }
            if let Some(max) = &filters.max_vram {
                let vram = loaded
                    .iter()
                    .find(|l| l.model_asset_id.as_deref() == Some(m.canonical_id.as_str()))
                    .map(|l| l.vram_bytes);
                if vram.is_some_and(|v| v > max.0) {
                    return false;
                }
            }
            if let Some(days) = filters.unused_days {
                if let Some(lm) = m.last_modified {
                    let age = chrono::Utc::now() - lm;
                    if age < chrono::Duration::days(days as i64) {
                        return false;
                    }
                }
            }
            true
        })
        .cloned()
        .collect();

    // `--unique` (default) collapses shared assets across provider refs.
    // `:unknown` ids are not content-derived — two distinct files can carry
    // the same one (observed: both Ternary-Bonsai Q2_0 GGUFs collapsed to a
    // single row), so they are never deduped here.
    if !filters.all_refs {
        let mut seen = std::collections::HashSet::new();
        out.retain(|m| {
            m.canonical_id.contains(":unknown")
                || seen.insert(m.canonical_id.clone())
        });
    }
    out
}

fn cmd_inspect(model: &str, out: &cli::OutputOpts) -> KestrelResult<u8> {
    let path = std::path::Path::new(model);
    if !path.exists() {
        return Err(error::KestrelError::InvalidArgument(format!(
            "`{model}` is not a readable model file (zero-load inspect works on paths)"
        )));
    }
    let asset = parse_model_file(path)?;
    if out.json_mode() {
        println!("{}", serde_json::to_string_pretty(&asset)?);
    } else {
        ui::format::print_inspect(&asset);
    }
    Ok(0)
}

fn cmd_providers(cfg: &config::Config, out: &cli::OutputOpts) -> KestrelResult<u8> {
    let rt = rt()?;
    let snap = rt.block_on(collect_snapshot(cfg))?;
    if out.json_mode() {
        if out.jsonl {
            for p in &snap.providers {
                println!("{}", serde_json::to_string(p)?);
            }
        } else {
            println!("{}", serde_json::to_string_pretty(&snap.providers)?);
        }
        return Ok(0);
    }
    if out.csv {
        println!("id,kind,status,bind,port,version,auth");
        for p in &snap.providers {
            println!(
                "{},{},{},{},{},{},{}",
                ui::format::csv_escape(&p.id),
                p.kind.label(),
                format!("{:?}", p.status).to_lowercase(),
                p.bind_addr.as_deref().unwrap_or("-"),
                p.port.map(|x| x.to_string()).unwrap_or_else(|| "-".into()),
                p.version.as_deref().unwrap_or("-"),
                p.auth_enabled.map(|b| b.to_string()).unwrap_or_else(|| "-".into()),
            );
        }
        return Ok(0);
    }
    ui::format::print_providers_table(&snap.providers);
    Ok(0)
}

fn cmd_hw(out: &cli::OutputOpts) -> KestrelResult<u8> {
    let rt = tokio::runtime::Runtime::new().map_err(|e| error::KestrelError::Runtime(e.to_string()))?;
    let snap = rt.block_on(async { hw::collector().collect().await })?;
    if out.json_mode() {
        println!("{}", serde_json::to_string_pretty(&snap)?);
    } else if out.csv {
        println!("section,key,value");
        for g in &snap.host.gpus {
            println!("gpu{},name,{}", g.index, ui::format::csv_escape(&g.name));
            println!("gpu{},vram_used_bytes,{}", g.index, g.vram_used_bytes);
            println!("gpu{},vram_total_bytes,{}", g.index, g.vram_total_bytes);
        }
        println!("ram,used_bytes,{}", snap.host.ram_used_bytes);
        println!("ram,total_bytes,{}", snap.host.ram_total_bytes);
        println!("vram_unattributed_bytes,{},", snap.unattributed_vram_bytes);
        for (mount, free) in &snap.disk_free {
            println!("disk_free,{},{}", ui::format::csv_escape(mount), free);
        }
        for (pid, bytes) in &snap.pid_memory.rss {
            println!("pid_rss,{},{}", pid, bytes);
        }
    } else {
        ui::format::print_hw(&snap);
    }
    Ok(0)
}

fn cmd_fit(model: &str, ctx: Option<u64>, kv: &str, parallel: u32, out: &cli::OutputOpts) -> KestrelResult<u8> {
    if model.trim().is_empty() {
        return Err(error::KestrelError::InvalidArgument(
            "fit needs a model: an ollama tag, HF repo, canonical id, or file path".into(),
        ));
    }
    let path = std::path::Path::new(model);
    // Paths are parsed from disk; anything else resolves through the
    // provider inventory (ollama tags/names, HF-cache repos, raw dirs).
    let asset = if path.is_file() {
        parse_model_file(path)?
    } else {
        let cfg = config::Config::load();
        let rt = rt()?;
        // 1) installed inventory (ollama tags, HF-cache repos, raw dirs);
        // 2) Hub catalogs — score not-yet-pulled models from registry data.
        match rt.block_on(ops::hub::resolve_by_name(&cfg, model))? {
            Some(a) => a,
            None => match rt.block_on(ops::hub::resolve_remote(model)) {
                Ok(a) => a,
                Err(e) => {
                    return Err(error::KestrelError::Runtime(format!(
                        "`{model}` is not installed locally and not found in the Hub catalogs ({e}) — browse with `kestrel top` → [6] Hub, or pass a file path"
                    )))
                }
            },
        }
    };
    let kvq = hw::fit::KvQuant::parse(kv)?;
    let ctx = ctx.or(asset.context_max).unwrap_or(4096);
    let report = hw::fit::evaluate(&asset, ctx, kvq, parallel, u64::MAX / 2, u64::MAX / 2)?;
    if out.json_mode() {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!("fit: {:?} | est {:.2} GB | kv {:.2} GB",
            report.verdict,
            report.total_estimate_bytes as f64 / 1e9,
            report.kv_cache_bytes as f64 / 1e9);
    }
    // 5 = insufficient memory per SPEC exit codes
    Ok(match report.verdict {
        hw::fit::FitVerdict::OomRisk => 5,
        _ => 0,
    })
}

/// `hub search` / `hub tags` — the TUI Hub's browse + tag cards, on the CLI.
async fn cmd_hub(out: &cli::OutputOpts, action: cli::HubAction) -> KestrelResult<u8> {
    use ops::hub::{self, Source};
    let parse_source = |s: &str| -> KestrelResult<Option<Source>> {
        match s.to_lowercase().as_str() {
            "all" => Ok(None),
            "ollama" => Ok(Some(Source::Ollama)),
            "hf" | "huggingface" | "hugging_face" => Ok(Some(Source::HuggingFace)),
            other => Err(error::KestrelError::InvalidArgument(format!(
                "unknown --source `{other}` (use all | ollama | hf)"
            ))),
        }
    };
    match action {
        cli::HubAction::Search { query, source } => {
            if query.trim().is_empty() {
                return Err(error::KestrelError::InvalidArgument(
                    "hub search needs a query".into(),
                ));
            }
            let src = parse_source(&source)?;
            let catalog = match src {
                Some(s) => hub::search_cached(&query, s).await?,
                None => {
                    // Both sources, ollama first (matches the TUI's all-tab).
                    let mut merged = hub::search_cached(&query, Source::Ollama).await?;
                    if let Ok(hf) = hub::search_cached(&query, Source::HuggingFace).await {
                        merged.entries.extend(hf.entries);
                        merged.live = merged.live || hf.live;
                    }
                    merged
                }
            };
            if out.json_mode() {
                if out.jsonl {
                    for e in &catalog.entries {
                        println!("{}", serde_json::to_string(e)?);
                    }
                } else {
                    println!("{}", serde_json::to_string_pretty(&catalog)?);
                }
                return Ok(0);
            }
            if out.csv {
                println!("source,name,description");
                for e in &catalog.entries {
                    println!(
                        "{},{},{}",
                        e.source.label(),
                        e.name,
                        ui::format::csv_escape(&e.desc)
                    );
                }
                return Ok(0);
            }
            if catalog.entries.is_empty() {
                println!("no catalog results for `{}`", query);
                return Ok(0);
            }
            println!(
                "{} result(s) for `{}`{}",
                catalog.entries.len(),
                query,
                if catalog.live { "" } else { " (offline — curated list)" }
            );
            for e in &catalog.entries {
                println!("  {:<4} {:<40} {}", e.source.label(), e.name, e.desc);
            }
            Ok(0)
        }
        cli::HubAction::Tags { model } => {
            if model.trim().is_empty() {
                return Err(error::KestrelError::InvalidArgument(
                    "hub tags needs a model name (e.g. `llama3.2`, `hf.co/user/repo`)".into(),
                ));
            }
            let (repo, files) = if let Some(rest) = model.strip_prefix("hf.co/").or_else(|| model.strip_prefix("hf:")) {
                (format!("hf.co/{rest}"), hub::hf_files_cached(rest).await?)
            } else {
                let page = hub::model_page_cached(&model).await?;
                (model.clone(), page.tags)
            };
            if files.is_empty() {
                println!("no downloadable tags/files found for `{repo}`");
                return Ok(0);
            }
            if out.json_mode() {
                if out.jsonl {
                    for t in &files {
                        println!("{}", serde_json::to_string(t)?);
                    }
                } else {
                    println!("{}", serde_json::to_string_pretty(&files)?);
                }
                return Ok(0);
            }
            if out.csv {
                println!("tag,size_bytes,ctx");
                for t in &files {
                    println!(
                        "{},{},{}",
                        t.tag,
                        t.size_bytes,
                        t.ctx.map(|c| c.to_string()).unwrap_or_default()
                    );
                }
                return Ok(0);
            }
            println!("{repo} — {} variant(s):", files.len());
            for t in &files {
                println!(
                    "  {:<28} {:>9}  {}",
                    t.tag,
                    ops::storage::human_bytes(t.size_bytes),
                    t.ctx
                        .map(|c| format!("{} ctx", c))
                        .unwrap_or_default()
                );
            }
            Ok(0)
        }
    }
}

/// `suggest` — the TUI Hub's For-You tab: catalog candidates scored against
/// this machine (est tok/s, % VRAM, FIT, SCORE). Offline-first: falls back to
/// the curated catalog when the registries are unreachable.
async fn cmd_suggest(out: &cli::OutputOpts, limit: usize) -> KestrelResult<u8> {
    let host = hw::collector().collect_lean().await?.host;
    let entries = ops::hub::curated_catalog().entries;
    let report = ops::hub::evaluate_suggestions(&entries, &host, 16).await?;
    if out.json_mode() {
        if out.jsonl {
            for s in report.items.iter().take(limit) {
                println!("{}", serde_json::to_string(s)?);
            }
        } else {
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        return Ok(0);
    }
    if report.items.is_empty() {
        println!("no suggestions (catalog unreachable and no offline entries fit)");
        return Ok(3);
    }
    if out.csv {
        println!("model,size_bytes,params_est_b,ctx,vram_pct,fit,gpu_tok_s,cpu_tok_s,score");
        for s in report.items.iter().take(limit) {
            println!(
                "{},{},{},{},{:.0},{:?},{},{},{:.1}",
                s.model,
                s.size_bytes,
                s.params_est_b,
                s.ctx.map(|c| c.to_string()).unwrap_or_default(),
                s.vram_pct,
                s.fit,
                s.gpu_tok_s.map(|v| format!("{v:.1}")).unwrap_or_default(),
                s.cpu_tok_s,
                s.score
            );
        }
        return Ok(0);
    }
    println!("for this machine: {}", report.machine);
    println!(
        "{:<30} {:>8} {:>7} {:>6} {:>4} {:>8} {:>6}",
        "MODEL", "SIZE", "PARAMS", "VRAM%", "FIT", "TOK/S", "SCORE"
    );
    for s in report.items.iter().take(limit) {
        println!(
            "{:<30} {:>8} {:>4.1}B {:>5.0}% {:>4} {:>8} {:>6.1}",
            truncate(&s.model, 29),
            ops::storage::human_bytes(s.size_bytes),
            s.params_est_b,
            s.vram_pct,
            s.fit.label(),
            s.gpu_tok_s
                .map(|v| format!("{v:.0}"))
                .unwrap_or_else(|| format!("{:.0} cpu", s.cpu_tok_s)),
            s.score
        );
    }
    Ok(0)
}

fn cmd_doctor(out: &cli::OutputOpts) -> KestrelResult<u8> {
    let report = ops::doctor::run()?;
    if out.json_mode() {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!("doctor: {}", report.summary);
        for c in &report.checks {
            let tag = match c.status {
                ops::doctor::CheckStatus::Ok => "ok  ",
                ops::doctor::CheckStatus::Warn => "WARN",
                ops::doctor::CheckStatus::Fail => "FAIL",
            };
            println!("  [{tag}] {:<20} {}", c.name, c.detail);
        }
    }
    // SPEC §6.H: 3 = warnings/degraded; a hard Fail is a runtime error (1).
    let fails = report.checks.iter().filter(|c| c.status == ops::doctor::CheckStatus::Fail).count();
    Ok(if fails > 0 { 1 } else if report.warnings > 0 { 3 } else { 0 })
}

/// `rm <model> [--dry-run] [--yes]` — safe delete with real reclaimed bytes
/// (shared blobs subtracted; managed stores refused at the storage layer).
async fn cmd_rm(
    cfg: &config::Config,
    model: &str,
    dry_run: bool,
    yes: bool,
) -> KestrelResult<u8> {
    let reg = providers::registry(cfg);
    let mut matching: Vec<model::ModelAsset> = Vec::new();
    let mut others: Vec<model::ModelAsset> = Vec::new();
    for adapter in &reg {
        if let Ok(scan) = adapter.scan().await {
            for a in scan.assets {
                let hit = a.canonical_id.to_lowercase().contains(&model.to_lowercase())
                    || a.display_name.to_lowercase().contains(&model.to_lowercase())
                    || a.provider_refs.iter().any(|r| {
                        r.local_ref.to_lowercase().contains(&model.to_lowercase())
                    });
                if hit {
                    matching.push(a);
                } else {
                    others.push(a);
                }
            }
        }
    }
    if matching.is_empty() {
        return Err(error::KestrelError::InvalidArgument(format!(
            "no model matching `{model}` found on disk or in any provider"
        )));
    }

    // Real reclaimed = apparent size minus bytes shared with surviving assets.
    let other_hashes: std::collections::HashSet<&str> = others
        .iter()
        .filter_map(|a| a.content_hash.as_deref())
        .collect();
    let mut real = 0u64;
    for a in &matching {
        let shared = a
            .content_hash
            .as_deref()
            .is_some_and(|h| other_hashes.contains(h));
        if !shared {
            real += a.apparent_bytes;
        }
    }

    let managed = ops::storage::managed_roots(cfg);
    for a in &matching {
        let refs: Vec<String> = a
            .provider_refs
            .iter()
            .map(|r| format!("{}:{}", r.provider_id, r.local_ref))
            .collect();
        if dry_run {
            println!(
                "would delete `{}` ({}) · real reclaimed {}{}",
                a.display_name,
                refs.join(", "),
                ops::storage::human_bytes(real),
                if a.content_hash.as_deref().is_some_and(|h| other_hashes.contains(h)) {
                    " (shared blob — files kept, provider ref removed)"
                } else {
                    ""
                }
            );
        } else {
            if !yes && !std::io::IsTerminal::is_terminal(&std::io::stdin()) {
                return Err(error::KestrelError::InvalidArgument(
                    "rm in a non-interactive shell requires --yes".into(),
                ));
            }
            // Provider-level delete first (ollama manifest removal releases the
            // tag's tracked size for the store's GC; blobs shared with kept
            // tags are retained by design).
            let mut reclaimed = ops::storage::delete_paths(&a.storage_paths, &managed);
            for r in &a.provider_refs {
                if r.kind == model::ProviderKind::Ollama {
                    match ops::lifecycle::ollama_delete(cfg, &r.local_ref).await {
                        Ok(()) => reclaimed += a.apparent_bytes,
                        Err(e) => eprintln!("  ollama delete {}: {e}", r.local_ref),
                    }
                }
            }
            println!(
                "deleted `{}` · released {} from provider store",
                a.display_name,
                ops::storage::human_bytes(reclaimed)
            );
        }
    }
    if dry_run {
        println!("dry-run: nothing deleted (add --yes to apply; total real reclaim {})", ops::storage::human_bytes(real));
    }
    Ok(0)
}

/// `ping [provider]` — parallel liveness matrix (SPEC §6.F).
async fn cmd_ping(cfg: &config::Config, provider: Option<&str>) -> KestrelResult<u8> {
    let (providers, loaded) = ops::doctor::ping_scan(cfg).await?;
    let rows: Vec<_> = providers
        .iter()
        .filter(|p| provider.is_none_or(|f| p.id.contains(f)))
        .collect();
    if rows.is_empty() {
        return Err(error::KestrelError::ProviderUnreachable(format!(
            "no provider matching `{}` detected",
            provider.unwrap_or("<any>")
        )));
    }
    for p in &rows {
        println!(
            "{:<12} {:<12} {}  {}",
            p.id,
            format!("{:?}", p.status).to_lowercase(),
            p.port.map(|x| format!(":{x}")).unwrap_or_default(),
            p.version.as_deref().unwrap_or("-")
        );
        for inst in loaded.iter().filter(|i| i.provider_id == p.id) {
            println!(
                "    {} {:?}  {}",
                inst.state.glyph(),
                inst.state,
                inst.instance_id
            );
        }
    }
    let all_down = rows.iter().all(|p| {
        matches!(
            p.status,
            model::ProviderStatus::Unreachable | model::ProviderStatus::AuthRequired
        )
    });
    // SPEC §6.H: 0 ok · 4 all unreachable/auth · 3 degraded mix.
    Ok(if all_down {
        4
    } else if rows.iter().any(|p| p.status != model::ProviderStatus::Running) {
        3
    } else {
        0
    })
}

/// `bench <model>` — resolve a live endpoint, run the 3-pass suite, save the
/// baseline for `compare`.
async fn cmd_bench(cfg: &config::Config, model: &str) -> KestrelResult<u8> {
    // Endpoint + model id resolution: prefer instance endpoints; fall back to
    // the provider base URL (Ollama instances carry no per-instance endpoint).
    for adapter in providers::registry(cfg) {
        let scan = match adapter.scan().await {
            Ok(s) => s,
            Err(_) => continue,
        };
        let matches = |i: &model::LoadedInstance| {
            i.state == model::InstanceState::Ready
                && (i.instance_id.to_lowercase().contains(&model.to_lowercase())
                    || i
                        .model_asset_id
                        .as_deref()
                        .is_some_and(|a| a.to_lowercase().contains(&model.to_lowercase())))
        };
        let Some(inst) = scan.loaded.iter().find(|i| matches(i)) else {
            continue;
        };
        let endpoint = inst
            .endpoint_url
            .clone()
            .or_else(|| scan.provider.as_ref().and_then(|p| p.base_urls.first().cloned()));
        let Some(endpoint) = endpoint else { continue };
        let model_id = inst
            .instance_id
            .strip_prefix("ollama:")
            .and_then(|r| r.split_once('#').map(|(tag, _)| tag.to_string()))
            .or_else(|| inst.model_asset_id.clone())
            .unwrap_or_else(|| inst.instance_id.clone());

        let result = ops::bench::bench_once(&endpoint, &model_id).await?;
        println!(
            "bench {model_id} @ {endpoint}\n  warm TTFT: {} ms\n  gen tok/s: {} (p95 {})\n  cold load / VRAM delta: not tracked yet",
            result.warm_ttft_ms.map(|v| format!("{v:.1}")).unwrap_or_else(|| "n/a".into()),
            result.gen_tps_mean.map(|v| format!("{v:.1}")).unwrap_or_else(|| "n/a".into()),
            result.gen_tps_p95.map(|v| format!("{v:.1}")).unwrap_or_else(|| "n/a".into()),
        );
        let path = ops::bench::save_baseline(cfg, &result)?;
        println!("  baseline saved: {}", path.display());
        return Ok(0);
    }
    Err(error::KestrelError::ProviderUnreachable(format!(
        "no loaded model matching `{model}` with a live endpoint"
    )))
}

/// `compare <m1> <m2> …` — metadata + saved baseline matrix (SPEC §6.F).
async fn cmd_compare(cfg: &config::Config, models: &[String]) -> KestrelResult<u8> {
    println!(
        "{:<28} {:>10} {:<9} {:>8} {:>10} {:>10} {:>10}",
        "MODEL", "SIZE", "QUANT", "CTX", "TTFT ms", "TOK/S", "P95"
    );
    for m in models {
        // Resolve metadata from a file path OR provider disk truth.
        let path = std::path::Path::new(m);
        let mut meta: Option<(u64, Option<String>, Option<u64>)> = None;
        if path.exists() {
            if let Ok(a) = parsers::parse_any(path) {
                meta = Some((a.apparent_bytes, a.quantization.clone(), a.context_max));
            }
        }
        if meta.is_none() {
            for adapter in providers::registry(cfg) {
                if let Ok(scan) = adapter.scan().await {
                    if let Some(a) = scan.assets.iter().find(|a| {
                        a.display_name.to_lowercase().contains(&m.to_lowercase())
                            || a.provider_refs.iter().any(|r| {
                                r.local_ref.to_lowercase().contains(&m.to_lowercase())
                            })
                    }) {
                        meta = Some((a.apparent_bytes, a.quantization.clone(), a.context_max));
                        break;
                    }
                }
            }
        }
        let (size, quant, ctx, found) = match meta {
            Some((b, q, c)) => (
                ops::storage::human_bytes(b),
                q.unwrap_or_else(|| "-".into()),
                c.map(|x| x.to_string()).unwrap_or_else(|| "-".into()),
                true,
            ),
            None => ("-".into(), "-".into(), "-".into(), false),
        };
        let label = if found {
            truncate(m, 27)
        } else {
            format!("{} (not found)", truncate(m, 17))
        };
        let baseline = ops::bench::load_baseline(cfg, m)?;
        println!(
            "{:<28} {:>10} {:<9} {:>8} {:>10} {:>10} {:>10}",
            label,
            size,
            quant,
            ctx,
            baseline
                .as_ref()
                .and_then(|b| b.warm_ttft_ms)
                .map(|v| format!("{v:.0}"))
                .unwrap_or_else(|| "-".into()),
            baseline
                .as_ref()
                .and_then(|b| b.gen_tps_mean)
                .map(|v| format!("{v:.1}"))
                .unwrap_or_else(|| "-".into()),
            baseline
                .as_ref()
                .and_then(|b| b.gen_tps_p95)
                .map(|v| format!("{v:.1}"))
                .unwrap_or_else(|| "-".into()),
        );
    }
    Ok(0)
}

fn truncate(s: &str, n: usize) -> String {
    if s.chars().count() <= n {
        s.to_string()
    } else {
        format!("{}…", s.chars().take(n - 1).collect::<String>())
    }
}

/// Longest mount-point prefix for a path, from /proc/mounts (`ls --group-by
/// drive`). Unresolvable paths (no storage path, non-unix) group as `n/a`.
#[cfg(unix)]
fn drive_of(path: Option<&std::path::Path>) -> String {
    use std::collections::BTreeMap;
    use std::os::unix::fs::MetadataExt;
    static CACHE: std::sync::OnceLock<BTreeMap<String, (u64, u64)>> = std::sync::OnceLock::new();
    let mounts = CACHE.get_or_init(|| {
        let mut map = BTreeMap::new();
        if let Ok(text) = std::fs::read_to_string("/proc/mounts") {
            for line in text.lines() {
                let mut parts = line.split_whitespace();
                let (Some(_dev), Some(mnt)) = (parts.next(), parts.next()) else { continue };
                let Ok(meta) = std::fs::metadata(mnt) else { continue };
                map.insert(mnt.to_string(), (meta.dev(), meta.rdev()));
            }
        }
        map
    });
    let Some(path) = path else { return "n/a".into() };
    // Exact device identity first (dev_t of the nearest existing ancestor).
    let mut cur = Some(path);
    let target_dev = loop {
        match cur {
            Some(p) => match std::fs::metadata(p) {
                Ok(m) => break m.dev(),
                Err(_) => cur = p.parent(),
            },
            None => return "n/a".into(),
        }
    };
    let mut best: Option<(&String, bool, usize)> = None; // (mount, dev-match, len)
    for (mnt, (dev, _)) in mounts {
        if !path.starts_with(mnt) {
            continue;
        }
        let dev_match = *dev == target_dev;
        let len = mnt.len();
        if best
            .map(|(_, b_dev, b_len)| (dev_match, len) > (b_dev, b_len))
            .unwrap_or(true)
        {
            best = Some((mnt, dev_match, len));
        }
    }
    best.map(|(mnt, _, _)| mnt.clone()).unwrap_or_else(|| "n/a".into())
}

#[cfg(not(unix))]
fn drive_of(_path: Option<&std::path::Path>) -> String {
    "n/a".into()
}
