//! CLI surface — `SPEC.md` §8. Full command tree, global output flags.

use clap::{Args, Parser, Subcommand};
use clap_complete::Shell;

/// htop + nvtop + docker ps + ncdu, purpose-built for every local AI model.
#[derive(Parser, Debug)]
#[command(name = "kestrel", version, about, propagate_version = true)]
pub struct Cli {
    /// Global output flags shared by every subcommand.
    #[command(flatten)]
    pub output: OutputOpts,

    #[command(subcommand)]
    pub command: Command,
}

/// Global output modes — `SPEC.md` §6.H.
#[derive(Args, Debug, Default)]
pub struct OutputOpts {
    /// Single-line status bar output (tmux/Starship/Waybar).
    #[arg(long, global = true, conflicts_with_all = ["json", "jsonl", "csv"])]
    pub compact: bool,

    /// Versioned JSON envelope on stdout.
    #[arg(long, global = true, conflicts_with_all = ["compact", "jsonl", "csv"])]
    pub json: bool,

    /// Streaming JSON lines on stdout.
    #[arg(long, global = true, conflicts_with_all = ["compact", "json", "csv"])]
    pub jsonl: bool,

    /// CSV table on stdout.
    #[arg(long, global = true, conflicts_with_all = ["compact", "json", "jsonl"])]
    pub csv: bool,

    /// Disable all color output (also honors NO_COLOR).
    #[arg(long, global = true)]
    pub no_color: bool,
}

impl OutputOpts {
    pub fn json_mode(&self) -> bool {
        self.json || self.jsonl
    }
}

#[derive(Subcommand, Debug)]
pub enum Command {
    /// One-shot snapshot: hardware + live + warnings
    Status,
    /// Interactive live command center TUI
    Top {
        /// Poll interval, e.g. `1s`, `500ms`
        #[arg(long, default_value = "1s")]
        interval: PollInterval,
    },
    /// Unified disk + live inventory
    Ls {
        #[command(flatten)]
        filters: LsFilters,
    },
    /// Zero-load deep header & runtime metadata
    Inspect {
        /// Model canonical id, provider ref, or path
        model: String,
    },
    /// Detected runtimes, ports, versions, capabilities
    Providers,
    /// GPU/VRAM/unified memory/RAM/disk/PID attribution
    Hw,
    /// Pre-load VRAM/RAM fit & offload calculator
    Fit {
        model: String,
        /// Context window to evaluate
        #[arg(long)]
        ctx: Option<u64>,
        /// KV-cache quantization: f16 | q8_0 | q4_0
        #[arg(long, default_value = "f16")]
        kv_quant: String,
        /// Parallel request slots
        #[arg(long, default_value_t = 1, value_parser = clap::builder::RangedI64ValueParser::<u32>::new().range(1..=256))]
        parallel: u32,
    },
    /// Load/warm model via native adapter
    Load {
        model: String,
        #[arg(long)]
        provider: Option<String>,
        #[arg(long)]
        ctx: Option<u64>,
        /// GPU placement: max | auto | cpu | layers:N
        #[arg(long, default_value = "auto")]
        gpu: String,
        /// Idle TTL, e.g. `15m`
        #[arg(long)]
        ttl: Option<String>,
        #[arg(long, default_value_t = 1)]
        parallel: u32,
    },
    /// Cleanly unload specific or all models
    Unload {
        /// Model id, or omit with --all
        model: Option<String>,
        #[arg(long)]
        provider: Option<String>,
        #[arg(long)]
        all: bool,
    },
    /// Emergency parallel VRAM reclaim
    Free {
        #[arg(long)]
        keep: Option<String>,
        #[arg(long)]
        force: bool,
    },
    /// Manage tracked/service runtimes
    #[command(subcommand)]
    Service(ServiceCmd),
    /// Switch multi-model preset from config.toml
    Profile {
        #[command(subcommand)]
        action: ProfileAction,
    },
    /// Download/register with integrity checks
    Pull {
        /// Provider-specific reference (e.g. `ollama:qwen3:14b`, `hf:Qwen/Qwen3-14B`)
        r#ref: String,
    },
    /// Register a local file/folder into a provider store
    Import {
        path: String,
        #[arg(long)]
        provider: Option<String>,
    },
    /// Usage breakdown by drive/provider/format/quant
    Disk,
    /// Exact & near-duplicate finder + safe cleanup
    Dedupe {
        /// Replace exact duplicates with hardlinks (same filesystem only)
        #[arg(long)]
        link: bool,
        /// Force preview mode even with --yes (preview is the default anyway)
        #[arg(long)]
        dry_run: bool,
        /// Confirm linking in non-interactive shells
        #[arg(long)]
        yes: bool,
    },
    /// Safe delete with real reclaimed-byte calculation
    Rm {
        model: String,
        /// Force preview mode even with --yes (preview is the default anyway)
        #[arg(long)]
        dry_run: bool,
        /// Confirm deletion in non-interactive shells
        #[arg(long)]
        yes: bool,
    },
    /// Fast liveness & readiness matrix
    Ping {
        /// Restrict the matrix to one provider id
        provider: Option<String>,
    },
    /// Cross-provider TTFT/tok/s/VRAM micro-benchmark
    Bench {
        model: String,
        #[arg(long)]
        suite: Option<String>,
    },
    /// Side-by-side specs + saved bench matrix
    Compare {
        models: Vec<String>,
    },
    /// Unified tailing & OOM/error highlighting
    Logs {
        /// Provider id or model id
        target: Option<String>,
        #[arg(short = 'f', long)]
        follow: bool,
        #[arg(long, value_parser = clap::builder::RangedI64ValueParser::<usize>::new().range(1..=1_000_000))]
        lines: Option<usize>,
    },
    /// Drivers, env vars, integrity, 0.0.0.0 security audit
    Doctor,
    /// API env exports for a model
    Env {
        model: String,
    },
    /// curl/Python snippets for a model
    Snippet {
        model: String,
    },
    /// Dynamic shell completions
    Completions {
        #[arg(value_enum)]
        shell: Shell,
    },
    /// Browse the model catalogs behind the TUI Hub (ollama.com + Hugging Face)
    Hub {
        #[command(subcommand)]
        action: HubAction,
    },
    /// Ranked model suggestions for this machine — TUI Hub → For You
    Suggest {
        /// Max suggestions to print
        #[arg(long, default_value_t = 20, value_parser = clap::builder::RangedI64ValueParser::<usize>::new().range(1..=40))]
        limit: usize,
    },
    /// Manage scan paths, profiles, aliases, adapters
    #[command(subcommand)]
    Config(ConfigCmd),
    /// [feature: daemon] SQLite history + alerts
    #[cfg(feature = "daemon")]
    Daemon {
        #[command(subcommand)]
        action: DaemonAction,
    },
    /// [feature: daemon] collector body — spawned detached by `daemon start`
    #[cfg(feature = "daemon")]
    #[command(name = "__run", hide = true)]
    DaemonRun,
    /// [feature: proxy] 127.0.0.1 OpenAI/Anthropic router
    #[cfg(feature = "proxy")]
    Proxy {
        #[command(subcommand)]
        action: ProxyAction,
    },
}

#[derive(Subcommand, Debug)]
pub enum HubAction {
    /// Search both catalogs (`--source` narrows: all | ollama | hf)
    Search {
        query: String,
        #[arg(long, default_value = "all")]
        source: String,
    },
    /// Every downloadable variant of one model (tag/file cards in the TUI)
    Tags { model: String },
}

#[derive(Subcommand, Debug)]
pub enum ProxyAction {
    /// Start the router on 127.0.0.1
    Start {
        #[arg(long, default_value_t = 8080)]
        port: u16,
        /// Idle TTL before ollama eviction, e.g. `30m`
        #[arg(long, default_value = "30m")]
        ttl: String,
    },
}

#[derive(Subcommand, Debug)]
pub enum ServiceCmd {
    Start { provider: String },
    Stop { provider: String },
    Restart { provider: String },
}

#[derive(Subcommand, Debug)]
pub enum ProfileAction {
    Apply { name: String },
    List,
}

#[derive(Subcommand, Debug)]
pub enum ConfigCmd {
    Init,
    Edit,
}

#[cfg(feature = "daemon")]
#[derive(Subcommand, Debug)]
pub enum DaemonAction {
    Start,
    Stop,
    Status,
}

/// `ls` multi-facet filters — `SPEC.md` §6.A.
#[derive(Args, Debug, Default)]
pub struct LsFilters {
    #[arg(long)]
    pub provider: Option<String>,
    /// loaded | disk | orphan | corrupt | duplicate
    #[arg(long)]
    pub state: Option<String>,
    #[arg(long)]
    pub format: Option<String>,
    #[arg(long)]
    pub quant: Option<String>,
    #[arg(long)]
    pub modality: Option<String>,
    #[arg(long)]
    pub capability: Option<String>,
    /// Minimum apparent size, e.g. `4GB` (bad values are arg errors, not silent no-ops)
    #[arg(long)]
    pub min_size: Option<SizeArg>,
    /// Max VRAM footprint, e.g. `12GB`
    #[arg(long)]
    pub max_vram: Option<SizeArg>,
    #[arg(long)]
    pub unused_days: Option<u64>,
    /// provider | family | quant | drive
    #[arg(long)]
    pub group_by: Option<String>,
    /// Deduplicate shared assets across provider refs
    #[arg(long)]
    pub unique: bool,
    /// Show every provider ref (default is unique view)
    #[arg(long)]
    pub all_refs: bool,
}

/// Human size filter value (`500MB`, `4GB`, `1.5TB`, plain bytes) so typos
/// fail at the arg parser instead of silently matching everything.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SizeArg(pub u64);

impl std::str::FromStr for SizeArg {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let s = s.trim().to_uppercase();
        let (num, mult) = if let Some(n) = s.strip_suffix("TB") {
            (n, 1e12)
        } else if let Some(n) = s.strip_suffix("GB") {
            (n, 1e9)
        } else if let Some(n) = s.strip_suffix("MB") {
            (n, 1e6)
        } else if let Some(n) = s.strip_suffix("KB") {
            (n, 1e3)
        } else {
            (s.as_str(), 1.0)
        };
        let n: f64 = num
            .trim()
            .parse()
            .map_err(|_| format!("invalid size `{s}` (use e.g. 500MB, 4GB, 1.5TB)"))?;
        if !n.is_finite() || n < 0.0 {
            return Err(format!("invalid size `{s}` (use e.g. 500MB, 4GB, 1.5TB)"));
        }
        Ok(Self((n * mult) as u64))
    }
}

/// Newtype so clap can parse `1s` / `500ms` style spans.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PollInterval(pub std::time::Duration);

impl std::fmt::Display for PollInterval {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}ms", self.0.as_millis())
    }
}

impl std::str::FromStr for PollInterval {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let s = s.trim();
        let (num, unit) = s.split_at(
            s.find(|c: char| !c.is_ascii_digit())
                .ok_or("missing time unit (s/ms)")?,
        );
        let n: u64 = num
            .parse()
            .map_err(|_| format!("invalid number `{num}`"))?;
        let d = match unit {
            "s" | "sec" => std::time::Duration::from_secs(n),
            "ms" => std::time::Duration::from_millis(n),
            other => return Err(format!("unknown time unit `{other}` (use s or ms)")),
        };
        Ok(Self(d))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_interval_spans() {
        assert_eq!("1s".parse::<PollInterval>().unwrap().0, std::time::Duration::from_secs(1));
        assert_eq!("500ms".parse::<PollInterval>().unwrap().0, std::time::Duration::from_millis(500));
        assert!("5".parse::<PollInterval>().is_err());
    }

    #[test]
    fn cli_parses_smoke() {
        use clap::CommandFactory;
        Cli::command().debug_assert();
    }
}
