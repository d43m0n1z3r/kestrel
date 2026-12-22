//! CLI surface Full command tree, global output flags.

use clap::{Args, Parser, Subcommand};
use clap_complete::Shell;

#[derive(Parser, Debug)]
#[command(name = "kestrel", version, about, propagate_version = true)]
pub struct Cli {
    #[command(flatten)]
    pub output: OutputOpts,

    #[command(subcommand)]
    pub command: Command,
}

/// Global output modes
#[derive(Args, Debug, Default)]
pub struct OutputOpts {
    #[arg(long, global = true, conflicts_with_all = ["json", "jsonl", "csv"])]
    pub compact: bool,

    #[arg(long, global = true, conflicts_with_all = ["compact", "jsonl", "csv"])]
    pub json: bool,

    #[arg(long, global = true, conflicts_with_all = ["compact", "json", "csv"])]
    pub jsonl: bool,

    #[arg(long, global = true, conflicts_with_all = ["compact", "json", "jsonl"])]
    pub csv: bool,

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
    Status,
    Top {
        #[arg(long, default_value = "1s")]
        interval: PollInterval,
    },
    Ls {
        #[command(flatten)]
        filters: LsFilters,
    },
    Inspect {
        model: String,
    },
    Providers,
    Hw,
    Fit {
        model: String,
        #[arg(long)]
        ctx: Option<u64>,
        #[arg(long, default_value = "f16")]
        kv_quant: String,
        #[arg(long, default_value_t = 1, value_parser = clap::builder::RangedI64ValueParser::<u32>::new().range(1..=256))]
        parallel: u32,
    },
    Load {
        model: String,
        #[arg(long)]
        provider: Option<String>,
        #[arg(long)]
        ctx: Option<u64>,
        #[arg(long, default_value = "auto")]
        gpu: String,
        #[arg(long)]
        ttl: Option<String>,
        #[arg(long, default_value_t = 1)]
        parallel: u32,
    },
    Unload {
        model: Option<String>,
        #[arg(long)]
        provider: Option<String>,
        #[arg(long)]
        all: bool,
    },
    Free {
        #[arg(long)]
        keep: Option<String>,
        #[arg(long)]
        force: bool,
    },
    #[command(subcommand)]
    Service(ServiceCmd),
    Profile {
        #[command(subcommand)]
        action: ProfileAction,
    },
    Pull {
        r#ref: String,
    },
    Import {
        path: String,
        #[arg(long)]
        provider: Option<String>,
    },
    Disk,
    Dedupe {
        #[arg(long)]
        link: bool,
        #[arg(long)]
        dry_run: bool,
        #[arg(long)]
        yes: bool,
    },
    Rm {
        model: String,
        #[arg(long)]
        dry_run: bool,
        #[arg(long)]
        yes: bool,
    },
    Ping {
        provider: Option<String>,
    },
    Bench {
        model: String,
        #[arg(long)]
        suite: Option<String>,
    },
    Compare {
        models: Vec<String>,
    },
    Logs {
        target: Option<String>,
        #[arg(short = 'f', long)]
        follow: bool,
        #[arg(long, value_parser = clap::builder::RangedI64ValueParser::<usize>::new().range(1..=1_000_000))]
        lines: Option<usize>,
    },
    Doctor,
    Env {
        model: String,
    },
    Snippet {
        model: String,
    },
    Completions {
        #[arg(value_enum)]
        shell: Shell,
    },
    Hub {
        #[command(subcommand)]
        action: HubAction,
    },
    Suggest {
        #[arg(long, default_value_t = 20, value_parser = clap::builder::RangedI64ValueParser::<usize>::new().range(1..=40))]
        limit: usize,
    },
    #[command(subcommand)]
    Config(ConfigCmd),
    #[cfg(feature = "daemon")]
    Daemon {
        #[command(subcommand)]
        action: DaemonAction,
    },
    #[cfg(feature = "daemon")]
    #[command(name = "__run", hide = true)]
    DaemonRun,
    #[cfg(feature = "proxy")]
    Proxy {
        #[command(subcommand)]
        action: ProxyAction,
    },
}

#[derive(Subcommand, Debug)]
pub enum HubAction {
    Search {
        query: String,
        #[arg(long, default_value = "all")]
        source: String,
    },
    Tags { model: String },
}

#[derive(Subcommand, Debug)]
pub enum ProxyAction {
    Start {
        #[arg(long, default_value_t = 8080)]
        port: u16,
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

/// `ls` multi-facet filters
#[derive(Args, Debug, Default)]
pub struct LsFilters {
    #[arg(long)]
    pub provider: Option<String>,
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
    #[arg(long)]
    pub min_size: Option<SizeArg>,
    #[arg(long)]
    pub max_vram: Option<SizeArg>,
    #[arg(long)]
    pub unused_days: Option<u64>,
    #[arg(long)]
    pub group_by: Option<String>,
    #[arg(long)]
    pub unique: bool,
    #[arg(long)]
    pub all_refs: bool,
}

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
