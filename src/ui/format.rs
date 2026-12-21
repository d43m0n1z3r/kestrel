//! Human-readable table printers + CSV/byte formatting shared by CLI commands
//! (`SPEC.md` §6.H output contracts). All printers are pure stdout writers —
//! no color codes here (tables are for scripts and humans; NO_COLOR applies
//! to the TUI palette, see `theme`).

use crate::hw::HardwareSnapshot;
use crate::model::{ModelAsset, Provider, Snapshot};

/// Decimal (1000-based) byte formatting, matching the existing `gb()` scale:
/// `0 B`, `999 B`, `1.0 KB`, `15.2 GB`, `1.1 TB`.
pub fn fmt_bytes(bytes: u64) -> String {
    const UNITS: [&str; 6] = ["B", "KB", "MB", "GB", "TB", "PB"];
    if bytes == 0 {
        return "0 B".to_string();
    }
    let mut v = bytes as f64;
    let mut unit = 0usize;
    while v >= 1000.0 && unit < UNITS.len() - 1 {
        v /= 1000.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{bytes} B")
    } else {
        format!("{v:.1} {}", UNITS[unit])
    }
}

fn gb(bytes: u64) -> String {
    fmt_bytes(bytes)
}

/// Escape one CSV field — quote only when required, doubling inner quotes.
pub fn csv_escape(s: &str) -> String {
    if s.contains(',') || s.contains('"') || s.contains('\n') || s.contains('\r') {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

/// One-shot snapshot: per-GPU lines, RAM, counts, warnings (`kestrel status`).
pub fn print_status_table(snap: &Snapshot) {
    println!(
        "kestrel {} — {}",
        snap.schema_version,
        snap.generated_at.format("%Y-%m-%d %H:%M:%SZ")
    );
    if snap.host.gpus.is_empty() {
        println!("  GPU: none detected");
    }
    for g in &snap.host.gpus {
        let pct = if g.vram_total_bytes > 0 {
            g.vram_used_bytes as f64 / g.vram_total_bytes as f64 * 100.0
        } else {
            0.0
        };
        println!(
            "  GPU {}: {} — {}/{} ({:.0}%)",
            g.index,
            g.name,
            gb(g.vram_used_bytes),
            gb(g.vram_total_bytes),
            pct
        );
        println!(
            "        temp: {} · power: {}",
            g.temperature_c.map(|t| format!("{t}°C")).unwrap_or_else(|| "-".into()),
            g.power_watts.map(|w| format!("{w}W")).unwrap_or_else(|| "-".into()),
        );
    }
    println!(
        "  RAM: {}/{}",
        gb(snap.host.ram_used_bytes),
        gb(snap.host.ram_total_bytes)
    );
    println!(
        "  providers: {} · models: {} · loaded: {}",
        snap.providers.len(),
        snap.models.len(),
        snap.loaded.len()
    );
    for p in &snap.providers {
        println!(
            "    ● {} ({}) — {:?}{}",
            p.id,
            p.kind.label(),
            p.status,
            p.version.as_deref().map(|v| format!(" {v}")).unwrap_or_default(),
        );
    }
    for l in &snap.loaded {
        println!(
            "    {} {} — {} VRAM · {} tok/s",
            l.state.glyph(),
            l.model_asset_id.as_deref().unwrap_or_else(|| l.instance_id.as_str()),
            gb(l.vram_bytes),
            l.gen_tps.map(|t| format!("{t:.1}")).unwrap_or_else(|| "-".into()),
        );
    }
    if snap.warnings.is_empty() {
        println!("  warnings: none");
    } else {
        println!("  warnings: {}", snap.warnings.len());
        for w in &snap.warnings {
            println!("    warn: {w}");
        }
    }
}

/// Disk-truth inventory (`kestrel ls`): apparent + unique footprint.
pub fn print_models_table(models: &[ModelAsset]) {
    println!(
        "{:<44} {:<12} {:<8} {:>10} {:>10}  {}",
        "CANONICAL ID", "FORMAT", "QUANT", "SIZE", "UNIQUE", "INTEGRITY"
    );
    for m in models {
        println!(
            "{:<44} {:<12} {:<8} {:>10} {:>10}  {:?}",
            truncate(&m.canonical_id, 43),
            crate::model::format_label(m.format),
            m.quantization.as_deref().unwrap_or("-"),
            gb(m.apparent_bytes),
            gb(m.unique_bytes),
            m.integrity_status,
        );
    }
}

/// Detected runtimes (`kestrel providers`): bind, port, version, auth.
pub fn print_providers_table(providers: &[Provider]) {
    println!(
        "{:<20} {:<10} {:<12} {:<16} {:>6}  {:<12} {}",
        "ID", "KIND", "STATUS", "BIND", "PORT", "VERSION", "AUTH"
    );
    for p in providers {
        println!(
            "{:<20} {:<10} {:<12} {:<16} {:>6}  {:<12} {}",
            truncate(&p.id, 19),
            p.kind.label(),
            format!("{:?}", p.status).to_lowercase(),
            p.bind_addr.as_deref().unwrap_or("-"),
            p.port.map(|x| x.to_string()).unwrap_or_else(|| "-".into()),
            p.version.as_deref().unwrap_or("-"),
            match p.auth_enabled {
                Some(true) => "yes",
                Some(false) => "no",
                None => "-",
            },
        );
    }
}

/// Hardware telemetry (`kestrel hw`): GPUs, RAM, unattributed VRAM, disks,
/// top-5 RSS PIDs (`SPEC.md` §6.C per-PID attribution).
pub fn print_hw(snap: &HardwareSnapshot) {
    if snap.host.gpus.is_empty() {
        println!("GPU: none detected");
    }
    for g in &snap.host.gpus {
        println!(
            "GPU {}: {} — {}/{}",
            g.index,
            g.name,
            gb(g.vram_used_bytes),
            gb(g.vram_total_bytes)
        );
    }
    println!(
        "RAM: {}/{}",
        gb(snap.host.ram_used_bytes),
        gb(snap.host.ram_total_bytes)
    );
    if snap.unattributed_vram_bytes > 0 {
        println!(
            "unattributed VRAM: {} (zombie workers / other processes)",
            gb(snap.unattributed_vram_bytes)
        );
    } else {
        println!("unattributed VRAM: 0 B");
    }
    for (mount, free) in &snap.disk_free {
        println!("disk {}: {} free", mount, gb(*free));
    }
    let top5: Vec<_> = {
        let mut v: Vec<(u32, u64)> = snap.pid_memory.rss.iter().map(|(p, b)| (*p, *b)).collect();
        v.sort_by(|a, b| b.1.cmp(&a.1));
        v.truncate(5);
        v
    };
    if top5.is_empty() {
        println!("top RSS PIDs: none");
    } else {
        println!("top RSS PIDs:");
        for (pid, bytes) in top5 {
            println!("  pid {pid}: {}", gb(bytes));
        }
    }
}

/// Zero-load inspection (`kestrel inspect <path>`): header metadata,
/// companion files and cross-provider refs — no tensor I/O.
pub fn print_inspect(asset: &ModelAsset) {
    println!("name:         {}", asset.display_name);
    println!("canonical_id: {}", asset.canonical_id);
    println!("format:       {}", crate::model::format_label(asset.format));
    if let Some(f) = &asset.family { println!("family:       {f}"); }
    if let Some(q) = &asset.quantization { println!("quant:        {q}"); }
    if let Some(p) = asset.param_count_b { println!("params:       {:.2}B", p); }
    if let Some(c) = asset.context_max { println!("ctx_max:      {c}"); }
    println!("size:         {}", gb(asset.apparent_bytes));
    println!("unique:       {}", gb(asset.unique_bytes));
    println!("integrity:    {:?}", asset.integrity_status);
    if let Some(l) = &asset.license { println!("license:      {l}"); }
    for c in &asset.companion_files {
        println!("companion:    {:?} {} ({})", c.kind, c.path.display(), gb(c.bytes));
    }
    if asset.provider_refs.is_empty() {
        println!("provider refs: none");
    } else {
        for r in &asset.provider_refs {
            println!(
                "provider ref: {} ({}) local={}{}",
                r.provider_id,
                r.kind.label(),
                r.local_ref,
                r.quantization.as_deref().map(|q| format!(" quant={q}")).unwrap_or_default(),
            );
        }
    }
}

/// CSV inventory (`--csv` output mode, `SPEC.md` §6.H): header row + one row
/// per model, RFC-4180 quoting for commas/quotes/newlines.
pub fn print_csv_models(models: &[ModelAsset]) {
    println!(
        "canonical_id,display_name,format,quantization,apparent_bytes,unique_bytes,integrity_status"
    );
    for m in models {
        println!(
            "{},{},{},{},{},{},{}",
            csv_escape(&m.canonical_id),
            csv_escape(&m.display_name),
            csv_escape(crate::model::format_label(m.format)),
            csv_escape(m.quantization.as_deref().unwrap_or("")),
            m.apparent_bytes,
            m.unique_bytes,
            csv_escape(&format!("{:?}", m.integrity_status)),
        );
    }
}

fn truncate(s: &str, n: usize) -> String {
    if s.chars().count() <= n {
        s.to_string()
    } else {
        format!("{}…", s.chars().take(n.saturating_sub(1)).collect::<String>())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bytes_at_zero_and_small_values() {
        assert_eq!(fmt_bytes(0), "0 B");
        assert_eq!(fmt_bytes(1), "1 B");
        assert_eq!(fmt_bytes(512), "512 B");
        assert_eq!(fmt_bytes(999), "999 B");
    }

    #[test]
    fn bytes_decimal_boundaries() {
        // 1000-based per existing gb() convention
        assert_eq!(fmt_bytes(1000), "1.0 KB");
        assert_eq!(fmt_bytes(1_234), "1.2 KB");
        assert_eq!(fmt_bytes(999_999), "1000.0 KB"); // boundary rounds up before unit bump
        assert_eq!(fmt_bytes(1_000_000), "1.0 MB");
        assert_eq!(fmt_bytes(15_200_000_000), "15.2 GB");
        assert_eq!(fmt_bytes(1_100_000_000_000), "1.1 TB");
    }

    #[test]
    fn bytes_very_large_and_exact_units() {
        assert_eq!(fmt_bytes(24_000_000_000), "24.0 GB");
        assert_eq!(fmt_bytes(1_000_000_000_000_000), "1.0 PB");
        assert_eq!(fmt_bytes(u64::MAX), "18446.7 PB"); // saturates at last unit
    }

    #[test]
    fn csv_plain_field_unchanged() {
        assert_eq!(csv_escape("plain"), "plain");
        assert_eq!(csv_escape(""), "");
        assert_eq!(csv_escape("qwen3-14b-q4_k_m"), "qwen3-14b-q4_k_m");
        assert_eq!(csv_escape("has space"), "has space");
    }

    #[test]
    fn csv_comma_gets_quoted() {
        assert_eq!(csv_escape("a,b"), "\"a,b\"");
    }

    #[test]
    fn csv_quote_gets_escaped_and_quoted() {
        assert_eq!(csv_escape("say \"hi\""), "\"say \"\"hi\"\"\"");
    }

    #[test]
    fn csv_newline_and_cr_get_quoted() {
        assert_eq!(csv_escape("line1\nline2"), "\"line1\nline2\"");
        assert_eq!(csv_escape("a\rb"), "\"a\rb\"");
    }

    #[test]
    fn csv_combined_nasty_field() {
        assert_eq!(csv_escape("a,\"b\"\nc"), "\"a,\"\"b\"\"\nc\"");
    }
}
