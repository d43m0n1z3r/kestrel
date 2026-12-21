//! [feature = "daemon"] — SQLite ring buffer + alerts (phase 3, behind `daemon` feature).
//!
//! `daemon start` spawns a detached collector process (`kestrel daemon __run`,
//! hidden subcommand) that survives the parent CLI exit and writes one
//! telemetry sample per poll interval to a bounded SQLite ring buffer
//! (14-day retention), plus load/unload/crash/alert events.
//!
//! Alert evaluator (SPEC §6.G): VRAM above `alerts.vram_high_pct`, disk free
//! below `alerts.disk_free_min_gb` — threshold-crossing events, deduplicated
//! until the metric recovers. Best-effort desktop notification via
//! `notify-send` when present.

use crate::error::{KestrelError, KestrelResult};
use rusqlite::Connection;
use std::path::PathBuf;
use std::time::Duration;

impl From<rusqlite::Error> for KestrelError {
    fn from(e: rusqlite::Error) -> Self {
        Self::Runtime(format!("daemon db: {e}"))
    }
}

#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct DaemonStatus {
    pub running: bool,
    pub pid: Option<u32>,
    pub db_path: String,
    pub samples: u64,
    pub events: u64,
    pub alerts: u64,
    pub retention_days: u32,
    pub poll_interval_ms: u64,
}

pub fn db_path() -> PathBuf {
    crate::config::Config::path()
        .parent()
        .unwrap_or(std::path::Path::new("."))
        .join("daemon.sqlite3")
}

pub fn pid_path() -> PathBuf {
    crate::config::Config::path()
        .parent()
        .unwrap_or(std::path::Path::new("."))
        .join("daemon.pid")
}

const RETENTION_DAYS: u32 = 14;

fn open_db(path: &std::path::Path) -> KestrelResult<Connection> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let conn = Connection::open(path)?;
    conn.execute_batch(
        "PRAGMA journal_mode=WAL;
         CREATE TABLE IF NOT EXISTS samples (
            ts INTEGER PRIMARY KEY,          -- unix millis
            vram_used_bytes INTEGER NOT NULL,
            vram_total_bytes INTEGER NOT NULL,
            ram_used_bytes INTEGER NOT NULL,
            ram_total_bytes INTEGER NOT NULL,
            loaded_count INTEGER NOT NULL,
            gen_tps REAL
        );
        CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts INTEGER NOT NULL,
            kind TEXT NOT NULL,              -- load | unload | crash | alert:vram | alert:disk
            detail TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_events_ts ON events(ts);
        CREATE INDEX IF NOT EXISTS idx_events_kind ON events(kind);",
    )?;
    Ok(conn)
}

fn count(conn: &Connection, sql: &str) -> u64 {
    conn.query_row(sql, [], |row| row.get::<_, i64>(0)).unwrap_or(0) as u64
}

/// Is the pid in the pidfile alive? (and is it actually a kestrel daemon?)
fn pid_alive() -> Option<u32> {
    let raw = std::fs::read_to_string(pid_path()).ok()?;
    let pid: u32 = raw.trim().parse().ok()?;
    #[cfg(target_os = "linux")]
    {
        // /proc/<pid> exists AND the process is a kestrel daemon (avoid pid reuse
        // false-positives by checking the comm + the collector marker in cmdline).
        let comm = std::fs::read_to_string(format!("/proc/{pid}/comm")).unwrap_or_default();
        if !comm.trim().eq_ignore_ascii_case("kestrel") {
            return None;
        }
        let cmdline = std::fs::read_to_string(format!("/proc/{pid}/cmdline")).unwrap_or_default();
        if !cmdline.contains("__run") {
            return None;
        }
    }
    Some(pid)
}

// ---------------------------------------------------------------------------
// start / stop / status
// ---------------------------------------------------------------------------

/// `daemon start`: spawn a detached collector child + write the pidfile.
pub fn start() -> KestrelResult<DaemonStatus> {
    if let Some(pid) = pid_alive() {
        return Err(KestrelError::Runtime(format!(
            "daemon already running (pid {pid})"
        )));
    }
    let exe = std::env::current_exe()
        .map_err(|e| KestrelError::Runtime(format!("cannot locate kestrel binary: {e}")))?;
    let mut cmd = std::process::Command::new(&exe);
    cmd.arg("__run")
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt as _;
        cmd.process_group(0); // detach: survives the parent CLI exit
    }
    let child = cmd.spawn()
        .map_err(|e| KestrelError::Runtime(format!("cannot spawn collector: {e}")))?;
    std::fs::write(pid_path(), child.id().to_string())?;
    // Give the child a beat to open the db, then report.
    std::thread::sleep(Duration::from_millis(300));
    status()
}

/// `daemon stop`: SIGTERM the collector, clear the pidfile.
pub fn stop() -> KestrelResult<DaemonStatus> {
    if let Some(pid) = pid_alive() {
        // Clean shutdown request: the collector exits on SIGTERM.
        #[cfg(unix)]
        {
            // rustix/libc not linked directly; use kill via Command (no shell).
            let ok = std::process::Command::new("kill")
                .args(["-TERM", &pid.to_string()])
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .status()
                .map(|s| s.success())
                .unwrap_or(false);
            if !ok {
                return Err(KestrelError::Runtime(format!(
                    "failed to signal daemon pid {pid}"
                )));
            }
        }
    }
    let _ = std::fs::remove_file(pid_path());
    status()
}

/// `daemon status`: pidfile liveness + real db counters.
pub fn status() -> KestrelResult<DaemonStatus> {
    let pid = pid_alive();
    let path = db_path();
    if !path.exists() {
        return Ok(DaemonStatus {
            running: pid.is_some(),
            pid,
            db_path: path.to_string_lossy().into_owned(),
            retention_days: RETENTION_DAYS,
            ..Default::default()
        });
    }
    let conn = open_db(&path)?;
    Ok(DaemonStatus {
        running: pid.is_some(),
        pid,
        db_path: path.to_string_lossy().into_owned(),
        samples: count(&conn, "SELECT COUNT(*) FROM samples"),
        events: count(&conn, "SELECT COUNT(*) FROM events WHERE kind != 'alert:vram' AND kind != 'alert:disk'"),
        alerts: count(&conn, "SELECT COUNT(*) FROM events WHERE kind LIKE 'alert%'"),
        retention_days: RETENTION_DAYS,
        poll_interval_ms: crate::config::Config::load().general.poll_interval_ms,
    })
}

// ---------------------------------------------------------------------------
// Collector loop (the detached child body)
// ---------------------------------------------------------------------------

/// One telemetry sample insert + ring-buffer trim.
fn insert_sample(
    conn: &Connection,
    vram_used: u64,
    vram_total: u64,
    ram_used: u64,
    ram_total: u64,
    loaded_count: u64,
    gen_tps: Option<f64>,
) -> KestrelResult<()> {
    let ts = chrono::Utc::now().timestamp_millis();
    conn.execute(
        "INSERT INTO samples (ts, vram_used_bytes, vram_total_bytes, ram_used_bytes,
                              ram_total_bytes, loaded_count, gen_tps)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
        rusqlite::params![
            ts,
            vram_used as i64,
            vram_total as i64,
            ram_used as i64,
            ram_total as i64,
            loaded_count as i64,
            gen_tps
        ],
    )?;
    let cutoff = chrono::Utc::now().timestamp_millis() - (RETENTION_DAYS as i64) * 86_400_000;
    conn.execute("DELETE FROM samples WHERE ts < ?1", [cutoff])?;
    conn.execute(
        "DELETE FROM events WHERE ts < ?1",
        [chrono::Utc::now().timestamp_millis() - (RETENTION_DAYS as i64) * 86_400_000],
    )?;
    Ok(())
}

fn insert_event(conn: &Connection, kind: &str, detail: &str) -> KestrelResult<()> {
    conn.execute(
        "INSERT INTO events (ts, kind, detail) VALUES (?1, ?2, ?3)",
        rusqlite::params![chrono::Utc::now().timestamp_millis(), kind, detail],
    )?;
    Ok(())
}

/// Best-effort desktop notification (Linux `notify-send`), never fatal.
fn notify(title: &str, body: &str) {
    #[cfg(target_os = "linux")]
    {
        let _ = std::process::Command::new("notify-send")
            .args([title, body])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status();
    }
}

/// The detached collector body: sample → diff roster → evaluate alerts → trim.
/// Exits on SIGTERM (`daemon stop`). Runs its own tokio runtime (the child
/// process has none).
pub fn collect_loop() -> KestrelResult<()> {
    let rt = tokio::runtime::Runtime::new()
        .map_err(|e| KestrelError::Runtime(format!("collector runtime: {e}")))?;
    rt.block_on(collect_loop_inner())
}

async fn collect_loop_inner() -> KestrelResult<()> {
    let cfg = crate::config::Config::load();
    let conn = open_db(&db_path())?;
    conn.execute_batch("PRAGMA journal_mode=WAL; PRAGMA busy_timeout=2000;")?;
    insert_event(&conn, "daemon", "collector started")?;

    let poll = Duration::from_millis(cfg.general.poll_interval_ms.max(250));
    let mut prev_loaded: Vec<String> = Vec::new();
    let mut vram_alert_active = false;
    let mut disk_alert_active = false;
    let hw = crate::hw::collector();

    loop {
        // Hardware (lean) — never fatal.
        let host = match hw.collect_lean().await {
            Ok(h) => h.host,
            Err(_) => crate::model::HostInfo::default(),
        };
        let gpu_used: u64 = host.gpus.iter().map(|g| g.vram_used_bytes).sum();
        let gpu_total: u64 = host.gpus.iter().map(|g| g.vram_total_bytes).sum();
        let tps: f64 = host
            .gpus
            .iter()
            .map(|_| 0.0) // tok/s arrives from provider scans below
            .sum();
        let _ = tps;

        // Provider roster (for load/unload/crash detection) + tok/s.
        let mut loaded_names: Vec<String> = Vec::new();
        let mut gen_tps = 0.0f64;
        let mut crashed: Vec<String> = Vec::new();
        for adapter in crate::providers::registry(&cfg) {
            let scan = match adapter.scan().await {
                Ok(s) => s,
                Err(_) => continue,
            };
            for inst in scan.loaded {
                if inst.state == crate::model::InstanceState::Error {
                    crashed.push(inst.instance_id.clone());
                }
                if matches!(
                    inst.state,
                    crate::model::InstanceState::Ready | crate::model::InstanceState::Busy
                ) {
                    let name = inst
                        .instance_id
                        .strip_prefix("ollama:")
                        .and_then(|r| r.split_once('#').map(|(t, _)| t.to_string()))
                        .unwrap_or_else(|| inst.instance_id.clone());
                    if !loaded_names.contains(&name) {
                        loaded_names.push(name);
                    }
                }
                if let Some(t) = inst.gen_tps {
                    gen_tps += t;
                }
            }
        }

        insert_sample(
            &conn,
            gpu_used,
            gpu_total,
            host.ram_used_bytes,
            host.ram_total_bytes,
            loaded_names.len() as u64,
            if gen_tps > 0.0 { Some(gen_tps) } else { None },
        )?;

        // Roster diff → load/unload events.
        for name in &loaded_names {
            if !prev_loaded.contains(name) {
                insert_event(&conn, "load", name)?;
            }
        }
        for name in &prev_loaded {
            if !loaded_names.contains(name) {
                insert_event(&conn, "unload", name)?;
            }
        }
        for c in &crashed {
            insert_event(&conn, "crash", c)?;
            notify("kestrel: model crashed", c);
        }
        prev_loaded = loaded_names;

        // Alert evaluator: threshold CROSSINGS only (no repeat spam).
        if gpu_total > 0 {
            let pct = (gpu_used as f64 / gpu_total as f64 * 100.0) as u32;
            let over = pct >= cfg.alerts.vram_high_pct;
            if over && !vram_alert_active {
                insert_event(
                    &conn,
                    "alert:vram",
                    &format!("VRAM {pct}% ≥ {}%", cfg.alerts.vram_high_pct),
                )?;
                notify("kestrel: VRAM high", &format!("{pct}%"));
                vram_alert_active = true;
            } else if !over && vram_alert_active {
                vram_alert_active = false; // recovered; re-arm
            }
        }
        let disks = sysinfo::Disks::new_with_refreshed_list();
        let free_gb = disks
            .list()
            .iter()
            .map(|d| d.available_space() / 1_000_000_000)
            .max()
            .unwrap_or(0);
        let low = free_gb < cfg.alerts.disk_free_min_gb;
        if low && !disk_alert_active {
            insert_event(
                &conn,
                "alert:disk",
                &format!("{free_gb} GB free < {} GB", cfg.alerts.disk_free_min_gb),
            )?;
            notify("kestrel: disk low", &format!("{free_gb} GB free"));
            disk_alert_active = true;
        } else if !low && disk_alert_active {
            disk_alert_active = false;
        }

        std::thread::sleep(poll);
    }
}

/// Query helpers for future `daemon history` (phase-3.5); used by tests.
pub fn recent_events(db: &std::path::Path, limit: usize) -> KestrelResult<Vec<(String, String)>> {
    let conn = open_db(db)?;
    let mut stmt = conn.prepare("SELECT kind, detail FROM events ORDER BY ts DESC LIMIT ?1")?;
    let rows = stmt.query_map([limit as i64], |row| {
        Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
    })?;
    Ok(rows.flatten().collect())
}
