//! Hardware telemetry — `HardwareCollector` trait + platform dispatch
//! (`SPEC.md` §6.C). Linux primary; macOS/Windows compile-safe.

pub mod fit;
#[cfg(target_os = "linux")]
pub mod linux;
#[cfg(target_os = "macos")]
pub mod macos;
#[cfg(target_os = "windows")]
pub mod windows;

use crate::error::KestrelResult;
use crate::model::{Gpu, HostInfo};
use std::collections::BTreeMap;

/// Per-process memory attribution used to map VRAM/RSS to `LoadedInstance` PIDs.
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct PidMemory {
    /// pid -> RSS bytes
    pub rss: BTreeMap<u32, u64>,
    /// pid -> per-GPU VRAM bytes (gpu index -> bytes)
    pub vram: BTreeMap<u32, BTreeMap<u32, u64>>,
}

/// Snapshot everything needed by `kestrel hw` and the TUI header bar.
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct HardwareSnapshot {
    pub host: HostInfo,
    /// GPU memory held by processes kestrel cannot map to any LoadedInstance.
    pub unattributed_vram_bytes: u64,
    pub pid_memory: PidMemory,
    /// mount point -> free bytes
    pub disk_free: BTreeMap<String, u64>,
}

#[async_trait::async_trait]
pub trait HardwareCollector: Send + Sync {
    async fn collect(&self) -> KestrelResult<HardwareSnapshot>;

    /// Fast path for `status` / `ls` / `providers` / TUI ticks: skip the
    /// expensive extras (mount statvfs, per-PID RSS walks). Default = full
    /// collect; Linux overrides it.
    async fn collect_lean(&self) -> KestrelResult<HardwareSnapshot> {
        self.collect().await
    }
}

/// Platform-appropriate collector (NVML is runtime-loaded: missing drivers
/// degrade to CPU/RAM/disk telemetry, never crash startup).
pub fn collector() -> Box<dyn HardwareCollector> {
    #[cfg(target_os = "linux")]
    {
        Box::new(linux::LinuxCollector::new())
    }
    #[cfg(target_os = "macos")]
    {
        Box::new(macos::MacosCollector::new())
    }
    #[cfg(target_os = "windows")]
    {
        Box::new(windows::WindowsCollector::new())
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
    {
        Box::new(NullCollector)
    }
}

#[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
struct NullCollector;

#[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
#[async_trait::async_trait]
impl HardwareCollector for NullCollector {
    async fn collect(&self) -> KestrelResult<HardwareSnapshot> {
        Ok(HardwareSnapshot::default())
    }
}

/// Per-GPU VRAM held by one PID: `Vec<(gpu_index, bytes)>`.
/// Empty vec when no NVIDIA driver — callers degrade gracefully.
pub fn pid_vram_totals_for(pid: u32) -> Vec<(u32, u64)> {
    #[cfg(target_os = "linux")]
    {
        linux::nvml_pid_vram()
            .remove(&pid)
            .map(|per_gpu| per_gpu.into_iter().collect())
            .unwrap_or_default()
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = pid;
        Vec::new()
    }
}

/// Cross-platform per-PID total VRAM (bytes summed across all GPUs).
/// Empty map when no NVIDIA driver — callers degrade gracefully.
pub fn pid_vram_totals() -> std::collections::BTreeMap<u32, u64> {
    #[cfg(target_os = "linux")]
    {
        linux::nvml_pid_vram()
            .into_iter()
            .map(|(pid, per_gpu)| {
                (pid, per_gpu.values().sum())
            })
            .collect()
    }
    #[cfg(not(target_os = "linux"))]
    {
        std::collections::BTreeMap::new()
    }
}

/// Shared helper: collect system RAM via sysinfo (all platforms).
pub fn ram_snapshot() -> (u64, u64) {
    use sysinfo::System;
    let mut sys = System::new();
    sys.refresh_memory();
    (sys.used_memory(), sys.total_memory())
}

/// Shared helper: whole-system CPU utilization (0..=100).
///
/// sysinfo needs two refreshes spread over time for a real delta; a
/// process-global `System` accumulates that between calls, so the first
/// reading is 0 and subsequent ticks converge on the true value.
pub fn cpu_usage() -> f32 {
    use std::sync::Mutex;
    static SYS: Mutex<Option<sysinfo::System>> = Mutex::new(None);
    let Ok(mut guard) = SYS.lock() else { return 0.0 };
    let sys = guard.get_or_insert_with(sysinfo::System::new);
    sys.refresh_cpu_usage();
    sys.global_cpu_usage()
}

/// CPU model name (e.g. `AMD Ryzen 9 7945HX`), cached — it never changes at
/// runtime. Empty string when undetectable.
pub fn cpu_model() -> String {
    use std::sync::Mutex;
    static MODEL: Mutex<Option<String>> = Mutex::new(None);
    let Ok(mut guard) = MODEL.lock() else { return String::new() };
    if let Some(m) = guard.as_ref() {
        return m.clone();
    }
    let model = detect_cpu_model();
    *guard = Some(model.clone());
    model
}

/// OS name, hostname, kernel release — via sysinfo (cross-platform), cached.
pub fn system_identity() -> (String, String, String) {
    use std::sync::Mutex;
    static ID: Mutex<Option<(String, String, String)>> = Mutex::new(None);
    let Ok(mut guard) = ID.lock() else {
        return (String::new(), String::new(), String::new());
    };
    if let Some(id) = guard.as_ref() {
        return id.clone();
    }
    let id = (
        sysinfo::System::long_os_version().unwrap_or_default(),
        sysinfo::System::host_name().unwrap_or_default(),
        sysinfo::System::kernel_version().unwrap_or_default(),
    );
    *guard = Some(id.clone());
    id
}

/// Root filesystem (used, total), cached 10 s — the sysinfo disk sweep is
/// the dominant latency on FUSE/NTFS mounts and must not ride the 1 s TUI
/// tick. `None` when no root mount is found.
pub fn root_disk_cached() -> Option<(u64, u64)> {
    use std::sync::Mutex;
    use std::time::{Duration, Instant};
    static DISK: Mutex<Option<(u64, u64, Instant)>> = Mutex::new(None);
    const TTL: Duration = Duration::from_secs(10);
    let Ok(mut guard) = DISK.lock() else { return None };
    if let Some((used, total, at)) = guard.as_ref() {
        if at.elapsed() < TTL {
            return Some((*used, *total));
        }
    }
    let disk = sysinfo::Disks::new_with_refreshed_list()
        .list()
        .iter()
        .find(|d| d.mount_point() == std::path::Path::new("/"))
        .map(|d| {
            let total = d.total_space();
            let used = total.saturating_sub(d.available_space());
            (used, total)
        });
    if let Some((used, total)) = disk {
        *guard = Some((used, total, Instant::now()));
    }
    disk
}

fn detect_cpu_model() -> String {    #[cfg(target_os = "linux")]
    {
        // /proc/cpuinfo is the cheapest source (one tiny read, no full
        // sysinfo refresh on the TUI's hot path).
        if let Ok(info) = std::fs::read_to_string("/proc/cpuinfo") {
            for line in info.lines() {
                if line.starts_with("model name") {
                    if let Some(v) = line.split_once(':') {
                        let name = v.1.trim();
                        if !name.is_empty() {
                            return name.to_string();
                        }
                    }
                }
            }
        }
    }
    // sysinfo fallback (macOS / Windows / unusual Linux).
    let mut sys = sysinfo::System::new();
    sys.refresh_cpu_all();
    sys.cpus()
        .first()
        .map(|c| c.brand().trim().to_string())
        .unwrap_or_default()
}

/// Shared helper: NVML optional init → GPUs (empty vec when no NVIDIA driver).
///
/// The NVML handle is cached process-wide (`Mutex<Option<Nvml>>`): init costs
/// ~20 ms per call, which at a 1 s TUI tick is 2% CPU by itself. First call
/// initializes; later calls reuse. Missing drivers = `None` forever.
fn with_nvml<T>(f: impl FnOnce(&nvml_wrapper::Nvml) -> Option<T>) -> Option<T> {
    use std::sync::Mutex;
    static NVML: Mutex<Option<Result<nvml_wrapper::Nvml, ()>>> = Mutex::new(None);
    let mut guard = NVML.lock().ok()?;
    if guard.is_none() {
        *guard = Some(match nvml_wrapper::Nvml::init() {
            Ok(n) => Ok(n),
            // Missing NVIDIA drivers = graceful fallback, never a crash.
            Err(_) => Err(()),
        });
    }
    match guard.as_ref().unwrap() {
        Ok(nvml) => f(nvml),
        Err(_) => None,
    }
}

pub fn nvml_gpus() -> Vec<Gpu> {
    nvml_gpus_impl(true)
}

/// Lean variant: name + memory only (skips temperature/power NVML round-trips).
/// Used by the fast `collect_lean` path (status/ls/TUI ticks).
pub fn nvml_gpus_lean() -> Vec<Gpu> {
    nvml_gpus_impl(false)
}

fn nvml_gpus_impl(full: bool) -> Vec<Gpu> {
    with_nvml(|nvml| {
        let count = nvml.device_count().ok()?;
        let gpus: Vec<Gpu> = (0..count)
            .filter_map(|i| {
                let dev = nvml.device_by_index(i).ok()?;
                let mem = dev.memory_info().ok()?;
                Some(Gpu {
                    index: i as u32,
                    name: dev.name().unwrap_or_default(),
                    vram_used_bytes: mem.used,
                    vram_total_bytes: mem.total,
                    temperature_c: if full {
                        dev.temperature(nvml_wrapper::enum_wrappers::device::TemperatureSensor::Gpu).ok().map(|t| t as u32)
                    } else {
                        None
                    },
                    power_watts: if full {
                        dev.power_usage().ok().map(|mw| mw / 1000)
                    } else {
                        None
                    },
                })
            })
            .collect();
        Some(gpus)
    })
    .unwrap_or_default()
}
