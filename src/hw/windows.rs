//! Windows hardware collector — `SPEC.md` §6.C.
//!
//! Shape mirrors the Linux collector, minus `/proc`: NVML GPUs + per-PID VRAM,
//! sysinfo RAM/Disks, sysinfo process table for RSS. Under WDDM, NVML reports
//! `UsedGpuMemory::Unavailable` for process memory (the Windows KMD owns the
//! framebuffer), so per-PID VRAM attribution is best-effort.
//!
//! TODO(phase-2+): Win32 process/socket attribution, pagefile-backed commit
//! charge telemetry.
use crate::error::KestrelResult;
use crate::hw::{cpu_usage, nvml_gpus, ram_snapshot, HardwareCollector, HardwareSnapshot, PidMemory};
use crate::model::HostInfo;
use std::collections::BTreeMap;
use std::path::Path;

pub struct WindowsCollector;

impl WindowsCollector {
    pub fn new() -> Self {
        Self
    }
}

impl Default for WindowsCollector {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait::async_trait]
impl HardwareCollector for WindowsCollector {
    async fn collect(&self) -> KestrelResult<HardwareSnapshot> {
        let (ram_used_bytes, ram_total_bytes) = ram_snapshot();
        let (os_name, hostname, kernel) = crate::hw::system_identity();
        let (disk_used_bytes, disk_total_bytes) =
            crate::hw::root_disk_cached().unwrap_or((0, 0));
        let host = HostInfo {
            cpu_usage_pct: cpu_usage(),
            os: "windows".into(),
            gpus: nvml_gpus(),
            ram_used_bytes,
            ram_total_bytes,
            cpu_model: crate::hw::cpu_model(),
            os_name,
            hostname,
            kernel,
            disk_used_bytes,
            disk_total_bytes,
        };

        let rss = process_rss();
        let vram = nvml_pid_vram();
        let unattributed_vram_bytes = unattributed_vram(&host.gpus, &vram);

        Ok(HardwareSnapshot {
            host,
            unattributed_vram_bytes,
            pid_memory: PidMemory { rss, vram },
            disk_free: disk_free_map(),
        })
    }
}

/// GPU memory held by processes kestrel cannot map to a known instance.
/// Saturating on both sides — a stale NVML sample must never underflow.
fn unattributed_vram(
    gpus: &[crate::model::Gpu],
    pid_vram: &BTreeMap<u32, BTreeMap<u32, u64>>,
) -> u64 {
    gpus.iter()
        .map(|g| {
            let attributed: u64 = pid_vram.values()
                .filter_map(|per_gpu| per_gpu.get(&g.index))
                .sum();
            g.vram_used_bytes.saturating_sub(attributed)
        })
        .sum()
}

/// Per-PID, per-GPU VRAM from NVML compute process tables. Empty when no
/// NVIDIA driver is present; WDDM `Unavailable` entries are skipped.
fn nvml_pid_vram() -> BTreeMap<u32, BTreeMap<u32, u64>> {
    use nvml_wrapper::enums::device::UsedGpuMemory;
    let mut out: BTreeMap<u32, BTreeMap<u32, u64>> = BTreeMap::new();
    let Ok(nvml) = nvml_wrapper::Nvml::init() else {
        return out;
    };
    let count = nvml.device_count().unwrap_or(0);
    for i in 0..count {
        let Ok(dev) = nvml.device_by_index(i) else { continue };
        let Ok(procs) = dev.running_compute_processes() else { continue };
        for p in procs {
            let bytes = match p.used_gpu_memory {
                UsedGpuMemory::Used(b) => b,
                UsedGpuMemory::Unavailable => continue,
            };
            out.entry(p.pid).or_default().insert(i as u32, bytes);
        }
    }
    out
}

/// RSS per PID via sysinfo's process table (memory-only refresh).
fn process_rss() -> BTreeMap<u32, u64> {
    use sysinfo::{ProcessRefreshKind, ProcessesToUpdate};
    let mut out = BTreeMap::new();
    let mut sys = sysinfo::System::new();
    sys.refresh_processes_specifics(
        ProcessesToUpdate::All,
        true,
        ProcessRefreshKind::nothing().with_memory(),
    );
    for (pid, process) in sys.processes() {
        out.insert(pid.as_u32(), process.memory());
    }
    out
}

/// Mount point → free bytes via sysinfo.
fn disk_free_map() -> BTreeMap<String, u64> {
    let mut out = BTreeMap::new();
    for disk in sysinfo::Disks::new_with_refreshed_list().list() {
        let mount = disk.mount_point().to_string_lossy().to_string();
        out.insert(mount, disk.available_space());
    }
    out
}

/// Normalize a Windows mount path to a stable display key by trimming
/// trailing separators: `C:\` → `C:`, `D:\models\` → `D:\models`.
/// Pure helper so the key format is testable without a live system.
fn mount_key(mount: &Path) -> String {
    mount.to_string_lossy().trim_end_matches(['\\', '/']).to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mount_keys_are_stable() {
        assert_eq!(mount_key(Path::new("C:\\")), "C:");
        assert_eq!(mount_key(Path::new("D:\\")), "D:");
        assert_eq!(mount_key(Path::new("C:\\Users\\me\\models")), "C:\\Users\\me\\models");
        assert_eq!(mount_key(Path::new("C:")), "C:");
    }

    #[test]
    fn unattributed_saturates_per_gpu() {
        use crate::model::Gpu;
        let gpus = vec![Gpu {
            index: 0,
            name: "RTX".into(),
            vram_used_bytes: 5_000_000_000,
            vram_total_bytes: 8_000_000_000,
            temperature_c: None,
            power_watts: None,
        }];
        let mut pid_vram = BTreeMap::new();
        pid_vram.insert(42u32, BTreeMap::from([(0u32, 3_000_000_000u64)]));
        assert_eq!(unattributed_vram(&gpus, &pid_vram), 2_000_000_000);

        let mut over = BTreeMap::new();
        over.insert(42u32, BTreeMap::from([(0u32, 9_000_000_000u64)]));
        assert_eq!(unattributed_vram(&gpus, &over), 0);
    }
}
