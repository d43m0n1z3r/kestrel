//! Linux hardware collector — `SPEC.md` §6.C primary platform.
//!
//! Sources: NVML (NVIDIA GPUs + per-PID VRAM), `/proc/[pid]/statm` (RSS, cheap
//! — one small file per process, no `/proc/[pid]/status` parsing), sysinfo
//! `Disks` for mount free space. Everything degrades gracefully: a machine with
//! no NVIDIA driver still yields a valid snapshot with `gpus: []`.
//!
//! TODO(phase-2+): AMD ROCm via `/sys/class/drm/card*/device/mem_info_*` and
//! Intel DRM (i915/xe) `fdinfo` per-PID GPU memory attribution.
use crate::error::KestrelResult;
use crate::hw::{cpu_usage, nvml_gpus, ram_snapshot, HardwareCollector, HardwareSnapshot, PidMemory};
use crate::model::HostInfo;
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::Path;

/// Kernel page size on the supported architectures (x86_64, aarch64). The
/// statm RSS field is in pages; a 64K-page aarch64 build would overcount 16×,
/// which we accept as a documented limitation rather than pulling libc.
const PAGE_SIZE: u64 = 4096;
/// Upper bound on statm reads per snapshot (defensive: /proc can be huge).
const MAX_PROCESSES: usize = 2048;
/// Pseudo-filesystems never reported as model storage targets.
const SKIPPED_FSTYPES: &[&str] = &[
    "proc", "sysfs", "devtmpfs", "tmpfs", "squashfs", "overlay", "devpts",
    "mqueue", "hugetlbfs", "ramfs", "cgroup", "cgroup2", "debugfs", "tracefs",
    "bpf", "configfs", "fusectl", "securityfs", "pstore", "efivarfs", "autofs",
    "binfmt_misc", "nsfs", "rpc_pipefs", "sysv", "selinuxfs",
];

pub struct LinuxCollector;

impl LinuxCollector {
    pub fn new() -> Self {
        Self
    }
}

impl Default for LinuxCollector {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait::async_trait]
impl HardwareCollector for LinuxCollector {
    async fn collect(&self) -> KestrelResult<HardwareSnapshot> {
        // Each probe is a handful of tiny blocking syscalls; nothing here is
        // worth a spawn_blocking round-trip.
        let (ram_used_bytes, ram_total_bytes) = ram_snapshot();
        let (os_name, hostname, kernel) = crate::hw::system_identity();
        let (disk_used_bytes, disk_total_bytes) =
            crate::hw::root_disk_cached().unwrap_or((0, 0));
        let host = HostInfo {
            cpu_usage_pct: cpu_usage(),
            os: "linux".into(),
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

        let rss = read_pid_rss();
        let vram = nvml_pid_vram();
        let unattributed_vram_bytes = unattributed_vram(&host.gpus, &vram);
        let disk_free = disk_free_map();

        Ok(HardwareSnapshot {
            host,
            unattributed_vram_bytes,
            pid_memory: PidMemory { rss, vram },
            disk_free,
        })
    }

    /// Fast path (`status` / `ls` / `providers` / TUI ticks): NVML + RAM only.
    /// Skips the mount statvfs sweep and the /proc RSS walk — both irrelevant
    /// to the compact header and the dominant latency (NTFS/FUSE mounts).
    async fn collect_lean(&self) -> KestrelResult<HardwareSnapshot> {
        let (ram_used_bytes, ram_total_bytes) = ram_snapshot();
        let (os_name, hostname, kernel) = crate::hw::system_identity();
        let (disk_used_bytes, disk_total_bytes) =
            crate::hw::root_disk_cached().unwrap_or((0, 0));
        let host = HostInfo {
            cpu_usage_pct: cpu_usage(),
            os: "linux".into(),
            gpus: crate::hw::nvml_gpus_lean(),
            ram_used_bytes,
            ram_total_bytes,
            cpu_model: crate::hw::cpu_model(),
            os_name,
            hostname,
            kernel,
            disk_used_bytes,
            disk_total_bytes,
        };
        let unattributed_vram_bytes = unattributed_vram(&host.gpus, &BTreeMap::new());
        Ok(HardwareSnapshot {
            host,
            unattributed_vram_bytes,
            pid_memory: PidMemory::default(),
            disk_free: BTreeMap::new(),
        })
    }
}

/// GPU memory held by processes kestrel cannot map to a known instance
/// (zombie workers, browsers, crashed inference servers).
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

/// Parse a synthetic `/proc/mounts` body → deduped (device, mount point) pairs
/// for real filesystems, first mount wins per device (bind mounts drop out).
fn parse_mounts(mounts: &str) -> Vec<(String, String)> {
    let mut seen_devices = HashSet::new();
    let mut out = Vec::new();
    for line in mounts.lines() {
        let mut fields = line.split_whitespace();
        let (Some(device), Some(mount), Some(fstype)) = (fields.next(), fields.next(), fields.next())
        else {
            continue;
        };
        if SKIPPED_FSTYPES.iter().any(|skip| fstype == *skip) {
            continue;
        }
        if !seen_devices.insert(device.to_string()) {
            continue;
        }
        // Unescape octal sequences the kernel uses for spaces/special chars
        // (e.g. `/mnt/cool\040models` → `/mnt/cool models`).
        out.push((device.to_string(), unescape_mount(mount)));
    }
    out
}

/// Decode `\0nn` octal escapes from `/proc/mounts` path fields.
fn unescape_mount(path: &str) -> String {
    if !path.contains('\\') {
        return path.to_string();
    }
    let chars: Vec<char> = path.chars().collect();
    let mut out = String::with_capacity(chars.len());
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c == '\\' && i + 4 <= chars.len() && chars[i + 1..i + 4].iter().all(|d| d.is_digit(8)) {
            let decoded = ((chars[i + 1] as u32 - '0' as u32) * 64
                + (chars[i + 2] as u32 - '0' as u32) * 8
                + (chars[i + 3] as u32 - '0' as u32)) as u8 as char;
            out.push(decoded);
            i += 4;
        } else {
            // Not a valid escape: keep the backslash and every following char.
            out.push(c);
            i += 1;
        }
    }
    out
}

/// Parse one `/proc/[pid]/statm` line → resident bytes (field 2, in pages).
/// `None` when the line is malformed or has fewer than 2 fields.
fn parse_statm(line: &str) -> Option<u64> {
    let rss_pages = line.split_whitespace().nth(1)?;
    rss_pages.parse::<u64>().ok().map(|pages| pages.saturating_mul(PAGE_SIZE))
}

/// RSS per PID from `/proc/[pid]/statm`. Kernel threads report ~0 pages and
/// are recorded as-is (tiny values); capped at [`MAX_PROCESSES`] reads per
/// snapshot.</think>Now `macos.rs` and `windows.rs`:<tool_call>edit<arg_key>newString</arg_key><arg_value>/// RSS per PID from `/proc/[pid]/statm`. Kernel threads report ~0 pages and
/// are recorded as-is (tiny values); capped at [`MAX_PROCESSES`] reads per
/// snapshot.
fn read_pid_rss() -> BTreeMap<u32, u64> {
    let mut out = BTreeMap::new();
    let Ok(entries) = fs::read_dir("/proc") else {
        return out;
    };
    for entry in entries.flatten().take(MAX_PROCESSES) {
        let Some(pid) = entry.file_name().to_string_lossy().parse::<u32>().ok() else {
            continue;
        };
        let Ok(statm) = fs::read_to_string(entry.path().join("statm")) else {
            continue; // process exited between readdir and open
        };
        let Some(line) = statm.lines().next() else { continue };
        if let Some(rss) = parse_statm(line) {
            out.insert(pid, rss);
        }
    }
    out
}

/// Per-PID, per-GPU VRAM from NVML compute process tables.
/// Empty when no NVIDIA driver is present (`Nvml::init` fails) — never panics.
pub fn nvml_pid_vram() -> BTreeMap<u32, BTreeMap<u32, u64>> {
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
                // WDDM-style "unavailable" — nothing to attribute on Linux.
                UsedGpuMemory::Unavailable => continue,
            };
            out.entry(p.pid).or_default().insert(i as u32, bytes);
        }
    }
    out
}

/// Mount point → free bytes. `/proc/mounts` supplies the allow-list of real
/// local filesystems (deduped per device); sysinfo supplies the statvfs
/// numbers. If `/proc/mounts` is unreadable, report every sysinfo disk.
fn disk_free_map() -> BTreeMap<String, u64> {
    let allowed: Option<HashSet<String>> = fs::read_to_string("/proc/self/mounts").ok().map(
        |mounts| parse_mounts(&mounts).into_iter().map(|(_, mount)| mount).collect(),
    );

    let mut out = BTreeMap::new();
    for disk in sysinfo::Disks::new_with_refreshed_list().list() {
        let mount = disk.mount_point().to_string_lossy().to_string();
        if let Some(allowed) = &allowed {
            if !allowed.contains(&mount) {
                continue;
            }
        }
        out.insert(mount, disk.available_space());
    }
    out
}

/// Kept for future ROCm attribution: resolves the sysfs device directory of a
/// DRM card (e.g. `/sys/class/drm/card0/device`).
#[allow(dead_code)]
fn drm_device_dir(card: &Path) -> Option<std::path::PathBuf> {
    fs::canonicalize(card.join("device")).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    const SYNTHETIC_MOUNTS: &str = "\
/dev/nvme0n1p2 / ext4 rw,relatime 0 0
proc /proc proc rw,nosuid,nodev,noexec,relatime 0 0
sysfs /sys sysfs rw 0 0
devtmpfs /dev devtmpfs rw 0 0
tmpfs /run tmpfs rw 0 0
/dev/nvme0n1p2 /models ext4 rw,relatime 0 0
/dev/sda1 /mnt/data btrfs rw 0 0
overlay /var/lib/docker/overlay2/abc/merged overlay rw 0 0
squashfs /snap/core20 squashfs ro 0 0
tmpfs /mnt/cool\\040models tmpfs rw 0 0
/dev/sdb1 /mnt/usb exfat rw 0 0
";

    #[test]
    fn parse_mounts_filters_pseudo_fs_and_dedupes_devices() {
        let mounts = parse_mounts(SYNTHETIC_MOUNTS);
        // proc/sysfs/devtmpfs/tmpfs/squashfs/overlay skipped; the second
        // /dev/nvme0n1p2 bind-style mount deduped away.
        assert_eq!(
            mounts,
            vec![
                ("/dev/nvme0n1p2".to_string(), "/".to_string()),
                ("/dev/sda1".to_string(), "/mnt/data".to_string()),
                ("/dev/sdb1".to_string(), "/mnt/usb".to_string()),
            ]
        );
    }

    #[test]
    fn parse_statm_reads_rss_field() {
        // "total 567 pages resident" → 567 × 4096 bytes.
        assert_eq!(parse_statm("1234 567 0 0 0 0 0"), Some(567 * 4096));
        assert_eq!(parse_statm("100 0 0 0 0 0 0"), Some(0));
        assert_eq!(parse_statm("100"), None); // no RSS field
        assert_eq!(parse_statm("abc def 0"), None); // not numeric
        assert_eq!(parse_statm(""), None);
    }

    #[test]
    fn unescape_mount_decodes_octal() {
        assert_eq!(unescape_mount("/mnt/cool\\040models"), "/mnt/cool models");
        assert_eq!(unescape_mount("/plain/path"), "/plain/path");
        assert_eq!(unescape_mount("/broken\\999path"), "/broken\\999path"); // not octal → literal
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

        // Attributed > used (stale NVML sample) must saturate, not underflow.
        let mut over = BTreeMap::new();
        over.insert(42u32, BTreeMap::from([(0u32, 9_000_000_000u64)]));
        assert_eq!(unattributed_vram(&gpus, &over), 0);
    }
}
