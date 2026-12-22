//! macOS hardware collector
use crate::error::KestrelResult;
use crate::hw::{cpu_usage, ram_snapshot, HardwareCollector, HardwareSnapshot, PidMemory};
use crate::model::HostInfo;
use std::collections::BTreeMap;

#[allow(dead_code)]
const PAGE_SIZE: u64 = 4096;

pub struct MacosCollector;

impl MacosCollector {
    pub fn new() -> Self {
        Self
    }
}

impl Default for MacosCollector {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait::async_trait]
impl HardwareCollector for MacosCollector {
    async fn collect(&self) -> KestrelResult<HardwareSnapshot> {
        let (ram_used_bytes, ram_total_bytes) = ram_snapshot();
        let (os_name, hostname, kernel) = crate::hw::system_identity();
        let (disk_used_bytes, disk_total_bytes) =
            crate::hw::root_disk_cached().unwrap_or((0, 0));
        let host = HostInfo {
            cpu_usage_pct: cpu_usage(),
            os: "macos".into(),
            gpus: Vec::new(),
            ram_used_bytes,
            ram_total_bytes,
            cpu_model: crate::hw::cpu_model(),
            os_name,
            hostname,
            kernel,
            disk_used_bytes,
            disk_total_bytes,
        };

        Ok(HardwareSnapshot {
            host,
            unattributed_vram_bytes: 0,
            pid_memory: PidMemory {
                rss: process_rss(),
                vram: BTreeMap::new(),
            },
            disk_free: disk_free_map(),
        })
    }
}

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

fn disk_free_map() -> BTreeMap<String, u64> {
    let mut out = BTreeMap::new();
    for disk in sysinfo::Disks::new_with_refreshed_list().list() {
        let mount = disk.mount_point().to_string_lossy().to_string();
        out.insert(mount, disk.available_space());
    }
    out
}

fn parse_vm_stat_line(line: &str) -> Option<u64> {
    let value = line.rsplit(':').next()?.trim();
    let value = value.trim_end_matches('.');
    value.replace(',', "").parse::<u64>().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vm_stat_lines_parse() {
        assert_eq!(parse_vm_stat_line("Pages free: 12345."), Some(12345));
        assert_eq!(parse_vm_stat_line("Pages wired down: 4567."), Some(4567));
        assert_eq!(parse_vm_stat_line("Pages occupied by compressor: 123."), Some(123));
        assert_eq!(parse_vm_stat_line("Pages active: 1,234,567."), Some(1_234_567));
        assert_eq!(parse_vm_stat_line("Pages free: 99"), Some(99));
        assert_eq!(parse_vm_stat_line("Mach Virtual Memory Statistics:"), None);
        assert_eq!(parse_vm_stat_line("garbage"), None);
        assert_eq!(parse_vm_stat_line(""), None);
    }

    #[test]
    fn vm_stat_pages_convert_to_bytes() {
        assert_eq!(
            parse_vm_stat_line("Pages free: 12345.").map(|p| p * PAGE_SIZE),
            Some(12345 * 4096)
        );
    }
}
