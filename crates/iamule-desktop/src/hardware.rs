//! What the chat may tell the model about this PC (only if the person turns it on).

use sysinfo::System;

/// This PC: what the chat may tell the model about it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pc {
    pub os: String,
    pub cpu: String,
    pub threads: usize,
    pub ram_bytes: u64,
}

impl Pc {
    /// Reads the system once.
    pub fn read() -> Self {
        let os = System::long_os_version().unwrap_or_else(|_| std::env::consts::OS.to_string());
        let Ok(mut system) = System::new() else {
            return Self {
                os,
                cpu: String::new(),
                threads: 0,
                ram_bytes: 0,
            };
        };
        system.refresh_cpu_all();
        system.refresh_memory();
        Self {
            os,
            cpu: (system.cpus().first())
                .map_or(String::new(), |cpu| cpu.brand().trim().to_string()),
            threads: system.cpus().len(),
            ram_bytes: system.total_memory(),
        }
    }

    /// "Windows 11, CPU Ryzen 5 5600 (12 threads), 15.9 GiB RAM, GPU vulkan: RTX 3060 Ti".
    /// `gpu` is only given when there is one (the caller leaves out `cpu` and `unknown`).
    pub fn describe(&self, gpu: Option<&str>) -> String {
        let Self {
            os,
            cpu,
            threads,
            ram_bytes,
        } = self;
        let cpu = if cpu.is_empty() { "unknown" } else { cpu };
        let gib = *ram_bytes as f64 / f64::from(1u32 << 30);
        let mut text = format!("{os}, CPU {cpu} ({threads} threads), {gib:.1} GiB RAM");
        if let Some(gpu) = gpu {
            text.push_str(&format!(", GPU {gpu}"));
        }
        text
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pc(os: &str, cpu: &str, threads: usize, ram_bytes: u64) -> Pc {
        Pc {
            os: os.into(),
            cpu: cpu.into(),
            threads,
            ram_bytes,
        }
    }

    #[test]
    fn the_description_lists_system_cpu_ram_and_the_gpu_if_any() {
        assert_eq!(
            pc("Windows 11", "Ryzen 5 5600", 12, 17_093_091_328)
                .describe(Some("vulkan: RTX 3060 Ti")),
            "Windows 11, CPU Ryzen 5 5600 (12 threads), 15.9 GiB RAM, GPU vulkan: RTX 3060 Ti"
        );
        assert_eq!(
            pc("Linux", "", 4, 8 << 30).describe(None),
            "Linux, CPU unknown (4 threads), 8.0 GiB RAM"
        );
    }

    #[test]
    fn this_pc_reads_something() {
        let pc = Pc::read();
        assert!(!pc.os.is_empty() && pc.threads > 0 && pc.ram_bytes > 0);
    }
}
