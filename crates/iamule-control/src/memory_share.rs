//! How much of the free memory the node may take, as the person sets it: the
//! [`MEMORY_SHARE_FILE`](crate::MEMORY_SHARE_FILE) file in the config directory, which the desktop app writes and
//! the node reads at start. Two lines, `ram=70` and `gpu=90`, either of which may be
//! missing; percent of what is free plus what the node already takes.

use std::ops::RangeInclusive;

/// The variable that sets the RAM share (integer percent); it wins over the file.
pub const RAM_SHARE_VAR: &str = "IAMULE_RAM_SHARE";
/// The variable that sets the GPU share (integer percent); it wins over the file.
pub const GPU_SHARE_VAR: &str = "IAMULE_GPU_SHARE";

/// One share: its default and the percents it may take.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShareLimits {
    /// The key in the file and the name in messages.
    pub key: &'static str,
    pub default: u8,
    pub range: RangeInclusive<u8>,
}

/// RAM: the rest is left to the person using the PC, who shares it with every program.
pub const RAM_LIMITS: ShareLimits = ShareLimits {
    key: "ram",
    default: 70,
    range: 30..=90,
};
/// GPU memory: a dedicated GPU is shared only with the desktop and a few programs.
pub const GPU_LIMITS: ShareLimits = ShareLimits {
    key: "gpu",
    default: 90,
    range: 50..=95,
};

impl ShareLimits {
    /// `value` as a percent in range, or why it is not one.
    pub fn parse(&self, value: &str) -> Result<u8, String> {
        let value = value.trim();
        let percent: u8 = value
            .trim_end_matches('%')
            .trim_end()
            .parse()
            .map_err(|_| format!("{} share {value:?} is not a whole percent", self.key))?;
        if self.range.contains(&percent) {
            Ok(percent)
        } else {
            Err(format!(
                "{} share {percent} % is outside {}..={} %",
                self.key,
                self.range.start(),
                self.range.end()
            ))
        }
    }

    /// `percent` brought into range.
    pub fn clamp(&self, percent: i64) -> u8 {
        percent.clamp(i64::from(*self.range.start()), i64::from(*self.range.end())) as u8
    }
}

/// The two shares, in percent.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryShares {
    pub ram: u8,
    pub gpu: u8,
}

impl Default for MemoryShares {
    fn default() -> Self {
        Self {
            ram: RAM_LIMITS.default,
            gpu: GPU_LIMITS.default,
        }
    }
}

/// What the file sets: each share it holds in range, and a warning for each line it
/// could not use. Unknown keys are warned about too; blank lines are skipped.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ShareFile {
    pub ram: Option<u8>,
    pub gpu: Option<u8>,
    pub warnings: Vec<String>,
}

impl ShareFile {
    pub fn parse(text: &str) -> Self {
        let mut file = Self::default();
        for line in text.trim_start_matches('\u{feff}').lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let Some((key, value)) = line.split_once('=') else {
                file.warnings
                    .push(format!("line {line:?} is not key=value"));
                continue;
            };
            let (limits, slot) = match key.trim().to_ascii_lowercase().as_str() {
                "ram" => (&RAM_LIMITS, &mut file.ram),
                "gpu" => (&GPU_LIMITS, &mut file.gpu),
                other => {
                    file.warnings.push(format!("unknown key {other:?}"));
                    continue;
                }
            };
            match limits.parse(value) {
                Ok(percent) => *slot = Some(percent),
                Err(why) => file.warnings.push(why),
            }
        }
        file
    }

    /// The shares it sets, the defaults for the rest.
    pub fn shares(&self) -> MemoryShares {
        let default = MemoryShares::default();
        MemoryShares {
            ram: self.ram.unwrap_or(default.ram),
            gpu: self.gpu.unwrap_or(default.gpu),
        }
    }
}

impl MemoryShares {
    /// The file's text: both lines.
    pub fn render(&self) -> String {
        format!("ram={}\ngpu={}\n", self.ram, self.gpu)
    }

    /// The RAM share as a fraction.
    pub fn ram_fraction(&self) -> f64 {
        f64::from(self.ram) / 100.0
    }

    /// The GPU share as a fraction.
    pub fn gpu_fraction(&self) -> f64 {
        f64::from(self.gpu) / 100.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_lines_are_read_whatever_their_order_and_blanks() {
        let file = ShareFile::parse("\u{feff}\r\n GPU = 80 \r\nram=55%\r\n");
        assert_eq!(file.ram, Some(55));
        assert_eq!(file.gpu, Some(80));
        assert!(file.warnings.is_empty(), "{:?}", file.warnings);
        assert_eq!(file.shares(), MemoryShares { ram: 55, gpu: 80 });
    }

    #[test]
    fn a_missing_line_takes_the_default() {
        let file = ShareFile::parse("gpu=60\n");
        assert_eq!(file.shares(), MemoryShares { ram: 70, gpu: 60 });
        assert_eq!(ShareFile::parse("").shares(), MemoryShares::default());
    }

    #[test]
    fn garbage_and_out_of_range_values_are_warned_about_and_ignored() {
        let file = ShareFile::parse("ram=95\ngpu=lots\nswap=10\nnonsense\nram=-5\n");
        assert_eq!(file.shares(), MemoryShares::default());
        assert_eq!(file.warnings.len(), 5, "{:?}", file.warnings);
        assert!(
            file.warnings[0].contains("outside 30..=90"),
            "{:?}",
            file.warnings
        );
    }

    #[test]
    fn the_limits_are_inclusive() {
        assert_eq!(RAM_LIMITS.parse("30"), Ok(30));
        assert_eq!(RAM_LIMITS.parse("90"), Ok(90));
        assert!(RAM_LIMITS.parse("29").is_err());
        assert!(RAM_LIMITS.parse("91").is_err());
        assert_eq!(GPU_LIMITS.parse("50"), Ok(50));
        assert_eq!(GPU_LIMITS.parse("95"), Ok(95));
        assert!(GPU_LIMITS.parse("96").is_err());
        assert!(GPU_LIMITS.parse("7.5").is_err());
    }

    #[test]
    fn clamping_keeps_a_percent_in_range() {
        assert_eq!(RAM_LIMITS.clamp(10), 30);
        assert_eq!(RAM_LIMITS.clamp(75), 75);
        assert_eq!(GPU_LIMITS.clamp(300), 95);
    }

    #[test]
    fn what_is_rendered_reads_back() {
        let shares = MemoryShares { ram: 40, gpu: 85 };
        assert_eq!(shares.render(), "ram=40\ngpu=85\n");
        assert_eq!(ShareFile::parse(&shares.render()).shares(), shares);
        assert!((shares.ram_fraction() - 0.4).abs() < 1e-12);
        assert!((shares.gpu_fraction() - 0.85).abs() < 1e-12);
    }
}
