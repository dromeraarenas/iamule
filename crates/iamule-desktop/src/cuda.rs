//! llama.cpp's CUDA libraries, offered by the app. The node it starts has no console to
//! ask on, so it computes with candle (slower on NVIDIA GPUs) and says nothing the
//! person sees: the app asks the node's executable (`iamule cuda-libs`) whether this PC
//! could use them and, when the person agrees, has it download them.

use std::io::{BufRead, BufReader};
use std::path::Path;
use std::process::{Command, Stdio};

use serde::Deserialize;

use crate::i18n::{fill, tr};

/// What `iamule cuda-libs check` answers.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
#[serde(default)]
pub struct Offer {
    /// The NVIDIA GPU that would use them; empty if this PC cannot.
    pub gpu: String,
    /// What is still to download.
    pub bytes: u64,
    pub installed: bool,
}

/// Where the libraries stand, as the Settings page shows it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum Cuda {
    /// Nothing to say: not asked yet, or this PC has no use for them.
    #[default]
    Hidden,
    Offered(Offer),
    /// Being downloaded (the offer it came from, and the bytes done) or removed.
    /// Both keep what the page said before, until the next check says how they stand.
    Downloading(Offer, u64),
    Removing(Offer),
}

impl Cuda {
    /// The state a `check` leaves: the libraries are offered, or here, or of no use.
    pub fn from_offer(offer: Option<Offer>) -> Self {
        match offer {
            Some(offer) if !offer.gpu.is_empty() => Self::Offered(offer),
            _ => Self::Hidden,
        }
    }

    pub fn busy(&self) -> bool {
        matches!(self, Self::Downloading(..) | Self::Removing(_))
    }

    /// What it was before a download or a removal began: offered again, as it was.
    pub fn settled(self) -> Self {
        match self {
            Self::Downloading(offer, _) | Self::Removing(offer) => Self::Offered(offer),
            other => other,
        }
    }

    /// The line of the page and the label of its button; both empty when there is nothing
    /// to say.
    pub fn texts(&self) -> (String, String) {
        let size = |bytes: u64| format!("{} MB", bytes.div_ceil(1_000_000));
        let download = |o: &Offer| fill(&tr("Download CUDA libraries ({})"), &[&size(o.bytes)]);
        match self {
            Self::Hidden => Default::default(),
            Self::Offered(o) if o.installed => (
                fill(
                    &tr("llama.cpp's CUDA libraries are installed for your {}."),
                    &[&o.gpu],
                ),
                tr("Remove CUDA libraries"),
            ),
            Self::Offered(o) => (
                fill(
                    &tr(
                        "Your {} computes faster with llama.cpp's CUDA libraries ({}), which are not here yet.",
                    ),
                    &[&o.gpu, &size(o.bytes)],
                ),
                download(o),
            ),
            Self::Downloading(o, done) => (
                fill(
                    &tr("Downloading the CUDA libraries: {} %"),
                    &[&(done * 100 / o.bytes.max(1)).min(100)],
                ),
                String::new(),
            ),
            Self::Removing(_) => (tr("Removing the CUDA libraries…"), String::new()),
        }
    }
}

fn run(node_exe: &Path, action: &str) -> Command {
    let mut command = Command::new(node_exe);
    command
        .args(["cuda-libs", action])
        .stdin(Stdio::null())
        .stderr(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    command
}

/// Asks the node's executable whether the libraries are offered. `None` if it cannot be asked.
pub fn check(node_exe: &Path) -> Option<Offer> {
    let out = run(node_exe, "check")
        .output()
        .ok()
        .filter(|o| o.status.success())?;
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .rev()
        .find_map(|line| serde_json::from_str(line).ok())
}

/// Has the node's executable remove them. The error says which file stayed, as the
/// executable's own message does.
pub fn remove(node_exe: &Path) -> Result<(), String> {
    let out = run(node_exe, "remove")
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| e.to_string())?;
    if out.status.success() {
        return Ok(());
    }
    let why = String::from_utf8_lossy(&out.stderr);
    let why = why.lines().map(str::trim).find(|line| !line.is_empty());
    Err(why.map_or_else(|| tr("the libraries could not be removed"), str::to_string))
}

/// Has the node's executable download them, calling `progress(done, total)` as it says
/// so. The error is the short reason.
pub fn get(node_exe: &Path, mut progress: impl FnMut(u64, u64)) -> Result<(), String> {
    let mut child = run(node_exe, "get")
        .stdout(Stdio::piped())
        .spawn()
        .map_err(|e| e.to_string())?;
    if let Some(stdout) = child.stdout.take() {
        read_progress(BufReader::new(stdout), &mut progress);
    }
    match child.wait() {
        Ok(status) if status.success() => Ok(()),
        Ok(_) => Err(tr("the download failed")),
        Err(e) => Err(e.to_string()),
    }
}

/// The `{"done":N,"total":M}` lines of `get`.
fn read_progress(lines: impl BufRead, progress: &mut impl FnMut(u64, u64)) {
    #[derive(Deserialize)]
    struct Line {
        done: u64,
        total: u64,
    }
    for line in lines.lines().map_while(Result::ok) {
        if let Ok(Line { done, total }) = serde_json::from_str(&line) {
            progress(done, total);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn offer(installed: bool) -> Offer {
        Offer {
            gpu: "RTX 3060 Ti".into(),
            bytes: if installed { 0 } else { 356_000_000 },
            installed,
        }
    }

    #[test]
    fn a_pc_without_use_for_them_says_nothing() {
        assert_eq!(Cuda::from_offer(None), Cuda::Hidden);
        assert_eq!(Cuda::from_offer(Some(Offer::default())), Cuda::Hidden);
        assert_eq!(Cuda::Hidden.texts(), (String::new(), String::new()));
    }

    #[test]
    fn the_offer_names_the_gpu_and_the_size_on_its_button() {
        let (line, button) = Cuda::from_offer(Some(offer(false))).texts();
        assert!(
            line.contains("RTX 3060 Ti") && line.contains("356 MB"),
            "{line}"
        );
        assert!(button.contains("356 MB"), "{button}");
    }

    #[test]
    fn installed_libraries_can_be_removed() {
        let state = Cuda::from_offer(Some(offer(true)));
        assert!(matches!(&state, Cuda::Offered(o) if o.installed));
        assert!(!state.texts().1.is_empty());
    }

    #[test]
    fn while_downloading_there_is_a_percentage_and_no_button() {
        let state = Cuda::Downloading(
            Offer {
                bytes: 200,
                ..offer(false)
            },
            50,
        );
        assert!(state.busy());
        // Whatever language the system has.
        let (line, button) = state.texts();
        assert!(line.contains("25 %"), "{line}");
        assert!(button.is_empty());
    }

    #[test]
    fn a_removal_is_busy_and_settles_to_the_offer_it_began_with() {
        let state = Cuda::Removing(offer(true));
        assert!(state.busy());
        assert!(state.texts().1.is_empty());
        assert_eq!(state.settled(), Cuda::Offered(offer(true)));
    }

    #[test]
    fn progress_lines_are_read_and_other_output_is_ignored() {
        let text = "noise\n{\"done\":10,\"total\":40}\n{\"done\":40,\"total\":40}\n";
        let mut seen = Vec::new();
        read_progress(text.as_bytes(), &mut |done, total| seen.push((done, total)));
        assert_eq!(seen, [(10, 40), (40, 40)]);
    }

    #[test]
    fn the_answer_of_check_parses_with_missing_fields() {
        let offer: Offer = serde_json::from_str(r#"{"gpu":"X","bytes":5}"#).unwrap();
        assert_eq!(
            (offer.gpu.as_str(), offer.bytes, offer.installed),
            ("X", 5, false)
        );
    }
}
