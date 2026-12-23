//! The saved choices of the panel and the app: mode, sharing and model.

use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

pub const MODE_FILE: &str = "iamule-ui-mode.txt";
pub const MODEL_FILE: &str = "iamule-ui-model.txt";
/// The draft is chosen apart from the network model, so choosing it never
/// loses the `--model-id` the next start passes.
pub const DRAFT_FILE: &str = "iamule-ui-draft.txt";
/// The id of the most capable model the person accepted to move up to (read with
/// [`read_selected`]); a node of the app does not go past it without asking.
pub const UPGRADE_FILE: &str = "iamule-ui-upgrade.txt";
/// `off` makes the node `join` the network instead of `serve` it.
pub const SHARE_FILE: &str = "iamule-ui-share.txt";

/// `off` stops the node from downloading model pieces (no `-y`): it serves only what is on disk.
pub const DOWNLOAD_FILE: &str = "iamule-ui-download.txt";

/// Local is `--no-internet`: mDNS and LAN, no public DHT, UPnP or relays.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    #[default]
    Local,
    Internet,
}

impl Mode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Local => "local",
            Self::Internet => "internet",
        }
    }
}

/// The saved mode; anything but `internet` is the safe one.
pub fn read_mode(file: &Path) -> Mode {
    match fs::read_to_string(file)
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "internet" => Mode::Internet,
        _ => Mode::Local,
    }
}

/// A switch saved in a one-word file: on unless the file says `off`.
pub fn read_unless_off(file: &Path) -> bool {
    !fs::read_to_string(file)
        .unwrap_or_default()
        .trim()
        .eq_ignore_ascii_case("off")
}

/// Saves a switch in a one-word file: `on` or `off`.
pub fn write_switch(file: &Path, on: bool) -> anyhow::Result<()> {
    crate::files::write_atomic(file, if on { "on" } else { "off" })
}

/// Whether the node shares its resources; anything but `off` is yes.
pub fn read_share(file: &Path) -> bool {
    read_unless_off(file)
}

/// The word that allows downloading in Local mode too. A plain `on` (older versions
/// wrote it on Internet) does not.
const LOCAL_DOWNLOAD: &str = "local";

/// The words of the download file.
#[derive(PartialEq)]
enum SavedDownload {
    On,
    Local,
    Off,
}

/// `None` if nothing was saved, or nothing this version understands.
fn saved_download(file: &Path) -> Option<SavedDownload> {
    let text = fs::read_to_string(file).ok()?;
    match text.trim().to_ascii_lowercase().as_str() {
        "on" => Some(SavedDownload::On),
        LOCAL_DOWNLOAD => Some(SavedDownload::Local),
        "off" => Some(SavedDownload::Off),
        _ => None,
    }
}

/// What the person saved about downloading: `on`, `local`, `off`, or nothing (never
/// asked). Without it only Internet downloads (see `Supervisor::download`).
pub fn read_saved_download(file: &Path) -> Option<bool> {
    saved_download(file).map(|saved| saved != SavedDownload::Off)
}

/// Whether the person allowed downloading while in Local mode.
pub fn allows_local_download(file: &Path) -> bool {
    saved_download(file) == Some(SavedDownload::Local)
}

/// Saves the download choice made in `mode`.
pub fn write_download(file: &Path, on: bool, mode: Mode) -> anyhow::Result<()> {
    if on && mode == Mode::Local {
        crate::files::write_atomic(file, LOCAL_DOWNLOAD)
    } else {
        write_switch(file, on)
    }
}

/// Reads the saved network choice. Only the shape is checked here (a model id:
/// 1 to 64 of `[a-z0-9.-]`, and not `auto`): the node knows which ids exist, and
/// another version may have written the file.
pub fn read_selected(file: &Path) -> String {
    let id = fs::read_to_string(file).unwrap_or_default();
    let id = id.trim();
    let shaped = (1..=64).contains(&id.len())
        && id
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'.' || b == b'-');
    if shaped && id != "auto" {
        id.to_string()
    } else {
        String::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read_with(text: &str) -> (tempfile::TempDir, std::path::PathBuf) {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("f.txt");
        fs::write(&file, text).unwrap();
        (dir, file)
    }

    #[test]
    fn the_mode_defaults_to_local_and_unknown_text_is_local() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(read_mode(&dir.path().join("missing")), Mode::Local);
        for (text, mode) in [
            ("", Mode::Local),
            ("internet\n", Mode::Internet),
            ("INTERNET", Mode::Internet),
            ("unknown", Mode::Local),
        ] {
            let (_dir, file) = read_with(text);
            assert_eq!(read_mode(&file), mode, "{text:?}");
        }
    }

    #[test]
    fn sharing_is_on_unless_the_file_says_off() {
        let dir = tempfile::tempdir().unwrap();
        assert!(read_share(&dir.path().join("missing")));
        for (text, share) in [("off\n", false), ("x", true), ("on", true)] {
            let (_dir, file) = read_with(text);
            assert_eq!(read_share(&file), share, "{text:?}");
        }
    }

    #[test]
    fn the_download_choice_is_only_what_the_person_saved() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(read_saved_download(&dir.path().join("missing")), None);
        for (text, saved) in [
            ("on", Some(true)),
            ("local", Some(true)),
            ("OFF\n", Some(false)),
            ("x", None),
        ] {
            let (_dir, file) = read_with(text);
            assert_eq!(read_saved_download(&file), saved, "{text:?}");
        }
    }

    #[test]
    fn only_a_yes_given_in_local_mode_allows_downloading_there() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("f.txt");
        for (on, mode, word, local) in [
            (true, Mode::Internet, "on", false),
            (true, Mode::Local, "local", true),
            (false, Mode::Local, "off", false),
        ] {
            write_download(&file, on, mode).unwrap();
            assert_eq!(fs::read_to_string(&file).unwrap(), word);
            assert_eq!(allows_local_download(&file), local);
        }
    }

    #[test]
    fn a_switch_is_written_as_on_or_off_and_read_back() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("f.txt");
        write_switch(&file, false).unwrap();
        assert_eq!(fs::read_to_string(&file).unwrap(), "off");
        assert!(!read_unless_off(&file));
        write_switch(&file, true).unwrap();
        assert_eq!(fs::read_to_string(&file).unwrap(), "on");
        assert!(read_unless_off(&file));
    }

    #[test]
    fn a_saved_choice_that_is_not_an_id_reads_as_auto() {
        let too_long = "a".repeat(65);
        for (text, kept) in [
            ("qwen3-14b\n", "qwen3-14b"),
            ("  qwen3.5-0.8b ", "qwen3.5-0.8b"),
            ("", ""),
            ("auto", ""),
            ("../../etc", ""),
            ("Qwen3 14B", ""),
            (too_long.as_str(), ""),
        ] {
            let (_dir, file) = read_with(text);
            assert_eq!(read_selected(&file), kept, "{text:?}");
        }
    }
}
