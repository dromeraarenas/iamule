//! The saved choices of the panel and the app: mode, sharing and model.

use std::fs;
use std::io::{ErrorKind, Write};
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::files::{beside, write_atomic};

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

/// The model this PC serves for a chat, and until when (unix seconds).
pub const LOAN_FILE: &str = "iamule-ui-loan.txt";
/// How long a loan lasts without questions.
pub const LOAN_SECS: u64 = 15 * 60;
/// Which PCs a question may reach ([`Level`]).
pub const SCOPE_FILE: &str = "iamule-ui-scope.txt";
/// Exists once the PCs pinned by an older app went back to Auto. It holds the model
/// this one was pinned to while the person has not answered the notice.
pub const UNPINNED_FILE: &str = "iamule-ui-unpinned.txt";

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

/// Which PCs a question, and everything derived from it, may reach; the
/// narrowest first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Level {
    /// The node on this PC and no other.
    ThisPc,
    /// This PC and those of its list.
    MyPcs,
    /// The whole network.
    Network,
}

impl Level {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ThisPc => "this_pc",
            Self::MyPcs => "my_pcs",
            Self::Network => "network",
        }
    }

    /// The level named `word` ([`Level::as_str`]).
    pub fn parse(word: &str) -> Option<Self> {
        [Self::ThisPc, Self::MyPcs, Self::Network]
            .into_iter()
            .find(|level| level.as_str() == word)
    }
}

/// The saved level: the whole network with no file, and only this PC if the file
/// cannot be read or says something else.
pub fn read_level(identity: &Path) -> Level {
    match fs::read_to_string(beside(identity, SCOPE_FILE)) {
        Ok(text) => Level::parse(text.trim()).unwrap_or(Level::ThisPc),
        Err(e) if e.kind() == ErrorKind::NotFound => Level::Network,
        Err(_) => Level::ThisPc,
    }
}

pub fn write_level(identity: &Path, level: Level) -> anyhow::Result<()> {
    write_atomic(&beside(identity, SCOPE_FILE), level.as_str())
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
    write_atomic(file, if on { "on" } else { "off" })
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
        write_atomic(file, LOCAL_DOWNLOAD)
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
    if is_model_id(id) {
        id.to_string()
    } else {
        String::new()
    }
}

/// The shape of a model id, as [`read_selected`] takes it.
fn is_model_id(id: &str) -> bool {
    let shaped = (1..=64).contains(&id.len())
        && id
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'.' || b == b'-');
    shaped && id != "auto"
}

/// The model this PC serves for a chat, and until when (unix seconds).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Loan {
    pub id: String,
    pub until: u64,
}

/// The loan in force at `now`; `None` if there is none, it expired or it is not
/// understood. `identity` may be any file of the folder, as in the functions below.
pub fn read_loan(identity: &Path, now: u64) -> Option<Loan> {
    let text = fs::read_to_string(beside(identity, LOAN_FILE)).ok()?;
    let (id, until) = text.trim().split_once(' ')?;
    let until: u64 = until.parse().ok()?;
    // Further than a loan reaches: a clock was changed, and nobody stays lent for days.
    // A minute of leeway for a clock set back a little.
    let in_force = now < until && until - now <= LOAN_SECS + 60;
    (in_force && is_model_id(id)).then(|| Loan {
        id: id.to_string(),
        until,
    })
}

/// The model lent last, in force or lapsed: [`end_loan`] forgets it.
pub fn last_lent(identity: &Path) -> Option<String> {
    let text = fs::read_to_string(beside(identity, LOAN_FILE)).ok()?;
    let (id, _) = text.trim().split_once(' ')?;
    is_model_id(id).then(|| id.to_string())
}

/// Lends `id`, or renews it, for [`LOAN_SECS`] from `now`.
pub fn lend(identity: &Path, id: &str, now: u64) -> anyhow::Result<()> {
    let text = format!("{id} {}", now.saturating_add(LOAN_SECS));
    write_atomic(&beside(identity, LOAN_FILE), &text)
}

/// Lets the loan lapse at `now`, keeping its file: the node finishes the answers it is
/// writing before going back to Auto, while a loan ended with [`end_loan`] stops at once.
pub fn expire_loan(identity: &Path, now: u64) -> anyhow::Result<()> {
    match read_loan(identity, now) {
        Some(loan) => write_atomic(&beside(identity, LOAN_FILE), &format!("{} {now}", loan.id)),
        None => Ok(()),
    }
}

/// Whether there is a loan, in force or lapsed: [`end_loan`] takes it away.
pub fn has_loan(identity: &Path) -> bool {
    beside(identity, LOAN_FILE).exists()
}

/// What a node says, refusing a new turn while it lets the ones under way finish before
/// serving another model. The app waits it out.
pub const CHANGING_MODELS: &str = "this node is changing models";
/// How the note begins that says an answer under way reads the conversation
/// again, as a computer failed or lost what it had read; the app says it in
/// words of its own.
pub const STARTING_OVER: &str = "a computer failed or lost what it had read: starting over";

/// Ends the loan. No loan is no error.
pub fn end_loan(identity: &Path) -> anyhow::Result<()> {
    match fs::remove_file(beside(identity, LOAN_FILE)) {
        Err(e) if e.kind() != ErrorKind::NotFound => Err(e.into()),
        _ => Ok(()),
    }
}

/// Takes a PC pinned by an older app back to Auto, once in its life, and gives the
/// model it was pinned to, for the caller's log. Call it before reading [`MODEL_FILE`].
pub fn release_old_pin(identity: &Path) -> anyhow::Result<Option<String>> {
    let marker = beside(identity, UNPINNED_FILE);
    if marker.exists() {
        return Ok(None);
    }
    let pin_file = beside(identity, MODEL_FILE);
    let pin = read_selected(&pin_file);
    // The folder may not exist yet on a first run.
    if let Some(dir) = marker.parent() {
        fs::create_dir_all(dir)?;
    }
    // Whoever creates it does the change; any other process finds it done.
    match fs::File::create_new(&marker) {
        Ok(file) => move_pin(file, &marker, &pin_file, &pin)?,
        Err(e) if e.kind() == ErrorKind::AlreadyExists => return Ok(None),
        Err(e) => return Err(e.into()),
    }
    Ok(Some(pin).filter(|pin| !pin.is_empty()))
}

/// Keeps `pin` in the new `marker`, open as `file`, and takes it out of `pin_file`.
fn move_pin(mut file: impl Write, marker: &Path, pin_file: &Path, pin: &str) -> anyhow::Result<()> {
    let moved = file
        .write_all(pin.as_bytes())
        .map_err(anyhow::Error::from)
        .and_then(|()| match pin {
            "" => Ok(()),
            _ => write_atomic(pin_file, ""),
        });
    if moved.is_err() {
        // Still pinned: the next start tries again. Closed first, to be removed.
        drop(file);
        let _ = fs::remove_file(marker);
    }
    moved
}

/// The model the PC was pinned to, while the person has not answered.
pub fn unpinned_notice(identity: &Path) -> Option<String> {
    Some(read_selected(&beside(identity, UNPINNED_FILE))).filter(|id| !id.is_empty())
}

/// The person answered the notice: it is not said again.
pub fn answer_unpinned(identity: &Path) -> anyhow::Result<()> {
    write_atomic(&beside(identity, UNPINNED_FILE), "")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_unreadable_level_is_this_pc() {
        let dir = tempfile::tempdir().unwrap();
        let identity = dir.path().join("identity.key");
        let file = dir.path().join(SCOPE_FILE);
        assert_eq!(read_level(&identity), Level::Network);
        for level in [Level::ThisPc, Level::MyPcs, Level::Network] {
            write_level(&identity, level).unwrap();
            assert_eq!(read_level(&identity), level);
        }
        std::fs::write(&file, "everyone").unwrap();
        assert_eq!(read_level(&identity), Level::ThisPc);
        // Not to be read at all: a folder where the file should be.
        std::fs::remove_file(&file).unwrap();
        std::fs::create_dir(&file).unwrap();
        assert_eq!(read_level(&identity), Level::ThisPc);
    }
    use std::path::PathBuf;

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

    fn identity() -> (tempfile::TempDir, PathBuf) {
        let dir = tempfile::tempdir().unwrap();
        let identity = dir.path().join("identity.key");
        (dir, identity)
    }

    #[test]
    fn a_loan_ends_fifteen_minutes_after_the_last_question() {
        let (_dir, identity) = identity();
        assert_eq!(read_loan(&identity, 1000), None);
        lend(&identity, "qwen3-14b", 1000).unwrap();
        let loan = |now| read_loan(&identity, now).map(|loan| loan.id);
        assert_eq!(loan(1000 + LOAN_SECS - 1).as_deref(), Some("qwen3-14b"));
        assert_eq!(loan(1000 + LOAN_SECS), None);
        lend(&identity, "qwen3-14b", 1600).unwrap();
        assert_eq!(loan(1000 + LOAN_SECS).as_deref(), Some("qwen3-14b"));
        end_loan(&identity).unwrap();
        end_loan(&identity).unwrap();
        assert_eq!(loan(1601), None);
    }

    #[test]
    fn a_loan_nobody_could_have_made_is_none() {
        let (_dir, identity) = identity();
        for text in [
            "",
            "qwen3-4b",
            "qwen3-4b soon",
            "../x 1100",
            "auto 1100",
            "qwen3-4b 999999",
        ] {
            fs::write(beside(&identity, LOAN_FILE), text).unwrap();
            assert_eq!(read_loan(&identity, 1000), None, "{text}");
        }
    }

    #[test]
    fn an_old_pin_goes_back_to_auto_only_once() {
        let (_dir, identity) = identity();
        let pin = beside(&identity, MODEL_FILE);
        fs::write(&pin, "qwen3-14b").unwrap();
        let released = release_old_pin(&identity).unwrap();
        assert_eq!(released.as_deref(), Some("qwen3-14b"), "to be logged");
        assert_eq!(read_selected(&pin), "");
        assert_eq!(unpinned_notice(&identity).as_deref(), Some("qwen3-14b"));
        // Pinned again: nothing takes it away any more, answered or not.
        fs::write(&pin, "qwen3-4b").unwrap();
        release_old_pin(&identity).unwrap();
        assert_eq!(read_selected(&pin), "qwen3-4b");
        answer_unpinned(&identity).unwrap();
        release_old_pin(&identity).unwrap();
        assert_eq!(unpinned_notice(&identity), None);
        assert_eq!(read_selected(&pin), "qwen3-4b");
    }

    #[test]
    fn a_marker_that_cannot_be_written_is_not_left_behind() {
        struct Full;
        impl Write for Full {
            fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
                Err(std::io::Error::other("disk full"))
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let (_dir, identity) = identity();
        let marker = beside(&identity, UNPINNED_FILE);
        let pin = beside(&identity, MODEL_FILE);
        fs::write(&marker, "").unwrap();
        fs::write(&pin, "qwen3-14b").unwrap();
        assert!(move_pin(Full, &marker, &pin, "qwen3-14b").is_err());
        assert!(!marker.exists(), "the next start must try again");
        assert_eq!(read_selected(&pin), "qwen3-14b");
    }

    #[test]
    fn a_clock_set_back_a_little_keeps_the_loan() {
        let (_dir, identity) = identity();
        lend(&identity, "qwen3-4b", 1000).unwrap();
        assert!(read_loan(&identity, 940).is_some());
        assert_eq!(read_loan(&identity, 939), None);
    }

    #[test]
    fn a_new_install_has_nothing_to_release() {
        let (_dir, identity) = identity();
        assert_eq!(release_old_pin(&identity).unwrap(), None);
        assert_eq!(unpinned_notice(&identity), None);
        let pin = beside(&identity, MODEL_FILE);
        fs::write(&pin, "qwen3-4b").unwrap();
        release_old_pin(&identity).unwrap();
        assert_eq!(read_selected(&pin), "qwen3-4b");
    }
}
