//! The app's side of updates: when to ask GitHub, and what the Settings page says. The
//! download, the signature and the installer are `iamule-update`'s.

use std::path::Path;

use iamule_control::write_atomic;
use iamule_update::{Error, Step, Version};

use crate::i18n::{fill, tr};

/// The "Check for updates" switch, on unless the file says `off`.
pub const UPDATES_FILE: &str = "iamule-app-updates.txt";
/// When GitHub was last asked and the latest release it gave: `<unix seconds> [<version>]`.
pub const CHECKED_FILE: &str = "iamule-app-update-check.txt";

/// GitHub is asked at most once a day...
pub const DAY: u64 = 24 * 60 * 60;
/// ...or sooner when a node about announces a newer version, but not within six hours of
/// the last time (a peer's word only moves the check up; nothing is taken from it).
pub const HINT_GAP: u64 = 6 * 60 * 60;

/// The last answer of GitHub.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Checked {
    /// Unix seconds.
    pub at: u64,
    /// The latest release then, if the answer had one.
    pub latest: Option<Version>,
}

pub fn read_checked(file: &Path) -> Option<Checked> {
    let text = std::fs::read_to_string(file).ok()?;
    let mut words = text.split_whitespace();
    let at = words.next()?.parse().ok()?;
    let latest = words.next().and_then(Version::parse);
    Some(Checked { at, latest })
}

pub fn write_checked(file: &Path, checked: Checked) -> anyhow::Result<()> {
    let latest = checked.latest.map(|v| format!(" {v}")).unwrap_or_default();
    write_atomic(file, &format!("{}{latest}", checked.at))
}

/// Whether to ask GitHub now. Never with the switch off; otherwise when it was never
/// asked, a day after the last time (or if the clock went back), or six hours after it when
/// `hint` (a version a node about announces, not yet asked about) is newer than this
/// build and than what GitHub said last.
pub fn due(enabled: bool, checked: Option<Checked>, now: u64, hint: Option<Version>) -> bool {
    if !enabled {
        return false;
    }
    let Some(checked) = checked else {
        return true;
    };
    if now < checked.at {
        return true;
    }
    let since = now - checked.at;
    let hinted =
        hint.is_some_and(|h| h > Version::current() && checked.latest.is_none_or(|l| h > l));
    since >= DAY || (hinted && since >= HINT_GAP)
}

/// The release to offer: the latest GitHub gave, if newer than this build.
pub fn offered(checked: Option<Checked>) -> Option<Version> {
    checked?.latest.filter(|v| *v > Version::current())
}

/// The line under the switch when nothing is being done: what GitHub said last, if it
/// ever answered.
pub fn status_text(enabled: bool, checked: Option<Checked>) -> String {
    let answered = checked.is_some_and(|c| c.latest.is_some());
    match offered(checked) {
        _ if !enabled || !answered => String::new(),
        Some(latest) => fill(&tr("IAMule {} is available."), &[&latest]),
        None => fill(&tr("IAMule {} is up to date."), &[&Version::current()]),
    }
}

/// The line while an update is prepared.
pub fn step_text(version: Version, step: Step) -> String {
    match step {
        Step::Downloading(done, Some(total)) if total > 0 => fill(
            &tr("Downloading IAMule {}: {} %"),
            &[&version, &(done * 100 / total)],
        ),
        Step::Downloading(done, _) => fill(
            &tr("Downloading IAMule {}: {} MB"),
            &[&version, &(done / 1_000_000)],
        ),
        Step::Verifying => tr("Checking the signature of the update…"),
        Step::Extracting => tr("Extracting the update…"),
    }
}

/// Why an update was not installed, in the person's language.
pub fn failure_text(error: &Error) -> String {
    let why = match error {
        Error::Unsupported => tr("there is no update for this system"),
        Error::Elevated => tr("IAMule is running as administrator; open it normally to update it"),
        Error::Download(_) => tr("the download failed"),
        Error::BadSignature => tr("the signature of the release is not valid"),
        Error::NotListed(_) => {
            tr("the signed list of hashes does not include this system's archive")
        }
        Error::Altered(_) => tr("the downloaded archive is not the signed one"),
        Error::Archive(_) => tr("the archive could not be extracted"),
        Error::Install(_) => tr("the installer could not be started"),
    };
    fill(&tr("Not updated: {}"), &[&why])
}

/// How the last installer run ended, said once after it reopens the app.
pub fn result_text(result: &Result<Version, String>) -> String {
    match result {
        Ok(version) => fill(&tr("IAMule was updated to {}."), &[version]),
        Err(why) => fill(
            &tr("The update failed and IAMule {} was kept: {}"),
            &[&Version::current(), why],
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(text: &str) -> Version {
        Version::parse(text).unwrap()
    }

    fn checked(at: u64, latest: Option<&str>) -> Option<Checked> {
        Some(Checked {
            at,
            latest: latest.map(v),
        })
    }

    #[test]
    fn with_the_switch_off_nothing_is_ever_asked() {
        assert!(!due(false, None, 1_000_000, Some(v("99.0.0"))));
        assert!(!due(false, checked(0, None), 10 * DAY, Some(v("99.0.0"))));
    }

    #[test]
    fn github_is_asked_at_start_then_once_a_day() {
        let now = 10 * DAY;
        assert!(due(true, None, now, None));
        assert!(!due(true, checked(now - DAY + 1, None), now, None));
        assert!(due(true, checked(now - DAY, None), now, None));
        // A clock set back does not stop the checks for ever.
        assert!(due(true, checked(now + 5, None), now, None));
    }

    #[test]
    fn a_newer_version_seen_on_the_network_asks_sooner_but_not_at_once() {
        let now = 10 * DAY;
        let current = Version::current().to_string();
        let newer = Some(v("99.0.0"));
        assert!(due(
            true,
            checked(now - HINT_GAP, Some(&current)),
            now,
            newer
        ));
        assert!(!due(true, checked(now - HINT_GAP + 1, None), now, newer));
        // Not newer than this build or than what GitHub said: no hurry.
        let this = Some(Version::current());
        assert!(!due(true, checked(now - HINT_GAP, None), now, this));
        assert!(!due(
            true,
            checked(now - HINT_GAP, Some("99.0.0")),
            now,
            newer
        ));
    }

    #[test]
    fn only_a_newer_release_is_offered() {
        assert_eq!(offered(None), None);
        assert_eq!(offered(checked(1, None)), None);
        assert_eq!(offered(checked(1, Some("0.0.1"))), None);
        let current = Version::current().to_string();
        assert_eq!(offered(checked(1, Some(&current))), None);
        assert_eq!(offered(checked(1, Some("99.0.0"))), Some(v("99.0.0")));
    }

    #[test]
    fn the_line_says_up_to_date_only_after_github_answered() {
        let current = Version::current().to_string();
        assert_eq!(status_text(true, None), "");
        // Asked, but no answer: nothing is claimed.
        assert_eq!(status_text(true, checked(5, None)), "");
        assert!(status_text(true, checked(5, Some(&current))).contains("al día"));
        assert!(status_text(true, checked(5, Some("99.0.0"))).contains("99.0.0"));
        assert_eq!(status_text(false, checked(5, Some("99.0.0"))), "");
    }

    #[test]
    fn the_last_check_is_saved_and_read_back() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join(CHECKED_FILE);
        assert_eq!(read_checked(&file), None);
        let with = Checked {
            at: 1_766_000_000,
            latest: Some(v("0.13.0")),
        };
        write_checked(&file, with).unwrap();
        assert_eq!(read_checked(&file), Some(with));
        let without = Checked {
            at: 5,
            latest: None,
        };
        write_checked(&file, without).unwrap();
        assert_eq!(read_checked(&file), Some(without));
        std::fs::write(&file, "not a time").unwrap();
        assert_eq!(read_checked(&file), None);
    }

    #[test]
    fn every_failure_says_why_in_the_persons_language() {
        // Unit tests run in Spanish.
        let texts = [
            failure_text(&Error::BadSignature),
            failure_text(&Error::Altered("a.zip".into())),
            failure_text(&Error::NotListed("a.zip".into())),
        ];
        for text in &texts {
            assert!(text.starts_with("No se ha actualizado: "), "{text}");
        }
        assert!(texts[0].contains("firma"), "{}", texts[0]);
    }
}
