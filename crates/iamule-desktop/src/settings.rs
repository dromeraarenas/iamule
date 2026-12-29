//! What the Settings page saves and decides: theme, tray, models folder, memory
//! shares. Tested without a window.

use std::collections::HashSet;
use std::fmt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use anyhow::{Result, bail};
use iamule_control::{
    ControlError, GPU_LIMITS, GPU_SHARE_VAR, MEMORY_SHARE_FILE, MODELS_DIR_VAR,
    MODELS_POINTER_FILE, MemoryShares, RAM_LIMITS, RAM_SHARE_VAR, ShareFile, ShareLimits,
    Supervisor, write_atomic, write_switch,
};

use crate::control::{Switch, read_on};
use crate::i18n::{self, fill, tr};

/// Whether the person was already told who reads the files they attach.
pub const ATTACH_TOLD_FILE: &str = "iamule-ui-attach-told.txt";

/// `true` the first time only: the person is to be told who reads attached files.
pub fn first_attach(file: &Path) -> bool {
    if read_on(file) {
        return false;
    }
    // Not saved: told again next time, which does no harm.
    let _ = write_switch(file, true);
    true
}

/// The model to ask about: the `upgrade` the node reports, unless it may not download,
/// it was just `accepted` (the node takes a moment to hear it) or the person said
/// "not now" to it since the app started (`declined`).
pub fn upgrade_question<'a>(
    upgrade: Option<&'a str>,
    accepted: &str,
    declined: &HashSet<String>,
    downloads: bool,
) -> Option<&'a str> {
    upgrade.filter(|&id| downloads && id != accepted && !declined.contains(id))
}

/// What the first screen's download box says for the mode chosen. It starts ticked for
/// the Internet; on the local network nothing is downloaded unless the person set it
/// themself (`touched`), so `None` there leaves it unsaid.
pub fn welcome_download(internet: bool, ticked: bool, touched: bool) -> Option<bool> {
    (internet || touched).then_some(ticked)
}

/// The themes the window knows, in the order of the selector.
pub const THEMES: [&str; 3] = ["dark", "light", "system"];

/// Saves the theme; anything outside [`THEMES`] is an error.
pub fn write_theme(file: &Path, theme: &str) -> Result<()> {
    if !THEMES.contains(&theme) {
        bail!("unknown theme: {theme}");
    }
    write_atomic(file, theme)
}

/// Where the app language comes from: the system, or a catalogue code.
pub const SYSTEM_LANGUAGE: &str = "system";

/// The saved language: `system` unless the file names a language we have.
pub fn read_language(file: &Path) -> String {
    let saved = std::fs::read_to_string(file)
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase();
    if i18n::has_language(&saved) {
        saved
    } else {
        SYSTEM_LANGUAGE.into()
    }
}

/// What the language selector offers, as `(code, name)`: the system choice, then each
/// language by its own name.
pub fn language_options() -> Vec<(String, String)> {
    std::iter::once((SYSTEM_LANGUAGE.to_string(), tr("System")))
        .chain(
            i18n::languages()
                .into_iter()
                .map(|(code, name)| (code.to_string(), name)),
        )
        .collect()
}

/// Saves the language; anything but `system` or a catalogue code is an error.
pub fn write_language(file: &Path, language: &str) -> Result<()> {
    if language != SYSTEM_LANGUAGE && !i18n::has_language(language) {
        bail!("unknown language: {language}");
    }
    write_atomic(file, language)
}

/// What the person typed as their SearXNG instance: `None` for blank; an address
/// starting with http:// or https://, without trailing slashes; else an error.
pub fn clean_searxng(text: &str) -> Result<Option<String>, &'static str> {
    let url = text.trim().trim_end_matches('/');
    if url.is_empty() {
        return Ok(None);
    }
    let host = url
        .strip_prefix("https://")
        .or_else(|| url.strip_prefix("http://"));
    match host {
        Some(host) if !host.is_empty() => Ok(Some(url.to_string())),
        _ => Err("the address must start with http:// or https://"),
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum FolderError {
    NotAbsolute,
    NotAFolder,
    Locked,
    /// The node has not said yet which folders it uses: editing the list now would
    /// drop them.
    NotKnownYet,
    Write(String),
}

impl fmt::Display for FolderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotAbsolute => f.write_str("the models folder must be an absolute path"),
            Self::NotAFolder => f.write_str("that path is a file, not a folder"),
            Self::Locked => write!(f, "{MODELS_DIR_VAR} fixes the models folder"),
            Self::NotKnownYet => f.write_str("the models folders are not known yet"),
            Self::Write(error) => write!(f, "could not write: {error}"),
        }
    }
}

/// What the person typed, as a folder: blanks and one pair of quotes around it dropped.
pub fn clean_folder(text: &str) -> Result<PathBuf, FolderError> {
    let text = text.trim();
    let text = text
        .strip_prefix('"')
        .and_then(|t| t.strip_suffix('"'))
        .unwrap_or(text)
        .trim();
    let path = PathBuf::from(text);
    if text.is_empty() || !path.is_absolute() {
        return Err(FolderError::NotAbsolute);
    }
    if path.is_file() {
        return Err(FolderError::NotAFolder);
    }
    Ok(path)
}

/// Whether the variable fixes the folder, so the pointer would not count.
pub fn folder_locked(var: &dyn Fn(&str) -> Option<PathBuf>) -> bool {
    var(MODELS_DIR_VAR).is_some()
}

/// The folders with the one the person typed added at the end (a repeat is not added twice).
pub fn with_folder_added(folders: &[PathBuf], text: &str) -> Result<Vec<PathBuf>, FolderError> {
    let folder = clean_folder(text)?;
    if folders.is_empty() {
        return Err(FolderError::NotKnownYet);
    }
    let mut out = folders.to_vec();
    if !out.contains(&folder) {
        out.push(folder);
    }
    Ok(out)
}

/// The folders without the one at `index`; the last folder is never removed.
pub fn with_folder_removed(folders: &[PathBuf], index: usize) -> Vec<PathBuf> {
    let mut out = folders.to_vec();
    if out.len() > 1 && index < out.len() {
        out.remove(index);
    }
    out
}

/// The folders with the one at `index` a place earlier: the first one is where new
/// downloads go, so this is also how another folder becomes the first.
pub fn with_folder_raised(folders: &[PathBuf], index: usize) -> Vec<PathBuf> {
    let mut out = folders.to_vec();
    if index > 0 && index < out.len() {
        out.swap(index - 1, index);
    }
    out
}

/// What to tell when `folder` leaves the list while it holds models (a GGUF or a
/// `<model>/pieces` folder): they stay on disk but the node stops seeing them.
pub fn left_behind_notice(folder: &Path) -> Option<String> {
    let entries = std::fs::read_dir(folder).ok()?;
    let holds_models = entries.flatten().any(|entry| {
        let path = entry.path();
        path.join("pieces").is_dir() || path.extension().is_some_and(|e| e == "gguf")
    });
    holds_models.then(|| {
        fill(
            &tr("The models in {} no longer show up; they are not deleted."),
            &[&folder.display()],
        )
    })
}

/// Creates the folders if missing and writes them, one per line, to `models-dir.txt`
/// (in `config_dir`).
pub fn save_models_folders(
    config_dir: &Path,
    folders: &[PathBuf],
    locked: bool,
) -> Result<(), FolderError> {
    if locked {
        return Err(FolderError::Locked);
    }
    if folders.is_empty() {
        return Err(FolderError::NotKnownYet);
    }
    let write = |error: &dyn fmt::Display| FolderError::Write(error.to_string());
    for folder in folders {
        std::fs::create_dir_all(folder).map_err(|e| write(&e))?;
    }
    let lines: Vec<_> = folders.iter().map(|f| f.display().to_string()).collect();
    write_atomic(&config_dir.join(MODELS_POINTER_FILE), &lines.join("\n"))
        .map_err(|e| write(&format!("{e:#}")))
}

/// The folders the node would use now, in order: what `iamule models --dir` prints, one
/// per line after anything the node logged. `None` if it cannot be asked.
pub fn models_folders(node_exe: &Path) -> Option<Vec<PathBuf>> {
    let mut command = Command::new(node_exe);
    command
        .args(["models", "--dir"])
        .stdin(Stdio::null())
        .stderr(Stdio::null());
    iamule_control::without_window(&mut command);
    let out = command.output().ok().filter(|o| o.status.success())?;
    let text = String::from_utf8_lossy(&out.stdout);
    let mut folders: Vec<PathBuf> = (text.lines().rev().map(str::trim))
        .filter(|line| !line.is_empty())
        .map(PathBuf::from)
        .take_while(|path| path.is_absolute())
        .collect();
    folders.reverse();
    Some(folders).filter(|folders| !folders.is_empty())
}

/// The notice for a folder that could not be changed.
pub fn folder_notice(error: &FolderError) -> String {
    match error {
        FolderError::NotAbsolute => {
            tr("Type the full path of the folder (for example D:\\models).")
        }
        FolderError::NotAFolder => tr("That path is a file, not a folder."),
        FolderError::NotKnownYet => {
            tr("The models folders are not known yet. Try again in a moment.")
        }
        FolderError::Locked => fill(
            &tr("The folder is fixed by the {} variable."),
            &[&MODELS_DIR_VAR],
        ),
        FolderError::Write(e) => fill(&tr("The folder could not be saved: {}"), &[e]),
    }
}

/// The memory shares saved in `config_dir`: the defaults for what the file lacks or
/// cannot say, and when there is no file.
pub fn read_memory_shares(config_dir: &Path) -> MemoryShares {
    std::fs::read_to_string(config_dir.join(MEMORY_SHARE_FILE))
        .map(|text| ShareFile::parse(&text).shares())
        .unwrap_or_default()
}

/// Saves the shares the sliders give, brought into their ranges, and returns them.
pub fn save_memory_shares(config_dir: &Path, ram: i32, gpu: i32) -> Result<MemoryShares> {
    let shares = MemoryShares {
        ram: RAM_LIMITS.clamp(ram.into()),
        gpu: GPU_LIMITS.clamp(gpu.into()),
    };
    write_atomic(&config_dir.join(MEMORY_SHARE_FILE), &shares.render())?;
    Ok(shares)
}

/// The notices for the RAM and GPU shares that a variable of the app's environment (read
/// by `var`) fixes: the node inherits it and, like the node (`memory::choose_shares`), uses
/// it over the saved setting when it is a percent in range. Empty for a share it does not fix.
pub fn shares_fixed(var: &dyn Fn(&str) -> Option<String>) -> [String; 2] {
    let notice = |name: &str, limits: &ShareLimits| {
        let fixed = var(name).is_some_and(|value| limits.parse(&value).is_ok());
        if fixed {
            fill(
                &tr("The {} variable fixes this share: the setting is saved but not used."),
                &[&name],
            )
        } else {
            String::new()
        }
    };
    [
        notice(RAM_SHARE_VAR, &RAM_LIMITS),
        notice(GPU_SHARE_VAR, &GPU_LIMITS),
    ]
}

/// What to tell the person after saving the shares: they apply now if the node
/// restarted, else when it starts again.
pub fn memory_notice(restarted: std::result::Result<bool, ControlError>) -> String {
    match restarted {
        Ok(false) => tr("Applies when the node restarts."),
        other => restart_notice(&other.map(|r| Switch::Changed { restarted: r })),
    }
}

/// The person moved "share my GPU and memory" to `on`. Never writes while `read_only`.
pub fn switch_share(
    supervisor: &mut Supervisor,
    on: bool,
    read_only: bool,
    model: Option<&str>,
) -> std::result::Result<Switch, ControlError> {
    if read_only || on == supervisor.share() {
        return Ok(Switch::Ignored);
    }
    supervisor
        .set_share(on, model)
        .map(|restarted| Switch::Changed { restarted })
}

/// The person moved "download model pieces" to `on`. Never writes while `read_only`.
pub fn switch_download(
    supervisor: &mut Supervisor,
    on: bool,
    read_only: bool,
    model: Option<&str>,
) -> std::result::Result<Switch, ControlError> {
    if read_only || on == supervisor.download() {
        return Ok(Switch::Ignored);
    }
    supervisor
        .set_download(on, model)
        .map(|restarted| Switch::Changed { restarted })
}

/// What to tell the person after a setting that restarts the children: nothing if it
/// went well, the "saved, applies on the next start" text if Internet needs its
/// confirmation, the supervisor's explanation otherwise.
pub fn restart_notice(result: &std::result::Result<Switch, ControlError>) -> String {
    match result {
        Ok(_) => String::new(),
        Err(ControlError::NeedsConfirmation) => tr(
            "Saved. It will apply when you restart the node: connecting to the internet needs your confirmation in this session.",
        ),
        Err(error) => crate::control::explain(error),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::control::read_theme;
    use std::fs;

    #[test]
    fn the_box_ticked_from_the_start_counts_on_the_internet_alone() {
        assert_eq!(welcome_download(true, true, false), Some(true));
        assert_eq!(welcome_download(true, false, true), Some(false));
        assert_eq!(welcome_download(false, true, false), None);
        assert_eq!(welcome_download(false, true, true), Some(true));
        assert_eq!(welcome_download(false, false, true), Some(false));
    }

    #[test]
    fn a_model_is_asked_about_until_answered() {
        let ask = |declined: &[&str], accepted, downloads| {
            let declined = declined.iter().map(|id| id.to_string()).collect();
            upgrade_question(Some("big"), accepted, &declined, downloads)
        };
        assert_eq!(ask(&[], "", true), Some("big"));
        assert_eq!(ask(&[], "", false), None, "no downloads");
        assert_eq!(ask(&[], "big", true), None, "already said yes");
        assert_eq!(ask(&["big"], "", true), None, "not now");
        assert_eq!(ask(&["other"], "", true), Some("big"));
        assert_eq!(upgrade_question(None, "", &HashSet::new(), true), None);
    }

    #[test]
    fn a_searxng_address_is_cleaned_or_refused() {
        assert_eq!(clean_searxng("  "), Ok(None));
        assert_eq!(
            clean_searxng(" https://searx.example.org// "),
            Ok(Some("https://searx.example.org".into()))
        );
        assert_eq!(
            clean_searxng("http://192.168.1.5:8080/"),
            Ok(Some("http://192.168.1.5:8080".into()))
        );
        for bad in ["searx.example.org", "ftp://x", "https://"] {
            assert!(clean_searxng(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn the_theme_is_saved_and_read_back() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("theme.txt");
        for theme in THEMES {
            write_theme(&file, theme).unwrap();
            assert_eq!(read_theme(&file), theme);
        }
    }

    #[test]
    fn an_unknown_theme_is_not_saved() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("theme.txt");
        assert!(write_theme(&file, "pink").is_err());
        assert!(!file.exists());
    }

    #[test]
    fn the_language_is_saved_and_read_back() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("language.txt");
        assert_eq!(read_language(&file), SYSTEM_LANGUAGE);
        for language in [SYSTEM_LANGUAGE, "en", "es"] {
            write_language(&file, language).unwrap();
            assert_eq!(read_language(&file), language);
        }
    }

    #[test]
    fn an_unknown_or_corrupt_language_is_not_saved_nor_trusted() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("language.txt");
        assert!(write_language(&file, "klingon").is_err());
        assert!(!file.exists());
        fs::write(&file, b"\xff\xfe\x00junk").unwrap();
        assert_eq!(read_language(&file), SYSTEM_LANGUAGE);
        fs::write(&file, "  ES \n").unwrap();
        assert_eq!(read_language(&file), "es");
    }

    #[test]
    fn a_relative_folder_is_refused() {
        for text in ["models", "", "  "] {
            assert_eq!(
                clean_folder(text),
                Err(FolderError::NotAbsolute),
                "{text:?}"
            );
        }
    }

    #[test]
    fn quotes_and_blanks_around_the_folder_are_dropped() {
        let dir = tempfile::tempdir().unwrap();
        let want = dir.path().join("my models");
        let typed = format!("  \"{}\"\r\n", want.display());
        assert_eq!(clean_folder(&typed), Ok(want));
    }

    #[test]
    fn a_file_is_not_a_folder() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("f.txt");
        fs::write(&file, "x").unwrap();
        assert_eq!(
            clean_folder(&file.display().to_string()),
            Err(FolderError::NotAFolder)
        );
    }

    #[test]
    fn the_variable_locks_the_folder() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().to_path_buf();
        let with = |value: Option<PathBuf>| {
            move |name: &str| (name == MODELS_DIR_VAR).then(|| value.clone()).flatten()
        };
        assert!(folder_locked(&with(Some(path.clone()))));
        assert!(folder_locked(&with(Some(PathBuf::from("rel")))));
        assert!(!folder_locked(&with(None)));
        let cfg = dir.path().join("cfg");
        let got = save_models_folders(&cfg, &[path], true);
        assert_eq!(got, Err(FolderError::Locked));
        assert!(!cfg.join(MODELS_POINTER_FILE).exists());
    }

    #[test]
    fn saving_creates_the_folders_and_writes_one_per_line() {
        let dir = tempfile::tempdir().unwrap();
        let first = dir.path().join("a").join("b");
        let second = dir.path().join("c");
        let cfg = dir.path().join("cfg");
        let folders = vec![first.clone(), second.clone()];
        assert_eq!(save_models_folders(&cfg, &folders, false), Ok(()));
        assert!(first.is_dir() && second.is_dir());
        let pointer = fs::read_to_string(cfg.join(MODELS_POINTER_FILE)).unwrap();
        let want = format!("{}\n{}", first.display(), second.display());
        assert_eq!(pointer, want);
        let left: Vec<_> = fs::read_dir(&cfg).unwrap().flatten().collect();
        assert_eq!(left.len(), 1, "no temporary file left: {left:?}");
    }

    #[test]
    fn an_empty_list_is_never_edited_or_saved() {
        let dir = tempfile::tempdir().unwrap();
        let new = dir.path().join("new").display().to_string();
        assert_eq!(with_folder_added(&[], &new), Err(FolderError::NotKnownYet));
        let cfg = dir.path().join("cfg");
        assert_eq!(
            save_models_folders(&cfg, &[], false),
            Err(FolderError::NotKnownYet)
        );
        assert!(!cfg.join(MODELS_POINTER_FILE).exists());
    }

    #[test]
    fn a_folder_with_models_is_noticed_when_it_leaves() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(left_behind_notice(dir.path()), None);
        fs::write(dir.path().join("notes.txt"), b"x").unwrap();
        assert_eq!(left_behind_notice(dir.path()), None);
        fs::create_dir_all(dir.path().join("Qwen3-4B-Q4_K_M").join("pieces")).unwrap();
        assert!(left_behind_notice(dir.path()).is_some());
        let other = tempfile::tempdir().unwrap();
        fs::write(other.path().join("m.gguf"), b"x").unwrap();
        assert!(left_behind_notice(other.path()).is_some());
    }

    #[test]
    fn folders_are_added_removed_and_raised() {
        let dir = tempfile::tempdir().unwrap();
        let (a, b) = (dir.path().join("a"), dir.path().join("b"));
        let list = with_folder_added(std::slice::from_ref(&a), &b.display().to_string()).unwrap();
        assert_eq!(list, [a.clone(), b.clone()]);
        // A repeat adds nothing; a relative folder is refused.
        assert_eq!(
            with_folder_added(&list, &a.display().to_string()).unwrap(),
            list
        );
        assert_eq!(
            with_folder_added(&list, "rel"),
            Err(FolderError::NotAbsolute)
        );
        assert_eq!(with_folder_raised(&list, 1), [b.clone(), a.clone()]);
        assert_eq!(with_folder_raised(&list, 0), list);
        assert_eq!(with_folder_removed(&list, 0), std::slice::from_ref(&b));
        // The last folder stays, and an index out of range changes nothing.
        assert_eq!(
            with_folder_removed(std::slice::from_ref(&b), 0),
            std::slice::from_ref(&b)
        );
        assert_eq!(with_folder_removed(&list, 5), list);
    }

    #[test]
    fn a_share_variable_the_node_would_use_is_noticed() {
        let env = |pairs: &'static [(&'static str, &'static str)]| {
            move |name: &str| {
                (pairs.iter())
                    .find(|(k, _)| *k == name)
                    .map(|(_, v)| v.to_string())
            }
        };
        assert_eq!(shares_fixed(&env(&[])), ["", ""]);
        let [ram, gpu] = shares_fixed(&env(&[("IAMULE_GPU_SHARE", " 80 % ")]));
        assert_eq!(ram, "");
        assert!(gpu.contains("IAMULE_GPU_SHARE"), "{gpu}");
        // A blank or out-of-range value is skipped by the node, so the setting counts.
        let skipped = env(&[("IAMULE_RAM_SHARE", "95"), ("IAMULE_GPU_SHARE", " ")]);
        assert_eq!(shares_fixed(&skipped), ["", ""]);
        let [ram, _] = shares_fixed(&env(&[("IAMULE_RAM_SHARE", "50")]));
        assert!(ram.contains("IAMULE_RAM_SHARE"), "{ram}");
    }

    #[test]
    fn the_memory_shares_are_saved_and_read_back() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = dir.path().join("cfg");
        assert_eq!(read_memory_shares(&cfg), MemoryShares::default());
        let saved = save_memory_shares(&cfg, 55, 80).unwrap();
        assert_eq!(saved, MemoryShares { ram: 55, gpu: 80 });
        assert_eq!(read_memory_shares(&cfg), saved);
        assert_eq!(
            fs::read_to_string(cfg.join(MEMORY_SHARE_FILE)).unwrap(),
            "ram=55\ngpu=80\n"
        );
        let left: Vec<_> = fs::read_dir(&cfg).unwrap().flatten().collect();
        assert_eq!(left.len(), 1, "no temporary file left: {left:?}");
    }

    #[test]
    fn memory_shares_out_of_range_are_brought_in() {
        let dir = tempfile::tempdir().unwrap();
        let saved = save_memory_shares(dir.path(), 5, 100).unwrap();
        assert_eq!(saved, MemoryShares { ram: 30, gpu: 95 });
        fs::write(dir.path().join(MEMORY_SHARE_FILE), "ram=junk\ngpu=99\n").unwrap();
        assert_eq!(read_memory_shares(dir.path()), MemoryShares::default());
    }

    #[test]
    fn the_memory_notice_says_when_the_shares_apply() {
        assert_eq!(memory_notice(Ok(true)), "");
        assert_eq!(memory_notice(Ok(false)), "Se aplica al reiniciar el nodo.");
        let err = memory_notice(Err(ControlError::Save("x".into())));
        assert!(err.contains("No se pudo guardar el ajuste"), "{err}");
    }

    #[test]
    fn a_missing_node_gives_no_folder() {
        assert_eq!(models_folders(Path::new("nope.exe")), None);
    }

    #[test]
    fn folder_errors_are_said_in_spanish() {
        assert!(folder_notice(&FolderError::NotAbsolute).contains("ruta completa"));
        assert!(folder_notice(&FolderError::Write("x".into())).contains('x'));
    }

    fn offline_supervisor(dir: &Path) -> Supervisor {
        Supervisor::new(
            dir.join("identity.key"),
            dir.join("no-such-iamule.exe"),
            "http://127.0.0.1:4666".into(),
            iamule_control::API_HTTP.into(),
            iamule_control::Owner::App,
            true,
        )
    }

    #[test]
    fn turning_sharing_off_saves_join_for_the_next_start() {
        let dir = tempfile::tempdir().unwrap();
        let mut s = offline_supervisor(dir.path());
        assert_eq!(
            switch_share(&mut s, false, false, None),
            Ok(Switch::Changed { restarted: false })
        );
        assert!(!s.share());
    }

    #[test]
    fn turning_downloads_off_is_saved_and_refused_read_only() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join(iamule_control::MODE_FILE), "internet").unwrap();
        let mut s = offline_supervisor(dir.path());
        assert!(s.download(), "downloading is on by default on Internet");
        assert_eq!(
            switch_download(&mut s, false, true, None),
            Ok(Switch::Ignored)
        );
        assert!(s.download());
        assert_eq!(
            switch_download(&mut s, false, false, None),
            Ok(Switch::Changed { restarted: false })
        );
        assert!(!s.download());
        assert_eq!(
            switch_download(&mut s, false, false, None),
            Ok(Switch::Ignored)
        );
    }

    #[test]
    fn sharing_is_refused_read_only() {
        let dir = tempfile::tempdir().unwrap();
        let mut s = offline_supervisor(dir.path());
        assert_eq!(switch_share(&mut s, false, true, None), Ok(Switch::Ignored));
        assert!(s.share());
        assert!(!dir.path().join("iamule-ui-share.txt").exists());
    }

    #[test]
    fn moving_sharing_to_where_it_is_does_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let mut s = offline_supervisor(dir.path());
        assert_eq!(switch_share(&mut s, true, false, None), Ok(Switch::Ignored));
    }

    #[test]
    fn a_deferred_restart_says_saved_and_why() {
        let notice = restart_notice(&Err(ControlError::NeedsConfirmation));
        assert!(notice.starts_with("Guardado."));
        assert!(notice.contains("confirmación"));
        assert_eq!(restart_notice(&Ok(Switch::Changed { restarted: true })), "");
        assert_eq!(restart_notice(&Ok(Switch::Ignored)), "");
        let save_err = restart_notice(&Err(ControlError::Save("x".into())));
        assert!(save_err.contains("No se pudo guardar el ajuste"));
    }

    #[test]
    fn the_first_attachment_is_told_only_once() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join(ATTACH_TOLD_FILE);
        assert!(first_attach(&file));
        assert!(!first_attach(&file));
    }
}
