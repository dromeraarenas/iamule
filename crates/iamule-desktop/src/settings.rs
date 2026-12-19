//! What the Settings page saves and decides: theme, tray, models folder. Tested
//! without a window.

use std::fmt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use anyhow::{Result, bail};
use iamule_control::{ControlError, MODELS_DIR_VAR, MODELS_POINTER_FILE, Supervisor, write_atomic};

use crate::control::Switch;

/// The themes the window knows, in the order of the selector.
pub const THEMES: [&str; 3] = ["dark", "light", "system"];

/// Saves the theme; anything outside [`THEMES`] is an error.
pub fn write_theme(file: &Path, theme: &str) -> Result<()> {
    if !THEMES.contains(&theme) {
        bail!("unknown theme: {theme}");
    }
    write_atomic(file, theme)
}

#[derive(Debug, PartialEq, Eq)]
pub enum FolderError {
    NotAbsolute,
    NotAFolder,
    Locked,
    Write(String),
}

impl fmt::Display for FolderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotAbsolute => f.write_str("the models folder must be an absolute path"),
            Self::NotAFolder => f.write_str("that path is a file, not a folder"),
            Self::Locked => write!(f, "{MODELS_DIR_VAR} fixes the models folder"),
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

/// Creates the folder if missing and points `models-dir.txt` (in `config_dir`) at it.
pub fn save_models_folder(
    config_dir: &Path,
    text: &str,
    locked: bool,
) -> Result<PathBuf, FolderError> {
    if locked {
        return Err(FolderError::Locked);
    }
    let folder = clean_folder(text)?;
    let write = |error: &dyn fmt::Display| FolderError::Write(error.to_string());
    std::fs::create_dir_all(&folder).map_err(|e| write(&e))?;
    write_atomic(
        &config_dir.join(MODELS_POINTER_FILE),
        &folder.display().to_string(),
    )
    .map_err(|e| write(&format!("{e:#}")))?;
    Ok(folder)
}

/// The folder the node would use now: what `iamule models --dir` prints. `None` if
/// it cannot be asked.
pub fn models_folder(node_exe: &Path) -> Option<String> {
    let mut command = Command::new(node_exe);
    command
        .args(["models", "--dir"])
        .stdin(Stdio::null())
        .stderr(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    let out = command.output().ok().filter(|o| o.status.success())?;
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .rev()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .map(str::to_string)
}

/// The notice for a folder that could not be changed, in Spanish.
pub fn folder_notice(error: &FolderError) -> String {
    match error {
        FolderError::NotAbsolute => {
            "Escribe la ruta completa de la carpeta (por ejemplo D:\\modelos).".into()
        }
        FolderError::NotAFolder => "Esa ruta es un fichero, no una carpeta.".into(),
        FolderError::Locked => format!("La carpeta la fija la variable {MODELS_DIR_VAR}."),
        FolderError::Write(e) => format!("No se pudo guardar la carpeta: {e}"),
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

/// What to tell the person after a setting that restarts the children: nothing if it
/// went well, the "saved, applies on the next start" text if Internet needs its
/// confirmation, the supervisor's explanation otherwise.
pub fn restart_notice(result: &std::result::Result<Switch, ControlError>) -> String {
    match result {
        Ok(_) => String::new(),
        Err(ControlError::NeedsConfirmation) => {
            "Guardado. Se aplicará cuando reinicies el nodo: conectar a internet necesita tu confirmación en esta sesión.".into()
        }
        Err(error) => crate::control::explain(error),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::control::read_theme;
    use std::fs;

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
        let got = save_models_folder(&cfg, &path.display().to_string(), true);
        assert_eq!(got, Err(FolderError::Locked));
        assert!(!cfg.join(MODELS_POINTER_FILE).exists());
    }

    #[test]
    fn saving_creates_the_folder_and_writes_the_pointer() {
        let dir = tempfile::tempdir().unwrap();
        let new = dir.path().join("a").join("b");
        let cfg = dir.path().join("cfg");
        let got = save_models_folder(&cfg, &new.display().to_string(), false);
        assert_eq!(got, Ok(new.clone()));
        assert!(new.is_dir());
        let pointer = fs::read_to_string(cfg.join(MODELS_POINTER_FILE)).unwrap();
        assert_eq!(pointer.trim(), new.display().to_string());
        let left: Vec<_> = fs::read_dir(&cfg).unwrap().flatten().collect();
        assert_eq!(left.len(), 1, "no temporary file left: {left:?}");
    }

    #[test]
    fn a_missing_node_gives_no_folder() {
        assert_eq!(models_folder(Path::new("nope.exe")), None);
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
}
