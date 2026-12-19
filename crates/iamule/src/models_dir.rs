//! Which folder the models live in, and why.
//!
//! Precedence: the `IAMULE_MODELS_DIR` variable, then the `models-dir.txt` pointer file
//! in the config directory, then an older `models` folder that already holds IAMule
//! models (next to the executable or in the working directory), then the platform's
//! fixed folder. The choice is pure ([`resolve`]); [`current`] feeds it the real
//! environment once.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use anyhow::Result;

use crate::models;

pub const DIR_VAR: &str = iamule_control::MODELS_DIR_VAR;
pub const POINTER_FILE: &str = iamule_control::MODELS_POINTER_FILE;

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DirSource {
    Env,
    Config,
    Legacy,
    Default,
}

impl DirSource {
    /// How the choice is shown to the user.
    pub fn describe(self) -> &'static str {
        match self {
            DirSource::Env => DIR_VAR,
            DirSource::Config => POINTER_FILE,
            DirSource::Legacy => "existing models folder",
            DirSource::Default => "default",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ModelsDir {
    pub path: PathBuf,
    pub source: DirSource,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Os {
    Windows,
    Macos,
    Unix,
}

impl Os {
    pub const fn current() -> Self {
        if cfg!(windows) {
            Os::Windows
        } else if cfg!(target_os = "macos") {
            Os::Macos
        } else {
            Os::Unix
        }
    }
}

/// What the choice is made from; tests build it by hand.
pub struct Probe<'a> {
    pub os: Os,
    /// Environment lookup; empty values count as unset.
    pub var: &'a dyn Fn(&str) -> Option<PathBuf>,
    /// Contents of `models-dir.txt`, if it exists.
    pub pointer: Option<&'a str>,
    /// Older folders, in order: next to the executable, then the working directory.
    pub legacy: &'a [PathBuf],
}

pub fn resolve(probe: &Probe) -> ModelsDir {
    let found = |path: PathBuf, source| ModelsDir { path, source };
    if let Some(path) = (probe.var)(DIR_VAR) {
        if path.is_absolute() {
            return found(path, DirSource::Env);
        }
        tracing::warn!("{DIR_VAR} must be an absolute path; ignored");
    }
    if let Some(text) = probe.pointer {
        let path = PathBuf::from(text.trim_matches(|c: char| c == '\u{feff}' || c.is_whitespace()));
        if path.is_absolute() {
            return found(path, DirSource::Config);
        }
        tracing::warn!("{POINTER_FILE} must hold an absolute path; ignored");
    }
    if let Some(old) = probe.legacy.iter().find(|dir| looks_like_ours(dir)) {
        return found(old.clone(), DirSource::Legacy);
    }
    match fixed_dir(probe.os, probe.var) {
        Some(path) => found(path, DirSource::Default),
        None => found(
            probe
                .legacy
                .first()
                .cloned()
                .unwrap_or_else(|| PathBuf::from("models")),
            DirSource::Legacy,
        ),
    }
}

/// The platform's fixed folder; `None` when the user's directories are unknown.
pub fn fixed_dir(os: Os, var: &dyn Fn(&str) -> Option<PathBuf>) -> Option<PathBuf> {
    match os {
        Os::Windows => var("LOCALAPPDATA")
            .or_else(|| var("USERPROFILE").map(|home| home.join("AppData").join("Local")))
            .map(|base| base.join("IAMule").join("models")),
        Os::Macos => var("HOME").map(|home| {
            home.join("Library")
                .join("Application Support")
                .join("IAMule")
                .join("models")
        }),
        Os::Unix => var("XDG_DATA_HOME")
            .filter(|dir| dir.is_absolute())
            .or_else(|| var("HOME").map(|home| home.join(".local").join("share")))
            .map(|base| base.join("iamule").join("models")),
    }
}

#[cfg(not(test))]
fn env_var(name: &str) -> Option<PathBuf> {
    std::env::var_os(name)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

/// The folder of `identity.key` and `models-dir.txt`.
pub fn config_dir() -> Result<PathBuf> {
    iamule_control::config_dir()
}

/// Whether `dir` already holds IAMule models: a catalogue file or a `*/pieces` folder.
pub fn looks_like_ours(dir: &Path) -> bool {
    let named = models::catalogue_file_names()
        .iter()
        .any(|name| dir.join(name).is_file());
    named
        || std::fs::read_dir(dir).is_ok_and(|entries| {
            entries
                .flatten()
                .any(|entry| entry.path().join("pieces").is_dir())
        })
}

/// `<exe dir>/models` and `<cwd>/models`, whether or not they exist.
#[cfg(not(test))]
fn legacy_candidates() -> Vec<PathBuf> {
    let beside_exe = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(|dir| dir.join("models")));
    let here = std::env::current_dir().ok().map(|dir| dir.join("models"));
    beside_exe.into_iter().chain(here).collect()
}

/// Where an exact copy of a model may already be kept: the folder in use, the platform's
/// fixed folder and the older `models` folders.
#[cfg(not(test))]
pub fn search_dirs() -> Vec<PathBuf> {
    let mut dirs = vec![current().path.clone()];
    dirs.extend(fixed_dir(Os::current(), &env_var));
    dirs.extend(legacy_candidates());
    dirs
}

/// The process-wide choice, made once from the real environment.
pub fn current() -> &'static ModelsDir {
    static CHOICE: OnceLock<ModelsDir> = OnceLock::new();
    CHOICE.get_or_init(choose)
}

/// Tests keep the relative folder: they must never touch the user's real one.
#[cfg(test)]
fn choose() -> ModelsDir {
    ModelsDir {
        path: PathBuf::from("models"),
        source: DirSource::Default,
    }
}

#[cfg(not(test))]
fn choose() -> ModelsDir {
    let pointer = config_dir()
        .ok()
        .and_then(|dir| std::fs::read_to_string(dir.join(POINTER_FILE)).ok());
    resolve(&Probe {
        os: Os::current(),
        var: &env_var,
        pointer: pointer.as_deref(),
        legacy: &legacy_candidates(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vars(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<PathBuf> {
        let pairs: Vec<(String, String)> = pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        move |name| {
            pairs
                .iter()
                .find(|(k, v)| k == name && !v.is_empty())
                .map(|(_, v)| PathBuf::from(v))
        }
    }

    fn abs(name: &str) -> PathBuf {
        std::env::temp_dir().join(name)
    }

    fn pick(os: Os, env: &[(&str, &str)], pointer: Option<&str>, legacy: &[PathBuf]) -> ModelsDir {
        resolve(&Probe {
            os,
            var: &vars(env),
            pointer,
            legacy,
        })
    }

    fn with_gguf() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("Qwen3-4B-Q4_K_M.gguf"), b"x").unwrap();
        dir
    }

    #[test]
    fn the_variable_wins_over_everything() {
        let legacy = with_gguf();
        let x = abs("x");
        let y = abs("y");
        let got = pick(
            Os::Unix,
            &[(DIR_VAR, x.to_str().unwrap())],
            Some(y.to_str().unwrap()),
            &[legacy.path().to_path_buf()],
        );
        assert_eq!(
            got,
            ModelsDir {
                path: x,
                source: DirSource::Env
            }
        );
    }

    #[test]
    fn the_pointer_file_wins_over_legacy_and_default() {
        let legacy = with_gguf();
        let target = abs("pointed");
        let text = format!("\u{feff}  {}\r\n", target.display());
        let got = pick(
            Os::Unix,
            &[("HOME", "/h")],
            Some(&text),
            &[legacy.path().to_path_buf()],
        );
        assert_eq!(
            got,
            ModelsDir {
                path: target,
                source: DirSource::Config
            }
        );
    }

    #[test]
    fn a_relative_or_empty_pointer_is_ignored() {
        for text in ["models", "", "  \n"] {
            let got = pick(Os::Unix, &[("HOME", "/h")], Some(text), &[]);
            assert_eq!(got.source, DirSource::Default, "pointer {text:?}");
        }
    }

    #[test]
    fn a_relative_variable_is_ignored() {
        let got = pick(Os::Unix, &[(DIR_VAR, "models"), ("HOME", "/h")], None, &[]);
        assert_eq!(got.source, DirSource::Default);
    }

    #[test]
    fn a_legacy_folder_counts_only_with_iamule_models_in_it() {
        let env = [("HOME", "/h")];
        let empty = tempfile::tempdir().unwrap();
        let foreign = tempfile::tempdir().unwrap();
        std::fs::write(foreign.path().join("notes.txt"), b"x").unwrap();
        let got = pick(
            Os::Unix,
            &env,
            None,
            &[empty.path().to_path_buf(), foreign.path().to_path_buf()],
        );
        assert_eq!(got.source, DirSource::Default);

        let gguf = with_gguf();
        let got = pick(Os::Unix, &env, None, &[gguf.path().to_path_buf()]);
        assert_eq!(got.source, DirSource::Legacy);

        let pieces = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(pieces.path().join("Qwen3-4B-Q4_K_M").join("pieces")).unwrap();
        let got = pick(Os::Unix, &env, None, &[pieces.path().to_path_buf()]);
        assert_eq!(got.source, DirSource::Legacy);
    }

    #[test]
    fn the_folder_next_to_the_executable_goes_before_the_working_directory() {
        let (a, b) = (with_gguf(), with_gguf());
        let got = pick(
            Os::Unix,
            &[("HOME", "/h")],
            None,
            &[a.path().to_path_buf(), b.path().to_path_buf()],
        );
        assert_eq!(got.path, a.path());
    }

    #[test]
    fn windows_uses_localappdata() {
        let local = r"C:\Users\José Pérez\AppData\Local";
        let got = pick(Os::Windows, &[("LOCALAPPDATA", local)], None, &[]);
        assert_eq!(got.path, PathBuf::from(local).join("IAMule").join("models"));
        assert_eq!(got.source, DirSource::Default);
    }

    #[test]
    fn windows_falls_back_to_the_profile() {
        let got = pick(Os::Windows, &[("USERPROFILE", r"C:\Users\u")], None, &[]);
        let want = PathBuf::from(r"C:\Users\u")
            .join("AppData")
            .join("Local")
            .join("IAMule")
            .join("models");
        assert_eq!(got.path, want);
    }

    #[test]
    fn linux_follows_xdg_data_home_only_when_absolute() {
        let data = abs("d");
        let got = pick(
            Os::Unix,
            &[("XDG_DATA_HOME", data.to_str().unwrap())],
            None,
            &[],
        );
        assert_eq!(got.path, data.join("iamule").join("models"));
        let got = pick(
            Os::Unix,
            &[("XDG_DATA_HOME", "rel"), ("HOME", "/home/a b")],
            None,
            &[],
        );
        let want = PathBuf::from("/home/a b")
            .join(".local")
            .join("share")
            .join("iamule")
            .join("models");
        assert_eq!(got.path, want);
    }

    #[test]
    fn macos_uses_application_support() {
        let got = pick(Os::Macos, &[("HOME", "/Users/u")], None, &[]);
        let want = PathBuf::from("/Users/u")
            .join("Library")
            .join("Application Support")
            .join("IAMule")
            .join("models");
        assert_eq!(got.path, want);
    }

    #[test]
    fn with_no_user_directories_it_keeps_the_old_relative_folder() {
        let got = pick(Os::Unix, &[], None, &[]);
        assert_eq!(
            got,
            ModelsDir {
                path: PathBuf::from("models"),
                source: DirSource::Legacy
            }
        );
    }
}
