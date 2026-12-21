//! Which folder the models live in, and why.
//!
//! Precedence: the `IAMULE_MODELS_DIR` variable, then the `models-dir.txt` pointer file
//! in the config directory, then an older `models` folder that already holds IAMule
//! models (next to the executable or in the working directory), then the platform's
//! fixed folder. The choice is pure ([`resolve`]); [`current`] feeds it the real
//! environment once.
//!
//! The variable (separated like `PATH`: `;` on Windows, `:` elsewhere, unless the whole
//! value is a folder that exists) and the pointer file (one per line) can name an
//! ordered list of folders. A file is looked for in order and the first folder that
//! has it wins ([`locate`]); new downloads go to the first one.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use anyhow::Result;

use crate::models::{self, ModelFile};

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
#[serde(from = "ModelsDirWire")]
pub struct ModelsDir {
    /// The first folder: where new downloads go.
    pub path: PathBuf,
    pub source: DirSource,
    /// Every folder, in order of preference; the first is `path`.
    pub folders: Vec<PathBuf>,
}

/// What a node sends: an older one has no `folders`, only the `path`.
#[derive(serde::Deserialize)]
struct ModelsDirWire {
    path: PathBuf,
    source: DirSource,
    #[serde(default)]
    folders: Vec<PathBuf>,
}

impl From<ModelsDirWire> for ModelsDir {
    fn from(wire: ModelsDirWire) -> Self {
        let mut folders = wire.folders;
        if folders.is_empty() && !wire.path.as_os_str().is_empty() {
            folders.push(wire.path.clone());
        }
        Self {
            path: wire.path,
            source: wire.source,
            folders,
        }
    }
}

impl ModelsDir {
    pub fn new(folders: Vec<PathBuf>, source: DirSource) -> Self {
        let path = folders.first().cloned().unwrap_or_default();
        Self {
            path,
            source,
            folders,
        }
    }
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

/// The absolute folders among `pieces`, in order and without repeats; a relative one
/// is ignored with a warning naming `origin`.
fn absolute_folders(pieces: impl IntoIterator<Item = PathBuf>, origin: &str) -> Vec<PathBuf> {
    let mut folders: Vec<PathBuf> = Vec::new();
    for path in pieces.into_iter().filter(|p| !p.as_os_str().is_empty()) {
        if !path.is_absolute() {
            tracing::warn!("{origin} must hold absolute paths; ignored {path:?}");
        } else if !folders.contains(&path) {
            folders.push(path);
        }
    }
    folders
}

/// The folders of the variable: the whole value if it is a folder that exists (a Windows
/// path may hold a `;`), else its `PATH`-style parts.
fn env_folders(value: &Path) -> Vec<PathBuf> {
    if value.is_dir() {
        return absolute_folders([value.to_path_buf()], DIR_VAR);
    }
    absolute_folders(std::env::split_paths(value), DIR_VAR)
}

/// The folders of the pointer file, one per line; blanks and a byte-order mark around a
/// folder are dropped.
fn pointer_folders(text: &str) -> Vec<PathBuf> {
    let lines = text.lines().map(|line| {
        PathBuf::from(line.trim_matches(|c: char| c == '\u{feff}' || c.is_whitespace()))
    });
    absolute_folders(lines, POINTER_FILE)
}

pub fn resolve(probe: &Probe) -> ModelsDir {
    if let Some(var) = (probe.var)(DIR_VAR) {
        let folders = env_folders(&var);
        if !folders.is_empty() {
            return ModelsDir::new(folders, DirSource::Env);
        }
    }
    if let Some(text) = probe.pointer {
        let folders = pointer_folders(text);
        if !folders.is_empty() {
            return ModelsDir::new(folders, DirSource::Config);
        }
    }
    let single = |path: PathBuf, source| ModelsDir::new(vec![path], source);
    if let Some(old) = probe.legacy.iter().find(|dir| looks_like_ours(dir)) {
        return single(old.clone(), DirSource::Legacy);
    }
    match fixed_dir(probe.os, probe.var) {
        Some(path) => single(path, DirSource::Default),
        None => single(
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
    let mut dirs = current().folders.clone();
    dirs.extend(fixed_dir(Os::current(), &env_var));
    dirs.extend(legacy_candidates());
    dirs
}

/// Every models folder in use, in order of preference.
pub fn folders() -> &'static [PathBuf] {
    &current().folders
}

/// Where `file` is among `folders`: the first folder where it has the expected size
/// (so a truncated copy does not hide the good one in a later folder), else the first
/// that has a file of that name.
pub fn find_in(folders: &[PathBuf], file: &ModelFile) -> Option<PathBuf> {
    let candidates = || folders.iter().map(|dir| dir.join(file.name));
    candidates()
        .find(|path| std::fs::metadata(path).is_ok_and(|m| m.len() == file.size))
        .or_else(|| candidates().find(|path| path.is_file()))
}

/// Where `file` is: [`find_in`] the folders in use or, if none has it, where it would be
/// downloaded (the first folder).
pub fn locate(file: &ModelFile) -> PathBuf {
    find_in(folders(), file).unwrap_or_else(|| current().path.join(file.name))
}

/// The process-wide choice, made once from the real environment.
pub fn current() -> &'static ModelsDir {
    static CHOICE: OnceLock<ModelsDir> = OnceLock::new();
    CHOICE.get_or_init(choose)
}

/// Tests keep the relative folder: they must never touch the user's real one.
#[cfg(test)]
fn choose() -> ModelsDir {
    ModelsDir::new(vec![PathBuf::from("models")], DirSource::Default)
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
        assert_eq!(got, ModelsDir::new(vec![x], DirSource::Env));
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
        assert_eq!(got, ModelsDir::new(vec![target], DirSource::Config));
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
            ModelsDir::new(vec![PathBuf::from("models")], DirSource::Legacy)
        );
    }

    #[test]
    fn the_variable_splits_like_path_in_order() {
        let (a, b) = (abs("a"), abs("b"));
        let value = std::env::join_paths([&a, &b, &PathBuf::from("relative"), &a]).unwrap();
        let value = value.to_str().unwrap();
        let got = pick(Os::Unix, &[(DIR_VAR, value)], Some("/ignored"), &[]);
        assert_eq!(got.source, DirSource::Env);
        assert_eq!(got.folders, vec![a.clone(), b]);
        assert_eq!(got.path, a);
    }

    #[test]
    fn a_variable_that_is_one_existing_folder_is_not_split() {
        // A path may hold the separator (`;` is valid in a Windows name).
        let sep = if cfg!(windows) { ';' } else { ':' };
        let root = tempfile::tempdir().unwrap();
        let odd = root.path().join(format!("a{sep}b"));
        std::fs::create_dir_all(&odd).unwrap();
        let got = pick(Os::Unix, &[(DIR_VAR, odd.to_str().unwrap())], None, &[]);
        assert_eq!(got.folders, vec![odd]);
    }

    #[test]
    fn an_older_node_without_folders_still_gives_one() {
        let old = r#"{"path":"/m","source":"config"}"#;
        let got: ModelsDir = serde_json::from_str(old).unwrap();
        assert_eq!(got.folders, vec![PathBuf::from("/m")]);
        let new = ModelsDir::new(vec![abs("a"), abs("b")], DirSource::Env);
        let back: ModelsDir = serde_json::from_str(&serde_json::to_string(&new).unwrap()).unwrap();
        assert_eq!(back, new);
    }

    #[test]
    fn the_pointer_file_reads_one_folder_per_line() {
        let (a, b) = (abs("a"), abs("b"));
        let one = pick(Os::Unix, &[], Some(&a.display().to_string()), &[]);
        assert_eq!(one.folders, vec![a.clone()]);
        let text = format!(
            "\u{feff}{}\r\n\r\n  {}  \nrelative\n",
            a.display(),
            b.display()
        );
        let many = pick(Os::Unix, &[], Some(&text), &[]);
        assert_eq!((many.source, many.folders), (DirSource::Config, vec![a, b]));
    }

    fn declared(name: &str, size: u64) -> ModelFile<'_> {
        ModelFile {
            name,
            url: "",
            size,
            sha256: "",
        }
    }

    #[test]
    fn a_file_is_looked_for_in_order_and_the_first_folder_wins() {
        let (first, second) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let folders = [first.path().to_path_buf(), second.path().to_path_buf()];
        let file = declared("m.gguf", 1);
        assert_eq!(find_in(&folders, &file), None);
        std::fs::write(second.path().join("m.gguf"), b"2").unwrap();
        assert_eq!(find_in(&folders, &file), Some(second.path().join("m.gguf")));
        std::fs::write(first.path().join("m.gguf"), b"1").unwrap();
        assert_eq!(find_in(&folders, &file), Some(first.path().join("m.gguf")));
    }

    #[test]
    fn a_copy_of_the_right_size_wins_over_a_truncated_one_in_an_earlier_folder() {
        let (first, second) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let folders = [first.path().to_path_buf(), second.path().to_path_buf()];
        let file = declared("m.gguf", 4);
        std::fs::write(first.path().join("m.gguf"), b"tr").unwrap();
        std::fs::write(second.path().join("m.gguf"), b"good").unwrap();
        assert_eq!(find_in(&folders, &file), Some(second.path().join("m.gguf")));
        // With no copy of the right size, the first one by name.
        std::fs::write(second.path().join("m.gguf"), b"bad").unwrap();
        assert_eq!(find_in(&folders, &file), Some(first.path().join("m.gguf")));
    }
}
