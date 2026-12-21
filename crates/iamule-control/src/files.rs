//! State files beside the identity, and the node's status file.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use serde_json::Value;

/// The variable that fixes the models folder; it wins over the pointer file.
pub const MODELS_DIR_VAR: &str = "IAMULE_MODELS_DIR";
/// The file in the config directory that holds the models folder.
pub const MODELS_POINTER_FILE: &str = "models-dir.txt";
/// The file in the config directory that holds the memory shares (`memory_share`).
pub const MEMORY_SHARE_FILE: &str = "memory-share.txt";

/// The file beside the status file where the node saves its transfers.
pub const DOWNLOADS_NODE_FILE: &str = "iamule-downloads-node.json";
/// The file beside the status file where the API process saves its transfers.
pub const DOWNLOADS_API_FILE: &str = "iamule-downloads-api.json";

/// A status file older than this belongs to a node that is no longer running.
pub const STALE_AFTER: Duration = Duration::from_secs(45);

/// A state file named `name` in the identity's folder.
pub fn beside(identity: &Path, name: &str) -> PathBuf {
    identity
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join(name)
}

/// Writes `text` to `file` through a temporary file: a reader never sees a
/// half-written file. If it fails, it removes the temporary file and returns the error.
pub fn write_atomic(file: &Path, text: &str) -> Result<()> {
    if let Some(dir) = file.parent()
        && !dir.as_os_str().is_empty()
    {
        fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    }
    let tmp = tmp_path(file);
    let written = fs::write(&tmp, text)
        .and_then(|()| fs::rename(&tmp, file))
        .with_context(|| format!("writing {}", file.display()));
    if written.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    written
}

/// The temporary file that is renamed to the final file once writing ends.
pub fn tmp_path(file: &Path) -> PathBuf {
    let mut name = file.as_os_str().to_os_string();
    name.push(".tmp");
    PathBuf::from(name)
}

/// `%APPDATA%\iamule` on Windows, `$XDG_CONFIG_HOME/iamule` (or `~/.config/iamule`) elsewhere.
pub fn config_dir_for(windows: bool, var: &dyn Fn(&str) -> Option<PathBuf>) -> Option<PathBuf> {
    let base = if windows {
        var("APPDATA")
    } else {
        var("XDG_CONFIG_HOME").or_else(|| var("HOME").map(|home| home.join(".config")))
    };
    base.map(|dir| dir.join("iamule"))
}

fn env_var(name: &str) -> Option<PathBuf> {
    std::env::var_os(name)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

/// The folder of `identity.key` and the other small state files.
pub fn config_dir() -> Result<PathBuf> {
    config_dir_for(cfg!(windows), &env_var)
        .context("cannot find the user's config directory; pass --identity <FILE>")
}

/// `<config dir>/identity.key`.
pub fn default_identity() -> Result<PathBuf> {
    Ok(config_dir()?.join("identity.key"))
}

/// The JSON file that goes with the text state (`identity.status.json`).
/// It accepts both the state file (`identity.status`) and the identity.
pub fn status_json_file(base: &Path) -> PathBuf {
    base.with_extension("status.json")
}

/// The node's state as JSON, with the same age check as the text: if the node
/// has gone more than [`STALE_AFTER`] without writing, it is not running.
pub fn read_status_json(file: &Path) -> Result<Value> {
    let text = fs::read_to_string(file).with_context(|| format!("reading {}", file.display()))?;
    let value: Value = serde_json::from_str(&text)
        .with_context(|| format!("{} is not a status JSON", file.display()))?;
    let updated = value
        .get("updated")
        .and_then(Value::as_u64)
        .with_context(|| format!("{} has no update time", file.display()))?;
    status_age(updated)?;
    Ok(value)
}

/// Age of an `updated` stamp, or the error saying the node is no longer there.
pub fn status_age(updated: u64) -> Result<Duration> {
    let age = SystemTime::now()
        .duration_since(UNIX_EPOCH)?
        .saturating_sub(Duration::from_secs(updated));
    if age > STALE_AFTER {
        bail!(
            "no IAMule node is running: its last sign of life was {} ago",
            human_age(age)
        );
    }
    Ok(age)
}

/// `45 s`, `3 min`, `2 h`: how long ago something happened.
pub fn human_age(age: Duration) -> String {
    match age.as_secs() {
        s if s < 120 => format!("{s} s"),
        s if s < 7200 => format!("{} min", s / 60),
        s => format!("{} h", s / 3600),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn now() -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs()
    }

    #[test]
    fn a_stale_or_broken_status_is_not_a_running_node() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("identity.status.json");
        fs::write(&file, json!({ "updated": now() }).to_string()).unwrap();
        assert!(read_status_json(&file).is_ok());
        fs::write(&file, json!({ "updated": 1000 }).to_string()).unwrap();
        let err = read_status_json(&file).unwrap_err().to_string();
        assert!(err.contains("no IAMule node is running"), "{err}");
        fs::write(&file, "{").unwrap();
        assert!(read_status_json(&file).is_err());
        fs::write(&file, "{}").unwrap();
        assert!(read_status_json(&file).is_err());
    }

    #[test]
    fn write_atomic_leaves_no_temporary_file() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("sub").join("x.txt");
        write_atomic(&file, "hello").unwrap();
        assert_eq!(fs::read_to_string(&file).unwrap(), "hello");
        assert!(!tmp_path(&file).exists());
    }

    #[test]
    fn files_live_beside_the_identity() {
        let identity = Path::new("cfg").join("identity.key");
        assert_eq!(beside(&identity, "x.txt"), Path::new("cfg").join("x.txt"));
        assert_eq!(
            beside(Path::new("identity.key"), "x.txt"),
            Path::new("x.txt")
        );
    }

    #[test]
    fn the_config_dir_follows_the_system() {
        let var = |name: &str| match name {
            "APPDATA" => Some(PathBuf::from("A")),
            "HOME" => Some(PathBuf::from("H")),
            _ => None,
        };
        assert_eq!(
            config_dir_for(true, &var),
            Some(Path::new("A").join("iamule"))
        );
        assert_eq!(
            config_dir_for(false, &var),
            Some(Path::new("H").join(".config").join("iamule"))
        );
        assert_eq!(config_dir_for(true, &|_| None), None);
    }

    #[test]
    fn ages_are_human() {
        assert_eq!(human_age(Duration::from_secs(45)), "45 s");
        assert_eq!(human_age(Duration::from_secs(600)), "10 min");
        assert_eq!(human_age(Duration::from_secs(7300)), "2 h");
    }
}
