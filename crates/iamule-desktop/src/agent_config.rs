//! What an agent needs to talk to IAMule: the text "Copiar configuración" copies
//! and the OpenCode file "Configurar OpenCode por mí" writes. Plain Rust, no window.
//!
//! Formats checked on 2026-12-05 against https://opencode.ai/docs/providers/ and
//! https://opencode.ai/docs/config/ (OpenCode 2.x: `providers.<id>` with `package`
//! and `settings`) and https://docs.continue.dev/reference (`config.yaml`).

use std::fs;
use std::path::{Path, PathBuf};

use serde_json::{Map, Value, json};

/// The model name an agent is given.
pub const MODEL_NAME: &str = "iamule/auto";

const OPENCODE_SCHEMA: &str = "https://opencode.ai/config.json";
const NOT_PLAIN_JSON: &str =
    "the OpenCode configuration is not plain JSON: copy the configuration by hand";

/// `http://127.0.0.1:4667/v1` for the API at `api` (`127.0.0.1:4667`).
pub fn base_url(api: &str) -> String {
    format!("http://{api}/v1")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConfigKind {
    OpenCode,
    Continue,
    Generic,
}

impl ConfigKind {
    /// 0 is OpenCode, 1 Continue, anything else the generic text.
    pub fn of_index(index: i32) -> Self {
        match index {
            0 => Self::OpenCode,
            1 => Self::Continue,
            _ => Self::Generic,
        }
    }
}

/// The text "Copiar configuración" copies.
pub fn config_text(kind: ConfigKind, base_url: &str, key: &str) -> String {
    match kind {
        ConfigKind::OpenCode => {
            merged_opencode(None, base_url, key).expect("an empty configuration always merges")
        }
        ConfigKind::Continue => format!(
            "models:\n  - name: IAMule Auto\n    provider: openai\n    model: {MODEL_NAME}\n    \
             apiBase: {base_url}\n    apiKey: {key}\n"
        ),
        ConfigKind::Generic => {
            format!("Base URL: {base_url}\nAPI key:  {key}\nModel:    {MODEL_NAME}\n")
        }
    }
}

/// Where OpenCode reads its global configuration: `$XDG_CONFIG_HOME/opencode`,
/// else `~/.config/opencode`. `var` reads an environment variable.
pub fn opencode_file(var: &dyn Fn(&str) -> Option<PathBuf>) -> Option<PathBuf> {
    let folder = match var("XDG_CONFIG_HOME") {
        Some(config) => config,
        None => var("HOME").or_else(|| var("USERPROFILE"))?.join(".config"),
    };
    Some(folder.join("opencode").join("opencode.json"))
}

/// `existing` (the file's text, if there is one) with IAMule added as a provider.
/// What else the person had stays, and so does their default model.
pub fn merged_opencode(
    existing: Option<&str>,
    base_url: &str,
    key: &str,
) -> Result<String, String> {
    let mut config = match existing.filter(|text| !text.trim().is_empty()) {
        None => Map::new(),
        Some(text) => match serde_json::from_str(text) {
            Ok(Value::Object(config)) => config,
            _ => return Err(NOT_PLAIN_JSON.into()),
        },
    };
    let providers = config
        .entry("providers")
        .or_insert_with(|| Value::Object(Map::new()))
        .as_object_mut()
        .ok_or(NOT_PLAIN_JSON)?;
    providers.insert(
        "iamule".into(),
        json!({
            "name": "IAMule",
            "package": "@opencode/ai/providers/openai-compatible",
            "settings": { "baseURL": base_url, "apiKey": key },
            "models": { "auto": { "name": "IAMule Auto" } },
        }),
    );
    config
        .entry("$schema")
        .or_insert_with(|| OPENCODE_SCHEMA.into());
    config.entry("model").or_insert_with(|| MODEL_NAME.into());
    serde_json::to_string_pretty(&config).map_err(|e| e.to_string())
}

/// Writes the configuration of OpenCode at `file`, keeping a copy of what was
/// there in `<file>.iamule.bak`. Nothing is written if it is not plain JSON.
pub fn write_opencode(file: &Path, base_url: &str, key: &str) -> Result<(), String> {
    if key.is_empty() {
        return Err("choose an agent with access first: there is no key to write".into());
    }
    if file.with_file_name("opencode.jsonc").exists() {
        return Err(NOT_PLAIN_JSON.into());
    }
    let cannot = |e: &dyn std::fmt::Display| format!("could not write {}: {e}", file.display());
    let existing = match fs::read_to_string(file) {
        Ok(text) => Some(text),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => return Err(cannot(&e)),
    };
    let merged = merged_opencode(existing.as_deref(), base_url, key)?;
    if let Some(folder) = file.parent() {
        fs::create_dir_all(folder).map_err(|e| cannot(&e))?;
    }
    if existing.is_some() {
        // The first copy is the person's own file: later runs must not replace it with ours.
        let name = file.file_name().unwrap_or_default().to_string_lossy();
        let backup = file.with_file_name(format!("{name}.iamule.bak"));
        if !backup.exists() {
            fs::copy(file, backup).map_err(|e| cannot(&e))?;
        }
    }
    iamule_control::write_atomic(file, &merged).map_err(|e| cannot(&e))
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE: &str = "http://127.0.0.1:4667/v1";
    const KEY: &str = "iam-opencode-0123456789abcdef0123456789abcdef";

    #[test]
    fn the_base_url_is_openai_compatible() {
        assert_eq!(base_url("127.0.0.1:4667"), BASE);
    }

    #[test]
    fn the_opencode_text_is_json_with_the_provider_and_the_model() {
        let value: Value =
            serde_json::from_str(&config_text(ConfigKind::OpenCode, BASE, KEY)).unwrap();
        let provider = &value["providers"]["iamule"];
        assert_eq!(
            provider["package"],
            "@opencode/ai/providers/openai-compatible"
        );
        assert_eq!(provider["settings"]["baseURL"], BASE);
        assert_eq!(provider["settings"]["apiKey"], KEY);
        assert!(provider["models"]["auto"].is_object());
        assert_eq!(value["model"], "iamule/auto");
    }

    #[test]
    fn the_continue_and_generic_texts_carry_the_three_values() {
        for kind in [ConfigKind::Continue, ConfigKind::Generic] {
            let text = config_text(kind, BASE, KEY);
            for needle in [BASE, KEY, "iamule/auto"] {
                assert!(text.contains(needle), "{kind:?}: {text}");
            }
        }
        let continue_text = config_text(ConfigKind::Continue, BASE, KEY);
        assert!(continue_text.starts_with("models:\n  - name: IAMule Auto\n"));
    }

    #[test]
    fn merging_keeps_what_the_person_had() {
        let existing = r#"{"theme":"dark","model":"anthropic/claude","providers":{"other":{"name":"X"},"iamule":{"settings":{"apiKey":"old"}}}}"#;
        let merged: Value =
            serde_json::from_str(&merged_opencode(Some(existing), BASE, KEY).unwrap()).unwrap();
        assert_eq!(merged["theme"], "dark");
        assert_eq!(
            merged["model"], "anthropic/claude",
            "their default model stays"
        );
        assert_eq!(merged["providers"]["other"]["name"], "X");
        assert_eq!(merged["providers"]["iamule"]["settings"]["apiKey"], KEY);
        assert_eq!(merged["$schema"], OPENCODE_SCHEMA);
    }

    #[test]
    fn merging_into_nothing_is_the_whole_configuration() {
        for existing in [None, Some(""), Some("  \n")] {
            let merged: Value =
                serde_json::from_str(&merged_opencode(existing, BASE, KEY).unwrap()).unwrap();
            assert_eq!(merged["model"], "iamule/auto");
        }
    }

    #[test]
    fn a_configuration_that_is_not_plain_json_is_left_alone() {
        for existing in ["// mine\n{}", "[]", r#"{"providers":3}"#, "{"] {
            let why = merged_opencode(Some(existing), BASE, KEY).unwrap_err();
            assert!(why.contains("not plain JSON"), "{existing}");
        }
    }

    #[test]
    fn writing_makes_the_folder_and_keeps_a_copy() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("opencode/opencode.json");
        write_opencode(&file, BASE, KEY).unwrap();
        let backup = dir.path().join("opencode/opencode.json.iamule.bak");
        assert!(!backup.exists(), "nothing to copy the first time");
        fs::write(&file, r#"{"theme":"dark"}"#).unwrap();
        write_opencode(&file, BASE, KEY).unwrap();
        assert_eq!(fs::read_to_string(backup).unwrap(), r#"{"theme":"dark"}"#);
        let written: Value = serde_json::from_str(&fs::read_to_string(&file).unwrap()).unwrap();
        assert_eq!(written["theme"], "dark");
        assert_eq!(written["providers"]["iamule"]["settings"]["apiKey"], KEY);
    }

    #[test]
    fn the_copy_stays_the_original_after_a_second_run() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("opencode.json");
        fs::write(&file, r#"{"theme":"dark"}"#).unwrap();
        write_opencode(&file, BASE, KEY).unwrap();
        write_opencode(&file, BASE, "iam-other-00").unwrap();
        let backup = dir.path().join("opencode.json.iamule.bak");
        assert_eq!(fs::read_to_string(backup).unwrap(), r#"{"theme":"dark"}"#);
    }

    #[test]
    fn without_a_key_nothing_is_written() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("opencode.json");
        assert!(write_opencode(&file, BASE, "").is_err());
        assert!(!file.exists());
    }

    #[test]
    fn a_broken_file_or_a_jsonc_beside_it_is_not_overwritten() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("opencode.json");
        fs::write(&file, "// mine\n{}").unwrap();
        assert!(write_opencode(&file, BASE, KEY).is_err());
        assert_eq!(fs::read_to_string(&file).unwrap(), "// mine\n{}");
        assert!(!dir.path().join("opencode.json.iamule.bak").exists());
        fs::remove_file(&file).unwrap();
        fs::write(dir.path().join("opencode.jsonc"), "{}").unwrap();
        assert!(write_opencode(&file, BASE, KEY).is_err());
        assert!(!file.exists());
    }

    #[test]
    fn the_opencode_file_follows_xdg_then_home() {
        let var = |set: &'static [(&'static str, &'static str)]| {
            move |name: &str| {
                set.iter()
                    .find(|(k, _)| *k == name)
                    .map(|(_, v)| PathBuf::from(v))
            }
        };
        let path = |text: &str| Some(PathBuf::from(text));
        assert_eq!(
            opencode_file(&var(&[("XDG_CONFIG_HOME", "/x"), ("HOME", "/h")])),
            path("/x/opencode/opencode.json")
        );
        assert_eq!(
            opencode_file(&var(&[("HOME", "/h")])),
            path("/h/.config/opencode/opencode.json")
        );
        assert_eq!(
            opencode_file(&var(&[("USERPROFILE", "C:/Users/u")])),
            path("C:/Users/u/.config/opencode/opencode.json")
        );
        assert_eq!(opencode_file(&var(&[])), None);
    }
}
