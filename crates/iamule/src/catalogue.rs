//! The catalogue of models IAMule offers: one entry per `ModelId` plus the small
//! draft, derived from the enum so no list is kept by hand. A model with a
//! `ModelId` and a manifest shows up in the API, the app and the terminal
//! without touching anything else.

use std::sync::OnceLock;

use clap::ValueEnum;

use crate::ladder::Ladder;
use crate::models::{self, ModelId};
use crate::ui_status::ModelRole;

/// The id of the small draft: in the catalogue, but not a `ModelId`.
pub const DRAFT_ID: &str = "qwen3-0.6b";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entry {
    /// The CLI name of the model (`ModelId`'s name), or [`DRAFT_ID`].
    pub id: String,
    /// The name a person reads, from the model's first GGUF.
    pub label: String,
    /// `None` is the draft.
    pub model: Option<ModelId>,
    pub role: ModelRole,
}

impl Entry {
    fn of(model: ModelId, role: ModelRole) -> Self {
        Self {
            id: model.to_string(),
            label: display_name(model.file().name),
            model: Some(model),
            role,
        }
    }
}

/// Ladder rungs first (ladder order), then the draft, then every other
/// `ModelId` in enum order. Built once.
pub fn entries() -> &'static [Entry] {
    static ENTRIES: OnceLock<Vec<Entry>> = OnceLock::new();
    ENTRIES.get_or_init(|| {
        let ladder = Ladder::builtin().ids();
        let draft = Entry {
            id: DRAFT_ID.to_string(),
            label: display_name(models::DRAFT.name),
            model: None,
            role: ModelRole::Draft,
        };
        let mut all: Vec<Entry> = ladder
            .iter()
            .map(|m| Entry::of(*m, ModelRole::Ladder))
            .collect();
        all.push(draft);
        all.extend(
            ModelId::value_variants()
                .iter()
                .filter(|m| !ladder.contains(m))
                .map(|m| Entry::of(*m, ModelRole::Library)),
        );
        all
    })
}

/// `Some(None)` is the draft; `None` is no catalogue id.
pub fn find(id: &str) -> Option<Option<ModelId>> {
    entries().iter().find(|e| e.id == id).map(|e| e.model)
}

/// "Qwen3-4B-Q4_K_M.gguf" -> "Qwen3-4B": without the extension, the split
/// suffix (`-00001-of-00002`) and the quantization.
pub fn display_name(file: &str) -> String {
    let name = file.strip_suffix(".gguf").unwrap_or(file);
    let name = split_suffix(name).unwrap_or(name);
    let mut end = name.len();
    for (at, _) in name.match_indices('-') {
        let rest = &name[at..];
        let quant = rest.starts_with("-UD-")
            || rest.starts_with("-MXFP")
            || rest
                .strip_prefix("-Q")
                .is_some_and(|r| r.starts_with(|c: char| c.is_ascii_digit()));
        if quant {
            end = at;
            break;
        }
    }
    name[..end].to_string()
}

/// `name` without a trailing `-NNNNN-of-NNNNN`, if it has one.
fn split_suffix(name: &str) -> Option<&str> {
    let (rest, total) = name.rsplit_once('-')?;
    let (rest, of) = rest.rsplit_once('-')?;
    let (rest, part) = rest.rsplit_once('-')?;
    let digits = |s: &str| s.len() == 5 && s.bytes().all(|b| b.is_ascii_digit());
    (of == "of" && digits(part) && digits(total)).then_some(rest)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::manifest::Manifest;

    #[test]
    fn every_model_id_is_in_the_catalogue_exactly_once() {
        for model in ModelId::value_variants() {
            let rows = entries().iter().filter(|e| e.model == Some(*model)).count();
            assert_eq!(rows, 1, "{model}");
        }
        assert_eq!(entries().len(), ModelId::value_variants().len() + 1); // + the draft
    }

    #[test]
    fn stars_go_from_1_to_4_and_agents_need_a_tool_format() {
        for model in ModelId::value_variants() {
            let stars = model.stars();
            let all = [stars.reasoning, stars.code, stars.agents];
            assert!(all.iter().flatten().all(|n| (1..=4).contains(n)), "{model}");
            if crate::tools::dialect(*model).is_none() {
                assert_eq!(stars.agents, None, "{model}");
            }
        }
        // Rated for agents, but IAMule does not speak its tool format.
        let gemma = ModelId::Gemma4_26bA4b.stars();
        assert_eq!((gemma.code, gemma.agents), (Some(3), None));
        assert_eq!(ModelId::Qwen38_27b.stars().agents, Some(4));
    }

    #[test]
    fn the_ladder_comes_first_then_the_draft() {
        let ids: Vec<&str> = entries().iter().take(6).map(|e| e.id.as_str()).collect();
        assert_eq!(
            ids,
            [
                "qwen3.6-35b-a3b",
                "glm-4.7-flash",
                "qwen3-14b",
                "qwen3.5-9b",
                "qwen3-4b",
                DRAFT_ID
            ]
        );
        assert!(entries()[..5].iter().all(|e| e.role == ModelRole::Ladder));
        assert!(entries()[6..].iter().all(|e| e.role == ModelRole::Library));
    }

    #[test]
    fn the_ids_are_the_cli_names_and_unique() {
        let mut ids: Vec<&str> = entries().iter().map(|e| e.id.as_str()).collect();
        assert!(
            entries()
                .iter()
                .all(|e| e.model.is_none_or(|m| m.to_string() == e.id))
        );
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), entries().len());
    }

    #[test]
    fn the_display_name_drops_the_quantization_and_the_split_suffix() {
        for (file, name) in [
            ("Qwen3-4B-Q4_K_M.gguf", "Qwen3-4B"),
            ("Qwen3-0.6B-Q8_0.gguf", "Qwen3-0.6B"),
            ("GLM-4.5-Air-Q4_K_M-00001-of-00002.gguf", "GLM-4.5-Air"),
            ("gemma-4-26B-A4B-it-UD-Q4_K_M.gguf", "gemma-4-26B-A4B-it"),
            (
                "NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL.gguf",
                "NVIDIA-Nemotron-3.5-Bolt-E4B",
            ),
            (
                "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q4_0.gguf",
                "NVIDIA-Nemotron-3.5-Lightning-30B-A3B",
            ),
            ("gpt-oss-20b-MXFP4.gguf", "gpt-oss-20b"),
            (
                "Qwen3.5-397B-A17B-Q4_K_M-00001-of-00006.gguf",
                "Qwen3.5-397B-A17B",
            ),
        ] {
            assert_eq!(display_name(file), name);
        }
    }

    #[test]
    fn the_labels_are_unique_and_not_empty() {
        let mut labels: Vec<&str> = entries().iter().map(|e| e.label.as_str()).collect();
        assert!(labels.iter().all(|l| !l.is_empty()));
        labels.sort_unstable();
        labels.dedup();
        assert_eq!(labels.len(), entries().len());
    }

    #[test]
    fn find_knows_models_the_draft_and_nothing_else() {
        assert_eq!(find("qwen3.5-0.8b"), Some(Some(ModelId::Qwen35_0_8b)));
        assert_eq!(find(DRAFT_ID), Some(None));
        assert_eq!(find("gpt-4o"), None);
        assert_eq!(find(""), None);
    }

    /// The person's rule: a supported model is not finished until IAMule offers it.
    /// A manifest with pieces and no `ModelId` is a model somebody forgot to wire.
    #[test]
    fn every_manifest_with_pieces_belongs_to_a_model_id() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("manifests");
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            let json: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
            if json["pieces"].as_array().is_none_or(Vec::is_empty) {
                continue; // a stub: not a supported model yet
            }
            let sha = json["files"][0]["sha256"].as_str().unwrap();
            let wired = ModelId::value_variants()
                .iter()
                .any(|m| Manifest::builtin(*m).files[0].sha256 == sha);
            assert!(wired, "{} has no ModelId", path.display());
        }
    }
}
