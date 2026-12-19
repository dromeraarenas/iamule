//! Which engine computes a whole local model: candle or llama.cpp's `llama.dll`.
//!
//! The choice is a pure function of a few facts, so it is tested without a GPU. It covers
//! the process that holds the whole model (the local `bench`) and a node's coordinator
//! answering its own turns (`serves_whole`); the layers a node serves to others always run
//! in a `Stage`.

use anyhow::{Result, bail};

/// The engine that runs a whole local model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Engine {
    Candle,
    Llama,
}

/// What `IAMULE_ENGINE` asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Asked {
    Auto,
    Candle,
    Llama,
    /// The ggml layer trunk inside a `Stage`; a whole local model still runs in candle.
    Ggml,
}

#[derive(Debug, Clone, Copy)]
pub struct Facts {
    /// One local stage, no remote stages, no RTT injected, no experts in RAM.
    pub whole_local: bool,
    pub dense: bool,
    /// The process computes on an NVIDIA GPU through CUDA.
    pub cuda: bool,
    /// `llama.dll` of the pinned package is on disk.
    pub dll: bool,
}

impl Facts {
    /// Whether everything `auto` needs to take llama.cpp holds.
    fn all(self) -> bool {
        self.whole_local && self.dense && self.cuda && self.dll
    }
}

/// The error of asking for `llama` without the library.
pub const NO_LLAMA_DLL: &str = "IAMULE_ENGINE is llama, but llama.dll is not here (set IAMULE_LLAMA_DLL or let IAMule download it)";

/// Reads the two variables' values: `IAMULE_ENGINE`, and `IAMULE_LLAMA` (the old switch,
/// an alias of `llama`).
pub fn parse(engine: Option<&str>, legacy_llama: Option<&str>) -> Result<Asked> {
    match engine {
        Some("auto") => Ok(Asked::Auto),
        Some("candle") => Ok(Asked::Candle),
        Some("llama") => Ok(Asked::Llama),
        Some("ggml") => Ok(Asked::Ggml),
        Some(other) => bail!("IAMULE_ENGINE is {other:?}: expected auto, candle, llama or ggml"),
        None if legacy_llama.is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true")) => {
            Ok(Asked::Llama)
        }
        None => Ok(Asked::Auto),
    }
}

/// What this process was asked for, from the environment.
pub fn asked() -> Result<Asked> {
    parse(
        std::env::var("IAMULE_ENGINE").ok().as_deref(),
        std::env::var("IAMULE_LLAMA").ok().as_deref(),
    )
}

/// `asked()` for code that runs after `main` already read the variable and refused a bad
/// value: a bad one can only mean candle here.
pub fn asked_or_candle() -> Asked {
    asked().unwrap_or(Asked::Candle)
}

/// Which command asks for llama.cpp's CUDA package.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Runs {
    /// The `bench` command; `fits`: the whole model is local and dense, as `choose` needs
    /// for `auto`.
    Bench { fits: bool },
    /// A node (`serve`, or no command): it may answer its own turns with llama.dll.
    Node,
    /// Any other command, where only `ggml` uses the package.
    Other,
}

/// Whether this run should get llama.cpp's CUDA package. `llama` does nothing outside
/// `bench` and a node, so asking for it there is an error, not a silent candle.
pub fn wants_package(runs: Runs, asked: Asked) -> Result<bool> {
    match (runs, asked) {
        (_, Asked::Candle) => Ok(false),
        (Runs::Other, Asked::Llama) => {
            bail!("IAMULE_ENGINE is llama, which only works in bench or a node")
        }
        (Runs::Other, Asked::Auto) => Ok(false),
        (_, Asked::Ggml) | (Runs::Bench { .. } | Runs::Node, Asked::Llama) => Ok(true),
        (Runs::Bench { fits }, Asked::Auto) => Ok(fits),
        (Runs::Node, Asked::Auto) => Ok(true),
    }
}

/// Whether a node's coordinator answers its own turns with llama.dll. `whole_local` means
/// the node holds every layer on its GPU and the whole GGUF is on disk. Asked explicitly,
/// a node that llama.dll cannot serve still answers with candle.
pub fn serves_whole(asked: Asked, facts: Facts) -> bool {
    matches!(asked, Asked::Auto | Asked::Llama) && facts.all()
}

/// `Llama` only when the whole model is local, dense, on a ready CUDA GPU and the package
/// is on disk; otherwise candle. Asking for `llama` explicitly never falls back silently.
pub fn choose(asked: Asked, facts: Facts) -> Result<Engine> {
    match asked {
        Asked::Candle | Asked::Ggml => Ok(Engine::Candle),
        Asked::Llama if !facts.whole_local => bail!(
            "IAMULE_ENGINE is llama, but the llama.cpp backend is local only (one stage, no --stage, no --rtt-ms above 0)"
        ),
        Asked::Llama if !facts.dll => bail!(NO_LLAMA_DLL),
        Asked::Llama => Ok(Engine::Llama),
        Asked::Auto if facts.all() => Ok(Engine::Llama),
        Asked::Auto => Ok(Engine::Candle),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: Facts = Facts {
        whole_local: true,
        dense: true,
        cuda: true,
        dll: true,
    };

    #[test]
    fn auto_takes_llama_only_with_the_whole_model_on_a_ready_gpu() {
        assert_eq!(choose(Asked::Auto, ALL).unwrap(), Engine::Llama);
        for facts in [
            Facts {
                whole_local: false,
                ..ALL
            },
            Facts {
                dense: false,
                ..ALL
            },
            Facts { cuda: false, ..ALL },
        ] {
            assert_eq!(
                choose(Asked::Auto, facts).unwrap(),
                Engine::Candle,
                "{facts:?}"
            );
        }
    }

    #[test]
    fn auto_without_the_dll_stays_on_candle() {
        assert_eq!(
            choose(Asked::Auto, Facts { dll: false, ..ALL }).unwrap(),
            Engine::Candle
        );
    }

    #[test]
    fn candle_and_ggml_never_take_llama() {
        assert_eq!(choose(Asked::Candle, ALL).unwrap(), Engine::Candle);
        assert_eq!(choose(Asked::Ggml, ALL).unwrap(), Engine::Candle);
    }

    #[test]
    fn an_explicit_llama_fails_instead_of_falling_back() {
        // Forced: it does not need CUDA (the Vulkan llama.dll is measured this way).
        assert_eq!(
            choose(Asked::Llama, Facts { cuda: false, ..ALL }).unwrap(),
            Engine::Llama
        );
        let err = choose(Asked::Llama, Facts { dll: false, ..ALL }).unwrap_err();
        assert!(format!("{err:#}").contains("llama.dll"), "{err:#}");
        let err = choose(
            Asked::Llama,
            Facts {
                whole_local: false,
                ..ALL
            },
        )
        .unwrap_err();
        assert!(format!("{err:#}").contains("local"), "{err:#}");
    }

    #[test]
    fn the_package_is_offered_only_where_the_engine_uses_it() {
        let fits = |fits| Runs::Bench { fits };
        // `bench`: auto only when the model fits llama.dll; explicit asks always.
        assert!(wants_package(fits(true), Asked::Auto).unwrap());
        assert!(!wants_package(fits(false), Asked::Auto).unwrap());
        assert!(wants_package(fits(false), Asked::Llama).unwrap());
        assert!(wants_package(fits(false), Asked::Ggml).unwrap());
        assert!(!wants_package(fits(true), Asked::Candle).unwrap());
        // Other commands: only `ggml`; `llama` is an error, `auto` offers nothing.
        assert!(wants_package(Runs::Other, Asked::Ggml).unwrap());
        assert!(!wants_package(Runs::Other, Asked::Auto).unwrap());
        assert!(!wants_package(Runs::Other, Asked::Candle).unwrap());
        let err = wants_package(Runs::Other, Asked::Llama).unwrap_err();
        assert!(format!("{err:#}").contains("bench"), "{err:#}");
    }

    #[test]
    fn a_node_serves_whole_with_llama_unless_candle_or_ggml_is_asked() {
        assert!(serves_whole(Asked::Auto, ALL));
        assert!(serves_whole(Asked::Llama, ALL));
        assert!(!serves_whole(Asked::Candle, ALL));
        assert!(!serves_whole(Asked::Ggml, ALL));
        for facts in [
            Facts {
                whole_local: false,
                ..ALL
            },
            Facts {
                dense: false,
                ..ALL
            },
            Facts { cuda: false, ..ALL },
            Facts { dll: false, ..ALL },
        ] {
            assert!(!serves_whole(Asked::Auto, facts), "{facts:?}");
            // Asked explicitly, a node still serves what llama.dll cannot: with candle.
            assert!(!serves_whole(Asked::Llama, facts), "{facts:?}");
        }
    }

    #[test]
    fn the_package_is_offered_to_a_node() {
        assert!(wants_package(Runs::Node, Asked::Auto).unwrap());
        assert!(wants_package(Runs::Node, Asked::Llama).unwrap());
        assert!(wants_package(Runs::Node, Asked::Ggml).unwrap());
        assert!(!wants_package(Runs::Node, Asked::Candle).unwrap());
        // `ask --local`, `api --local`, `test`: as before.
        assert!(!wants_package(Runs::Other, Asked::Auto).unwrap());
        let err = wants_package(Runs::Other, Asked::Llama).unwrap_err();
        assert!(format!("{err:#}").contains("bench or a node"), "{err:#}");
    }

    #[test]
    fn the_variable_is_read_strictly() {
        assert_eq!(parse(None, None).unwrap(), Asked::Auto);
        assert_eq!(parse(Some("auto"), None).unwrap(), Asked::Auto);
        assert_eq!(parse(Some("llama"), None).unwrap(), Asked::Llama);
        assert_eq!(parse(Some("candle"), None).unwrap(), Asked::Candle);
        assert_eq!(parse(Some("ggml"), None).unwrap(), Asked::Ggml);
        assert_eq!(parse(None, Some("1")).unwrap(), Asked::Llama);
        assert_eq!(parse(None, Some("true")).unwrap(), Asked::Llama);
        assert_eq!(parse(None, Some("0")).unwrap(), Asked::Auto);
        assert!(parse(Some("fast"), None).is_err());
        // Outside `bench` and a node the old switch is not passed, so a command with it set
        // still starts.
        assert_eq!(parse(None, None).unwrap(), Asked::Auto);
        assert!(!wants_package(Runs::Other, parse(None, None).unwrap()).unwrap());
    }
}
