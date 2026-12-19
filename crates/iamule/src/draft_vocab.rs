//! Draft vocabularies (see `iamule_model::vocab`): `iamule draft-vocab`
//! calibrates one on a model's own answers to a fixed set of questions.

use std::collections::HashMap;
use std::fs::OpenOptions;
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use clap::Args;
use iamule_model::DraftVocab;
use iamule_net::NodeConfig;
use serde::{Deserialize, Serialize};

use crate::asker::{Asker, Heard, Question, Restart};
use crate::client::{Downloads, Message, eos_tokens, load_tokenizer, tokenize};
use crate::models::{self, ModelId};

#[derive(Args)]
pub struct DraftVocabArgs {
    /// The answers, one JSON line each; questions already answered there are
    /// not asked again.
    #[arg(long, value_name = "FILE")]
    texts: PathBuf,
    /// Where the draft vocabulary goes.
    #[arg(long, value_name = "FILE")]
    out: PathBuf,
    /// Token ids in it: a multiple of 8.
    #[arg(long, default_value_t = 40_000)]
    size: usize,
    /// Longest answer, in tokens.
    #[arg(long, default_value_t = 512)]
    max_tokens: usize,
}

/// One question of the corpus and the model's answer.
#[derive(Serialize, Deserialize)]
struct Answer {
    prompt: String,
    text: String,
}

/// Asks the network's `model` the questions of [`prompts`] not yet answered in
/// `args.texts` (appending each answer as it comes), then counts the tokens of
/// the answers with the model's tokenizer and writes the vocabulary to `args.out`.
pub async fn run(
    args: DraftVocabArgs,
    config: NodeConfig,
    model: ModelId,
    assume_yes: bool,
) -> Result<()> {
    let prompts = prompts();
    let mut answers = read_answers(&args.texts)?;
    let todo: Vec<usize> = (0..prompts.len())
        .filter(|&i| !answers.iter().any(|a| a.prompt == prompts[i]))
        .collect();
    if !todo.is_empty() {
        eprintln!(
            "Asking {model} {} question(s); the answers go to {}.",
            todo.len(),
            args.texts.display()
        );
        let asker = Asker::start(config, Some(model), Downloads::asking(assume_yes))?;
        if let Some(dir) = args.texts.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&args.texts)?;
        for (n, &i) in todo.iter().enumerate() {
            let messages = [Message {
                role: "user".into(),
                content: prompts[i].clone(),
                reasoning_content: None,
            }];
            let question = Question {
                model,
                messages: &messages,
                max_tokens: Some(args.max_tokens),
                stop: &[],
                conversation: None,
            };
            let mut on = |heard: Heard<'_>| {
                if let Heard::Failed { peer, why, .. } = heard {
                    eprintln!("  {peer} failed: {why}");
                }
            };
            let answered = asker.ask(question, Restart::Always, &mut on).await?;
            let stats = &answered.completion.stats;
            eprintln!(
                "  {}/{}: {} tokens, {:.1} tok/s",
                n + 1,
                todo.len(),
                stats.tokens,
                stats.tokens_per_sec()
            );
            let answer = Answer {
                prompt: prompts[i].clone(),
                text: answered.completion.text,
            };
            writeln!(file, "{}", serde_json::to_string(&answer)?)?;
            file.flush()?;
            answers.push(answer);
        }
    }

    let dir = models::default_dir();
    ensure!(
        models::ensure(&dir, &[model.tokenizer()], assume_yes)?,
        "the tokenizer of {model} is needed to count the tokens"
    );
    let tokenizer = load_tokenizer(&dir, model)?;
    let mut tokenized = Vec::with_capacity(answers.len());
    for answer in &answers {
        // An answer to a question no longer in the corpus is left out.
        if let Some(i) = prompts.iter().position(|p| *p == answer.prompt) {
            tokenized.push((i, tokenize(&tokenizer, &answer.text)?));
        }
    }
    let (counts, held) = split_counts(&tokenized);
    let mut always = eos_tokens(&tokenizer, model);
    always.extend(tokenizer.get_added_tokens_decoder().keys().copied());
    let vocab = DraftVocab::calibrated(&counts, &always, args.size)?;
    if let Some(dir) = args.out.parent() {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(&args.out, vocab.to_bytes())?;
    eprintln!(
        "{} answers: {} tokens counted ({} distinct), {} held out; the {} ids of the \
         vocabulary hold {:.2} % of the held-out ones.",
        tokenized.len(),
        counts.values().sum::<u64>(),
        counts.len(),
        held.len(),
        vocab.ids().len(),
        vocab.coverage(&held) * 100.0
    );
    println!(
        "{} sha256 {}",
        args.out.display(),
        models::sha256_hex(&args.out)?
    );
    Ok(())
}

/// The answers in `path`, none if it does not exist.
fn read_answers(path: &Path) -> Result<Vec<Answer>> {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e.into()),
    };
    (text.lines().enumerate())
        .filter(|(_, line)| !line.trim().is_empty())
        .map(|(n, line)| {
            serde_json::from_str(line).with_context(|| format!("{} line {}", path.display(), n + 1))
        })
        .collect()
}

/// Every fourth question (3, 7, 11…) is held out: its answer is not counted,
/// and measures how much of a new answer the vocabulary holds.
fn held_out(index: usize) -> bool {
    index % 4 == 3
}

/// The tokens of the answers by question number: how often each token comes
/// in those counted, and the tokens of those held out ([`held_out`]).
fn split_counts(tokenized: &[(usize, Vec<u32>)]) -> (HashMap<u32, u64>, Vec<u32>) {
    let mut counts = HashMap::new();
    let mut held = Vec::new();
    for (i, tokens) in tokenized {
        if held_out(*i) {
            held.extend(tokens);
        } else {
            for &t in tokens {
                *counts.entry(t).or_insert(0) += 1;
            }
        }
    }
    (counts, held)
}

/// GLM's, calibrated on its own answers: docs/2026-11-29-issue-9-vocabulario.md.
const GLM: &[u8] = include_bytes!("../vocab/glm-4.7-flash.vocab");

/// The draft vocabulary of `model`, if it has one.
pub(crate) fn builtin(model: ModelId) -> Option<DraftVocab> {
    let bytes = match model {
        ModelId::Glm47Flash => GLM,
        // The Qwen rungs did not clear the measurement gate.
        _ => return None,
    };
    Some(DraftVocab::from_bytes(bytes).expect("the built-in draft vocabulary is valid"))
}

/// Whether drafts propose among the calibrated tokens only: `var` (the value
/// of `IAMULE_DRAFT_VOCAB`) is 1 or unset, the default; 0 is among them all.
pub(crate) fn wanted(var: Option<&str>) -> Result<bool> {
    match var.map(str::trim) {
        None | Some("1") => Ok(true),
        Some("0") => Ok(false),
        Some(other) => bail!(
            "IAMULE_DRAFT_VOCAB is {other:?}: expected 1 (drafts among the calibrated \
             tokens, the default) or 0 (among them all)"
        ),
    }
}

/// The draft vocabulary of `model` on this machine, as `IAMULE_DRAFT_VOCAB` says.
pub(crate) fn here(model: ModelId) -> Result<Option<DraftVocab>> {
    let on = wanted(std::env::var("IAMULE_DRAFT_VOCAB").ok().as_deref())?;
    Ok(if on { builtin(model) } else { None })
}

const ES_TEMPLATES: &[&str] = &[
    "Explica {} a un niño de diez años.",
    "Resume en cinco puntos lo más importante sobre {}.",
    "¿Qué ventajas e inconvenientes tiene {}?",
    "Escribe un correo formal a un compañero de trabajo sobre {}.",
    "Escribe un poema corto sobre {}.",
    "Prepara un plan de estudio de una semana para entender {}.",
    "Escribe una historia breve en la que {} tenga un papel importante.",
    "¿Qué errores comunes comete la gente al hablar de {}?",
];
const ES_TOPICS: &[&str] = &[
    "la fotosíntesis",
    "la inflación",
    "las redes neuronales",
    "la Revolución francesa",
    "el ciclo del agua",
    "la energía solar",
    "el sistema inmunitario",
    "los agujeros negros",
    "la contabilidad de una pequeña empresa",
    "el teletrabajo",
];
const EN_TEMPLATES: &[&str] = &[
    "Explain {} in simple terms.",
    "Write a short essay about {}.",
    "List ten interesting facts about {}.",
    "What are the main criticisms of {}?",
    "Write a dialogue between two friends who disagree about {}.",
    "Give practical, step-by-step advice about {}.",
];
const EN_TOPICS: &[&str] = &[
    "climate change",
    "the stock market",
    "quantum computing",
    "the Roman Empire",
    "sleep",
    "electric cars",
    "open source software",
    "the human brain",
    "remote work",
    "coffee",
];
const CODE_TEMPLATES: &[&str] = &[
    "Write a {} function that reverses a singly linked list, with comments.",
    "Write a {} program that reads a CSV file and prints the average of its second column.",
    "Explain closures with a short {} example.",
    "Write unit tests in {} for a function that tells whether a string is a palindrome.",
];
const LANGUAGES: &[&str] = &["Rust", "Python", "JavaScript", "Java", "C++", "Go"];
const FIXED: &[&str] = &[
    "Resuelve paso a paso: 3x + 7 = 22.",
    "Un tren sale a las 9:40 y llega a las 13:15. ¿Cuánto dura el viaje?",
    "¿Cuál es la derivada de x^3 · sin(x)? Explica cada paso.",
    "Calcula el interés compuesto de 1.000 € al 4 % anual durante 5 años.",
    "What is the probability of getting two sixes when rolling two dice? Explain.",
    "Prove that the square root of 2 is irrational.",
    "Convert 72 degrees Fahrenheit to Celsius and show the formula.",
    "If a shirt costs 25 dollars after a 20% discount, what was the original price?",
    "Hola, ¿qué tal? Cuéntame algo curioso.",
    "Recomiéndame tres libros de ciencia ficción y di por qué.",
    "¿Cómo preparo una tortilla de patatas?",
    "Traduce al inglés: «Mañana iremos a la playa si no llueve.»",
    "Translate into Spanish: \"The meeting has been moved to Thursday afternoon.\"",
    "Write a haiku about autumn.",
    "Give me a packing list for a weekend hiking trip.",
    "Summarize the plot of Don Quixote in one paragraph.",
];

/// The questions whose answers calibrate a draft vocabulary, in a fixed
/// order: each template with each of its fillers, then the fixed ones.
pub(crate) fn prompts() -> Vec<String> {
    let mut all = Vec::new();
    for (templates, fillers) in [
        (ES_TEMPLATES, ES_TOPICS),
        (EN_TEMPLATES, EN_TOPICS),
        (CODE_TEMPLATES, LANGUAGES),
    ] {
        for template in templates {
            for filler in fillers {
                all.push(template.replacen("{}", filler, 1));
            }
        }
    }
    all.extend(FIXED.iter().map(|p| p.to_string()));
    all
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};
    use std::collections::HashSet;

    #[test]
    fn the_built_in_vocabularies_are_the_calibrated_ones() {
        // A new calibration changes this on purpose.
        assert_eq!(
            models::hex_of(Sha256::new_with_prefix(GLM)),
            "572592fdbab8bf8c48b85ccfae9d5d411b9bf5b8341c6ad75e1406cb35fcda8e"
        );
    }

    #[test]
    fn the_built_in_vocabularies_fit_their_heads() {
        let glm = builtin(ModelId::Glm47Flash).unwrap();
        assert_eq!(glm.ids().len(), 98_304);
        assert!(glm.ids().iter().all(|&id| id < 154_880));
        for id in [154_820, 154_827, 154_829] {
            assert!(glm.contains(id), "the GLM eos token {id} is missing");
        }
        // Qwen did not clear the measurement gate, so it has no list yet.
        for model in [
            ModelId::Qwen3_4b,
            ModelId::Qwen3_14b,
            ModelId::Qwen3_30bA3b,
            ModelId::Qwen3_4b2507,
            ModelId::Qwen3_30bA3b2507,
        ] {
            assert_eq!(builtin(model), None, "{model}");
        }
    }

    #[test]
    fn the_draft_vocabulary_is_on_unless_told_not() {
        assert!(wanted(None).unwrap());
        assert!(wanted(Some("1")).unwrap());
        assert!(wanted(Some(" 1 ")).unwrap());
        assert!(!wanted(Some("0")).unwrap());
        let err = wanted(Some("yes")).err().unwrap();
        assert!(err.to_string().contains("IAMULE_DRAFT_VOCAB"), "{err}");
    }

    #[test]
    fn the_corpus_has_180_distinct_questions() {
        let all = prompts();
        assert_eq!(all.len(), 180);
        assert_eq!(all.iter().collect::<HashSet<_>>().len(), 180);
        assert!(all.iter().all(|p| !p.contains("{}")));
    }

    #[test]
    fn a_quarter_of_the_corpus_is_held_out() {
        assert_eq!((0..180).filter(|&i| held_out(i)).count(), 45);
        let all = prompts();
        assert_eq!(
            all[3],
            "Explica la Revolución francesa a un niño de diez años."
        );
        assert_eq!(
            all[179],
            "Summarize the plot of Don Quixote in one paragraph."
        );
    }

    #[test]
    fn answers_already_written_are_read_back() {
        let path =
            std::env::temp_dir().join(format!("iamule-answers-{}.jsonl", std::process::id()));
        std::fs::write(
            &path,
            "{\"prompt\":\"a\",\"text\":\"x\"}\n{\"prompt\":\"b\",\"text\":\"y\"}\n\n",
        )
        .unwrap();
        let answers = read_answers(&path).unwrap();
        assert_eq!(answers.len(), 2);
        assert_eq!(
            [answers[0].prompt.as_str(), answers[1].prompt.as_str()],
            ["a", "b"]
        );
        let absent =
            std::env::temp_dir().join(format!("iamule-absent-{}.jsonl", std::process::id()));
        assert!(read_answers(&absent).unwrap().is_empty());
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn a_damaged_answers_file_says_which_line() {
        let path =
            std::env::temp_dir().join(format!("iamule-bad-answers-{}.jsonl", std::process::id()));
        std::fs::write(&path, "{\"prompt\":\"a\",\"text\":\"x\"}\n{oops\n").unwrap();
        let err = read_answers(&path).err().unwrap();
        assert!(format!("{err:#}").contains("line 2"), "{err:#}");
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn the_held_out_answers_are_left_out_of_the_counts() {
        let (counts, held) = split_counts(&[(0, vec![5, 5, 6]), (3, vec![7, 8]), (4, vec![6])]);
        assert_eq!(counts.len(), 2);
        assert_eq!(counts.get(&5), Some(&2));
        assert_eq!(counts.get(&6), Some(&2));
        assert_eq!(held, [7, 8]);
    }
}
