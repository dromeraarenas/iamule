//! What `iamule`, `ask`, `status` and `models` show a person at a terminal. Redirected,
//! each writes what it always wrote: none of this is used then.

use std::path::Path;

use anyhow::Error;
use iamule_control::Level;
use serde_json::Value;

use crate::ask::printable;
use crate::asker::{Heard, NoAllowedPcs, NoCoordinator, WhyNot};
use crate::catalogue::{self, DRAFT_ID};
use crate::chain::Uncovered;
use crate::models::ModelId;
use crate::peers::{read_status_json, status_json_file};
use crate::term::{self, AMBER, BLUE, CYAN, GREEN, GREY, Lang, RED, Term};
use crate::ui_status::{self, Availability, ModelView};
use crate::{library, models_dir, ui_network};

const GIB: f64 = (1u64 << 30) as f64;

/// A model to try first on a PC that has none.
const FIRST_MODEL: &str = "iamule download --model-id qwen3-4b";

/// A name from the network or the model, fit for one line of a terminal.
fn clean(text: &str) -> String {
    printable(text, true).replace(['\n', '\t'], " ")
}

/// The name a person reads of the model `id`.
fn label(id: &str) -> String {
    let entry = catalogue::entries().iter().find(|e| e.id == id);
    entry.map_or_else(|| clean(id), |e| e.label.clone())
}

fn gigabytes(lang: Lang, bytes: u64) -> String {
    format!("{} GB", lang.number(format!("{:.1}", bytes as f64 / GIB)))
}

/// `text` padded to `columns`, which colour sequences added afterwards do not upset.
fn pad(text: &str, columns: usize) -> String {
    format!("{text:<columns$}")
}

/// What `iamule` alone says before it starts the node. It says nothing of the network:
/// nothing is known of it yet.
pub fn home(term: Term, model: Option<ModelId>) -> String {
    let lang = term.lang;
    let command =
        |command: &str, what: &str| format!("{}{what}", term.paint(CYAN, &pad(command, 28)));
    let mut lines = vec![
        format!(
            "{}{}",
            term.paint(BLUE, "IAMule"),
            term.paint(GREY, concat!("  ", env!("CARGO_PKG_VERSION")))
        ),
        term.strong(lang.pick("Hola. ¿En qué te ayudo?", "Hello. How can I help?")),
        String::new(),
        format!(
            "{} {}",
            term.paint(GREEN, "●"),
            lang.pick(
                "Arrancando. Pulsa Ctrl+C para pararlo.",
                "Starting. Press Ctrl+C to stop."
            )
        ),
    ];
    if let Some(model) = model {
        lines.push(format!(
            "{} {}  {}",
            term.paint(GREEN, "●"),
            lang.pick("Modelo", "Model"),
            term.strong(&label(&model.to_string()))
        ));
    }
    lines.push(String::new());
    lines.push(command(
        lang.pick("iamule ask \"tu pregunta\"", "iamule ask \"your question\""),
        lang.pick("preguntar algo", "ask something"),
    ));
    lines.push(command(
        "iamule status",
        lang.pick("cómo va la red", "how the network is doing"),
    ));
    lines.push(command(
        "iamule models",
        lang.pick("tus modelos", "your models"),
    ));
    lines.push(command(
        "iamule help",
        lang.pick("todo lo demás", "everything else"),
    ));
    format!("\n{}\n", term.beside(term::MULE, &lines, 3))
}

/// The answer as it is written on a terminal: indented, and its words counted.
#[derive(Default)]
pub struct Answer {
    /// Whether the header is out.
    pub started: bool,
    mid_line: bool,
    in_word: bool,
    pub words: usize,
}

impl Answer {
    /// `text`, already free of control characters, as it goes to the terminal.
    pub fn push(&mut self, text: &str) -> String {
        let mut out = String::new();
        for c in text.chars() {
            if !self.mid_line && c != '\n' {
                out.push_str("  ");
            }
            self.mid_line = c != '\n';
            if !c.is_whitespace() && !self.in_word {
                self.words += 1;
            }
            self.in_word = !c.is_whitespace();
            out.push(c);
        }
        out
    }
}

/// The line that says which model answers, set apart from what follows.
pub fn answering(term: Term, model: ModelId) -> String {
    let label = label(&model.to_string());
    format!("  {} {}\n", term.paint(BLUE, "▌"), term.paint(GREY, &label))
}

pub fn answered(term: Term, words: usize, seconds: f64) -> String {
    let lang = term.lang;
    let noun = match words {
        1 => lang.pick("palabra", "word"),
        _ => lang.pick("palabras", "words"),
    };
    let time = lang.number(format!("{seconds:.1}"));
    let text = format!("{words} {noun} {} {time} s", lang.pick("en", "in"));
    format!("  {} {}", term.paint(GREEN, "✓"), term.paint(GREY, &text))
}

/// What is said while the answer is awaited; nothing for its text.
pub fn heard(term: Term, heard: &Heard<'_>) -> Option<String> {
    let lang = term.lang;
    let line = match heard {
        Heard::Failed { said: true, .. } => lang
            .pick(
                "El equipo que escribía la respuesta se ha cortado: empieza de nuevo.",
                "The computer writing the answer stopped: it starts over.",
            )
            .into(),
        // The other computer says why in English: only for who reads it.
        Heard::Failed { .. } if lang == Lang::Es => {
            "Un equipo no ha podido; pruebo con otro.".into()
        }
        Heard::Failed { why, .. } => {
            format!("A computer could not; trying another: {}", clean(why))
        }
        Heard::Waiting(note) if lang == Lang::Es => wait_in_spanish(note),
        Heard::Waiting(note) => clean(note),
        Heard::Asking(_) | Heard::Text(_) => return None,
    };
    // A wait is written over the one before, which has to fit in one line.
    let most = match heard {
        Heard::Waiting(_) => term
            .width
            .map_or(usize::MAX, |w| usize::from(w).saturating_sub(3)),
        _ => usize::MAX,
    };
    let line: String = line.chars().take(most).collect();
    Some(format!("  {}", term.paint(GREY, &line)))
}

/// A wait, which the computer that answers tells in English, by how it starts: what is
/// not known is still a wait.
fn wait_in_spanish(note: &str) -> String {
    if note.starts_with("loading what") {
        // `loading what coordinating <model> (42%) takes`
        let percent = (note.rsplit_once("%)"))
            .and_then(|(before, _)| before.rsplit_once('('))
            .and_then(|(_, percent)| percent.parse::<u8>().ok());
        return match percent {
            Some(percent) => format!("Preparando el modelo… {percent} %"),
            None => "Preparando el modelo…".into(),
        };
    }
    let text = if note.starts_with("the nodes are working") {
        "Pensando la respuesta…"
    } else if note.starts_with("waiting for nodes") {
        "Falta parte del modelo en la red; espero un poco…"
    } else if note.starts_with(iamule_control::CHANGING_MODELS) {
        "La red está cambiando de modelo; espero un poco…"
    } else {
        "Esperando turno…"
    };
    text.into()
}

/// Why nobody can answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Nobody {
    /// The computers reached do not hold a whole model between them.
    Network,
    /// None of the computers the saved level allows can; the code of why ([`WhyNot::code`]).
    Level(Level, &'static str),
    /// That level needs the node of this PC, which is not running.
    NoNode,
}

impl Nobody {
    /// `None` for an error that is about something else.
    pub fn of(error: &Error) -> Option<Self> {
        if let Some(closed) = error.downcast_ref::<NoAllowedPcs>() {
            return Some(match closed.why {
                WhyNot::NoNode => Self::NoNode,
                _ => Self::Level(closed.level, closed.why.code()),
            });
        }
        (Uncovered::is_cause_of(error) || NoCoordinator::is_cause_of(error))
            .then_some(Self::Network)
    }
}

pub fn nobody(term: Term, why: Nobody) -> String {
    let lang = term.lang;
    let title = format!(
        "✗ {}",
        lang.pick(
            "Nadie puede contestar ahora mismo.",
            "Nobody can answer right now."
        )
    );
    let (reason, advice) = match why {
        Nobody::Network => (
            lang.pick(
                "No hay equipos con un modelo completo en tu red.",
                "No computers in your network hold a whole model.",
            ),
            format!(
                "{} {} {}",
                lang.pick("Baja uno a este PC con", "Download one to this PC with"),
                term.paint(CYAN, FIRST_MODEL),
                lang.pick("y deja IAMule en marcha.", "and leave IAMule running.")
            ),
        ),
        Nobody::Level(level, cause) => (
            match level {
                Level::ThisPc => lang.pick(
                    "Tienes puesto que solo conteste este PC, y ahora no puede.",
                    "You chose that only this PC answers, and it cannot now.",
                ),
                _ => lang.pick(
                    "Tienes puesto que solo contesten tus equipos, y ninguno puede.",
                    "You chose that only your computers answer, and none can.",
                ),
            },
            match (level, cause) {
                (Level::ThisPc, _) => lang.pick(
                    "Baja un modelo entero a este PC o cambia ese ajuste en la aplicación.",
                    "Download a whole model to this PC, or change that setting in the app.",
                ),
                (_, iamule_control::EMPTY_LIST_CAUSE) => lang.pick(
                    "Aún no has añadido ninguno: hazlo en la aplicación, o cambia ese ajuste.",
                    "You have not added any yet: do it in the app, or change that setting.",
                ),
                (_, iamule_control::NOT_LISTED_CAUSE) => lang.pick(
                    "Añade este PC a la lista de equipos en tus otros equipos.",
                    "Add this PC to the list of computers on your other ones.",
                ),
                (_, iamule_control::NOT_COVERED_CAUSE) => lang.pick(
                    "Entre todos no tienen un modelo entero: enciende otro o cambia ese ajuste.",
                    "They do not hold a whole model: turn on another, or change that setting.",
                ),
                _ => lang.pick(
                    "Enciende otro equipo tuyo o cambia ese ajuste en la aplicación.",
                    "Turn on another of your computers, or change that setting in the app.",
                ),
            }
            .into(),
        ),
        Nobody::NoNode => (
            lang.pick(
                "Para preguntar a tus equipos, IAMule tiene que estar en marcha en este PC.",
                "To ask your computers, IAMule has to be running on this PC.",
            ),
            format!(
                "{} {}",
                lang.pick("Ábrelo con", "Start it with"),
                term.paint(CYAN, "iamule")
            ),
        ),
    };
    format!(
        "  {}\n    {}\n    {advice}",
        term.paint(RED, &title),
        term.paint(GREY, reason)
    )
}

/// A computer as `iamule status` draws it.
#[derive(Debug, PartialEq)]
struct Computer {
    name: String,
    /// The layers of the network's model it holds, as `start..end`; `None` if it has
    /// not said what it holds.
    layers: Option<Vec<(u32, u32)>>,
    /// Whether it holds another model.
    other_model: bool,
    /// Without whole layers: it runs the experts of others, or is taking its first ones.
    helps: bool,
    taking: bool,
    rtt_ms: Option<f64>,
}

#[derive(Debug, PartialEq)]
struct Network {
    /// The network's model and its layers.
    model: Option<(String, u32)>,
    reach: Option<bool>,
    offline: bool,
    here: Computer,
    peers: Vec<Computer>,
}

/// Reads the status JSON of the node on this PC.
fn network(json: &Value, lang: Lang) -> Network {
    let said = (json["model"].as_str())
        .and_then(|line| line.strip_prefix("Network model: "))
        .and_then(|line| line.split(' ').next());
    let own = json["holds"]["model"].as_str();
    // Without a ladder's word, what this node serves is the model to show.
    let known = (ui_network::known_models().iter())
        .find(|known| Some(known.id.as_str()) == said)
        .or_else(|| {
            (ui_network::known_models().iter()).find(|known| Some(known.name.as_str()) == own)
        });
    let name = known.map(|known| known.name.as_str());
    let computer = |label: String, entry: &Value| {
        let holds = &entry["holds"];
        let model = holds["model"].as_str();
        let here = model.is_some_and(|model| Some(model) == name);
        Computer {
            name: label,
            layers: model.map(|_| {
                (holds["layers"].as_array().into_iter().flatten())
                    .filter(|_| here)
                    .filter_map(|range| {
                        let bound = |i: usize| u32::try_from(range[i].as_u64()?).ok();
                        Some((bound(0)?, bound(1)?))
                    })
                    .collect()
            }),
            other_model: !here && model.is_some_and(|model| !model.is_empty()),
            helps: holds["helps"] == true,
            taking: holds["taking"] == true,
            rtt_ms: entry["rtt"].as_f64(),
        }
    };
    let peers = (json["peers"].as_array().into_iter().flatten())
        .map(|peer| {
            let id = peer["id"].as_str().unwrap_or_default();
            // The end of the id tells them apart; its start is the same for all.
            let skip = id.chars().count().saturating_sub(5);
            let tail: String = id.chars().skip(skip).collect();
            let label = format!("{} {}", lang.pick("Equipo", "PC"), clean(&tail));
            computer(label, peer)
        })
        .collect();
    Network {
        model: known.map(|known| (label(&known.id), known.layers)),
        reach: json["reach"].as_bool(),
        offline: !json["offline"].is_null(),
        here: computer(lang.pick("Este PC", "This PC").into(), json),
        peers,
    }
}

/// `1 a 17` for `0..17`: layers as a person counts them.
fn layers_text(lang: Lang, layers: &[(u32, u32)]) -> String {
    let runs: Vec<String> = layers
        .iter()
        .map(|(start, end)| format!("{} {} {end}", start + 1, lang.pick("a", "to")))
        .collect();
    format!("{} {}", lang.pick("capas", "layers"), runs.join(", "))
}

/// The most computers listed besides this one.
const PEERS_SHOWN: usize = 8;
const BAR: usize = 16;

fn status(term: Term, network: &Network) -> String {
    let lang = term.lang;
    let total = network.model.as_ref().map_or(0, |(_, layers)| *layers);
    let computers = || std::iter::once(&network.here).chain(&network.peers);
    let all = computers().flat_map(|c| c.layers.iter().flatten().copied());
    let covered = ui_network::union_len(all, total);
    let headline = if network.offline {
        lang.pick("Sin conexión a la red", "Not connected to the network")
    } else if network.model.is_none() {
        lang.pick(
            "En marcha; la red aún no tiene modelo",
            "Running; the network has no model yet",
        )
    } else if covered < total {
        lang.pick(
            "A la red le falta parte del modelo",
            "Part of the model is missing",
        )
    } else {
        lang.pick("Todo en orden", "All is well")
    };
    let reach = match network.reach {
        Some(true) => lang.pick(
            "Otros equipos pueden conectarse contigo.",
            "Other computers can connect to you.",
        ),
        Some(false) => lang.pick(
            "Otros equipos no pueden conectarse contigo.",
            "Other computers cannot connect to you.",
        ),
        None => lang.pick(
            "Aún no se sabe si pueden conectarse contigo.",
            "Not known yet if others can connect to you.",
        ),
    };
    let mut lines = vec![
        term.strong(headline),
        term.paint(GREY, reach),
        String::new(),
    ];
    let shown = computers().take(PEERS_SHOWN + 1);
    for (i, computer) in shown.enumerate() {
        let layers = computer.layers.as_deref().unwrap_or_default();
        // A cell is filled when the layer at its place is held.
        let filled = |cell: usize| {
            let layer = cell as u64 * u64::from(total) / BAR as u64;
            (layers.iter()).any(|&(a, b)| (u64::from(a)..u64::from(b)).contains(&layer))
        };
        let holds = match &computer.layers {
            _ if computer.other_model => lang.pick("otro modelo", "other model").into(),
            None => lang.pick("sin datos", "no data").into(),
            Some(layers) if !layers.is_empty() => layers_text(lang, layers),
            Some(_) if computer.helps => lang.pick("ayuda a otros", "helps others").into(),
            Some(_) if computer.taking => lang.pick("preparándose", "getting ready").into(),
            Some(_) => lang.pick("solo mira", "only watches").into(),
        };
        // This PC is at no distance from itself.
        let rtt = (computer.rtt_ms.filter(|_| i > 0))
            .map_or_else(String::new, |rtt| format!("  {rtt:.0} ms"));
        let colour = if i == 0 { BLUE } else { GREEN };
        lines.push(format!(
            "{}{}  {}",
            term.strong(&pad(&computer.name, 13)),
            term.bar(BAR, filled, colour),
            term.paint(GREY, &format!("{holds}{rtt}"))
        ));
    }
    if let Some(more) = network
        .peers
        .len()
        .checked_sub(PEERS_SHOWN)
        .filter(|&n| n > 0)
    {
        let text = format!(
            "{} {more} {}",
            lang.pick("y", "and"),
            lang.pick("equipos más", "more computers")
        );
        lines.push(term.paint(GREY, &text));
    }
    if let Some((model, _)) = &network.model {
        let state = if covered < total {
            let missing = format!(
                "{} {}",
                lang.pick("capas sin nadie:", "layers nobody holds:"),
                total - covered
            );
            term.paint(AMBER, &missing)
        } else {
            term.paint(GREEN, lang.pick("completo", "complete"))
        };
        lines.push(String::new());
        lines.push(format!(
            "{}  {}  {state}",
            term.paint(GREY, lang.pick("Modelo de la red", "Network model")),
            term.strong(model)
        ));
    }
    lines.push(String::new());
    lines.push(format!(
        "{} {}",
        term.paint(GREY, lang.pick("Más detalles:", "More details:")),
        term.paint(CYAN, "iamule status --verbose")
    ));
    format!("\n{}\n", term.beside(term::HEAD, &lines, 1))
}

/// `iamule status` on a terminal. Without a node running it says so and ends with 1,
/// as the command does anywhere.
pub fn print_status(term: Term, status_file: &Path) {
    let Ok(json) = read_status_json(&status_json_file(status_file)) else {
        let lang = term.lang;
        let title = lang.pick(
            "✗ IAMule no está en marcha en este PC.",
            "✗ IAMule is not running on this PC.",
        );
        eprintln!(
            "  {}\n    {} {}",
            term.paint(RED, title),
            lang.pick("Ábrelo con", "Start it with"),
            term.paint(CYAN, "iamule")
        );
        std::process::exit(1);
    };
    print!("{}", status(term, &network(&json, term.lang)));
}

/// A model as `iamule models` lists it.
struct Row {
    id: String,
    label: String,
    bytes: u64,
    state: Availability,
    /// Whether this PC has something of it that no other model uses.
    own_files: bool,
    to_download: u64,
    needs_network: bool,
    running: bool,
}

impl Row {
    fn of(view: ModelView, running: Option<&str>) -> Self {
        let model = catalogue::find(&view.id).flatten();
        Self {
            running: model.is_some_and(|model| {
                let name = crate::manifest::Manifest::builtin(model).model.as_str();
                Some(name) == running
            }),
            bytes: view.total.bytes,
            state: view.status,
            own_files: view.disk_bytes.bytes > 0,
            to_download: view.to_download.bytes,
            needs_network: view.needs_network,
            id: view.id,
            label: view.label,
        }
    }

    /// How the list calls it: by its id when it is there to be picked.
    fn name(&self, all: bool) -> &str {
        if all { &self.id } else { &self.label }
    }

    /// Whether it is on this PC, whole or in part. A file several models share does
    /// not make each of them one of this PC's.
    fn here(&self) -> bool {
        match self.state {
            Availability::Ready | Availability::OnDisk => true,
            Availability::Client | Availability::Partial => self.own_files,
            Availability::Missing => false,
        }
    }
}

/// The rows of this PC, or with `all` of the whole catalogue, by the ids that
/// `--model-id` takes.
fn models(term: Term, folder: &str, free: Option<u64>, rows: &[Row], all: bool) -> String {
    let lang = term.lang;
    let free = free.map_or_else(String::new, |free| {
        format!(
            ", {} {}",
            gigabytes(lang, free),
            lang.pick("libres", "free")
        )
    });
    let mut out = format!(
        "\n  {}{}\n\n",
        term.strong(lang.pick("Tus modelos", "Your models")),
        term.paint(GREY, &format!("   {folder}{free}"))
    );
    let shown: Vec<&Row> = rows.iter().filter(|row| all || row.here()).collect();
    if shown.is_empty() {
        out.push_str(&format!(
            "  {}\n  {} {}\n",
            lang.pick(
                "Todavía no tienes modelos en este PC.",
                "There are no models on this PC yet."
            ),
            lang.pick("Para bajar uno:", "To download one:"),
            term.paint(CYAN, FIRST_MODEL)
        ));
    }
    let widest = (shown.iter())
        .map(|row| row.name(all).chars().count())
        .max();
    let widest = widest.unwrap_or(0);
    for row in &shown {
        let (mark, colour) = match row.state {
            _ if !row.here() => (lang.pick("○ sin bajar", "○ not here"), GREY),
            Availability::Ready => (lang.pick("✓ listo", "✓ ready"), GREEN),
            Availability::OnDisk => (lang.pick("✓ en disco", "✓ on disk"), GREEN),
            _ => (lang.pick("● a medias", "● partly"), AMBER),
        };
        let note = if row.running {
            lang.pick("en marcha", "running").to_string()
        } else if row.here() && row.state == Availability::Partial && row.to_download > 0 {
            format!(
                "{} {}",
                lang.pick("faltan", "missing"),
                gigabytes(lang, row.to_download)
            )
        } else if row.needs_network {
            lang.pick("con la red", "with the network").into()
        } else {
            String::new()
        };
        let line = format!(
            "  {}{}   {}{}",
            term.strong(&pad(row.name(all), widest)),
            term.paint(GREY, &format!("  {:>8}", gigabytes(lang, row.bytes))),
            term.paint(colour, &pad(mark, 13)),
            term.paint(GREY, &note)
        );
        out.push_str(line.trim_end());
        out.push('\n');
    }
    let more = rows.len() - shown.len();
    if more > 0 {
        let lead = format!(
            "{} {more} {}:",
            lang.pick("Y", "And"),
            lang.pick("más", "more")
        );
        out.push_str(&format!(
            "\n  {} {}\n",
            term.paint(GREY, &lead),
            term.paint(CYAN, "iamule models --all")
        ));
    }
    out.push('\n');
    out
}

/// `iamule models` on a terminal.
pub fn print_models(term: Term, all: bool, status_file: Option<&Path>) {
    let dir = models_dir::current();
    // The model this PC's node serves now, as it announces it.
    let node = status_file.and_then(|file| read_status_json(&status_json_file(file)).ok());
    let running = node
        .as_ref()
        .and_then(|json| json["holds"]["model"].as_str());
    let status = ui_status::offline_status();
    let rows: Vec<Row> = ui_status::model_views_at(&status, "", &dir.folders)
        .into_iter()
        .filter(|view| view.id != DRAFT_ID)
        .map(|view| Row::of(view, running))
        .collect();
    let folders: Vec<_> = dir
        .folders
        .iter()
        .map(|folder| folder.display().to_string())
        .collect();
    let free = library::free_space(&dir.path);
    print!("{}", models(term, &folders.join(", "), free, &rows, all));
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::term::Depth;

    fn plain(lang: Lang) -> Term {
        Term {
            colour: None,
            width: Some(100),
            lang,
        }
    }

    fn colour(lang: Lang) -> Term {
        Term {
            colour: Some(Depth::Full),
            ..plain(lang)
        }
    }

    #[test]
    fn home_lists_the_commands_and_tells_no_state() {
        let text = home(plain(Lang::Es), None);
        assert!(!text.contains('\x1b'), "{text}");
        for command in [
            "iamule ask",
            "iamule status",
            "iamule models",
            "iamule help",
        ] {
            assert!(text.contains(command), "{text}");
        }
        assert!(!text.contains("Modelo"), "{text}");
        assert!(home(plain(Lang::En), None).contains("How can I help?"));
        let drawn = home(colour(Lang::Es), None);
        assert!(drawn.contains('▀') && drawn.contains("¿En qué te ayudo?"));
    }

    #[test]
    fn an_answer_is_indented_and_its_words_counted() {
        let mut answer = Answer::default();
        let text = answer.push("La Lu") + &answer.push("na tira\n\ndel mar");
        assert_eq!(text, "  La Luna tira\n\n  del mar");
        assert_eq!(answer.words, 5);
        assert_eq!(
            answered(plain(Lang::Es), 48, 2.14),
            "  ✓ 48 palabras en 2,1 s"
        );
        assert_eq!(answered(plain(Lang::En), 1, 2.0), "  ✓ 1 word in 2.0 s");
    }

    #[test]
    fn what_comes_from_the_network_cannot_drive_the_terminal() {
        let why = Heard::Waiting("a\x1b[2J\nb");
        assert_eq!(heard(plain(Lang::En), &why).unwrap(), "  a[2J b");
        let json = json!({
            "model": "Network model: x\x1b]0;t\x07 (",
            "peers": [{ "id": "abc\x1b[2J" }],
        });
        let text = status(plain(Lang::En), &network(&json, Lang::En));
        assert!(!text.contains(['\x1b', '\x07']), "{text:?}");
        let wait = |note| heard(plain(Lang::Es), &Heard::Waiting(note)).unwrap();
        let loading = "loading what coordinating M (v2) (42%) takes";
        assert_eq!(wait(loading), "  Preparando el modelo… 42 %");
        assert_eq!(
            wait("loading what coordinating M takes"),
            "  Preparando el modelo…"
        );
        assert_eq!(wait("a later note"), "  Esperando turno…");
    }

    #[test]
    fn nobody_can_answer_is_said_with_what_to_try() {
        let text = nobody(plain(Lang::Es), Nobody::Network);
        assert!(text.contains("Nadie puede contestar"), "{text}");
        assert!(text.contains(FIRST_MODEL), "{text}");
        assert!(nobody(colour(Lang::En), Nobody::Network).contains('\x1b'));
        let level = |level, cause| nobody(plain(Lang::En), Nobody::Level(level, cause));
        let alone = level(Level::ThisPc, iamule_control::NOT_COVERED_CAUSE);
        assert!(
            alone.contains("only this PC") && !alone.contains("Turn on"),
            "{alone}"
        );
        let unlisted = level(Level::MyPcs, iamule_control::NOT_LISTED_CAUSE);
        assert!(unlisted.contains("Add this PC"), "{unlisted}");
        assert_eq!(Nobody::of(&anyhow::anyhow!("something else")), None);
    }

    #[test]
    fn status_draws_who_holds_which_layers() {
        let known = &ui_network::known_models()[0];
        let half = known.layers / 2;
        let holds = |from: u32, to: u32| json!({ "model": known.name, "layers": [[from, to]] });
        let json = json!({
            "model": format!("Network model: {} (offered 1 GB", known.id),
            "reach": true,
            "offline": null,
            "holds": holds(0, half),
            "peers": [
                { "id": "12D3KooWabcde", "rtt": 12.4, "holds": holds(0, known.layers) },
                { "id": "12D3KooWfghij", "rtt": null, "holds": { "model": "", "layers": [] } },
                { "id": "12D3KooWklmno" },
            ],
        });
        let read = network(&json, Lang::Es);
        assert_eq!(read.here.layers, Some(vec![(0, half)]));
        let text = status(plain(Lang::Es), &read);
        assert!(!text.contains('\x1b'), "{text}");
        for part in [
            "Todo en orden",
            &format!("capas 1 a {half}"),
            "Equipo abcde",
            "12 ms",
            "solo mira",
            "sin datos",
            "completo",
        ] {
            assert!(text.contains(part), "{part} not in {text}");
        }
        assert!(status(colour(Lang::Es), &read).contains('\x1b'));
    }

    #[test]
    fn models_lists_those_of_this_pc_and_counts_the_rest() {
        let row = |label: &str, state, own_files| Row {
            id: label.to_lowercase(),
            label: label.into(),
            bytes: 3 << 30,
            state,
            own_files,
            to_download: 1 << 30,
            needs_network: false,
            running: false,
        };
        let rows = [
            row("Ready", Availability::Ready, true),
            row("Half", Availability::Partial, true),
            // Only a file it shares with another model.
            row("Shared", Availability::Partial, false),
            row("Gone", Availability::Missing, false),
        ];
        let text = models(plain(Lang::Es), "D:\\m", Some(44 << 30), &rows, false);
        assert!(!text.contains('\x1b'), "{text}");
        assert!(text.contains("D:\\m, 44,0 GB libres"), "{text}");
        assert!(text.contains("✓ listo") && text.contains("faltan 1,0 GB"));
        assert!(!text.contains("Shared") && !text.contains("Gone"), "{text}");
        assert!(text.contains("Y 2 más: iamule models --all"), "{text}");
        let all = models(plain(Lang::En), "m", None, &rows, true);
        assert!(all.contains("○ not here") && all.contains("gone"), "{all}");
        // What a file it shares lacks says nothing of a model that is not here.
        assert_eq!(all.matches("missing").count(), 1, "{all}");
        assert!(!all.contains("--all"), "{all}");
        assert!(models(colour(Lang::En), "m", None, &rows, false).contains('\x1b'));
    }
}
