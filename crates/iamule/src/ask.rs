//! `iamule ask`: answer a question with the model the network serves.
//!
//! A node that holds the model generates the answer (it coordinates it) and
//! this machine prints it as it comes, loading nothing of the model. With
//! `--local`, or when no node can coordinate, this machine generates it as
//! before: it keeps the tokenizer, the embedding and the LM head, and every
//! transformer layer runs on other nodes.

use std::borrow::Cow;
use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Result, ensure};
use clap::Args;
use iamule_control::read_level;
use iamule_net::{NodeConfig, PeerId};

use crate::asker::{Asker, Heard, Question, Restart, WholeNetwork, is_left_to_this_machine};
use crate::chain::COVERAGE_WAIT;
use crate::client::{ChatClient, Downloads, Message, new_session, no_chain};
use crate::ladder::Ladder;
use crate::measure::Measured;
use crate::models::ModelId;
use crate::remote::Recomputed;
use crate::screens::{self, Answer, Nobody};
use crate::term::{self, GREY, Term};

#[derive(Args)]
pub struct AskArgs {
    /// The question.
    prompt: String,
    /// Longest answer, in tokens.
    #[arg(long, default_value_t = 200)]
    max_tokens: usize,
    /// Generate the answer on this machine, as before nodes could: it loads the
    /// model's first and last step, its tokenizer and what guesses ahead
    /// (downloading them), and the nodes run only the layers. To compare.
    #[arg(long)]
    pub local: bool,
    /// Append to this file, as one JSON line, where the time of the answer went:
    /// each node's computing and network, and this machine's share. Figures only,
    /// never the text.
    #[arg(long, value_name = "FILE", requires = "local")]
    measure: Option<PathBuf>,
}

impl AskArgs {
    /// The terminal the question is drawn on, only with a person reading both streams:
    /// else each is written as ever, as `--local` always is.
    pub fn screen(&self) -> Option<Term> {
        (!self.local)
            .then(term::stdout)
            .flatten()
            .and_then(|_| term::stderr())
    }
}

/// Asks `model`, or without it the model the network serves.
pub async fn run(
    args: AskArgs,
    config: NodeConfig,
    model: Option<ModelId>,
    assume_yes: bool,
    status_file: &std::path::Path,
) -> Result<()> {
    ensure!(!args.prompt.trim().is_empty(), "the question is empty");
    let screen = args.screen();
    let question = vec![Message {
        role: "user".into(),
        content: args.prompt,
        reasoning_content: None,
        images: Vec::new(),
    }];
    let downloads = Downloads::asking(assume_yes);
    if args.local {
        let level = read_level(status_file);
        ensure!(
            WholeNetwork::of(level).is_some(),
            "--local shares the layers with the whole network, and the saved level is {}",
            level.as_str()
        );
        let client = ChatClient::start(config, model, downloads).await?;
        let measure = args.measure.as_deref();
        return generate_here(&client, model, question, args.max_tokens, measure, None).await;
    }
    let asker = Asker::start(config, model, downloads)?.on_node(status_file);
    let asked = model;
    // Read once: the question keeps the reach it was asked with.
    let reach = asker.reach(asker.level());
    let model = asker
        .model_at(&reach, model, &Ladder::builtin().ids())
        .await;
    match screen {
        Some(term) => {
            let text = term.lang.pick(
                "Buscando quién puede contestar…",
                "Looking for who can answer…",
            );
            eprintln!("  {}", term.paint(GREY, text));
        }
        None => {
            if asked.is_none() {
                eprintln!("Model: {model}, the one the network serves.");
            }
            eprintln!("Looking for nodes that can answer with {model}...");
        }
    }
    let mut stdout = std::io::stdout();
    let terminal = stdout.is_terminal();
    let mut said = false;
    let mut asking_peer = None;
    let mut answer = Answer::default();
    // The last line said is a wait: the next one takes its place.
    let mut waiting = false;
    let mut on = |heard: Heard<'_>| match heard {
        Heard::Text(text) => {
            said = true;
            waiting = false;
            let text = printable(text, terminal);
            match screen {
                Some(term) => {
                    if !answer.started {
                        answer.started = true;
                        eprintln!("\n{}", screens::answering(term, model));
                    }
                    let _ = write!(stdout, "{}", answer.push(&text));
                }
                None => {
                    let _ = write!(stdout, "{text}");
                }
            }
            let _ = stdout.flush();
        }
        other => {
            // The text so far stops mid-line: what is told starts on a line of its own.
            let restarts = matches!(other, Heard::Failed { said: true, .. });
            if restarts {
                eprint!("\n\n");
            }
            match screen {
                Some(term) => {
                    if restarts {
                        answer = Answer::default();
                    }
                    if let Some(line) = screens::heard(term, &other) {
                        let over =
                            std::mem::replace(&mut waiting, matches!(other, Heard::Waiting(_)));
                        if over && waiting && term.colour.is_some() {
                            eprint!("\x1b[A\x1b[2K");
                        }
                        eprintln!("{line}");
                    }
                }
                None => {
                    tell(&asker, &other, &mut asking_peer);
                    // The answer follows, set apart.
                    if matches!(other, Heard::Asking(_)) {
                        eprintln!();
                    }
                }
            }
        }
    };
    let asking = Question {
        model,
        messages: &question,
        max_tokens: Some(args.max_tokens),
        stop: &[],
        // One question, one conversation: give the nodes an id they can keep
        // the caches under, as a chat client does across its turns.
        conversation: Some(new_session()),
    };
    let answered = asker.ask_at(&reach, asking, Restart::Always, &mut on).await;
    let result = match answered {
        Ok(answered) => {
            println!();
            let done = &answered.completion;
            match screen {
                Some(term) => {
                    let seconds = done.stats.elapsed.as_secs_f64();
                    eprintln!("\n{}", screens::answered(term, answer.words, seconds));
                }
                None => eprintln!(
                    "\n{} tokens in {:.1} s ({:.2} tok/s), written by {}",
                    done.stats.tokens,
                    done.stats.elapsed.as_secs_f64(),
                    done.stats.tokens_per_sec(),
                    answered.by
                ),
            }
            Ok(())
        }
        Err(e) if is_left_to_this_machine(&e) => {
            // The level may have been lowered while the network was asked.
            match WholeNetwork::of(asker.again(&reach).level()) {
                None => Err(e),
                Some(all) => {
                    if said && screen.is_none() {
                        eprintln!("\n\n[the answer starts over on this machine]");
                    }
                    match screen {
                        Some(term) => {
                            let text = term.lang.pick(
                                "Nadie más puede escribirla: la escribe este PC.",
                                "Nobody else can write it: this PC does.",
                            );
                            eprintln!("  {}", term.paint(GREY, text));
                        }
                        None => eprintln!(
                            "{e}: this machine writes the answer itself, the nodes running the layers."
                        ),
                    }
                    generate_here(
                        &asker.local(all),
                        Some(model),
                        question,
                        args.max_tokens,
                        None,
                        screen,
                    )
                    .await
                }
            }
        }
        Err(e) => Err(e),
    };
    // On a terminal, nobody answering is explained rather than dumped.
    if let (Some(term), Err(e)) = (screen, &result)
        && let Some(why) = Nobody::of(e)
    {
        eprintln!("{}", screens::nobody(term, why));
        std::process::exit(1);
    }
    result
}

/// Answers `question` with `client`, which generates here: with `model`, or
/// without it the model the network serves. Appends where the time went to `measure`.
/// With `screen`, it says on the terminal only what a person asking needs.
async fn generate_here(
    client: &ChatClient,
    model: Option<ModelId>,
    question: Vec<Message>,
    max_tokens: usize,
    measure: Option<&Path>,
    screen: Option<Term>,
) -> Result<()> {
    let model = match model {
        Some(model) => model,
        None => {
            let model = client.model_now().await;
            eprintln!("Model: {model}, the one the network serves.");
            model
        }
    };
    let drafts = client.drafts_with(model).await?;
    if screen.is_none() {
        eprintln!("Drafting with {drafts}.");
        eprintln!("Looking for nodes serving {model}...");
    }
    let chain = client
        .wait_for_chain(model, COVERAGE_WAIT, |missing| match screen {
            Some(term) => {
                let text = term.lang.pick(
                    "Todavía falta parte del modelo en la red; espero un poco…",
                    "Part of the model is still missing; waiting a little…",
                );
                eprintln!("  {}", term.paint(GREY, text));
            }
            None => eprintln!(
                "  not covered yet: {missing}. Waiting up to {} s for nodes to take it, longer while they take pieces of it...",
                COVERAGE_WAIT.as_secs()
            ),
        })
        .await?
        .map_err(|missing| no_chain(&missing, client.connected()))?;
    match screen {
        Some(term) => eprintln!("\n{}", screens::answering(term, model)),
        None => {
            for (peer, tramo) in &chain {
                let rtt = rtt_ms(client.rtt(peer));
                eprintln!(
                    "  layers {:>2}..{:<2} on {peer} (rtt {rtt})",
                    tramo.layers.start, tramo.layers.end
                );
            }
            eprintln!();
        }
    }
    let mut answer = Answer::default();
    let mut stdout = std::io::stdout();
    let terminal = stdout.is_terminal();
    let mut prepared = client
        .prepare(
            Arc::new(move |_| question.clone()),
            Some(max_tokens),
            Some(model),
        )
        .await?;
    if measure.is_some() {
        prepared = prepared.measured();
    }
    let started = Instant::now();
    let mut first_text = None;
    let done = client
        .complete(
            prepared,
            |text| {
                first_text.get_or_insert_with(|| started.elapsed());
                let text = printable(text, terminal);
                let _ = match screen {
                    Some(_) => write!(stdout, "{}", answer.push(&text)),
                    None => write!(stdout, "{text}"),
                };
                let _ = stdout.flush();
            },
            None,
        )
        .await?;
    println!();
    if let Some(term) = screen {
        let seconds = done.stats.elapsed.as_secs_f64();
        eprintln!("\n{}", screens::answered(term, answer.words, seconds));
        return Ok(());
    }
    eprintln!(
        "\n{} tokens in {:.1} s ({:.2} tok/s{}) through {} node{}{}",
        done.stats.tokens,
        done.stats.elapsed.as_secs_f64(),
        done.stats.tokens_per_sec(),
        if done.stats.drafted > 0 {
            let looked_up = match done.stats.looked_up {
                0 => String::new(),
                n => format!(
                    ", {} of {n} looked up in the conversation",
                    done.stats.looked_up_accepted
                ),
            };
            format!(
                ", {:.0}% of drafts accepted{looked_up}",
                done.stats.acceptance() * 100.0
            )
        } else {
            String::new()
        },
        done.chain.len(),
        if done.chain.len() == 1 { "" } else { "s" },
        // A question asked once is always a new conversation: no news in that.
        if done.recomputed == Some(Recomputed::NotHeld) {
            String::new()
        } else {
            done.recomputed_note()
        }
    );
    if let Some(file) = measure {
        let measured = Measured::of(&done, first_text, |peer| client.rtt(peer));
        eprint!("{}", measured.table());
        measured.append(file)?;
    }
    Ok(())
}

/// The model's text as written to stdout. On a terminal it loses the control characters
/// other than newlines and tabs, with which the node that writes the answer could rewrite
/// lines, the title or the clipboard; redirected, it stays exact.
pub(crate) fn printable(text: &str, terminal: bool) -> Cow<'_, str> {
    let unwanted = |c: char| c.is_control() && c != '\n' && c != '\t';
    if terminal && text.contains(unwanted) {
        text.replace(unwanted, "").into()
    } else {
        text.into()
    }
}

/// Tells on stderr what the network does with a question: whom it asks, who
/// fails, and why the answer waits. `asking` is the peer being asked, if any. The
/// answer's text is left to the caller.
pub(crate) fn tell(asker: &Asker, heard: &Heard<'_>, asking: &mut Option<PeerId>) {
    if let Some(line) = line_for(heard, asking, |peer| asker.rtt(peer)) {
        eprintln!("{line}");
    }
}

/// The line `tell` writes for `heard`, if it says anything. Once the peer asked has
/// failed nobody is being asked: what the asker says next (every coordinator is
/// busy) is no note of that peer.
fn line_for(
    heard: &Heard<'_>,
    asking: &mut Option<PeerId>,
    rtt: impl Fn(&PeerId) -> Option<Duration>,
) -> Option<String> {
    Some(match heard {
        Heard::Asking(peer) => {
            *asking = Some(*peer);
            let rtt = rtt_ms(rtt(peer));
            format!("  asking {peer} (rtt {rtt}) to write the answer")
        }
        Heard::Failed {
            peer,
            why,
            said: true,
        } => {
            *asking = None;
            format!("[{peer} stopped writing the answer ({why}): it starts over]")
        }
        Heard::Failed { peer, why, .. } => {
            *asking = None;
            format!("  {peer} cannot: {why}")
        }
        Heard::Waiting(note) => match asking {
            Some(peer) => format!("  {peer}: {note}"),
            None => format!("  {note}"),
        },
        Heard::Text(_) => return None,
    })
}

/// `11.0 ms`, or `?` if not measured.
fn rtt_ms(rtt: Option<Duration>) -> String {
    rtt.map_or("?".into(), |rtt| {
        format!("{:.1} ms", rtt.as_secs_f64() * 1e3)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_the_asker_says_after_a_failure_names_no_peer() {
        let (peer, rtt) = (PeerId::random(), |_: &PeerId| None);
        let mut asking = None;
        let mut say = |heard: Heard<'_>| line_for(&heard, &mut asking, rtt);
        assert_eq!(
            say(Heard::Asking(peer)).unwrap(),
            format!("  asking {peer} (rtt ?) to write the answer")
        );
        assert_eq!(
            say(Heard::Waiting("loading")).unwrap(),
            format!("  {peer}: loading")
        );
        let failed = Heard::Failed {
            peer,
            why: "no room",
            said: false,
        };
        assert_eq!(say(failed).unwrap(), format!("  {peer} cannot: no room"));
        // The asker's own note, after every candidate failed.
        assert_eq!(
            say(Heard::Waiting("every coordinator is busy")).unwrap(),
            "  every coordinator is busy"
        );
        assert_eq!(say(Heard::Text("hi")), None);
    }

    #[test]
    fn an_answer_on_a_terminal_carries_no_control_characters() {
        assert_eq!(printable("a\x1b[2Jb\r\n\tc", true), "a[2Jb\n\tc");
        // Redirected, it stays exact.
        assert_eq!(printable("a\x1b[2Jb", false), "a\x1b[2Jb");
    }
}
