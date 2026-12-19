//! `iamule test`: is generating through the network faster than on this machine?
//!
//! Runs the same prompt several ways and writes a report to send back:
//! entirely on this machine; through each reachable node that serves the whole
//! model, this machine generating (it keeps only the embedding and the LM head,
//! as `--local` does), plainly and with speculative decoding; and asking the
//! network, a node that coordinates the model generating it all (as `ask` and
//! `api` do). A model without a small draft model (GLM), or `-k 0`, is
//! measured with plain generation only.

use std::fmt::Write as _;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{Result, ensure};
use clap::Args;
use iamule_model::{
    GenStats, GgufFile, ModelConfig, Stage, StageSpec, generate, generate_pipelined,
    generate_speculative,
};
use iamule_net::{NodeConfig, NodeHandle, PeerId};

use crate::asker::{Asker, Heard, Question, Restart};
use crate::chain::{COVERAGE_WAIT, ChainFinder, first_only};
use crate::client::{
    DISCOVERY, Downloads, Message, eos_tokens, join_as_client, load_ends, load_tokenizer,
    new_session, tokenize,
};
use crate::manifest::Manifest;
use crate::memory;
use crate::models::{self, ModelId};
use crate::node::lock;
use crate::peers::describe;
use crate::remote::{Hop, RemoteTarget, Replaying, Timing, hops};

const PROMPT: &str = "Write a Python function `is_prime(n)` that returns True if n is a prime number.\n\n```python\n";
const REPORT_FILE: &str = "iamule-report.txt";
/// Differences smaller than this between two single runs mean nothing.
const NOISE: f64 = 0.10;
/// Draft tokens the pipelined mode may propose while one call is in flight.
const PIPELINE_AHEAD: usize = 8;

#[derive(Args)]
pub struct TestArgs {
    /// Tokens to generate per run.
    #[arg(long, default_value_t = 48)]
    tokens: usize,
    /// Draft tokens per round in the speculative runs (0: plain generation only,
    /// as for a model without a small draft model).
    #[arg(short, default_value_t = 4)]
    k: usize,
    /// Measure at most this many nodes, nearest first.
    #[arg(long, default_value_t = 6)]
    max_nodes: usize,
}

struct NodeResult {
    /// The node measured, or the chain of them.
    who: String,
    rtt: Option<Duration>,
    outcome: Result<(GenStats, GenStats, GenStats, bool), String>,
    /// Where the time went, one line per mode.
    breakdown: Vec<String>,
}

/// The answer of the network asked as `ask` asks it: a node generates it all.
struct Coordinated {
    /// The node that coordinated it.
    by: String,
    /// From asking to the last word: the tokens over all of that time.
    stats: GenStats,
}

/// One thing to measure: a name for the report, the latency to it, the nodes
/// to go through, and how to choose them again if they are not fixed.
type Run = (String, Option<Duration>, Vec<Hop>, Option<ChainFinder>);

/// Whether the whole model, loaded on this machine, stays within the memory a
/// node may take here: `factor` real bytes per byte of the file.
fn fits_here(file_bytes: u64, factor: f64, budget: u64) -> bool {
    file_bytes as f64 * factor <= budget as f64
}

pub async fn run(
    mut args: TestArgs,
    config: NodeConfig,
    model_id: ModelId,
    own_node: Option<PeerId>,
    assume_yes: bool,
    status_file: &Path,
) -> Result<()> {
    let dir = models::default_dir();
    let fetch_dir = dir.clone();
    let draft_file = model_id.draft().filter(|_| args.k > 0);
    if draft_file.is_none() {
        eprintln!("{}", plain_only_note(model_id, args.k));
        args.k = 0;
    }
    let files: Vec<_> = draft_file
        .into_iter()
        .chain([model_id.tokenizer()])
        .collect();
    let ready = tokio::task::spawn_blocking(move || models::ensure(&fetch_dir, &files, assume_yes))
        .await??;
    ensure!(ready, "the test needs those files");

    let tokenizer = load_tokenizer(&dir, model_id)?;
    let prompt = tokenize(&tokenizer, PROMPT)?;
    let eos = eos_tokens(&tokenizer, model_id);

    // The local run needs the whole model in this machine's memory.
    let first = model_id.file();
    let files = model_id.files();
    let bytes: u64 = files.iter().map(|f| f.size).sum();
    let name = Manifest::builtin(model_id).model.clone();
    // This machine's own share runs on its GPU, if it has one.
    let device = iamule_model::stage_device()?;
    let (factor, budget) = match iamule_model::gpu_memory(&device)? {
        Some((free, _)) => (
            memory::DEFAULT_FACTOR_GPU,
            (free as f64 * memory::SHARE) as u64,
        ),
        None => (
            match model_id.is_moe() {
                true => memory::DEFAULT_FACTOR_MOE,
                false => memory::DEFAULT_FACTOR_DENSE,
            },
            memory::target(memory::free_ram()?, memory::own_ram()?),
        ),
    };
    let fits = fits_here(bytes, factor, budget);
    let whole_file = fits && {
        let fetch_dir = dir.clone();
        tokio::task::spawn_blocking(move || models::ensure(&fetch_dir, files, assume_yes)).await??
    };

    eprintln!("Loading the models...");
    let mut draft = match draft_file {
        Some(file) => {
            let path = dir.join(file.name);
            let config = ModelConfig::read(&path)?;
            let spec = StageSpec::full(&config);
            Some(Stage::load(&mut GgufFile::open(&path)?, spec, &device)?)
        }
        None => None,
    };

    // The local run, if any: what it generated and how fast.
    let (ends, model, local) = if whole_file {
        let model_path = dir.join(first.name);
        let model = ModelConfig::read(&model_path)?;
        let mut file = GgufFile::open(&model_path)?;
        let mut local = Stage::load(&mut file, StageSpec::full(&model), &device)?;
        eprintln!("1/3  This machine alone...");
        generate(&mut local, &prompt, 4, &eos).await?; // pages the weights in
        let (reference, stats) = generate(&mut local, &prompt, args.tokens, &eos).await?;
        eprintln!("     {:.2} tok/s", stats.tokens_per_sec());
        (local, model, Some((reference, stats)))
    } else {
        eprintln!("1/3  This machine alone: skipped, the model is too big to load here whole.");
        let loaded = tokio::task::spawn_blocking(move || load_ends(model_id, assume_yes)).await??;
        let Some((ends, model)) = loaded else {
            anyhow::bail!("the test needs the model's first and last step");
        };
        (ends, model, None)
    };
    if let Some(draft) = &mut draft {
        generate(draft, &prompt, 4, &eos).await?;
    }
    let local_note = if fits {
        "not measured (the whole model file is not on this machine)".to_string()
    } else {
        format!(
            "not measured: the model ({} on disk, about {} loaded) does not fit in the memory              this machine can spare ({})",
            models::human(bytes),
            models::human((bytes as f64 * factor) as u64),
            models::human(budget)
        )
    };

    // Nodes are looked for only now, with the processor idle: connections made
    // before a long local run would have gone stale by the time they are used.
    eprintln!("     looking for nodes...");
    let (node, peers) = join_as_client(config)?;
    tokio::time::sleep(DISCOVERY).await;
    let finder = ChainFinder::of_config(peers.clone(), model_id, name.clone(), &model);
    // Nodes holding the whole model, nearest first. The node this machine
    // itself runs is skipped: going through it would only measure loopback.
    let mut nodes: Vec<(PeerId, Option<Duration>)> = lock(&peers)
        .peers()
        .filter(|(peer, entry)| {
            Some(**peer) != own_node
                && matches!(&entry.holdings, Some(Some(h))
                    if h.model == name && finder.holds_whole(h))
        })
        .map(|(peer, entry)| (*peer, entry.rtt))
        .collect();
    nodes.sort_by_key(|(peer, rtt)| (rtt.unwrap_or(Duration::MAX), peer.to_string()));
    let skipped = nodes.len().saturating_sub(args.max_nodes);
    nodes.truncate(args.max_nodes);

    // What to measure: each node that holds the whole model or, when none
    // does, the chain of nodes that covers it between them.
    let mut runs: Vec<Run> = nodes
        .iter()
        .map(|(peer, rtt)| {
            let hop = Hop {
                detached: false,
                peer: *peer,
                layers: 0..model.num_layers as u32,
            };
            (peer.to_string(), *rtt, vec![hop], None)
        })
        .collect();
    let mut uncovered = None;
    if runs.is_empty() {
        let found = finder
            .wait(
                COVERAGE_WAIT,
                Duration::ZERO,
                first_only(|missing| {
                    eprintln!(
                        "     not covered yet: {missing}. Waiting up to {} s, longer while nodes take pieces of it...",
                        COVERAGE_WAIT.as_secs()
                    );
                }),
            )
            .await;
        match found {
            Ok(chain) => {
                let table = lock(&peers);
                let rtt = chain.iter().filter_map(|(peer, _)| table.rtt(peer)).max();
                let who: Vec<String> = chain
                    .iter()
                    .map(|(peer, t)| {
                        format!("{peer} (layers {}..{})", t.layers.start, t.layers.end)
                    })
                    .collect();
                let who = format!("chain of {}: {}", chain.len(), who.join(" -> "));
                runs.push((who, rtt, hops(&chain), Some(finder.clone())));
            }
            Err(missing) => uncovered = Some(missing.to_string()),
        }
    }
    let connected = lock(&peers).peers().count();
    let mut seen: Vec<String> = lock(&peers)
        .peers()
        .map(|(peer, entry)| {
            let what = match &entry.holdings {
                Some(holdings) if entry.holds_something() => describe(holdings.as_ref()),
                Some(_) => "serves nothing".into(),
                None => "has not said what it holds yet".into(),
            };
            let own = if Some(*peer) == own_node {
                " (this machine)"
            } else {
                ""
            };
            format!("{peer}  {what}{own}")
        })
        .collect();
    seen.sort();

    eprintln!(
        "2/3  Through the network, this machine generating: {} to measure ({connected} connected)...",
        runs.len()
    );
    let reference = local.as_ref().map(|(tokens, _)| tokens.as_slice());
    let mut results = Vec::new();
    let ends = Arc::new(ends);
    for (who, rtt, chain, finder) in runs {
        let (outcome, breakdown) = measure(
            ends.clone(),
            draft.as_mut(),
            &node,
            &name,
            chain,
            finder,
            &prompt,
            &eos,
            &args,
            reference,
        )
        .await;
        match &outcome {
            Ok((plain, ..)) if draft.is_none() => {
                eprintln!("     {who}: {:.2} tok/s plain", plain.tokens_per_sec())
            }
            Ok((plain, spec, pipe, _)) => eprintln!(
                "     {who}: {:.2} tok/s plain, {:.2} speculative, {:.2} pipelined",
                plain.tokens_per_sec(),
                spec.tokens_per_sec(),
                pipe.tokens_per_sec()
            ),
            Err(e) => eprintln!("     {who}: failed ({e})"),
        }
        results.push(NodeResult {
            who,
            rtt,
            outcome,
            breakdown,
        });
    }

    eprintln!("3/3  Asking the network, a node generating...");
    let asker = Asker::new(node.clone(), peers.clone(), Some(model_id), Downloads::No);
    let coordinated = coordinated(&asker, model_id, args.tokens, own_node).await;
    match &coordinated {
        Ok(c) => eprintln!(
            "     {:.2} tok/s, written by {}",
            c.stats.tokens_per_sec(),
            c.by
        ),
        Err(e) => eprintln!("     failed ({e})"),
    }

    let report = render_report(&Report {
        machine: &machine_info(),
        own_node,
        model: &name,
        layers: model.num_layers,
        args: &args,
        local: local.as_ref().map(|(_, stats)| stats),
        local_note: &local_note,
        connected,
        skipped,
        uncovered: uncovered.as_deref(),
        results: &results,
        coordinated: Some(&coordinated),
        seen: &seen,
        node_status: crate::peers::read_status(status_file).ok(),
    });
    println!("\n{report}");
    match std::fs::write(REPORT_FILE, &report) {
        Ok(()) => eprintln!(
            "Report saved to {}. Please send that file back.",
            Path::new(REPORT_FILE)
                .canonicalize()
                .map_or(REPORT_FILE.into(), |p| p
                    .display()
                    .to_string()
                    .trim_start_matches(r"\\?\")
                    .to_string())
        ),
        Err(e) => eprintln!("Could not save the report ({e}); please copy the text above."),
    }
    Ok(())
}

/// The prompt answered by `model` as `ask` asks it, `tokens` of it: a node
/// coordinates it, maybe `own_node`. A first short answer has it load what that takes.
async fn coordinated(
    asker: &Asker,
    model: ModelId,
    tokens: usize,
    own_node: Option<PeerId>,
) -> Result<Coordinated, String> {
    let question = [Message {
        role: "user".into(),
        content: PROMPT.into(),
        reasoning_content: None,
    }];
    // Says what the network does, not the text of the answer.
    let mut asking = None;
    let mut tell_heard = |heard: Heard<'_>| crate::ask::tell(asker, &heard, &mut asking);
    let ask = |tokens| Question {
        model,
        messages: &question,
        max_tokens: Some(tokens),
        stop: &[],
        conversation: None,
    };
    let failed = |e: anyhow::Error| format!("{e:#}");
    // Warm-up: the coordinator loads what it needs the first time.
    let warm_up = asker.ask(ask(2), Restart::Always, &mut tell_heard);
    warm_up.await.map_err(failed)?;
    let answered = asker.ask(ask(tokens), Restart::Always, &mut tell_heard);
    let answered = answered.await.map_err(failed)?;
    // Unlike the runs through the nodes, which leave it out.
    let own = if Some(answered.by) == own_node {
        " (this PC's node)"
    } else {
        ""
    };
    Ok(Coordinated {
        by: format!("{}{own}", answered.by),
        stats: answered.completion.stats,
    })
}

/// Why the test measures plain generation only, for a model without a small
/// draft model or when asked for `k` 0 draft tokens.
fn plain_only_note(model: ModelId, k: usize) -> String {
    if k == 0 {
        return "-k 0: plain generation only.".into();
    }
    format!("{model} has no small draft model: plain generation only.")
}

/// Plain, speculative and pipelined generation through one chain. The outputs
/// must equal `reference` (the local run) or, without one, each other. Without
/// a draft only the plain run is made, and stands for the other two.
#[allow(clippy::too_many_arguments)]
async fn measure(
    ends: Arc<Stage>,
    draft: Option<&mut Stage>,
    node: &NodeHandle,
    model: &str,
    chain: Vec<Hop>,
    finder: Option<ChainFinder>,
    prompt: &[u32],
    eos: &[u32],
    args: &TestArgs,
    reference: Option<&[u32]>,
) -> (
    Result<(GenStats, GenStats, GenStats, bool), String>,
    Vec<String>,
) {
    let mut target = Replaying::new(RemoteTarget {
        timing: Default::default(),
        ends,
        stages: node.clone().into(),
        model: model.to_string(),
        chain,
        asker: PeerId::random(),
        session: new_session(),
        finder,
        turn: Default::default(),
        mtp: None,
        audit: None,
        seen: Vec::new(),
        whole: Default::default(),
    });
    let mut breakdown = Vec::new();
    let outcome = async {
        generate(&mut target, prompt, 2, eos).await?; // warm-up
        target.inner.timing = Timing::default();
        let (plain_out, plain) = generate(&mut target, prompt, args.tokens, eos).await?;
        breakdown.push(breakdown_line("plain", &target.inner.timing, plain.elapsed));
        let Some(draft) = draft else {
            let same = reference.is_none_or(|local| plain_out == local);
            if !same {
                breakdown.push("plain differs from the local run".into());
            }
            return anyhow::Ok((plain.clone(), plain.clone(), plain, same));
        };
        target.inner.timing = Timing::default();
        let (spec_out, spec) =
            generate_speculative(&mut target, draft, prompt, args.tokens, args.k, eos).await?;
        breakdown.push(breakdown_line(
            "speculative",
            &target.inner.timing,
            spec.elapsed,
        ));
        target.inner.timing = Timing::default();
        let (pipe_out, pipe) =
            generate_pipelined(&mut target, draft, prompt, args.tokens, PIPELINE_AHEAD, eos)
                .await?;
        breakdown.push(breakdown_line(
            "pipelined",
            &target.inner.timing,
            pipe.elapsed,
        ));
        let (reference, against) = match reference {
            Some(local) => (local, "the local run"),
            None => (plain_out.as_slice(), "the plain run"),
        };
        let same = plain_out == reference && spec_out == reference && pipe_out == reference;
        // Say which mode strayed, and where. Feeding tokens in batches rounds
        // differently from one at a time, which can tip the choice between
        // two almost equally likely tokens.
        for (mode, out) in [
            ("plain", &plain_out),
            ("speculative", &spec_out),
            ("pipelined", &pipe_out),
        ] {
            if let Some(at) = out.iter().zip(reference).position(|(a, b)| a != b) {
                breakdown.push(format!(
                    "{mode} differs from {against} from token {} on",
                    at + 1
                ));
            }
        }
        if let Some(why) = target.cause {
            breakdown.push(format!(
                "the nodes were chosen again {} time(s) during the runs (last: {why})",
                target.rebuilds
            ));
        }
        anyhow::Ok((plain, spec, pipe, same))
    }
    .await
    .map_err(|e| format!("{e:#}"));
    (outcome, breakdown)
}

/// Per call to the node: its own computing, the network, and this machine's
/// share (embedding, the output layer and, when speculating, the draft model).
fn breakdown_line(mode: &str, timing: &Timing, elapsed: Duration) -> String {
    let (node, network, here) = timing.per_call_ms(elapsed);
    let node = if timing.node.is_zero() {
        "node computes       ? ms".to_string()
    } else {
        format!("node computes {node:>7.0} ms")
    };
    format!(
        "{mode:<11} {:>3} calls | per call: {node} | network {network:>6.0} ms | this machine {here:>6.0} ms",
        timing.calls
    )
}

/// What the report is written from.
struct Report<'a> {
    machine: &'a str,
    own_node: Option<PeerId>,
    model: &'a str,
    layers: usize,
    args: &'a TestArgs,
    /// The local run, when the model fits on this machine.
    local: Option<&'a GenStats>,
    /// Why there is no local run.
    local_note: &'a str,
    connected: usize,
    skipped: usize,
    /// What the network lacked of the model, if it never covered it.
    uncovered: Option<&'a str>,
    results: &'a [NodeResult],
    /// The network asked, a node generating; `None` if not measured.
    coordinated: Option<&'a Result<Coordinated, String>>,
    seen: &'a [String],
    /// What `iamule status` prints for the node on this PC, if one is running.
    node_status: Option<String>,
}

/// `8.00 tok/s (2.00x, 75% accepted)`: a speed, how it compares with this
/// machine's when that is known, and the share of draft tokens accepted.
fn speed(rate: f64, local: Option<f64>, accepted: Option<f64>) -> String {
    let notes: Vec<String> = [
        local.map(|l| format!("{:.2}x", rate / l)),
        accepted.map(|a| format!("{:.0}% accepted", a * 100.0)),
    ]
    .into_iter()
    .flatten()
    .collect();
    if notes.is_empty() {
        format!("{rate:>6.2} tok/s")
    } else {
        format!("{rate:>6.2} tok/s ({})", notes.join(", "))
    }
}

fn render_report(r: &Report) -> String {
    let mut out = String::new();
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let local_rate = r.local.map(GenStats::tokens_per_sec);
    let _ = writeln!(
        out,
        "IAMule test report (iamule {}, unix time {now})",
        env!("CARGO_PKG_VERSION")
    );
    let _ = writeln!(out, "{}", r.machine);
    let _ = writeln!(
        out,
        "This machine's node: {}",
        r.own_node.map_or("none yet".into(), |p| p.to_string())
    );
    let _ = writeln!(out, "Node on this PC:");
    match &r.node_status {
        Some(status) => {
            let _ = write!(out, "{status}");
        }
        None => {
            let _ = writeln!(out, "no node running on this PC");
        }
    }
    // Without drafting, the speculative and pipelined results are the plain one.
    let plain_only = r.args.k == 0;
    let modes = if plain_only {
        "plain generation only (no draft model)".to_string()
    } else {
        format!(
            "speculative k={} · pipelined ahead={PIPELINE_AHEAD}",
            r.args.k
        )
    };
    let _ = writeln!(
        out,
        "Model: {} ({} layers) · {} tokens per run · {modes}",
        r.model, r.layers, r.args.tokens
    );
    let _ = writeln!(out);
    match local_rate {
        Some(rate) => {
            let _ = writeln!(
                out,
                "This machine alone:   {rate:>6.2} tok/s   ({:.1} ms per layer)",
                1e3 / (rate * r.layers as f64)
            );
        }
        None => {
            let _ = writeln!(out, "This machine alone:   {}", r.local_note);
        }
    }
    let _ = writeln!(
        out,
        "Through the network:  {} node{} connected, {} measured{}",
        r.connected,
        if r.connected == 1 { "" } else { "s" },
        r.results.len(),
        if r.skipped > 0 {
            format!(", {} more not measured", r.skipped)
        } else {
            String::new()
        }
    );
    let mut best: Option<(f64, &str)> = None;
    for result in r.results {
        let rtt = result.rtt.map_or("      ?".into(), |rtt| {
            format!("{:>5.1} ms", rtt.as_secs_f64() * 1e3)
        });
        match &result.outcome {
            Ok((plain, spec, pipe, same)) => {
                let (p, s, q) = (
                    plain.tokens_per_sec(),
                    spec.tokens_per_sec(),
                    pipe.tokens_per_sec(),
                );
                let same = if *same { "yes" } else { "NO" };
                if plain_only {
                    let _ = writeln!(
                        out,
                        "  {}  rtt {rtt}  plain {}  same output: {same}",
                        result.who,
                        speed(p, local_rate, None),
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "  {}  rtt {rtt}  plain {}  speculative {}  pipelined {}  same output: {same}",
                        result.who,
                        speed(p, local_rate, None),
                        speed(s, local_rate, Some(spec.acceptance())),
                        speed(q, local_rate, Some(pipe.acceptance())),
                    );
                }
                for line in &result.breakdown {
                    let _ = writeln!(out, "      {line}");
                }
                let top = p.max(s).max(q);
                if best.is_none_or(|(rate, _)| top > rate) {
                    best = Some((top, &result.who));
                }
            }
            Err(e) => {
                let _ = writeln!(out, "  {}  rtt {rtt}  failed: {e}", result.who);
            }
        }
    }
    if let Some(coordinated) = r.coordinated {
        let _ = match coordinated {
            Ok(c) => {
                let rate = c.stats.tokens_per_sec();
                let against = best.map_or(String::new(), |(best, _)| {
                    format!(
                        ", {:.2}x this machine generating through the nodes",
                        rate / best
                    )
                });
                writeln!(
                    out,
                    "Asking the network:   {} written by {}{against}",
                    speed(rate, local_rate, None),
                    c.by
                )
            }
            Err(e) => writeln!(out, "Asking the network:   failed: {e}"),
        };
    }
    let _ = writeln!(out);
    let verdict = match (best, local_rate, r.uncovered) {
        (None, _, Some(missing)) => {
            format!("Result: the reachable nodes do not serve the whole model: {missing}.")
        }
        (None, Some(_), None) if r.results.is_empty() => {
            "Result: no other node serving the model was reachable, so only the local speed was measured.".to_string()
        }
        (None, _, None) => "Result: no node could be measured.".to_string(),
        (Some((rate, who)), None, _) => format!(
            "Result: this machine cannot run the model alone; the network runs it at {rate:.2} tok/s through {who}."
        ),
        // Single runs differ by several percent from one to the next.
        (Some((rate, who)), Some(local), _) if rate > local * (1.0 + NOISE) => format!(
            "Result: the network is FASTER than this machine: {:.2}x through {who}.",
            rate / local
        ),
        (Some((rate, who)), Some(local), _) if rate < local * (1.0 - NOISE) => format!(
            "Result: this machine alone is faster; the best node ({who}) reaches {:.2}x of its speed.",
            rate / local
        ),
        (Some((rate, who)), Some(local), _) => format!(
            "Result: about the same; the best node ({who}) reaches {:.2}x of this machine's speed, within measurement noise.",
            rate / local
        ),
    };
    let _ = writeln!(out, "{verdict}");
    if !r.seen.is_empty() {
        let _ = writeln!(out, "\nNodes seen:");
        for line in r.seen {
            let _ = writeln!(out, "  {line}");
        }
    }
    out
}

/// CPU, memory and graphics card, for the report. Best effort.
fn machine_info() -> String {
    let cores = std::thread::available_parallelism().map_or(0, |n| n.get());
    let details = if cfg!(windows) {
        let script = "$c=(Get-CimInstance Win32_Processor | Select-Object -First 1).Name.Trim();\
            $r=[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB);\
            $g=(Get-CimInstance Win32_VideoController | ForEach-Object { $_.Name }) -join ', ';\
            \"CPU: $c | RAM: $r GB | GPU: $g\"";
        let mut cmd = std::process::Command::new("powershell");
        cmd.args(["-NoProfile", "-NonInteractive", "-Command", script]);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }
        cmd.output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
            .filter(|s| !s.is_empty())
    } else {
        None
    };
    format!(
        "Machine: {} | {cores} logical cores | {}",
        details.unwrap_or_else(|| "hardware details unavailable".into()),
        std::env::consts::OS
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stats(tokens: usize, secs: f64) -> GenStats {
        GenStats {
            tokens,
            elapsed: Duration::from_secs_f64(secs),
            drafted: 40,
            accepted: 30,
            ..GenStats::default()
        }
    }

    fn report_with(
        local: Option<&GenStats>,
        uncovered: Option<&str>,
        results: &[NodeResult],
    ) -> String {
        let args = TestArgs {
            tokens: 48,
            k: 4,
            max_nodes: 6,
        };
        render_report(&Report {
            machine: "Machine: test",
            own_node: None,
            model: "m.gguf",
            layers: 36,
            args: &args,
            local,
            local_note: "not measured: the model does not fit",
            connected: 3,
            skipped: 0,
            uncovered,
            results,
            coordinated: None,
            seen: &[],
            node_status: None,
        })
    }

    fn report_with_status(node_status: Option<String>) -> String {
        let args = TestArgs {
            tokens: 48,
            k: 4,
            max_nodes: 6,
        };
        render_report(&Report {
            machine: "Machine: test",
            own_node: None,
            model: "m.gguf",
            layers: 36,
            args: &args,
            local: None,
            local_note: "not measured",
            connected: 0,
            skipped: 0,
            uncovered: None,
            results: &[],
            coordinated: None,
            seen: &[],
            node_status,
        })
    }

    fn report(local_secs: f64, results: &[NodeResult]) -> String {
        report_with(Some(&stats(48, local_secs)), None, results)
    }

    #[test]
    fn a_model_too_big_for_this_machine_is_measured_through_the_network_only() {
        let results = [NodeResult {
            who: "chain of 3: a -> b -> c".into(),
            rtt: Some(Duration::from_millis(40)),
            outcome: Ok((stats(48, 12.0), stats(48, 8.0), stats(48, 6.0), true)),
            breakdown: Vec::new(),
        }];
        let text = report_with(None, None, &results);
        assert!(
            text.contains("This machine alone:   not measured: the model does not fit"),
            "{text}"
        );
        assert!(text.contains("plain   4.00 tok/s  speculative"), "{text}");
        assert!(
            text.contains("pipelined   8.00 tok/s (75% accepted)"),
            "{text}"
        );
        assert!(
            text.contains("the network runs it at 8.00 tok/s through chain of 3"),
            "{text}"
        );
        // And when the nodes never covered it, the report says what was missing.
        let text = report_with(None, Some("no node runs layers 24..48"), &[]);
        assert!(
            text.contains("do not serve the whole model: no node runs layers 24..48."),
            "{text}"
        );
    }

    #[test]
    fn the_local_run_needs_the_model_to_fit_in_the_budget() {
        const GB: u64 = 1 << 30;
        assert!(fits_here(2 * GB, 2.5, 5 * GB));
        assert!(!fits_here(2 * GB, 2.5, 5 * GB - 1));
        assert!(!fits_here(18 * GB, 2.5, 11 * GB));
    }

    #[test]
    fn says_when_the_network_is_faster() {
        let peer = PeerId::random();
        let results = [NodeResult {
            who: peer.to_string(),
            rtt: Some(Duration::from_millis(12)),
            outcome: Ok((stats(48, 6.0), stats(48, 4.0), stats(48, 4.0), true)),
            breakdown: Vec::new(),
        }];
        let text = report(12.0, &results);
        assert!(
            text.contains("This machine alone:     4.00 tok/s"),
            "{text}"
        );
        assert!(text.contains("plain   8.00 tok/s (2.00x)"), "{text}");
        assert!(
            text.contains("speculative  12.00 tok/s (3.00x, 75% accepted)"),
            "{text}"
        );
        assert!(
            text.contains(&format!("FASTER than this machine: 3.00x through {peer}")),
            "{text}"
        );
    }

    #[test]
    fn says_when_this_machine_wins_and_reports_failures() {
        let (slow, busy) = (PeerId::random(), PeerId::random());
        let results = [
            NodeResult {
                who: slow.to_string(),
                rtt: None,
                outcome: Ok((stats(48, 24.0), stats(48, 48.0), stats(48, 48.0), false)),
                breakdown: Vec::new(),
            },
            NodeResult {
                who: busy.to_string(),
                rtt: Some(Duration::from_millis(3)),
                outcome: Err("busy".into()),
                breakdown: Vec::new(),
            },
        ];
        let text = report(12.0, &results);
        assert!(text.contains("same output: NO"), "{text}");
        assert!(
            text.contains(&format!("{busy}  rtt   3.0 ms  failed: busy")),
            "{text}"
        );
        assert!(text.contains("this machine alone is faster"), "{text}");
        assert!(text.contains("reaches 0.50x"), "{text}");
    }

    #[test]
    fn small_differences_are_called_noise() {
        let results = [NodeResult {
            who: PeerId::random().to_string(),
            rtt: Some(Duration::from_millis(1)),
            outcome: Ok((stats(48, 12.5), stats(48, 11.5), stats(48, 11.5), true)),
            breakdown: Vec::new(),
        }];
        let text = report(12.0, &results);
        assert!(text.contains("about the same"), "{text}");
        assert!(text.contains("reaches 1.04x"), "{text}");
    }

    #[test]
    fn a_model_without_a_draft_is_measured_plain_only() {
        let args = TestArgs {
            tokens: 48,
            k: 0,
            max_nodes: 6,
        };
        let plain = stats(48, 12.0);
        let results = [NodeResult {
            who: "chain of 5".into(),
            rtt: Some(Duration::from_millis(2)),
            outcome: Ok((plain.clone(), plain.clone(), plain, true)),
            breakdown: Vec::new(),
        }];
        let text = render_report(&Report {
            machine: "Machine: test",
            own_node: None,
            model: "GLM-4.7-Flash-Q4_K_M.gguf",
            layers: 47,
            args: &args,
            local: None,
            local_note: "not measured",
            connected: 5,
            skipped: 0,
            uncovered: None,
            results: &results,
            coordinated: None,
            seen: &[],
            node_status: None,
        });
        assert!(
            text.contains("plain generation only (no draft model)"),
            "{text}"
        );
        assert!(
            text.contains("chain of 5  rtt   2.0 ms  plain   4.00 tok/s  same output: yes"),
            "{text}"
        );
        assert!(!text.contains("speculative"), "{text}");
    }

    #[test]
    fn says_why_only_plain_generation_is_measured() {
        assert_eq!(
            plain_only_note(ModelId::Glm47Flash, 4),
            "glm-4.7-flash has no small draft model: plain generation only."
        );
        assert_eq!(
            plain_only_note(ModelId::Qwen3_30bA3b, 0),
            "-k 0: plain generation only."
        );
    }

    #[test]
    fn the_report_compares_asking_the_network_with_generating_here() {
        let args = TestArgs {
            tokens: 48,
            k: 4,
            max_nodes: 6,
        };
        let results = [NodeResult {
            who: "chain of 2".into(),
            rtt: Some(Duration::from_millis(11)),
            outcome: Ok((stats(48, 12.0), stats(48, 8.0), stats(48, 6.0), true)),
            breakdown: Vec::new(),
        }];
        let asked = Ok(Coordinated {
            by: "node A".into(),
            stats: GenStats {
                tokens: 48,
                elapsed: Duration::from_secs(1),
                ..GenStats::default()
            },
        });
        let failed = Err("no node could coordinate qwen3-4b".to_string());
        let render = |coordinated| {
            render_report(&Report {
                machine: "Machine: test",
                own_node: None,
                model: "m.gguf",
                layers: 36,
                args: &args,
                local: None,
                local_note: "not measured",
                connected: 2,
                skipped: 0,
                uncovered: None,
                results: &results,
                coordinated,
                seen: &[],
                node_status: None,
            })
        };
        let text = render(Some(&asked));
        assert!(
            text.contains("Asking the network:    48.00 tok/s written by node A, 6.00x this machine generating through the nodes"),
            "{text}"
        );
        let text = render(Some(&failed));
        assert!(
            text.contains("Asking the network:   failed: no node could coordinate"),
            "{text}"
        );
    }

    #[test]
    fn says_when_nothing_could_be_compared() {
        assert!(report(12.0, &[]).contains("no other node serving the model was reachable"));
    }

    #[test]
    fn the_report_carries_the_status_of_the_node_on_this_pc() {
        let with = report_with_status(Some(
            "Node X
Reachable: no (waiting)
"
            .into(),
        ));
        assert!(
            with.contains(
                "Node on this PC:
Node X
Reachable: no (waiting)"
            ),
            "{with}"
        );
        let without = report_with_status(None);
        assert!(without.contains("no node running on this PC"), "{without}");
    }
}
