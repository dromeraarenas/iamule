//! `iamule bench`: how many tokens/s does a pipeline over the network give,
//! with and without speculative decoding and with drafts looked up in the
//! conversation, as the latency per hop grows? A model without a small draft
//! model (GLM) is measured with plain generation and lookups only.

use std::ops::Range;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail, ensure};
use candle_core::Device;
use clap::Args;
use iamule_model::{
    ExpertBank, GgufFile, LOOKUP_MAX, ModelConfig, Stage, StageSpec, generate, generate_lookup,
    generate_pipelined, generate_speculative,
};
use iamule_net::{Gateway, Ledger, Multiaddr, NetEvent, NodeConfig, PeerId, Protocol};
use tokenizers::Tokenizer;
use tokio::sync::mpsc::UnboundedReceiver;
use tokio::time::timeout;
use tracing::{info, warn};

use crate::client::{eos_tokens, new_session, tokenize};
use crate::models::ModelId;
use crate::models_dir;
use crate::node::{self, Held, InjectedRtt};
use crate::peers::PeerTable;
use crate::remote::{Hop, RemoteTarget};
use crate::{engine, llama};
use crate::{memory, models};

const DEFAULT_PROMPTS: [&str; 3] = [
    "Write a Python function `is_prime(n)` that returns True if n is a prime number.\n\n```python\n",
    "The printing press changed Europe because",
    // An answer that copies its prompt, as when editing code: what looking up
    // the conversation is for.
    "Here is a function:\n\n```python\ndef is_prime(n):\n    if n < 2:\n        return False\n    for i in range(2, int(n ** 0.5) + 1):\n        if n % i == 0:\n            return False\n    return True\n```\n\nThe same function again, unchanged:\n\n```python\ndef is_prime(n):\n",
];

#[derive(Args)]
pub struct BenchArgs {
    /// Target model, split across the stages.
    /// [default: the --model-id file, or Qwen3-4B without one; downloaded on first use]
    #[arg(long)]
    model: Option<PathBuf>,
    /// Draft model, run locally by the client. Must share the target's tokenizer.
    /// [default: Qwen3-0.6B, downloaded on first use; none for a model without
    /// a small draft model (GLM), which is measured with plain generation only]
    #[arg(long)]
    draft: Option<PathBuf>,
    /// Tokenizer shared by both models. [default: the model's, downloaded on first use]
    #[arg(long)]
    tokenizer: Option<PathBuf>,
    /// Number of local stages the target is split into.
    #[arg(long, default_value_t = 2)]
    stages: usize,
    /// First N layers with experts: their attention runs on the bench device,
    /// their experts in RAM (like llama.cpp's --n-cpu-moe). Local stages only.
    #[arg(long, default_value_t = 0)]
    cpu_moe: usize,
    /// Use stages started elsewhere with `iamule serve` instead of local ones
    /// (repeatable, in layer order). Their address must end in /p2p/<peer id>.
    #[arg(long = "stage", value_name = "MULTIADDR")]
    remote_stages: Vec<Multiaddr>,
    /// Round trip added per stage call, in ms (local stages only).
    #[arg(long, value_delimiter = ',', default_value = "0,20,50,100")]
    rtt_ms: Vec<u64>,
    /// Tokens to generate per run.
    #[arg(long, default_value_t = 48)]
    tokens: usize,
    /// Draft tokens proposed per target call.
    #[arg(short, default_value_t = 4)]
    k: usize,
    /// Most tokens per call proposed from what the conversation already holds
    /// (prompt lookup, no draft model), measured as a column of its own; 0
    /// makes that column plain generation again.
    #[arg(long, default_value_t = LOOKUP_MAX)]
    lookup: usize,
    /// Prompt to generate from (repeatable). Defaults to one code, one prose and one copying prompt.
    #[arg(long = "prompt")]
    prompts: Vec<String>,
    /// Measured runs per row; the table shows mean ± standard deviation.
    /// One extra run per prompt is made first and discarded (cold caches).
    #[arg(long, default_value_t = 3, value_parser = clap::value_parser!(u32).range(1..))]
    repeat: u32,
}

/// Whether the target runs whole in this process: one local stage, no remote stages, no
/// latency injected, no experts in RAM. Only then can another engine take the model.
fn whole_local(args: &BenchArgs) -> bool {
    args.stages == 1
        && args.remote_stages.is_empty()
        && args.cpu_moe == 0
        && args.rtt_ms.iter().all(|&ms| ms == 0)
}

/// Whether `auto` could run this bench on `llama.dll`, which is what its CUDA package is
/// for: the whole model local and dense. The model is not loaded yet, so a `--model` file
/// is read for its layers and the default one is told by its name.
pub fn fits_llama(args: &BenchArgs, model_id: Option<ModelId>) -> bool {
    whole_local(args)
        && match &args.model {
            Some(path) => ModelConfig::read(path).is_ok_and(|config| config.is_dense()),
            None => !model_id.unwrap_or(ModelId::Qwen3_4b).is_moe(),
        }
}

/// Measures `model_id` (the global `--model-id`) or, without one, Qwen3-4B.
pub async fn run(mut args: BenchArgs, model_id: Option<ModelId>, assume_yes: bool) -> Result<()> {
    ensure!(
        args.lookup <= LOOKUP_MAX,
        "--lookup is at most {LOOKUP_MAX}"
    );
    ensure!(
        args.cpu_moe == 0 || args.remote_stages.is_empty(),
        "--cpu-moe needs local stages; it cannot apply to --stage peers"
    );
    // Files not given on the command line come from the models directory,
    // fetched on first use.
    let id = model_id.unwrap_or(ModelId::Qwen3_4b);
    let target_file = model_id.map_or(models::TARGET, ModelId::file);
    let wanted = [
        (&args.model, Some(target_file)),
        (&args.draft, id.draft()),
        (&args.tokenizer, Some(id.tokenizer())),
    ];
    let defaults: Vec<_> = wanted
        .iter()
        .filter(|(given, _)| given.is_none())
        .filter_map(|(_, file)| *file)
        .collect();
    let fetch_dir = models::default_dir();
    let ready =
        tokio::task::spawn_blocking(move || models::ensure(&fetch_dir, &defaults, assume_yes))
            .await??;
    ensure!(ready, "the benchmark needs those files");
    let [model_path, draft_path, tokenizer_path] = wanted.map(|(given, file)| {
        given
            .clone()
            .or_else(|| file.map(|file| models_dir::locate(&file)))
    });
    let (model_path, tokenizer_path) = (
        model_path.expect("the target has a default"),
        tokenizer_path.expect("the tokenizer has a default"),
    );

    let tokenizer = Tokenizer::from_file(&tokenizer_path)
        .map_err(|e| anyhow!("loading {}: {e}", tokenizer_path.display()))?;
    let eos = eos_tokens(&tokenizer, id);
    let stage_device = iamule_model::stage_device()?;
    let config = ModelConfig::read(&model_path)?;
    // Mamba2 blocks keep no marks (candle) and llama.cpp cannot roll them back:
    // a rejected lookup proposal could not be dropped, so lookup stays at 0.
    if config.mamba2.is_some() {
        args.lookup = 0;
    }
    // A model the ggml trunk cannot build stays on candle even if ggml is loaded.
    let backend = match iamule_model::ggml::get() {
        Some(gpu) if config.fits_ggml_trunk() => format!("{} on {}", gpu.kind().name(), gpu.name()),
        _ => format!("candle on {stage_device:?}"),
    };

    let prompts: Vec<String> = if args.prompts.is_empty() {
        DEFAULT_PROMPTS.iter().map(|p| p.to_string()).collect()
    } else {
        args.prompts.clone()
    };
    // Tokenized once, whichever engine runs them.
    let prompt_ids = prompts
        .into_iter()
        .map(|prompt| tokenize(&tokenizer, &prompt).map(|ids| (prompt, ids)))
        .collect::<Result<Vec<_>>>()?;
    // llama.cpp's own greedy decoder runs the same bench loops when the whole model is
    // local on a ready CUDA GPU (or when IAMULE_ENGINE=llama asks): no candle in the way.
    let asked = engine::asked()?;
    let chosen = engine::choose(
        asked,
        engine::Facts {
            whole_local: whole_local(&args),
            dense: config.is_dense(),
            cuda: stage_device.is_cuda(),
            dll: llama::available(),
        },
    )?;
    // A hybrid model (Qwen3.5/3.6, `qwen35moe`) mixes full-attention and
    // linear-attention blocks. llama.cpp's `llama_memory_seq_rm` cannot roll
    // a linear block's state back, so a rejected lookup proposal would leave
    // the cache inconsistent; lookup stays at 0 for them.
    let lookup = if config.linear.is_some() {
        0
    } else {
        args.lookup
    };
    let llama_engine = if chosen == engine::Engine::Llama {
        let longest = prompt_ids
            .iter()
            .map(|(_, ids)| ids.len())
            .max()
            .unwrap_or(0);
        let n_ctx = llama::context_for(longest, args.tokens, lookup);
        match llama::LlamaSession::new(&model_path, n_ctx) {
            Ok(engine) => Some(engine),
            Err(e) if asked == engine::Asked::Auto => {
                warn!("llama.dll did not load ({e:#}); computing with candle");
                None
            }
            Err(e) => return Err(e),
        }
    } else {
        None
    };
    if let Some(mut target) = llama_engine {
        if draft_path.is_some() {
            warn!(
                "llama.cpp backend: the draft model is not used (no speculative columns); IAMULE_ENGINE=candle or ggml measures them"
            );
        }
        info!("warming up llama.cpp");
        generate(&mut target, &[9707], 2, &[]).await?;
        println!(
            "\ntarget {} ({} layers, llama.cpp backend) · lookup up to {} · {} tokens per run · {} runs per row\n",
            file_name(&model_path),
            config.num_layers,
            lookup,
            args.tokens,
            args.repeat
        );
        for (prompt, ids) in &prompt_ids {
            println!("prompt: {prompt:?} ({} tokens)", ids.len());
            let (reference, _) = generate(&mut target, ids, args.tokens, &eos).await?;
            let text = tokenizer
                .decode(&reference, false)
                .map_err(|e| anyhow!("decoding: {e}"))?;
            println!("  output: {text:?}");
            println!(
                "  {:>9} | {:>13} | {:>13} | {:>9} | {:>14} | same output",
                "RTT/hop", "plain tok/s", "lookup tok/s", "looked up", "calls/token"
            );
            let mut plain_rates = Vec::new();
            let mut lookup_rates = Vec::new();
            let mut same = "yes".to_string();
            let mut last = None;
            for _ in 0..args.repeat {
                let (plain_out, plain) = generate(&mut target, ids, args.tokens, &eos).await?;
                let (lookup_out, lookup) =
                    generate_lookup(&mut target, ids, args.tokens, args.lookup, &eos).await?;
                plain_rates.push(plain.tokens_per_sec());
                lookup_rates.push(lookup.tokens_per_sec());
                if same == "yes" {
                    same = same_output(&plain_out, &lookup_out);
                }
                last = Some((plain, lookup));
            }
            let (plain, lookup) = last.expect("repeat is at least 1");
            let (plain_mean, plain_sd) = mean_sd(&plain_rates);
            let (lookup_mean, lookup_sd) = mean_sd(&lookup_rates);
            println!(
                "  {:>9} | {:>6.2} ± {:<4.2} | {:>6.2} ± {:<4.2} | {:>8.0}% | {:>5.2} → {:>5.2} | {}",
                "real",
                plain_mean,
                plain_sd,
                lookup_mean,
                lookup_sd,
                lookup.acceptance() * 100.0,
                plain.calls_per_token(),
                lookup.calls_per_token(),
                same,
            );
            println!();
        }
        return Ok(());
    }

    let moe_layers = config.num_layers.saturating_sub(config.leading_dense);
    ensure!(
        args.cpu_moe <= moe_layers,
        "--cpu-moe is at most {moe_layers} (the layers with experts of this model)"
    );
    let cut = config.leading_dense + args.cpu_moe;
    let rtt: InjectedRtt = Arc::new(AtomicU64::new(0));

    let model = file_name(&model_path);
    let (chain, bootstrap, rtts) = if args.remote_stages.is_empty() {
        ensure!(args.stages >= 1, "--stages must be at least 1");
        let mut chain = Vec::new();
        let mut addrs = Vec::new();
        for whole in split_layers(config.trunk_len(), args.stages) {
            for layers in split_at_cpu_moe(whole, cut) {
                info!(?layers, "loading local stage");
                let hop_layers = layers.start as u32..layers.end as u32;
                let experts_in_ram = args.cpu_moe > 0 && layers.end <= cut;
                let spec = StageSpec {
                    layers: layers.clone(),
                    embed: false,
                    head: false,
                    experts: if experts_in_ram {
                        0..0
                    } else {
                        0..config.expert_count as u32
                    },
                };
                let model = Stage::load(&mut GgufFile::open(&model_path)?, spec, &stage_device)?;
                let mut held = Held::trunk(model);
                if experts_in_ram {
                    let pieces = config.expert_pieces(layers, 0..config.expert_count as u32);
                    held.extra =
                        ExpertBank::load(&mut GgufFile::open(&model_path)?, pieces, &Device::Cpu)?;
                }
                let (node, mut events) = iamule_net::spawn(loopback(vec![]))?;
                let addr = listening_addr(&mut events).await?;
                tokio::spawn(node::serve(
                    held,
                    node.clone(),
                    file_name(&model_path),
                    events,
                    rtt.clone(),
                    Arc::new(Mutex::new(PeerTable::new())),
                    Arc::new(memory::Roomy),
                ));
                chain.push(Hop {
                    detached: false,
                    peer: node.peer_id(),
                    layers: hop_layers,
                });
                addrs.push(addr.with(Protocol::P2p(node.peer_id())));
            }
        }
        let rtts = args.rtt_ms.iter().map(|&ms| Some(ms)).collect();
        (chain, addrs, rtts)
    } else {
        let chain = args
            .remote_stages
            .iter()
            .map(|addr| {
                Ok(Hop {
                    detached: false,
                    peer: peer_of(addr)?,
                    // Learned from the stage's announcement below.
                    layers: 0..0,
                })
            })
            .collect::<Result<_>>()?;
        (chain, args.remote_stages.clone(), vec![None])
    };

    info!("loading client: embedding + head of the target, and the draft model if any");
    let ends = StageSpec {
        layers: 0..0,
        embed: true,
        head: true,
        experts: 0..0,
    };
    // Where the client's own share runs (experiments: IAMULE_CLIENT_DEVICE for the
    // target's first and last step, IAMULE_DRAFT_DEVICE for the draft model).
    let ends_device = iamule_model::device_from("IAMULE_CLIENT_DEVICE")?;
    let draft_device = iamule_model::device_from("IAMULE_DRAFT_DEVICE")?;
    let ends = Stage::load(&mut GgufFile::open(&model_path)?, ends, &ends_device)?;
    let mut draft = match &draft_path {
        Some(path) => {
            let config = ModelConfig::read(path)?;
            let spec = StageSpec::full(&config);
            Some(Stage::load(
                &mut GgufFile::open(path)?,
                spec,
                &draft_device,
            )?)
        }
        None => None,
    };

    let mut client_config = loopback(bootstrap);
    if !args.remote_stages.is_empty() {
        // A socket bound to loopback cannot reach stages on other machines.
        client_config.listen = vec![
            "/ip4/0.0.0.0/udp/0/quic-v1".parse()?,
            "/ip4/0.0.0.0/tcp/0".parse()?,
        ];
    }
    let (client, mut events) = iamule_net::spawn(client_config)?;
    let mut chain = chain;
    if args.remote_stages.is_empty() {
        let peers: Vec<PeerId> = chain.iter().map(|hop| hop.peer).collect();
        wait_connected(&mut events, &peers).await?;
    } else {
        wait_trunks(&mut events, &model, &mut chain).await?;
    }
    tokio::spawn(async move { while events.recv().await.is_some() {} });

    let session = new_session();
    let mut target = RemoteTarget {
        timing: Default::default(),
        ends: Arc::new(ends),
        stages: client.into(),
        model,
        chain,
        asker: PeerId::random(),
        session,
        finder: None,
        turn: Default::default(),
        mtp: None,
        audit: None,
        seen: Vec::new(),
        whole: Default::default(),
    };

    info!("warming up");
    generate(&mut target, &[9707], 2, &[]).await?;
    if let Some(draft) = &mut draft {
        generate(draft, &[9707], 2, &[]).await?;
    }

    let drafting = match &draft_path {
        Some(path) => format!("draft {} · k={}", file_name(path), args.k),
        None => "no draft model: plain generation only".into(),
    };
    let cpu_moe = if args.cpu_moe == 0 {
        String::new()
    } else {
        format!(" · {} MoE layers with experts in RAM", args.cpu_moe)
    };
    println!(
        "\ntarget {} ({} layers, {backend}, {} stages){cpu_moe} · {drafting} · lookup up to {} · {} tokens per run · {} runs per row\n",
        file_name(&model_path),
        config.num_layers,
        target.chain.len(),
        args.lookup,
        args.tokens,
        args.repeat
    );

    for (prompt, ids) in &prompt_ids {
        println!("prompt: {prompt:?} ({} tokens)", ids.len());
        // Discarded run: pages the weights in and warms the caches for this prompt.
        rtt.store(0, Ordering::Relaxed);
        let (reference, _) = generate(&mut target, ids, args.tokens, &eos).await?;
        let text = tokenizer
            .decode(&reference, false)
            .map_err(|e| anyhow!("decoding: {e}"))?;
        println!("  output: {text:?}");
        let Some(draft) = &mut draft else {
            println!(
                "  {:>9} | {:>13} | {:>13} | {:>9} | {:>14} | same output",
                "RTT/hop", "plain tok/s", "lookup tok/s", "looked up", "calls/token"
            );
            for &ms in &rtts {
                if let Some(ms) = ms {
                    rtt.store(ms, Ordering::Relaxed);
                }
                let (mut plain_rates, mut lookup_rates) = (Vec::new(), Vec::new());
                let mut same = "yes".to_string();
                let mut last = None;
                for _ in 0..args.repeat {
                    let (plain_out, plain) = generate(&mut target, ids, args.tokens, &eos).await?;
                    let (lookup_out, lookup) =
                        generate_lookup(&mut target, ids, args.tokens, args.lookup, &eos).await?;
                    plain_rates.push(plain.tokens_per_sec());
                    lookup_rates.push(lookup.tokens_per_sec());
                    if same == "yes" {
                        same = same_output(&plain_out, &lookup_out);
                    }
                    last = Some((plain, lookup));
                }
                let (plain, lookup) = last.expect("repeat is at least 1");
                let (plain_mean, plain_sd) = mean_sd(&plain_rates);
                let (lookup_mean, lookup_sd) = mean_sd(&lookup_rates);
                println!(
                    "  {:>9} | {:>6.2} ± {:<4.2} | {:>6.2} ± {:<4.2} | {:>8.0}% | {:>5.2} → {:>5.2} | {}",
                    ms.map_or("real".into(), |ms| format!("{ms} ms")),
                    plain_mean,
                    plain_sd,
                    lookup_mean,
                    lookup_sd,
                    lookup.acceptance() * 100.0,
                    plain.calls_per_token(),
                    lookup.calls_per_token(),
                    same,
                );
            }
            println!();
            continue;
        };
        generate_speculative(&mut target, draft, ids, args.tokens, args.k, &eos).await?;
        println!(
            "  {:>9} | {:>13} | {:>13} | {:>13} | {:>7} | {:>8} | {:>13} | {:>9} | {:>22} | same output (spec, lookup)",
            "RTT/hop",
            "plain tok/s",
            "spec tok/s",
            "pipe tok/s",
            "speedup",
            "accepted",
            "lookup tok/s",
            "looked up",
            "calls/token"
        );
        for &ms in &rtts {
            if let Some(ms) = ms {
                rtt.store(ms, Ordering::Relaxed);
            }
            let mut plain_rates = Vec::new();
            let mut spec_rates = Vec::new();
            let mut pipe_rates = Vec::new();
            let mut lookup_rates = Vec::new();
            let mut same = "yes".to_string();
            let mut same_lookup = "yes".to_string();
            let mut last = None;
            // Alternate the modes so thermal drift hits all alike.
            for _ in 0..args.repeat {
                let (plain_out, plain) = generate(&mut target, ids, args.tokens, &eos).await?;
                let (spec_out, spec) =
                    generate_speculative(&mut target, draft, ids, args.tokens, args.k, &eos)
                        .await?;
                let (pipe_out, pipe) =
                    generate_pipelined(&mut target, draft, ids, args.tokens, args.k, &eos).await?;
                let (lookup_out, lookup) =
                    generate_lookup(&mut target, ids, args.tokens, args.lookup, &eos).await?;
                plain_rates.push(plain.tokens_per_sec());
                spec_rates.push(spec.tokens_per_sec());
                pipe_rates.push(pipe.tokens_per_sec());
                lookup_rates.push(lookup.tokens_per_sec());
                if same == "yes" {
                    same = same_output(&plain_out, &spec_out);
                }
                if same == "yes" {
                    same = same_output(&plain_out, &pipe_out);
                }
                if same_lookup == "yes" {
                    same_lookup = same_output(&plain_out, &lookup_out);
                }
                last = Some((plain, spec, pipe, lookup));
            }
            let (plain, spec, _pipe, lookup) = last.expect("repeat is at least 1");
            let (plain_mean, plain_sd) = mean_sd(&plain_rates);
            let (spec_mean, spec_sd) = mean_sd(&spec_rates);
            let (pipe_mean, pipe_sd) = mean_sd(&pipe_rates);
            let (lookup_mean, lookup_sd) = mean_sd(&lookup_rates);
            println!(
                "  {:>9} | {:>6.2} ± {:<4.2} | {:>6.2} ± {:<4.2} | {:>6.2} ± {:<4.2} | {:>6.2}x | {:>7.0}% | {:>6.2} ± {:<4.2} | {:>8.0}% | {:>5.2} → {:>5.2} → {:>5.2} | {}, {}",
                ms.map_or("real".into(), |ms| format!("{ms} ms")),
                plain_mean,
                plain_sd,
                spec_mean,
                spec_sd,
                pipe_mean,
                pipe_sd,
                spec_mean / plain_mean,
                spec.acceptance() * 100.0,
                lookup_mean,
                lookup_sd,
                lookup.acceptance() * 100.0,
                plain.calls_per_token(),
                spec.calls_per_token(),
                lookup.calls_per_token(),
                same,
                same_lookup,
            );
        }
        println!();
    }
    Ok(())
}

/// Splits `n` layers into `parts` contiguous ranges of near-equal size.
fn split_layers(n: usize, parts: usize) -> Vec<Range<usize>> {
    (0..parts)
        .map(|i| i * n / parts..(i + 1) * n / parts)
        .collect()
}

/// Splits a stage at `cut`, the first layer whose experts stay in RAM. A stage
/// wholly on one side stays as it is; empty pieces never reach a node.
fn split_at_cpu_moe(layers: Range<usize>, cut: usize) -> Vec<Range<usize>> {
    if layers.start >= cut || layers.end <= cut {
        return vec![layers];
    }
    vec![layers.start..cut, cut..layers.end]
}

/// Mean and sample standard deviation (0 for a single sample).
fn mean_sd(xs: &[f64]) -> (f64, f64) {
    let n = xs.len() as f64;
    let mean = xs.iter().sum::<f64>() / n;
    if xs.len() < 2 {
        return (mean, 0.0);
    }
    let var = xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
    (mean, var.sqrt())
}

fn same_output(plain: &[u32], spec: &[u32]) -> String {
    match plain.iter().zip(spec).position(|(a, b)| a != b) {
        None if plain.len() == spec.len() => "yes".into(),
        None => format!("no (lengths {} vs {})", plain.len(), spec.len()),
        Some(i) => format!("no (diverges at token {i})"),
    }
}

pub(crate) fn loopback(bootstrap: Vec<Multiaddr>) -> NodeConfig {
    NodeConfig {
        listen: vec!["/ip4/127.0.0.1/udp/0/quic-v1".parse().unwrap()],
        bootstrap,
        mdns: false,
        dht_server: false,
        keypair: None,
        holdings: None,
        nat: false,
        upnp: false,
        amino: Vec::new(),
        gateway: Gateway::Off,
        external: Vec::new(),
        remembered: Vec::new(),
        amino_budget: None,
        ledger: Ledger::default(),
        piece_ledger: Ledger::default(),
    }
}

fn peer_of(addr: &Multiaddr) -> Result<PeerId> {
    addr.iter()
        .find_map(|p| match p {
            Protocol::P2p(peer) => Some(peer),
            _ => None,
        })
        .with_context(|| format!("{addr} does not end in /p2p/<peer id>"))
}

pub(crate) async fn listening_addr(events: &mut UnboundedReceiver<NetEvent>) -> Result<Multiaddr> {
    timeout(Duration::from_secs(10), async {
        while let Some(event) = events.recv().await {
            if let NetEvent::Listening(addr) = event {
                return Ok(addr);
            }
        }
        bail!("node stopped before listening")
    })
    .await?
}

pub(crate) async fn wait_connected(
    events: &mut UnboundedReceiver<NetEvent>,
    peers: &[PeerId],
) -> Result<()> {
    let mut missing: Vec<PeerId> = peers.to_vec();
    timeout(Duration::from_secs(30), async {
        while !missing.is_empty() {
            match events.recv().await {
                Some(NetEvent::PeerConnected(peer)) => missing.retain(|p| *p != peer),
                Some(_) => {}
                None => bail!("client node stopped"),
            }
        }
        Ok(())
    })
    .await
    .map_err(|_| anyhow!("could not connect to every stage within 30 s"))?
}

/// Fills in the layers of each hop from what its node announces: one trunk tramo of
/// `model`.
async fn wait_trunks(
    events: &mut UnboundedReceiver<NetEvent>,
    model: &str,
    chain: &mut [Hop],
) -> Result<()> {
    timeout(Duration::from_secs(30), async {
        while chain.iter().any(|hop| hop.layers.is_empty()) {
            match events.recv().await {
                Some(NetEvent::PeerInfo {
                    peer,
                    holdings: Some(holdings),
                    ..
                }) => {
                    let Some(hop) = chain.iter_mut().find(|hop| hop.peer == peer) else {
                        continue;
                    };
                    ensure!(
                        holdings.model == model,
                        "stage {peer} serves {}, not {model}",
                        holdings.model
                    );
                    let mut trunks = holdings.tramos.iter().filter(|t| t.trunk);
                    match (trunks.next(), trunks.next()) {
                        (Some(t), None) => hop.layers = t.layers.clone(),
                        _ => bail!("stage {peer} does not serve one run of layers"),
                    }
                }
                Some(_) => {}
                None => bail!("client node stopped"),
            }
        }
        Ok(())
    })
    .await
    .map_err(|_| anyhow!("not every stage said which layers it serves within 30 s"))?
}

fn file_name(path: &std::path::Path) -> String {
    path.file_name().map_or_else(
        || path.display().to_string(),
        |n| n.to_string_lossy().into_owned(),
    )
}

#[cfg(test)]
mod tests {
    use clap::Parser;

    use super::*;

    fn args(flags: &[&str]) -> BenchArgs {
        #[derive(Parser)]
        struct Cli {
            #[command(flatten)]
            args: BenchArgs,
        }
        Cli::parse_from(std::iter::once("bench").chain(flags.iter().copied())).args
    }

    #[test]
    fn only_one_local_stage_without_latency_is_the_whole_model() {
        assert!(whole_local(&args(&["--stages", "1", "--rtt-ms", "0"])));
        assert!(!whole_local(&args(&["--stages", "2", "--rtt-ms", "0"])));
        assert!(!whole_local(&args(&["--stages", "1", "--rtt-ms", "0,20"])));
        assert!(!whole_local(&args(&[
            "--stages",
            "1",
            "--rtt-ms",
            "0",
            "--cpu-moe",
            "1"
        ])));
        assert!(!whole_local(&args(&[
            "--stages",
            "1",
            "--rtt-ms",
            "0",
            "--stage",
            "/ip4/127.0.0.1/tcp/1/p2p/12D3KooWGzBkPj7sJ6oYgqYzGbcJzSSkGVAaLHmHcFLkV9pZp1Lh",
        ])));
        // The default table (0,20,50,100 ms) measures the network: candle.
        assert!(!whole_local(&args(&["--stages", "1"])));
    }

    #[test]
    fn layers_split_evenly_and_cover_everything() {
        assert_eq!(split_layers(36, 2), vec![0..18, 18..36]);
        assert_eq!(split_layers(36, 4), vec![0..9, 9..18, 18..27, 27..36]);
        assert_eq!(split_layers(28, 3), vec![0..9, 9..18, 18..28]);
    }

    #[test]
    fn cpu_moe_splits_only_the_stage_that_crosses_the_cut() {
        assert_eq!(split_at_cpu_moe(0..4, 0), vec![0..4]);
        assert_eq!(split_at_cpu_moe(0..4, 4), vec![0..4]);
        assert_eq!(split_at_cpu_moe(0..4, 2), vec![0..2, 2..4]);
        assert_eq!(split_at_cpu_moe(2..6, 2), vec![2..6]);
        assert_eq!(split_at_cpu_moe(2..6, 4), vec![2..4, 4..6]);
        assert_eq!(split_at_cpu_moe(2..6, 6), vec![2..6]);
    }

    #[test]
    fn mean_and_sample_deviation() {
        assert_eq!(mean_sd(&[4.0]), (4.0, 0.0));
        let (mean, sd) = mean_sd(&[2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]);
        assert_eq!(mean, 5.0);
        assert!((sd - 2.138).abs() < 1e-3, "{sd}");
    }

    #[test]
    fn reports_where_outputs_diverge() {
        assert_eq!(same_output(&[1, 2, 3], &[1, 2, 3]), "yes");
        assert_eq!(
            same_output(&[1, 2, 3], &[1, 5, 3]),
            "no (diverges at token 1)"
        );
        assert_eq!(same_output(&[1, 2], &[1, 2, 3]), "no (lengths 2 vs 3)");
    }
}
