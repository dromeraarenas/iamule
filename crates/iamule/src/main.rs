// In tests, disk tramos are lists of layer ranges, often of one.
#![cfg_attr(test, allow(clippy::single_range_in_vec_init))]

mod activity;
mod admission;
mod agents;
mod api;
mod ask;
mod asker;
mod audio;
mod audit;
mod auto;
mod backends;
mod backlog;
mod bench;
mod brake;
mod bundle;
mod busy;
mod catalogue;
mod chain;
mod choose;
mod client;
mod clients;
mod conversation;
mod coordinate;
mod cuda_libs;
mod cuda_offer;
mod draft_vocab;
mod drain;
mod engine;
mod fixed;
mod follow;
mod image_clean;
mod image_encoder;
mod images;
mod ladder;
mod launch;
mod library;
mod llama;
mod load_progress;
mod local_gguf;
mod local_import;
mod manifest;
mod measure;
mod memory;
mod models;
mod models_dir;
mod node;
#[allow(dead_code)] // Some of what it tells about a page only its tests use.
mod ocr;
mod outward;
mod own_peers;
mod pdf_images;
mod peers;
mod pieces;
mod plan;
mod power;
mod preference;
mod read_media;
mod remembered;
mod remote;
mod review;
mod router;
mod screens;
mod selftest;
mod setup;
mod store;
mod term;
#[cfg(test)]
mod testserver;
mod tools;
mod transcribe;
mod transfers;
mod ui;
mod ui_network;
mod ui_status;
mod update;
#[cfg(all(
    any(windows, target_os = "linux"),
    target_arch = "x86_64",
    not(feature = "cuda")
))]
mod variant;
mod video;
mod vision;
mod whole;

use drain::DRAIN_PATIENCE;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize};
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, anyhow, bail, ensure};
use clap::{Args, Parser, Subcommand};
use iamule_control::{Idle, LoadProgress, Startup, write_startup};
use iamule_model::{ExpertBank, Stage, StageSpec};
use iamule_net::{Gateway, Holdings, Keypair, Ledger, Multiaddr, NetEvent, NodeConfig, Tramo};
use tracing::{info, warn};

use crate::fixed::Weights;
use crate::ladder::{Ceiling, Ladder};
use crate::load_progress::Counted;
use crate::local_gguf::Shelf;
use crate::manifest::Manifest;
use crate::models::ModelId;
use crate::node::Held;
use crate::peers::PeerTable;
use crate::remembered::Remembered;
use crate::store::PieceStore;
use tracing_subscriber::EnvFilter;

/// `iamule --version`: the app's version and the network's, which only moves
/// when nodes of the previous release could no longer follow.
fn version_line() -> &'static str {
    static LINE: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    LINE.get_or_init(|| {
        format!(
            "{} (network {})",
            env!("CARGO_PKG_VERSION"),
            iamule_net::NETWORK_VERSION
        )
    })
}

/// IAMule: join the peer-to-peer network that runs large open-weight LLMs.
#[derive(Parser)]
#[command(version = version_line())]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,
    /// The model to serve, ask or measure. [default: the one the network serves;
    /// glm-4.7-flash for bench, manifest and seed]
    #[arg(long, value_enum, global = true)]
    model_id: Option<ModelId>,
    #[command(flatten)]
    net: NetArgs,
}

#[derive(Subcommand)]
enum Command {
    /// Serve a model to the network. Unless told which part to serve, the node
    /// chooses its pieces itself and follows the memory the PC can spare. Running
    /// `iamule` with no command does this with the default model.
    Serve(ServeArgs),
    /// Ask the model a question; other nodes run its layers.
    Ask(ask::AskArgs),
    /// Serve an OpenAI-compatible API on this machine, answered by the network.
    Api(api::ApiArgs),
    /// Serves a local panel to start and watch the node and the API of this machine.
    Ui(ui::UiArgs),
    /// Measure this machine against the network and write a report to send back.
    Test(selftest::TestArgs),
    /// Show the peers of the node running on this machine and what they serve.
    Status(StatusArgs),
    /// List the models and the folder they are kept in.
    Models(library::ModelsArgs),
    /// Download what this PC needs to serve and ask a model (the global --model-id).
    Download,
    /// Join the network without serving a model.
    Join,
    /// Measure tokens/s through a pipeline of stages, with and without speculative decoding.
    Bench(bench::BenchArgs),
    /// Predict the fastest chain for a described network (nothing is run).
    Plan(plan::PlanArgs),
    /// Update IAMule to the latest release: download it from GitHub, check its signature and install it.
    Update(update::UpdateArgs),
    /// The wizard that asks for the folders and runs the installer (`install.sh` or
    /// `install.ps1`).
    #[command(hide = true)]
    Setup(setup::SetupArgs),
    /// Pin every piece of a model file by SHA-256 and print the manifest as JSON.
    #[command(hide = true)]
    Manifest(manifest::ManifestArgs),
    /// Fill a model's piece store from a complete local copy of it (development).
    #[command(hide = true)]
    Seed(store::SeedArgs),
    /// Calibrate a draft vocabulary on the answers of a model the network serves (development).
    #[command(hide = true)]
    DraftVocab(draft_vocab::DraftVocabArgs),
    /// Lay out the GPU libraries of a release archive (release scripts).
    #[command(hide = true)]
    Bundle(bundle::BundleArgs),
    /// Start the Vulkan driver and print the GPU it finds (run apart by `iamule` itself).
    #[command(hide = true)]
    VulkanProbe,
    /// Check, download or remove llama.cpp's CUDA libraries, for the desktop app.
    #[command(hide = true)]
    CudaLibs(cuda_offer::CudaLibsArgs),
    /// Read a picture, a recording or a video for the desktop app, as JSON lines.
    #[command(hide = true)]
    ReadMedia(read_media::ReadMediaArgs),
}

#[derive(Args)]
struct StatusArgs {
    /// On a terminal, show every detail instead of the summary.
    #[arg(long)]
    verbose: bool,
}

/// Port a node listens on unless told otherwise, so its address is stable.
const DEFAULT_PORT: u16 = 4664;

#[derive(Args, Clone)]
struct NetArgs {
    /// Address to listen on (repeatable). Defaults to QUIC and TCP on every interface.
    #[arg(long = "listen", value_name = "MULTIADDR", global = true)]
    listen: Vec<Multiaddr>,

    /// Peer to dial at startup (repeatable), e.g. /ip4/1.2.3.4/udp/4664/quic-v1.
    /// Peers listed in a `peers.txt` next to the executable are dialed too.
    #[arg(long = "peer", value_name = "MULTIADDR", global = true)]
    peers: Vec<Multiaddr>,

    /// Listen on this port (QUIC and TCP, every interface).
    /// [default: 4664, or a random one if it is taken]
    #[arg(long, global = true, conflicts_with = "listen")]
    port: Option<u16>,

    /// Download missing model files (and CUDA libraries) without asking.
    #[arg(short = 'y', long, global = true)]
    yes: bool,

    /// Don't discover peers on the local network.
    #[arg(long, global = true)]
    no_mdns: bool,

    /// Set by the app, which asks the person: an automatic node does not move up to a
    /// more capable model until they say yes.
    #[arg(long, global = true, hide = true)]
    ask_upgrade: bool,

    /// Don't use the internet to find or reach peers: no public DHT, no UPnP, no relays.
    #[arg(long, global = true)]
    no_internet: bool,

    /// File holding this node's private key; created on first use. The peer id
    /// derives from it, so two nodes on one machine need different files.
    /// [default: identity.key in the user's IAMule config directory]
    #[arg(long, value_name = "FILE", global = true)]
    identity: Option<PathBuf>,

    /// Set from `IAMULE_ISOLATED=1`: no mDNS, no public DHT, no `peers.txt`.
    #[arg(skip)]
    isolated: bool,

    /// Set from `IAMULE_P2P_PORT` when the default listen port is fixed for tests.
    #[arg(skip = DEFAULT_PORT)]
    p2p_port: u16,
}

impl NetArgs {
    /// Applies `IAMULE_ISOLATED` and `IAMULE_P2P_PORT`; values are passed in so tests need not touch the process env.
    fn apply_env(&mut self, isolated: Option<&str>, p2p_port: Option<&str>) -> Result<()> {
        if isolated == Some("1") {
            self.isolated = true;
            self.no_mdns = true;
            self.no_internet = true;
        }
        if let Some(raw) = p2p_port {
            self.p2p_port = raw
                .parse::<u16>()
                .ok()
                .filter(|&p| p != 0)
                .ok_or_else(|| anyhow!("IAMULE_P2P_PORT must be a port number"))?;
        }
        Ok(())
    }

    fn apply_env_from_process(&mut self) -> Result<()> {
        self.apply_env(
            std::env::var("IAMULE_ISOLATED").ok().as_deref(),
            std::env::var("IAMULE_P2P_PORT").ok().as_deref(),
        )
    }

    fn identity_file(&self) -> Result<PathBuf> {
        match &self.identity {
            Some(path) => Ok(path.clone()),
            None => default_identity_path(),
        }
    }

    /// Where a running node mirrors its peer table, for `iamule status`.
    fn status_file(&self) -> Result<PathBuf> {
        Ok(self.identity_file()?.with_extension("status"))
    }

    /// Peers to dial: `--peer` plus the given `peers.txt` paths.
    fn bootstrap_from(&self, files: Vec<PathBuf>) -> Result<Vec<Multiaddr>> {
        let mut bootstrap = self.peers.clone();
        if !self.isolated {
            for file in files {
                let found = read_peers_file(&file)?;
                info!(file = %file.display(), peers = found.len(), "peers file loaded");
                bootstrap.extend(found);
            }
        }
        Ok(bootstrap)
    }

    /// Peers to dial: `--peer` plus every `peers.txt`.
    fn bootstrap(&self) -> Result<Vec<Multiaddr>> {
        self.bootstrap_from(peers_files())
    }

    /// Without internet, the node talks only to the local network and to
    /// `written`, the peers the owner listed.
    fn lan_only(&self, written: Vec<Multiaddr>) -> Option<Vec<Multiaddr>> {
        self.no_internet.then_some(written)
    }

    /// A short-lived node for one command: a fresh identity and random ports,
    /// so it can run next to (and reach) the node already on this machine.
    fn client_config(&self) -> Result<NodeConfig> {
        let mut bootstrap = self.bootstrap()?;
        // Only what the owner wrote: not what the node on this PC knows of.
        let lan_only = self.lan_only(bootstrap.clone());
        bootstrap.push(format!("/ip4/127.0.0.1/udp/{}/quic-v1", self.p2p_port).parse()?);
        // Whoever this machine's node is connected to is worth reaching too.
        bootstrap.extend(peers::known_peers(&self.status_file()?));
        Ok(NodeConfig {
            bootstrap,
            lan_only,
            mdns: !self.no_mdns,
            // Gone in a minute: not worth telling other nodes about.
            dht_server: false,
            // The internet is reached through the node on this PC.
            gateway: Gateway::Use,
            ..NodeConfig::default()
        })
    }

    fn config(self) -> Result<NodeConfig> {
        let identity = self.identity_file()?;
        let keypair = iamule_net::load_or_create_identity(&identity)?;
        info!(file = %identity.display(), "identity loaded");
        let remembered = Remembered::load(&identity.with_extension("nodes"), SystemTime::now());
        let mut config = self.node_config(Some(keypair), remembered.addrs())?;
        config.ledger = Ledger::load(&identity.with_extension("ledger"));
        config.piece_ledger = Ledger::load(&identity.with_extension("pieces.ledger"));
        Ok(config)
    }

    /// The node's configuration, without touching the disk or the network.
    fn node_config(
        &self,
        keypair: Option<Keypair>,
        remembered: Vec<Multiaddr>,
    ) -> Result<NodeConfig> {
        let bootstrap = self.bootstrap()?;
        let mut config = NodeConfig {
            lan_only: self.lan_only(bootstrap.clone()),
            bootstrap,
            mdns: !self.no_mdns,
            keypair,
            remembered,
            gateway: Gateway::Serve,
            ..NodeConfig::default()
        };
        if !self.no_internet {
            config.amino = iamule_net::amino::bootstrap();
            config.upnp = true;
            config.nat = true;
        }
        if let Some(port) = self.port {
            config.listen = listen_on_port(port);
        } else if !self.listen.is_empty() {
            config.listen = self.listen.clone();
        } else if self.p2p_port != DEFAULT_PORT || port_is_free(self.p2p_port) {
            config.listen = listen_on_port(self.p2p_port);
        } else {
            info!(
                "port {} is taken; listening on a random port",
                self.p2p_port
            );
        }
        Ok(config)
    }
}

fn port_is_free(port: u16) -> bool {
    std::net::UdpSocket::bind(("0.0.0.0", port)).is_ok()
        && std::net::TcpListener::bind(("0.0.0.0", port)).is_ok()
}

/// `peers.txt` next to the executable, whether or not it exists. Not the one of the
/// working directory: whoever filled that folder would widen what a local-only node
/// talks to.
fn peers_candidates() -> Vec<PathBuf> {
    let exe = std::env::current_exe().ok();
    let beside_exe = exe.and_then(|exe| exe.parent().map(|dir| dir.join("peers.txt")));
    beside_exe.into_iter().collect()
}

/// The `peers.txt` to read, if there is one. Says once if the working directory has
/// another, which is not read.
fn peers_files() -> Vec<PathBuf> {
    let files: Vec<PathBuf> = peers_candidates()
        .into_iter()
        .filter(|file| file.is_file())
        .collect();
    static SAID: std::sync::Once = std::sync::Once::new();
    let here = std::env::current_dir().map(|dir| dir.join("peers.txt"));
    if let Ok(here) = here
        && here.is_file()
        // Started from its own folder, both are the same file.
        && !files.iter().any(|file| file.canonicalize().ok() == here.canonicalize().ok())
    {
        SAID.call_once(|| {
            eprintln!(
                "{} is ignored: use --peer, or move it next to the iamule program.",
                here.display()
            );
        });
    }
    files
}

/// One multiaddr per line; blank lines and lines starting with `#` are skipped.
fn read_peers_file(path: &std::path::Path) -> Result<Vec<Multiaddr>> {
    let text =
        std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    parse_peers(&text).with_context(|| format!("in {}", path.display()))
}

fn parse_peers(text: &str) -> Result<Vec<Multiaddr>> {
    text.lines()
        .enumerate()
        .map(|(i, line)| (i + 1, line.trim().trim_start_matches('\u{feff}')))
        .filter(|(_, line)| !line.is_empty() && !line.starts_with('#'))
        .map(|(n, line)| {
            line.parse()
                .map_err(|e| anyhow!("line {n}: {line:?} is not a valid address ({e})"))
        })
        .collect()
}

fn listen_on_port(port: u16) -> Vec<Multiaddr> {
    [
        format!("/ip4/0.0.0.0/udp/{port}/quic-v1"),
        format!("/ip4/0.0.0.0/tcp/{port}"),
        format!("/ip6/::/udp/{port}/quic-v1"),
        format!("/ip6/::/tcp/{port}"),
    ]
    .iter()
    .map(|addr| addr.parse().expect("valid multiaddr"))
    .collect()
}

/// `%APPDATA%\iamule\identity.key` on Windows, `$XDG_CONFIG_HOME/iamule/identity.key`
/// (or `~/.config/iamule/identity.key`) elsewhere.
fn default_identity_path() -> Result<PathBuf> {
    iamule_control::default_identity()
}

pub(crate) use iamule_control::write_atomic;

/// Unix seconds now, or 0 if the clock is before 1970: the time is only
/// shown in the panel, it is not worth failing over.
pub(crate) fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |age| age.as_secs())
}

#[derive(Args, Default)]
struct ServeArgs {
    /// The global --model-id. With none of --model, --layers, --experts and --helper
    /// the node chooses its pieces of it itself, downloads them and adjusts them to the
    /// memory the PC can spare (default glm-4.7-flash); with those flags it serves a
    /// fixed part of it, downloading only the pieces of that part (default qwen3-4b).
    #[arg(skip)]
    model_id: Option<ModelId>,
    /// Where the node keeps its pieces, chosen by itself or those of its --layers.
    /// [default: models/<model>/pieces]
    #[arg(long, value_name = "DIR", hide = true)]
    pieces: Option<PathBuf>,
    /// Model file (GGUF) to serve a fixed part of, given by --layers, --experts and
    /// --helper. [default: the pieces of that part of the --model-id model, downloaded
    /// on first use (or taken from a GGUF of it already on this PC)]
    #[arg(long)]
    model: Option<PathBuf>,
    /// Layers to serve, e.g. 0..18. [default: all of them]
    #[arg(long, value_parser = parse_range::<usize>)]
    layers: Option<Range<usize>>,
    /// Experts of those layers to hold, e.g. 0..64. [default: all of them]
    #[arg(long, value_parser = parse_range::<u32>)]
    experts: Option<Range<u32>>,
    /// Hold only experts (no layers of the trunk) and compute them for other
    /// nodes. Needs a model with experts.
    #[arg(long)]
    helper: bool,
    /// Delay added before every reply, in ms, to emulate a distant peer.
    #[arg(long, default_value_t = 0)]
    inject_rtt_ms: u64,
    /// Percent of the free RAM (plus what the node already takes) the node may take,
    /// 30 to 90. [default: IAMULE_RAM_SHARE, else memory-share.txt, else 70]
    #[arg(long, value_name = "PERCENT", value_parser = |v: &str| iamule_control::RAM_LIMITS.parse(v))]
    ram_share: Option<u8>,
    /// Percent of the GPU's free memory (plus what the node already takes there) the
    /// node may take, 50 to 95. [default: IAMULE_GPU_SHARE, else memory-share.txt, else 90]
    #[arg(long, value_name = "PERCENT", value_parser = |v: &str| iamule_control::GPU_LIMITS.parse(v))]
    gpu_share: Option<u8>,
}

/// What a node holds, as the `serve` flags ask for it.
#[derive(Debug, PartialEq)]
struct Share {
    layers: Range<usize>,
    experts: Range<u32>,
    helper: bool,
}

impl Share {
    /// Fills in what the flags leave out and refuses what the model cannot do.
    fn plan(
        num_layers: usize,
        expert_count: usize,
        layers: Option<Range<usize>>,
        experts: Option<Range<u32>>,
        helper: bool,
    ) -> Result<Self> {
        let all_experts = expert_count as u32;
        let layers = layers.unwrap_or(0..num_layers);
        anyhow::ensure!(
            layers.end <= num_layers,
            "--layers {}..{} goes past the model's {} layers",
            layers.start,
            layers.end,
            num_layers
        );
        anyhow::ensure!(
            !helper || all_experts > 0,
            "--helper needs a model with experts; this one is dense"
        );
        let experts = match experts {
            None => 0..all_experts,
            Some(_) if all_experts == 0 => {
                bail!("--experts given, but this model is dense and has no experts")
            }
            Some(experts) => {
                anyhow::ensure!(
                    experts.end <= all_experts,
                    "--experts {}..{} goes past the model's {all_experts} experts",
                    experts.start,
                    experts.end
                );
                experts
            }
        };
        Ok(Self {
            layers,
            experts,
            helper,
        })
    }
}

fn parse_range<T>(s: &str) -> Result<Range<T>>
where
    T: std::str::FromStr + PartialOrd,
    T::Err: std::error::Error + Send + Sync + 'static,
{
    let (start, end) = s
        .split_once("..")
        .ok_or_else(|| anyhow!("expected START..END, e.g. 0..18"))?;
    let range = start.trim().parse()?..end.trim().parse()?;
    anyhow::ensure!(range.start < range.end, "empty range {s}");
    Ok(range)
}

#[tokio::main]
async fn main() -> Result<()> {
    // Double-clicked in Explorer: the app opens and there is no node to start here.
    if launch::open_app_instead() {
        return Ok(());
    }
    let mut cli = Cli::parse();
    cli.net.apply_env_from_process()?;
    if let Ok(ram) = memory::total_ram() {
        iamule_net::limit_frame_memory(ram);
    }
    // Commands that print an answer keep the log out of the way.
    let default_filter = match cli.command {
        // A person is told in their words what the warnings of a question say.
        Some(Command::Ask(ref args)) if args.screen().is_some() => "error",
        Some(
            Command::Ask(_)
            | Command::Api(_)
            | Command::Ui(_)
            | Command::Test(_)
            | Command::Status(_)
            | Command::Setup(_)
            | Command::Models(_)
            | Command::Download
            | Command::CudaLibs(_)
            | Command::ReadMedia(_)
            | Command::Plan(_)
            | Command::Update(_),
        ) => "warn,quinn_udp=error,libp2p_kad=error",
        _ => "info,libp2p_mdns=warn,libp2p_swarm=warn,quinn_udp=error,libp2p_kad=error",
    };
    // A Windows console shows the colours of the log only once asked to.
    let _ = term::stderr();
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| default_filter.into()),
        )
        .with_writer(std::io::stderr)
        .init();
    power::run_at_full_speed();
    cuda_libs::use_libs_dir();
    // Commands that compute get the GPU ready before anything picks the device.
    // `ask` and `api` compute only with `--local`: else a node generates.
    let computes = match &cli.command {
        None | Some(Command::Serve(_) | Command::Test(_) | Command::Bench(_)) => true,
        Some(Command::Ask(args)) => args.local,
        Some(Command::Api(args)) => args.local,
        _ => false,
    };
    let yes = cli.net.yes;
    // The CPU build hands over to the CUDA 12 one when this PC has a GPU for it: to
    // compute, and for `cuda-libs`, whose GPU check only that build can make.
    #[cfg(all(
        any(windows, target_os = "linux"),
        target_arch = "x86_64",
        not(feature = "cuda")
    ))]
    if computes || matches!(cli.command, Some(Command::CudaLibs(_))) {
        tokio::task::spawn_blocking(move || variant::relay_if_any(yes)).await?;
    }
    if computes {
        tokio::task::spawn_blocking(move || cuda_libs::prepare(yes)).await?;
        let _vulkan_ready = tokio::task::spawn_blocking(move || backends::prepare(yes)).await??;
        // `bench` and a node run llama.dll; elsewhere the package is for `IAMULE_ENGINE=ggml`
        // and the old `IAMULE_LLAMA` switch is ignored.
        let (asked, runs) = match &cli.command {
            Some(Command::Bench(args)) => (
                engine::asked()?,
                engine::Runs::Bench {
                    fits: bench::fits_llama(args, cli.model_id),
                },
            ),
            None | Some(Command::Serve(_)) => (engine::asked()?, engine::Runs::Node),
            _ => (
                engine::parse(std::env::var("IAMULE_ENGINE").ok().as_deref(), None)?,
                engine::Runs::Other,
            ),
        };
        if engine::wants_package(runs, asked)? {
            let trunk = engine::wants_trunk(runs, asked);
            tokio::task::spawn_blocking(move || backends::prepare_cuda(yes, asked, trunk))
                .await??;
        }
        if runs == engine::Runs::Node && asked == engine::Asked::Llama {
            anyhow::ensure!(llama::available(), engine::NO_LLAMA_DLL);
            tokio::task::spawn_blocking(llama::check)
                .await?
                .context("IAMULE_ENGINE is llama, but llama.dll does not load")?;
        }
    }

    match cli.command {
        None => {
            if let Some(term) = term::stdout() {
                print!("{}", screens::home(term, cli.model_id));
            }
            let args = ServeArgs {
                model_id: cli.model_id,
                ..ServeArgs::default()
            };
            let result = serve(args, cli.net).await;
            if let Err(e) = &result {
                // Started with a double click, the window would close at once.
                eprintln!("\nError: {e:#}\n\nPress Enter to exit.");
                let _ = std::io::stdin().read_line(&mut String::new());
            }
            result
        }
        Some(Command::Serve(mut args)) => {
            args.model_id = cli.model_id;
            serve(args, cli.net).await
        }
        Some(Command::Join) => join(cli.net, Idle::NotSharing).await,
        Some(Command::Ask(args)) => {
            let config = cli.net.client_config()?;
            ask::run(
                args,
                config,
                cli.model_id,
                cli.net.yes,
                &cli.net.status_file()?,
            )
            .await
        }
        Some(Command::Api(args)) => {
            let config = cli.net.client_config()?;
            let clients = clients::file(&cli.net.identity_file()?);
            let status = cli.net.status_file()?;
            api::run(args, config, cli.model_id, cli.net.yes, clients, status).await
        }
        Some(Command::Ui(args)) => ui::run(args, cli.net.identity_file()?).await,
        Some(Command::Test(args)) => {
            let config = cli.net.client_config()?;
            // The node this machine runs, if any, is left out of the comparison.
            let identity = cli.net.identity_file()?;
            let own_node = identity
                .is_file()
                .then(|| iamule_net::load_or_create_identity(&identity))
                .transpose()?
                .map(|key| key.public().to_peer_id());
            let model = match cli.model_id {
                Some(model) => model,
                None => {
                    let model = client::network_model(cli.net.client_config()?).await?;
                    eprintln!("Model: {model}, the one the network serves.");
                    model
                }
            };
            selftest::run(
                args,
                config,
                model,
                own_node,
                cli.net.yes,
                &cli.net.status_file()?,
            )
            .await
        }
        Some(Command::Status(args)) => {
            let status_file = cli.net.status_file()?;
            match term::stdout().filter(|_| !args.verbose) {
                Some(term) => screens::print_status(term, &status_file),
                None => {
                    print!("{}", library::current_folder_line());
                    print!("{}", peers::read_status(&status_file)?);
                }
            }
            Ok(())
        }
        Some(Command::Models(args)) => match term::stdout().filter(|_| args.is_listing()) {
            Some(term) => {
                let status_file = cli.net.status_file().ok();
                screens::print_models(term, args.all, status_file.as_deref());
                Ok(())
            }
            None => library::run(args, cli.net.yes),
        },
        Some(Command::Download) => library::download(cli.model_id, cli.net.yes),
        Some(Command::CudaLibs(args)) => cuda_offer::run(args),
        Some(Command::ReadMedia(args)) => read_media::run(args),
        Some(Command::Bench(args)) => bench::run(args, cli.model_id, cli.net.yes).await,
        Some(Command::Plan(args)) => plan::run(args),
        Some(Command::Update(args)) => update::run(args, cli.net.yes),
        Some(Command::Setup(args)) => tokio::task::spawn_blocking(move || setup::run(args)).await?,
        Some(Command::Manifest(args)) => manifest::run(args, cli.model_id.unwrap_or_default()),
        Some(Command::Seed(args)) => store::seed(args, cli.model_id.unwrap_or_default()),
        Some(Command::Bundle(args)) => bundle::run(args),
        Some(Command::VulkanProbe) => backends::print_probe(),
        Some(Command::DraftVocab(args)) => {
            let config = cli.net.client_config()?;
            let model = (cli.model_id)
                .context("draft-vocab needs --model-id: the model whose answers calibrate it")?;
            draft_vocab::run(args, config, model, cli.net.yes).await
        }
    }
}

async fn join(net: NetArgs, why: Idle) -> Result<()> {
    let status_file = net.status_file()?;
    review::clear_orphan(&status_file);
    let (node, mut events) = iamule_net::spawn(net.config()?)?;
    info!(peer_id = %node.peer_id(), "IAMule node started");
    let mut table = PeerTable::published(status_file, node.peer_id(), None);
    table.set_startup(Startup::Nothing { why });
    let mut heartbeat = tokio::time::interval(peers::HEARTBEAT);
    loop {
        tokio::select! {
            event = events.recv() => {
                let event = event.context("node stopped")?;
                table.apply(&event);
                // A dropped `StageRequest` tells the peer this node serves no stage.
                if let NetEvent::Listening(addr) = event {
                    info!("listening on {}", with_own_id(addr, node.peer_id()));
                }
            },
            _ = heartbeat.tick() => table.heartbeat(),
            _ = tokio::signal::ctrl_c() => {
                info!("shutting down");
                return Ok(());
            }
        }
    }
}

/// Logs this node's addresses (one per interface and transport, all reported right
/// after start) before the event stream is handed to the node's loop.
async fn show_addresses(
    node: &iamule_net::NodeHandle,
    events: &mut tokio::sync::mpsc::UnboundedReceiver<NetEvent>,
    table: &mut PeerTable,
    what: &str,
) -> Result<()> {
    let announce = tokio::time::sleep(std::time::Duration::from_millis(500));
    tokio::pin!(announce);
    loop {
        tokio::select! {
            event = events.recv() => {
                let event = event.context("node stopped")?;
                table.apply(&event);
                if let NetEvent::Listening(addr) = event {
                    info!("{what} on {}", with_own_id(addr, node.peer_id()));
                }
            },
            _ = &mut announce => return Ok(()),
        }
    }
}

/// `addr` ending in `/p2p/<me>`, as others dial it. An address through a relay
/// already ends that way.
fn with_own_id(addr: Multiaddr, me: iamule_net::PeerId) -> Multiaddr {
    addr.with_p2p(me).unwrap_or_else(|addr| addr)
}

/// Bytes an automatic node may still download: what it may store of the model (the disk
/// budget, never more than the model) beyond what the store already holds.
fn bytes_to_download(model_size: u64, stored: u64, disk_budget: u64) -> u64 {
    disk_budget.min(model_size).saturating_sub(stored)
}

/// Whether an automatic node may download `bytes`: yes when there is nothing to
/// download or `--yes` was given, and otherwise whatever `ask` answers.
fn may_download(
    bytes: u64,
    assume_yes: bool,
    ask: impl FnOnce(u64) -> Result<bool>,
) -> Result<bool> {
    if bytes == 0 || assume_yes {
        return Ok(true);
    }
    ask(bytes)
}

/// A node that chooses what to hold and follows its memory: of `args.model_id`, or
/// without it of the model the person chose by hand (the API saves it beside the
/// identity) or, with none, of the model of the ladder the network can afford. The
/// node follows that choice while it runs: when it changes, it starts over with it.
/// A model lent to a chat counts as chosen by hand until the loan ends.
async fn serve_auto(args: ServeArgs, net: NetArgs) -> Result<()> {
    let choice_file = match args.model_id {
        Some(_) => None,
        None => Some(iamule_control::beside(
            &net.identity_file()?,
            iamule_control::MODEL_FILE,
        )),
    };
    if let Some(file) = &choice_file {
        forget_old_choices(file);
    }
    let mut by_hand = (choice_file.as_deref()).and_then(|file| wanted_model(file, unix_now()));
    loop {
        let round = Round {
            model: args.model_id.or(by_hand),
            by_hand,
            pieces: args.pieces.clone(),
            inject_rtt_ms: args.inject_rtt_ms,
            choice_file: choice_file.clone(),
            net: net.clone(),
        };
        // Each round runs in a runtime of its own: dropping it ends every task and
        // socket of the node, so the next round can listen on the same ports.
        let ended = tokio::task::spawn_blocking(move || {
            let runtime = tokio::runtime::Runtime::new()?;
            let ended = runtime.block_on(round.serve());
            runtime.shutdown_timeout(Duration::from_secs(10));
            ended
        })
        .await??;
        match ended {
            Ended::Stopped => return Ok(()),
            Ended::Chosen(new) => {
                info!(model = ?new, "the chosen model changed: the node starts over with it");
                by_hand = new;
            }
        }
    }
}

/// How a round of an automatic node ended.
enum Ended {
    Stopped,
    /// The person chose another model (`None` is Auto).
    Chosen(Option<ModelId>),
}

/// One run of an automatic node with one model, until it is stopped or the choice changes.
struct Round {
    /// The model to serve: `--model-id`, else the choice by hand; `None` follows the ladder.
    model: Option<ModelId>,
    by_hand: Option<ModelId>,
    pieces: Option<PathBuf>,
    inject_rtt_ms: u64,
    choice_file: Option<PathBuf>,
    net: NetArgs,
}

impl Round {
    async fn serve(self) -> Result<Ended> {
        let Self {
            model,
            by_hand,
            pieces,
            inject_rtt_ms,
            choice_file,
            net,
        } = self;
        let pinned = choice_file.as_deref().and_then(ui_status::chosen_model);
        let lent = is_loan(by_hand, pinned);
        // What the person chose and already has on this PC is consent enough to serve
        // it. A loan downloads nothing whatever else is allowed.
        let yes = net.yes || lent || by_hand.is_some_and(store::is_here);
        // Before anything downloads, so the Downloads screen sees what the node fetches.
        let status_file = net.status_file()?;
        crate::transfers::persist_beside(&status_file, crate::transfers::By::Node);
        write_startup(&status_file, &Startup::Starting);
        review::clear_orphan(&status_file);
        let progress = review::progress_file(&status_file);
        let auto = match model {
            Some(model) => {
                fixed_auto(model, pieces, yes, !lent, by_hand.is_some(), progress).await?
            }
            None => {
                let upgrade_file = if net.ask_upgrade {
                    Some(iamule_control::beside(
                        &net.identity_file()?,
                        iamule_control::UPGRADE_FILE,
                    ))
                } else {
                    None
                };
                ladder_auto(pieces, net.yes, upgrade_file, progress).await?
            }
        };
        let Some((auto, review)) = auto else {
            info!("no download: joining the network without serving");
            return tokio::select! {
                result = join(net, Idle::NoDownload) => result.map(|()| Ended::Stopped),
                new = changed_choice(choice_file, by_hand) => Ok(Ended::Chosen(new)),
            };
        };
        let (node, mut events) = iamule_net::spawn(net.config()?)?;
        let mut table = PeerTable::published(status_file, node.peer_id(), None);
        show_addresses(&node, &mut events, &mut table, "listening").await?;
        info!("ready; press Ctrl+C to stop");
        let rtt = Arc::new(AtomicU64::new(inject_rtt_ms));
        let peers = Arc::new(Mutex::new(table));
        let changed = next_choice(choice_file, by_hand, pinned, peers.clone());
        // Held until the round is over: dropping it stops the reading.
        let _review = review.start(peers.clone());
        tokio::select! {
            _ = auto::serve_auto(auto, node.clone(), events, rtt, peers) => Ok(Ended::Stopped),
            _ = tokio::signal::ctrl_c() => {
                info!("shutting down");
                Ok(Ended::Stopped)
            }
            new = changed => Ok(Ended::Chosen(new)),
        }
    }
}

/// What the person wants this PC to serve now: the pin, else a loan in force, else
/// `None` (Auto). `file` is `MODEL_FILE`.
fn wanted_model(file: &Path, now: u64) -> Option<ModelId> {
    ui_status::chosen_model(file).or_else(|| {
        let loan = iamule_control::read_loan(file, now)?;
        catalogue::find(&loan.id).flatten()
    })
}

/// Whether the model chosen by hand is one on loan: it is not the pinned one.
fn is_loan(by_hand: Option<ModelId>, pinned: Option<ModelId>) -> bool {
    by_hand.is_some() && by_hand != pinned
}

/// What a node does once, when it starts: a PC pinned by an older app goes back to
/// Auto, and no loan survives a restart.
fn forget_old_choices(file: &Path) {
    match iamule_control::release_old_pin(file) {
        Ok(Some(id)) => info!("back to Auto: this PC was pinned to {id}"),
        Ok(None) => {}
        Err(e) => warn!("could not go back to Auto: {e:#}"),
    }
    if let Err(e) = iamule_control::end_loan(file) {
        warn!("could not end the old loan: {e:#}");
    }
}

/// Waits until the model chosen in `file` is no longer `current`, and gives the new
/// one. Never ends without a file (a node of `--model-id`).
///
/// Pinning the model on loan is no new model: the round goes on as the loan started
/// it, downloading nothing, until the node starts again or the choice changes.
async fn changed_choice(file: Option<PathBuf>, current: Option<ModelId>) -> Option<ModelId> {
    let Some(file) = file else {
        return std::future::pending().await;
    };
    loop {
        tokio::time::sleep(std::time::Duration::from_secs(2)).await;
        let now = wanted_model(&file, unix_now());
        if now != current {
            return now;
        }
    }
}

/// Waits until the node is to start over, and gives the model to start with: once the
/// choice changes and, unless it is its owner's order, the turns under way are over (at
/// most [`DRAIN_PATIENCE`]); meanwhile no new one is taken. `pinned` is the pin the round
/// started with.
async fn next_choice(
    file: Option<PathBuf>,
    current: Option<ModelId>,
    pinned: Option<ModelId>,
    peers: Arc<Mutex<PeerTable>>,
) -> Option<ModelId> {
    let Some(file) = file else {
        return std::future::pending().await;
    };
    let drain = node::lock(&peers).drain();
    let lent = is_loan(current, pinned);
    loop {
        let changed = changed_choice(Some(file.clone()), current).await;
        // Pinning, back to Auto by its button and closing the app do not wait: a pin
        // changed, or the loan was taken away (one that lapses keeps its file).
        let ordered = || {
            ui_status::chosen_model(&file) != pinned || (lent && !iamule_control::has_loan(&file))
        };
        if ordered() {
            return changed;
        }
        drain.close();
        node::lock(&peers).publish_startup();
        let deadline = tokio::time::Instant::now() + DRAIN_PATIENCE;
        loop {
            let wanted = wanted_model(&file, unix_now());
            if wanted == current {
                break;
            }
            if ordered() || !drain.busy() || tokio::time::Instant::now() >= deadline {
                return wanted;
            }
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
        // Back to what it serves: it goes on as it was.
        drain.open();
        node::lock(&peers).publish_startup();
    }
}

/// An automatic node of `model` alone, its pieces in `pieces` (or its default
/// store), and the review of its local copy (nothing without `with_ends`); `None`
/// if the owner does not let it download. Without `download` it fetches nothing.
async fn fixed_auto(
    model: ModelId,
    pieces: Option<PathBuf>,
    assume_yes: bool,
    download: bool,
    with_ends: bool,
    progress: PathBuf,
) -> Result<Option<(auto::Auto, review::Review)>> {
    let manifest = Manifest::builtin(model);
    let dir = pieces.unwrap_or_else(|| store::pieces_dir(model));
    let meter: Arc<dyn memory::Meter> = Arc::new(memory::System);
    auto::check_meter(&*meter).context(AUTO_NEEDS_METER)?;
    let gpu = auto_gpu()?;
    let on_gpu = gpu.is_some();
    let store = Arc::new(PieceStore::open(dir.clone(), manifest)?);
    // Never download unasked (as for whole model files).
    let stored = store.disk_bytes();
    let budget = memory::disk_budget(memory::free_disk(&dir)?, stored);
    let size: u64 = manifest.gguf_files().map(|f| f.size).sum();
    let wanted = bytes_to_download(size, stored, budget);
    let (name, shown) = (manifest.model.clone(), dir.display().to_string());
    let ok = tokio::task::spawn_blocking(move || {
        may_download(wanted, assume_yes, |bytes| {
            let size = models::human(bytes);
            if term::spanish() {
                eprintln!(
                    "IAMule descargará hasta {size} de {name} en {shown}: \
                     los trozos que este equipo elija servir."
                );
            } else {
                eprintln!(
                    "IAMule will download up to {size} of {name} into {shown}, \
                     as the pieces this node chooses to serve."
                );
            }
            models::confirm_download()
        })
    })
    .await??;
    if !ok {
        return Ok(None);
    }
    info!(
        model = %manifest.model,
        pieces = %dir.display(),
        on_gpu,
        "this node chooses what to hold by itself and follows the memory the PC can spare"
    );
    // A node chosen by hand holds the whole model, first and last step included:
    // they come from the GGUF the person already has, as for a client.
    let review = review::Review {
        stores: with_ends.then(|| store.clone()).into_iter().collect(),
        shelf: Shelf::here(),
        ladder: None,
        ceiling: None,
        every: review::EVERY,
        progress,
    };
    let auto = auto::Auto {
        served: auto::Served::from_store(manifest, store, download),
        meter,
        gpu,
        timing: auto::Timing::default(),
        watch: None,
        ladder: None,
    };
    Ok(Some((auto, review)))
}

/// The mask of the ladder's rungs a node accepts: all of them if it may download, and
/// otherwise only those whose pieces (`on_disk`, per rung) are all there already.
fn rungs_accepted(may_download: bool, on_disk: &[bool]) -> u8 {
    (0..on_disk.len())
        .filter(|&i| may_download || on_disk[i])
        .fold(0u8, |mask, i| mask | 1 << i)
}

/// The rung an automatic node starts with, holding nothing until it has chosen: the
/// first it accepts, or the least capable while it accepts none.
fn first_rung(accepts: u8, rungs: usize) -> usize {
    (accepts.trailing_zeros() as usize).min(rungs - 1)
}

/// The ceiling a node that asks before moving up starts with: the most capable rung
/// among those with a node piece on disk (`has_pieces`, per rung) and the one the
/// person `accepted`; `usize::MAX` if there is neither, so its first choice is free.
fn upgrade_ceiling(ladder: &Ladder, has_pieces: &[bool], accepted: Option<ModelId>) -> usize {
    let on_disk = has_pieces.iter().position(|&has| has);
    let accepted = accepted.and_then(|id| ladder.rung_of_id(id));
    (on_disk.into_iter().chain(accepted))
        .min()
        .unwrap_or(usize::MAX)
}

/// What `ladder_auto` found of a rung, reading nothing.
#[derive(Debug, Clone, Copy, Default)]
struct Looked {
    /// All a node may serve is stored.
    on_disk: bool,
    /// A local file may bring it.
    candidate: bool,
    /// Something of it is stored or verified.
    verified: bool,
}

/// The ceiling of a node that asks before moving up, before its review: the best of
/// what is verified, what the person `accepted` and what may yet turn out to be on
/// this PC.
fn starting_ceiling(ladder: &Ladder, looked: &[Looked], accepted: Option<ModelId>) -> Ceiling {
    let verified: Vec<bool> = looked.iter().map(|rung| rung.verified).collect();
    let pending = (looked.iter().enumerate())
        .filter(|(_, rung)| rung.candidate && !rung.verified)
        .fold(0u8, |mask, (i, _)| mask | 1 << i);
    Ceiling::new(upgrade_ceiling(ladder, &verified, accepted), pending)
}

/// Raises `ceiling` as the person accepts more capable models in `file`, until the
/// round that reads it is over (each round follows its own).
async fn follow_upgrade(file: PathBuf, ladder: &'static Ladder, ceiling: Weak<Ceiling>) {
    loop {
        tokio::time::sleep(std::time::Duration::from_secs(2)).await;
        let Some(ceiling) = ceiling.upgrade() else {
            return;
        };
        let accepted = ui_status::chosen_model(&file);
        ceiling.hold(upgrade_ceiling(ladder, &[], accepted));
    }
}

/// An automatic node of the ladder (red estable 5.2): it asks once whether it may
/// download the three models. If not, it serves only those whose pieces are all on
/// disk already or are found in a GGUF of the person, and its memory counts only for
/// those; `None` if there is neither. With `upgrade_file`, it moves up past what it
/// has only once accepted there. It reads no GGUF: that is the review it returns.
async fn ladder_auto(
    pieces: Option<PathBuf>,
    assume_yes: bool,
    upgrade_file: Option<PathBuf>,
    progress: PathBuf,
) -> Result<Option<(auto::Auto, review::Review)>> {
    ensure!(
        pieces.is_none(),
        "--pieces needs --model-id: each model of the ladder keeps its own store"
    );
    let meter: Arc<dyn memory::Meter> = Arc::new(memory::System);
    auto::check_meter(&*meter).context(AUTO_NEEDS_METER)?;
    let gpu = auto_gpu()?;
    let ladder = Ladder::builtin();
    let served = (ladder.rungs.iter())
        .map(|rung| {
            let manifest = Manifest::builtin(rung.id);
            let store = PieceStore::open(store::pieces_dir(rung.id), manifest)?;
            Ok(auto::Served::from_store(manifest, Arc::new(store), false))
        })
        .collect::<Result<Vec<_>>>()?;
    // What each rung has on disk, and whether a GGUF of the person may bring it: that
    // walks folders, off the runtime. Such a file is only a candidate until the
    // review has read it, and never gives permission for anything.
    let shelf = Shelf::here();
    let (stores, look): (Vec<_>, _) = (
        served.iter().map(|m| m.store.clone()).collect(),
        shelf.clone(),
    );
    let looked = tokio::task::spawn_blocking(move || {
        (stores.iter())
            .map(|s| Looked {
                on_disk: s.has_node_pieces(),
                candidate: s.local_candidate(&look).is_some(),
                verified: s.holds_verified(&look),
            })
            .collect::<Vec<_>>()
    })
    .await?;
    let on_disk: Vec<bool> = looked.iter().map(|rung| rung.on_disk).collect();
    let candidates = looked.iter().any(|rung| rung.candidate);
    // Never download unasked (as for whole model files). Asked whenever a model lacks
    // pieces, whatever the disk holds now: what the node may download later, as the
    // network changes models, is up to the whole three.
    let missing = on_disk.contains(&false);
    let stored: u64 = served.iter().map(|m| m.store.disk_bytes()).sum();
    let size: u64 = (served.iter())
        .flat_map(|m| m.manifest.gguf_files())
        .map(|f| f.size)
        .sum();
    let shown = models::default_dir().display().to_string();
    let ok =
        !missing || assume_yes || tokio::task::spawn_blocking(move || {
            let size = models::human(size.saturating_sub(stored));
            let names = ladder.names();
            if term::spanish() {
                eprintln!(
                    "IAMule puede descargar hasta {size} en {shown}: los trozos que este equipo \
                     elija servir del modelo que la red pueda permitirse ({names})."
                );
            } else {
                eprintln!(
                    "IAMule may download up to {size} of {names} into {shown}, as the pieces \
                     this node chooses to serve of the model the network can afford."
                );
            }
            models::confirm_download()
        })
        .await??;
    // Declined, the node serves only what it has, and lets none of it go.
    let served: Vec<auto::Served> = (served.into_iter())
        .map(|m| auto::Served { download: ok, ..m })
        .collect();
    let accepts = rungs_accepted(ok, &on_disk);
    if accepts == 0 && !candidates {
        return Ok(None);
    }
    let names: Vec<&str> = (ladder.rungs.iter().enumerate())
        .filter(|&(i, _)| crate::ladder::in_mask(accepts, i))
        .map(|(_, rung)| rung.name.as_str())
        .collect();
    if !ok {
        info!(
            ?names,
            "no download: serving only the models whose pieces are all on disk"
        );
    }
    info!(
        ?names,
        "this node serves the model the network can afford, chooses what to hold of it \
         by itself and follows the memory the PC can spare"
    );
    let ceiling = upgrade_file.map(|file| {
        let accepted = ui_status::chosen_model(&file);
        let ceiling = Arc::new(starting_ceiling(ladder, &looked, accepted));
        tokio::spawn(follow_upgrade(file, ladder, Arc::downgrade(&ceiling)));
        ceiling
    });
    let first = served[first_rung(accepts, served.len())].clone();
    let accepts = Arc::new(AtomicU8::new(accepts));
    let current = Arc::new(AtomicUsize::new(usize::MAX));
    let review = review::Review {
        stores: served.iter().map(|m| m.store.clone()).collect(),
        shelf,
        ladder: Some((ladder.clone(), accepts.clone(), current.clone())),
        ceiling: ceiling.clone(),
        every: review::EVERY,
        progress,
    };
    let auto = auto::Auto {
        served: first,
        meter,
        gpu,
        timing: auto::Timing::default(),
        watch: None,
        ladder: Some(auto::AutoLadder {
            ladder: ladder.clone(),
            models: served,
            accepts,
            current,
            ceiling,
        }),
    };
    Ok(Some((auto, review)))
}

/// The GPU an automatic node may put its first layers on (design 5.3): the process's
/// device, if it is a GPU whose memory can be read. The node follows that memory
/// besides the PC's.
fn auto_gpu() -> Result<Option<auto::GpuSide>> {
    let device = iamule_model::stage_device()?;
    let (meter, dense_only) = match memory::Gpu::new(&device) {
        Ok(Some(gpu)) => (gpu, false),
        // candle computes on the CPU: the GPU is ggml's (Vulkan), if the process loaded one.
        Ok(None) => match memory::Gpu::ggml() {
            Some(gpu) => (gpu, true),
            None => return Ok(None),
        },
        Err(e) => {
            warn!("cannot read the GPU's memory, so every layer stays in RAM: {e:#}");
            return Ok(None);
        }
    };
    Ok(Some(auto::GpuSide {
        device,
        meter: Arc::new(meter),
        dense_only,
    }))
}

/// Why an automatic node cannot start without reading the memory.
const AUTO_NEEDS_METER: &str = "automatic mode follows this machine's memory; choose a fixed \
                                part with --layers, --experts or --helper instead";

/// The device a node of fixed layers runs them on: the process's. A trunk with only
/// part of the experts asks other nodes for the rest off the GPU's turn (`off_gpu`),
/// so it no longer has to run on the CPU (design 5.4, changed on 2026-11-21).
fn fixed_device() -> Result<candle_core::Device> {
    iamule_model::stage_device()
}

async fn serve(args: ServeArgs, net: NetArgs) -> Result<()> {
    memory::init_shares(memory::ShareFlags {
        ram: args.ram_share,
        gpu: args.gpu_share,
    });
    let manual =
        args.model.is_some() || args.layers.is_some() || args.experts.is_some() || args.helper;
    if !manual {
        return serve_auto(args, net).await;
    }
    // The GGUF given, or else the pieces of this node's share of the model (the 4B
    // unless told otherwise), which come from an exact local GGUF, the network or the
    // mirrors: never the whole file for a part of it.
    let (weights, model_name) = match args.model {
        Some(path) => {
            let name = path
                .file_name()
                .context("the model path has no file name")?;
            let name = name.to_string_lossy().into_owned();
            if args.pieces.is_some() {
                warn!("--pieces is ignored: this node reads the --model file");
            }
            (Weights::File(path), name)
        }
        None => {
            let model = args.model_id.unwrap_or(ModelId::Qwen3_4b);
            let dir = args.pieces.unwrap_or_else(|| store::pieces_dir(model));
            let store = PieceStore::open(dir, Manifest::builtin(model))?;
            // Announced as automatic nodes do, so the network matches its tramo.
            let name = store.manifest().model.clone();
            let shown = name.clone();
            let weights = tokio::task::spawn_blocking(move || {
                Weights::pieces(store).with_context(|| {
                    format!(
                        "reading the headers of {shown}: no GGUF of it on this PC and no \
                         network to fetch them (use --model to serve a file)"
                    )
                })
            })
            .await??;
            (weights, name)
        }
    };
    let config = weights.config()?;
    let share = Share::plan(
        config.trunk_len(),
        config.expert_count,
        args.layers,
        args.experts,
        args.helper,
    )?;
    let assume_yes = net.yes;
    let (weights, share, ready) = tokio::task::spawn_blocking(move || {
        let ready = weights.prepare(&share, assume_yes)?;
        anyhow::Ok((weights, share, ready))
    })
    .await??;
    if !ready {
        info!("no model: joining the network without serving");
        return join(net, Idle::NoDownload).await;
    }
    let reading = weights.reading(&share);
    let Share {
        layers,
        experts,
        helper,
    } = share;
    info!(model = %model_name, ?layers, ?experts, helper, "loading");
    let status_file = net.status_file()?;
    let model = catalogue::display_name(&model_name);
    write_startup(
        &status_file,
        &Startup::Loading {
            model: model.clone(),
            progress: None,
        },
    );
    let mut tell = |progress: LoadProgress| {
        let phase = Startup::Loading {
            model: model.clone(),
            progress: Some(progress),
        };
        write_startup(&status_file, &phase);
    };
    let mut file = weights.source()?;
    if let Some((layout, reading)) = reading {
        file = Box::new(Counted::new(file, layout, &reading, &mut tell));
    }
    // The caches follow the memory where they live: the GPU's for layers loaded
    // there, the PC's otherwise.
    let (held, meter, on_gpu): (_, Arc<dyn memory::Meter>, Option<Range<usize>>) = if helper {
        let pieces = config.expert_pieces(layers.clone(), experts.clone());
        let bank = ExpertBank::load(&mut *file, pieces, &candle_core::Device::Cpu)?;
        (
            Held::helper(bank, config.hidden_size),
            Arc::new(memory::System),
            None,
        )
    } else {
        let spec = StageSpec {
            layers: layers.clone(),
            embed: false,
            head: false,
            experts: experts.clone(),
        };
        let device = fixed_device()?;
        if !device.is_cpu() {
            info!("loading the layers on the GPU");
        }
        // Read before loading: what the node takes is what goes from there.
        let (gpu, ggml) = (memory::Gpu::new(&device), memory::Gpu::ggml());
        let stage = Stage::load(&mut *file, spec, &device)?;
        // A dense trunk on ggml's device keeps its caches there too.
        let gpu = match gpu {
            Ok(None) if stage.on_gpu() => Ok(ggml),
            read => read,
        };
        let on_gpu = stage.on_gpu().then(|| layers.clone());
        (Held::trunk(stage), memory::fixed_meter(gpu), on_gpu)
    };
    drop(file);
    info!("warming up");
    write_startup(&status_file, &Startup::Warming { model });
    held.warm_up(None)?;
    // One tramo: the layers loaded, with the trunk unless this is a helper.
    let holdings = Holdings {
        // A node of fixed layers downloads nothing: what reads pictures is here or not.
        vision: coordinate::model_named(&model_name)
            .is_some_and(|model| image_encoder::available(model, client::Downloads::No)),
        model: model_name,
        tramos: vec![Tramo {
            layers: layers.start as u32..layers.end as u32,
            trunk: !helper,
            experts: experts.clone(),
        }],
        taking: Vec::new(),
        layer_micros: held.layer_micros()?,
        ..Default::default()
    };
    crate::transfers::persist_beside(&status_file, crate::transfers::By::Node);
    let mut config = net.config()?;
    config.holdings = Some(holdings.clone());
    let (node, mut events) = iamule_net::spawn(config)?;
    let model = holdings.model.clone();
    let mut table = PeerTable::published(status_file, node.peer_id(), Some(holdings));
    let on_gpu = on_gpu.map(|r| r.start as u32..r.end as u32);
    table.set_own_gpu(on_gpu.into_iter().collect(), Vec::new());
    table.set_startup(Startup::Ready);
    let what = format!("serving layers {layers:?}, experts {experts:?}");
    show_addresses(&node, &mut events, &mut table, &what).await?;
    info!("ready; press Ctrl+C to stop");
    let rtt = Arc::new(AtomicU64::new(args.inject_rtt_ms));
    tokio::select! {
        _ = node::serve(held, node.clone(), model, events, rtt, Arc::new(Mutex::new(table)), meter) => Ok(()),
        _ = tokio::signal::ctrl_c() => {
            info!("shutting down");
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fixed node always runs on the process's device, however few of the model's
    /// experts it holds: the rest are asked for off the GPU's turn.
    #[test]
    fn a_share_of_some_experts_runs_on_the_process_device() {
        let own = iamule_model::stage_device().unwrap();
        for experts in [0..64, 64..128, 0..128, 0..0] {
            assert!(fixed_device().unwrap().same_device(&own), "{experts:?}");
        }
    }

    #[test]
    fn a_node_that_accepts_nothing_yet_starts_with_the_least_capable() {
        assert_eq!(first_rung(0, 5), 4);
        assert_eq!(first_rung(0b00110, 5), 1);
        assert_eq!(first_rung(0b11111, 5), 0);
    }

    #[test]
    fn a_shown_address_ends_in_this_node_once() {
        let me = iamule_net::PeerId::random();
        let relay = iamule_net::PeerId::random();
        let direct: Multiaddr = "/ip4/192.168.1.53/udp/4664/quic-v1".parse().unwrap();
        assert_eq!(
            with_own_id(direct.clone(), me).to_string(),
            format!("{direct}/p2p/{me}")
        );
        // An address through a relay already ends in this node's id.
        let circuit: Multiaddr =
            format!("/ip4/159.100.14.178/tcp/4001/p2p/{relay}/p2p-circuit/p2p/{me}")
                .parse()
                .unwrap();
        assert_eq!(with_own_id(circuit.clone(), me), circuit);
    }

    #[test]
    fn auto_mode_asks_before_downloading() {
        const GB: u64 = 1 << 30;
        // What the disk allows, capped at the model, minus what is stored.
        assert_eq!(bytes_to_download(18 * GB, 0, 7 * GB), 7 * GB);
        assert_eq!(bytes_to_download(2 * GB, 0, 70 * GB), 2 * GB);
        assert_eq!(bytes_to_download(2 * GB, GB, 70 * GB), GB);
        assert_eq!(bytes_to_download(2 * GB, 2 * GB, 70 * GB), 0);
        assert_eq!(bytes_to_download(18 * GB, 9 * GB, 7 * GB), 0);

        let asked = std::cell::Cell::new(0);
        let answer = |yes: bool| {
            let asked = &asked;
            move |bytes: u64| {
                assert_eq!(bytes, GB);
                asked.set(asked.get() + 1);
                Ok(yes)
            }
        };
        assert!(may_download(GB, false, answer(true)).unwrap());
        assert!(!may_download(GB, false, answer(false)).unwrap());
        assert_eq!(asked.get(), 2);
        // `--yes`, or nothing to download: no question.
        assert!(may_download(GB, true, answer(false)).unwrap());
        assert!(may_download(0, false, answer(false)).unwrap());
        assert_eq!(asked.get(), 2);
    }

    #[test]
    fn a_node_that_may_download_accepts_rungs_without_pieces_on_disk() {
        // Five rungs, none on disk (a new PC): with permission it accepts all of them.
        assert_eq!(rungs_accepted(true, &[false; 5]), 0b11111);
        // Without it, only the rungs whose pieces are all there.
        assert_eq!(rungs_accepted(false, &[false; 5]), 0);
        assert_eq!(
            rungs_accepted(false, &[false, true, false, true, false]),
            0b01010
        );
    }

    #[tokio::test]
    async fn following_the_upgrades_ends_with_its_round() {
        let ceiling = Arc::new(Ceiling::new(0, 0));
        let follow = tokio::spawn(follow_upgrade(
            PathBuf::from("no-such-file"),
            Ladder::builtin(),
            Arc::downgrade(&ceiling),
        ));
        drop(ceiling);
        tokio::time::timeout(Duration::from_secs(10), follow)
            .await
            .expect("still following")
            .unwrap();
    }

    #[test]
    fn before_the_review_the_ceiling_counts_the_copies_to_be_read() {
        let ladder = Ladder::builtin();
        let unread = Looked {
            candidate: true,
            ..Default::default()
        };
        let verified = Looked {
            verified: true,
            ..unread
        };
        let none = Looked::default();
        // Only copies to be read.
        let ceiling = starting_ceiling(ladder, &[none, unread, unread], None);
        assert_eq!(ceiling.get(), 1);
        // A verified one below an unread one: up to the unread one for now, down once
        // it turns out to be another file.
        let ceiling = starting_ceiling(ladder, &[none, unread, verified], None);
        assert_eq!(ceiling.get(), 1);
        ceiling.reviewed(1, false);
        assert_eq!(ceiling.get(), 2);
    }

    #[test]
    fn the_upgrade_ceiling_is_the_best_of_the_disk_and_the_yes() {
        let ladder = Ladder::builtin();
        let id = |i: usize| Some(ladder.rungs[i].id);
        let none = [false; 5];
        assert_eq!(upgrade_ceiling(ladder, &none, None), usize::MAX);
        let disk = [false, false, true, false, true];
        assert_eq!(upgrade_ceiling(ladder, &disk, None), 2);
        assert_eq!(upgrade_ceiling(ladder, &disk, id(1)), 1);
        assert_eq!(upgrade_ceiling(ladder, &disk, id(3)), 2);
        assert_eq!(upgrade_ceiling(ladder, &none, id(3)), 3);
        // A model that is not on the ladder accepts nothing.
        assert_eq!(
            upgrade_ceiling(ladder, &none, Some(ModelId::Qwen35_0_8b)),
            usize::MAX
        );
    }

    #[test]
    fn port_option_listens_on_quic_and_tcp() {
        let addrs: Vec<String> = listen_on_port(4001).iter().map(|a| a.to_string()).collect();
        assert_eq!(
            addrs,
            [
                "/ip4/0.0.0.0/udp/4001/quic-v1",
                "/ip4/0.0.0.0/tcp/4001",
                "/ip6/::/udp/4001/quic-v1",
                "/ip6/::/tcp/4001"
            ]
        );
    }

    fn net(args: &[&str]) -> NetArgs {
        Cli::parse_from(args).net
    }

    #[test]
    fn a_node_joins_the_internet_unless_told_not_to() {
        let c = net(&["iamule"]).node_config(None, vec![]).unwrap();
        assert!(!c.amino.is_empty() && c.upnp && c.nat && c.gateway == Gateway::Serve);
        let c = net(&["iamule", "--no-internet"])
            .node_config(None, vec![])
            .unwrap();
        assert!(c.amino.is_empty() && !c.upnp && !c.nat && c.gateway == Gateway::Serve);
    }

    #[test]
    fn a_client_uses_the_node_on_its_pc_and_nothing_else() {
        let c = net(&["iamule", "ask", "hola"]).client_config().unwrap();
        assert!(c.amino.is_empty() && !c.upnp && !c.nat && c.gateway == Gateway::Use);
    }

    #[test]
    fn without_internet_both_processes_stay_on_the_local_network() {
        let dir = tempfile::tempdir().unwrap();
        let identity = dir.path().join("identity.key");
        let written = "/ip4/81.2.3.4/udp/4664/quic-v1";
        let args = [
            "iamule",
            "--identity",
            identity.to_str().unwrap(),
            "--peer",
            written,
        ];
        let n = net(&args);
        assert_eq!(n.node_config(None, vec![]).unwrap().lan_only, None);
        assert_eq!(n.client_config().unwrap().lan_only, None);

        // What the node on this PC says it knows is not what the owner wrote.
        let learned = format!(
            "/ip4/5.6.7.8/udp/4664/quic-v1/p2p/{}",
            iamule_net::PeerId::random()
        );
        std::fs::write(n.status_file().unwrap().with_extension("peers"), &learned).unwrap();
        let mut n = n;
        n.no_internet = true;
        let owner = |config: NodeConfig| {
            let listed = config.lan_only.expect("limited to the local network");
            assert!(
                listed.iter().any(|a| a.to_string() == written),
                "{listed:?}"
            );
            assert!(
                !listed.iter().any(|a| a.to_string().contains("5.6.7.8")),
                "{listed:?}"
            );
        };
        owner(n.node_config(None, vec![]).unwrap());
        let client = n.client_config().unwrap();
        assert!(client.bootstrap.iter().any(|a| a.to_string() == learned));
        owner(client);
    }

    #[test]
    fn listens_on_ipv6_too() {
        let l = listen_on_port(4664);
        assert!(
            l.iter()
                .any(|a| a.to_string() == "/ip6/::/udp/4664/quic-v1")
        );
        assert!(l.iter().any(|a| a.to_string() == "/ip6/::/tcp/4664"));
    }

    #[test]
    fn parses_peers_files() {
        // Notepad may save the file with a byte-order mark and CRLF line ends.
        let text = "\u{feff}# my peers\r\n\r\n/ip4/10.0.0.1/udp/4664/quic-v1\r\n  /ip4/10.0.0.2/tcp/4664  \r\n";
        let peers: Vec<String> = parse_peers(text)
            .unwrap()
            .iter()
            .map(|a| a.to_string())
            .collect();
        assert_eq!(
            peers,
            ["/ip4/10.0.0.1/udp/4664/quic-v1", "/ip4/10.0.0.2/tcp/4664"]
        );
        let err = parse_peers("/ip4/10.0.0.1/tcp/1\nnot an address\n").unwrap_err();
        assert!(err.to_string().contains("line 2"), "{err}");
    }

    #[test]
    fn isolated_env_turns_off_mdns_dht_and_peers_files() {
        let dir = tempfile::tempdir().unwrap();
        let peers_file = dir.path().join("peers.txt");
        std::fs::write(&peers_file, "/ip4/10.0.0.1/udp/4664/quic-v1\n").unwrap();
        let mut n = net(&["iamule"]);
        n.apply_env(Some("1"), None).unwrap();
        let config = n.node_config(None, vec![]).unwrap();
        assert!(!config.mdns);
        assert!(config.amino.is_empty());
        assert!(!config.upnp);
        let boot = n.bootstrap_from(vec![peers_file]).unwrap();
        assert!(!boot.iter().any(|a| a.to_string().contains("10.0.0.1")));
    }

    #[test]
    fn p2p_port_moves_listen_and_client_dial() {
        let port = std::net::TcpListener::bind("0.0.0.0:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let dir = tempfile::tempdir().unwrap();
        let identity = dir.path().join("identity.key");
        let mut n = net(&["iamule", "--identity", identity.to_str().unwrap()]);
        n.apply_env(None, Some(&port.to_string())).unwrap();
        let config = n.node_config(None, vec![]).unwrap();
        let needle = format!("/udp/{port}/");
        assert!(
            config
                .listen
                .iter()
                .any(|a| a.to_string().contains(&needle))
        );
        let client = n.client_config().unwrap();
        let boot: Vec<String> = client.bootstrap.iter().map(|a| a.to_string()).collect();
        assert!(!boot.iter().any(|a| a.contains("/udp/4664/")), "{boot:?}");
        let dial = format!("/ip4/127.0.0.1/udp/{port}/quic-v1");
        assert!(
            boot.iter().any(|a| a == &dial),
            "client bootstrap should dial the configured P2P port: {boot:?}"
        );
    }

    #[test]
    fn p2p_port_rejects_garbage() {
        let mut n = net(&["iamule"]);
        let msg = "IAMULE_P2P_PORT must be a port number";
        let err = n.apply_env(None, Some("abc")).unwrap_err();
        assert!(err.to_string().contains(msg), "{err}");
        let err = n.apply_env(None, Some("0")).unwrap_err();
        assert!(err.to_string().contains(msg), "{err}");
    }

    #[test]
    fn detects_a_taken_port() {
        let held = std::net::TcpListener::bind("0.0.0.0:0").unwrap();
        assert!(!port_is_free(held.local_addr().unwrap().port()));
    }

    #[test]
    fn fixed_p2p_port_stays_when_taken() {
        let held = std::net::TcpListener::bind("0.0.0.0:0").unwrap();
        let port = held.local_addr().unwrap().port();
        let mut n = net(&["iamule"]);
        n.apply_env(None, Some(&port.to_string())).unwrap();
        let config = n.node_config(None, vec![]).unwrap();
        let needle = format!("/udp/{port}/");
        assert!(
            config
                .listen
                .iter()
                .any(|a| a.to_string().contains(&needle)),
            "fixed IAMULE_P2P_PORT must not fall back to a random listen: {:?}",
            config.listen
        );
    }

    #[test]
    fn parses_layer_ranges() {
        assert_eq!(parse_range::<usize>("0..18").unwrap(), 0..18);
        assert_eq!(parse_range::<usize>(" 18 .. 36 ").unwrap(), 18..36);
        assert!(parse_range::<usize>("18").is_err());
        assert!(parse_range::<usize>("5..5").is_err());
        assert_eq!(parse_range::<u32>("0..64").unwrap(), 0..64);
    }

    #[test]
    fn serve_flags_default_to_everything_the_model_has() {
        let dense = Share::plan(28, 0, None, None, false).unwrap();
        assert_eq!((dense.layers, dense.experts), (0..28, 0..0));
        let moe = Share::plan(48, 128, Some(0..24), None, false).unwrap();
        assert_eq!((moe.layers, moe.experts), (0..24, 0..128));
        let part = Share::plan(48, 128, None, Some(0..64), false).unwrap();
        assert_eq!((part.layers, part.experts), (0..48, 0..64));
        let helper = Share::plan(48, 128, None, Some(64..128), true).unwrap();
        assert!(helper.helper);
    }

    #[test]
    fn inconsistent_serve_flags_are_refused_with_a_reason() {
        let refused = |n, x, l, e, h| Share::plan(n, x, l, e, h).unwrap_err().to_string();
        assert!(refused(28, 0, None, None, true).contains("dense"));
        assert!(refused(28, 0, None, Some(0..4), false).contains("dense"));
        assert!(refused(48, 128, None, Some(100..129), false).contains("128 experts"));
        assert!(refused(48, 128, Some(40..49), None, false).contains("48 layers"));
    }

    fn choice() -> (tempfile::TempDir, std::path::PathBuf) {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join(iamule_control::MODEL_FILE);
        (dir, file)
    }

    #[test]
    fn a_pin_wins_over_a_loan_and_an_expired_loan_is_auto() {
        let (_dir, file) = choice();
        assert_eq!(wanted_model(&file, 1000), None);
        iamule_control::lend(&file, "qwen3-14b", 1000).unwrap();
        assert_eq!(wanted_model(&file, 1000), Some(ModelId::Qwen3_14b));
        std::fs::write(&file, "qwen3-4b").unwrap();
        assert_eq!(wanted_model(&file, 1000), Some(ModelId::Qwen3_4b));
        std::fs::write(&file, "").unwrap();
        assert_eq!(wanted_model(&file, 1000 + iamule_control::LOAN_SECS), None);
        iamule_control::lend(&file, "no-such-model", 1000).unwrap();
        assert_eq!(wanted_model(&file, 1000), None);
    }

    #[tokio::test(start_paused = true)]
    async fn the_node_follows_a_loan() {
        let (_dir, file) = choice();
        let now = crate::unix_now();
        iamule_control::lend(&file, "qwen3-14b", now).unwrap();
        let lent = Some(ModelId::Qwen3_14b);
        assert_eq!(changed_choice(Some(file.clone()), None).await, lent);
        iamule_control::end_loan(&file).unwrap();
        assert_eq!(changed_choice(Some(file), lent).await, None);
    }

    /// A node with an answer under way, about to hear of a change of choice.
    fn answering() -> (Arc<Mutex<PeerTable>>, Arc<drain::Drain>, admission::Key) {
        let peers = Arc::new(Mutex::new(PeerTable::new()));
        let drain = node::lock(&peers).drain();
        let turn = (iamule_net::PeerId::random(), 1, 0);
        assert!(drain.stage(turn, true));
        (peers, drain, turn)
    }

    #[tokio::test(start_paused = true)]
    async fn a_change_waits_for_the_answers_under_way_two_minutes_at_most() {
        let (_dir, file) = choice();
        let (peers, drain, turn) = answering();
        iamule_control::lend(&file, "qwen3-14b", crate::unix_now()).unwrap();
        let start = tokio::time::Instant::now();
        // The turn is kept alive by its calls, so only the limit ends the wait.
        let calls = async {
            loop {
                tokio::time::sleep(Duration::from_secs(10)).await;
                drain.stage(turn, false);
                drain.experts_asked();
            }
        };
        let changed = next_choice(Some(file), None, None, peers.clone());
        let new = tokio::select! {
            new = changed => new,
            () = calls => unreachable!(),
        };
        assert_eq!(new, Some(ModelId::Qwen3_14b));
        assert!(start.elapsed() >= DRAIN_PATIENCE, "{:?}", start.elapsed());
        assert!(start.elapsed() < DRAIN_PATIENCE + Duration::from_secs(5));
        assert!(drain.closed(), "no new turns while it goes");
    }

    #[tokio::test(start_paused = true)]
    async fn a_change_goes_on_as_soon_as_the_node_is_idle() {
        let (_dir, file) = choice();
        let peers = Arc::new(Mutex::new(PeerTable::new()));
        iamule_control::lend(&file, "qwen3-14b", crate::unix_now()).unwrap();
        let start = tokio::time::Instant::now();
        let new = next_choice(Some(file), None, None, peers).await;
        assert_eq!(new, Some(ModelId::Qwen3_14b));
        assert!(start.elapsed() < Duration::from_secs(5));
    }

    #[tokio::test(start_paused = true)]
    async fn the_owners_orders_do_not_wait() {
        // Back to Auto by its button or closing the app take the loan away; pinning
        // changes the pin.
        let lent = Some(ModelId::Qwen3_14b);
        for order in ["end", "pin"] {
            let (_dir, file) = choice();
            let (peers, _drain, _) = answering();
            iamule_control::lend(&file, "qwen3-14b", crate::unix_now()).unwrap();
            match order {
                "end" => iamule_control::end_loan(&file).unwrap(),
                _ => std::fs::write(&file, "qwen3-4b").unwrap(),
            }
            let start = tokio::time::Instant::now();
            next_choice(Some(file), lent, None, peers).await;
            assert!(start.elapsed() < Duration::from_secs(5), "{order}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn an_order_given_during_the_wait_cuts_it_short() {
        let (_dir, file) = choice();
        let (peers, drain, _) = answering();
        let now = crate::unix_now();
        iamule_control::lend(&file, "qwen3-14b", now).unwrap();
        // "Auto" chosen in the chat: the loan lapses, and the answer is waited for.
        iamule_control::expire_loan(&file, now).unwrap();
        let lent = Some(ModelId::Qwen3_14b);
        let changed = next_choice(Some(file.clone()), lent, None, peers);
        tokio::pin!(changed);
        assert!(
            tokio::time::timeout(Duration::from_secs(30), &mut changed)
                .await
                .is_err(),
            "still waiting"
        );
        assert!(drain.closed());
        // Its button.
        iamule_control::end_loan(&file).unwrap();
        let new = tokio::time::timeout(Duration::from_secs(5), changed).await;
        assert_eq!(new, Ok(None));
    }

    #[tokio::test(start_paused = true)]
    async fn a_loan_taken_again_during_the_wait_opens_the_node() {
        let (_dir, file) = choice();
        let (peers, drain, _) = answering();
        let now = crate::unix_now();
        iamule_control::lend(&file, "qwen3-14b", now).unwrap();
        iamule_control::expire_loan(&file, now).unwrap();
        let lent = Some(ModelId::Qwen3_14b);
        let changed = next_choice(Some(file.clone()), lent, None, peers);
        tokio::pin!(changed);
        let waited = tokio::time::timeout(Duration::from_secs(10), &mut changed).await;
        assert!(waited.is_err());
        iamule_control::lend(&file, "qwen3-14b", crate::unix_now()).unwrap();
        let waited = tokio::time::timeout(Duration::from_secs(300), &mut changed).await;
        assert!(waited.is_err(), "it goes on as it was");
        assert!(!drain.closed());
    }

    #[test]
    fn a_restart_does_not_keep_the_loan() {
        let (_dir, file) = choice();
        std::fs::write(&file, "qwen3-4b").unwrap();
        iamule_control::lend(&file, "qwen3-14b", 1000).unwrap();
        forget_old_choices(&file);
        assert_eq!(wanted_model(&file, 1000), None);
    }

    #[test]
    fn only_what_is_not_the_pin_is_on_loan() {
        let (lent, pinned) = (Some(ModelId::Qwen3_14b), Some(ModelId::Qwen3_4b));
        assert!(is_loan(lent, None));
        assert!(!is_loan(pinned, pinned));
        assert!(!is_loan(None, None));
    }

    /// `peers.txt` widens what a local-only node talks to: only the owner's own file,
    /// next to the executable, is read.
    #[test]
    fn peers_txt_is_not_read_from_the_working_directory() {
        let candidates = peers_candidates();
        let here = std::env::current_dir().unwrap().join("peers.txt");
        assert!(!candidates.contains(&here), "{candidates:?}");
        let exe = std::env::current_exe().unwrap();
        assert!(candidates.contains(&exe.parent().unwrap().join("peers.txt")));
    }
}
