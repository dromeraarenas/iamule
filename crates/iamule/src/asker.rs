//! A client that asks the network (cliente ligero, 3.1 and 3.4): it sends the
//! conversation to a node that coordinates the model, which generates the
//! answer, and reads the text as it is written. Nothing of the model is loaded
//! or downloaded here: that is the coordinator's.
//!
//! - **Who coordinates**: one of the nodes that hold the model, the best first
//!   ([`ChainFinder::coordinators`]): one holding it whole, else the fastest
//!   of the chain, else the one offering most memory. The node on this PC is one
//!   more, chosen the same way. One that fails is left for the next.
//! - **Busy is not unable**: a coordinator with no turn free now (`NoRoom`) is
//!   asked again after a while, a few times ([`BUSY_WAITS`]); only then does
//!   the question fail as busy. This PC never answers itself for that.
//! - **A coordinator that goes away mid-answer** (or says nothing for a while
//!   once it began writing: [`ChatReply::next`](iamule_net::ChatReply::next)):
//!   the question goes again to another, and the answer starts over, as
//!   [`Restart`] says.
//! - **When no node can coordinate** (none holds the model, or every one
//!   refused it or could not be reached): the caller answers as before the
//!   network could ([`Asker::local`]: this PC generates, the nodes run the layers).
//! - **Through the gateway**: a chat needs a direct connection to the
//!   coordinator. A node this process sees only through the node on its PC (a
//!   node behind a NAT that only the node on this PC reached) cannot be asked:
//!   it fails, is left out for a while ([`Cooling`]), and the next is asked,
//!   down to the node on this PC itself, whose chain reaches the others.
//! - **Its share**: [`MAX_PARALLEL`] questions asked at once, the share of one
//!   PC on a coordinator; the others wait their turn here.

use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail};
use clap::ValueEnum;
use iamule_model::GenStats;
use iamule_net::{
    ChatChunk, ChatErrorKind, ChatMessage, ChatRequest, FinishReason, NodeConfig, NodeHandle,
    PeerId,
};
use tokio::sync::Semaphore;
use tokio::time::Instant;

use crate::chain::{ChainFinder, Cooling, POLL, Uncovered};
use crate::client::{
    ChatClient, Completion, ContextTooLong, DISCOVERY, Downloads, MAX_PARALLEL, Message, SETTLE,
    join_as_client,
};
use crate::follow::NetworkModel;
use crate::ladder::Ladder;
use crate::models::ModelId;
use crate::node::lock;
use crate::peers::PeerTable;
use crate::remote::NoRoom;

/// How long to wait before asking again when every coordinator was busy, each
/// time; past the last, the question fails.
const BUSY_WAITS: [Duration; 4] = [
    Duration::from_secs(1),
    Duration::from_secs(2),
    Duration::from_secs(4),
    Duration::from_secs(8),
];
/// When a question goes again to another coordinator once the one answering
/// it fails (one that fails before a word of its answer is always left for
/// the next).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Restart {
    /// Always: the answer starts over, and whoever reads it is told so.
    Always,
    /// Only before a word of the answer went out; past that the question
    /// fails (a stream already sent cannot start over).
    BeforeText,
}

/// What an asker hears while a question is answered.
pub enum Heard<'a> {
    /// `peer` is asked to coordinate the answer.
    Asking(PeerId),
    /// `peer` refused or failed, `said` text of its answer first: then the
    /// answer starts over with the next.
    Failed {
        peer: PeerId,
        why: &'a str,
        said: bool,
    },
    /// The answer grows by this.
    Text(&'a str),
    /// Why the answer has not started: the coordinator's note, or every
    /// coordinator being busy.
    Waiting(&'a str),
}

/// A question for the network.
#[derive(Clone, Copy)]
pub struct Question<'a> {
    pub model: ModelId,
    pub messages: &'a [Message],
    /// The most tokens to answer with; by default, as many as the coordinator gives.
    pub max_tokens: Option<usize>,
    /// Texts the answer is cut at, the first that comes.
    pub stop: &'a [String],
    /// The id this conversation keeps on the nodes, so later turns go on from
    /// the caches of this one. `None` when the client has no id to give.
    pub conversation: Option<u64>,
}

/// No node could coordinate a question: none holds the model, or every one
/// refused it or could not be reached.
#[derive(Debug)]
pub struct NoCoordinator {
    model: ModelId,
    failures: Vec<String>,
}

impl NoCoordinator {
    pub fn is_cause_of(e: &anyhow::Error) -> bool {
        e.downcast_ref::<Self>().is_some()
    }
}

/// Whether a question that failed with `e` is left to this machine to answer: no
/// coordinator could (`NoCoordinator`), or the ones asked do not reach the model's
/// layers (`Uncovered`), which this node may, and otherwise tells the user why.
pub fn is_left_to_this_machine(e: &anyhow::Error) -> bool {
    NoCoordinator::is_cause_of(e) || Uncovered::is_cause_of(e)
}

impl std::fmt::Display for NoCoordinator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "no node could coordinate {}", self.model)?;
        if !self.failures.is_empty() {
            write!(f, " ({})", self.failures.join("; "))?;
        }
        Ok(())
    }
}

impl std::error::Error for NoCoordinator {}

/// A question no node could take as it is: past the protocol's limits.
#[derive(Debug)]
pub struct BadQuestion(pub String);

impl std::fmt::Display for BadQuestion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for BadQuestion {}

/// An answer, and the node that coordinated it.
pub struct Answered {
    /// Its stats are the answer as this process saw it: from asking to the
    /// last word, its tokens as the coordinator counted them.
    pub completion: Completion,
    pub by: PeerId,
}

/// How asking one coordinator ended.
enum Outcome {
    Done(Answered),
    /// The conversation does not fit: no other node would take it either.
    TooLong(ContextTooLong),
    /// It has no turn free now.
    Busy(String),
    /// A node of its chain had no room for the conversation: another
    /// coordinator, with another chain, may.
    NoRoom(NoRoom),
    /// Its own PC has no memory to coordinate: no fault of the conversation, nor
    /// of the node.
    Unable(String),
    /// It waited for the nodes to cover the model and gave up: another coordinator,
    /// which reaches other nodes, may still cover it.
    Uncovered(String),
    /// It refused or failed, `said` text first.
    Failed {
        said: bool,
        why: String,
    },
}

pub struct Asker {
    node: NodeHandle,
    peers: Arc<Mutex<PeerTable>>,
    /// The model `--model-id` or the panel fixes; `None` follows the network. It
    /// is atomic so it can change without blocking questions in flight.
    fixed: Arc<AtomicU8>,
    network: Arc<NetworkModel>,
    /// Each model it may ask for: how nodes announce it, and its shape.
    models: Vec<(ModelId, ChainFinder)>,
    downloads: Downloads,
    /// Questions asked at once: one PC's share of a coordinator's.
    asking: Semaphore,
    /// Until when it waits for coordinators to show up: a while after joining.
    discovering: Instant,
    /// The nodes that failed, left out of questions and of the reserve's chains.
    unreachable: Cooling,
    /// How long it waits each time every coordinator was busy.
    busy_waits: &'static [Duration],
    /// The client of before, made the first time no node coordinates. Made
    /// again if the panel changes the model, so it follows the choice.
    local: Mutex<Option<(Option<ModelId>, Arc<ChatClient>)>>,
}

/// Code of the model fixed in the atomic; `NONE` means follow the network.
const NONE: u8 = u8::MAX;

impl Asker {
    /// Encodes the choice, with no memory or shared state beyond the byte.
    fn code(model: Option<ModelId>) -> u8 {
        match model {
            None => NONE,
            Some(model) => ModelId::value_variants()
                .iter()
                .position(|id| *id == model)
                .and_then(|i| u8::try_from(i).ok())
                .expect("every model fits in the selection byte"),
        }
    }

    /// The inverse of [`Asker::code`].
    fn of_code(code: u8) -> Option<ModelId> {
        let index: usize = code.into();
        ModelId::value_variants().get(index).copied()
    }

    /// Joins the network. Asks for `fixed` (`--model-id`), or else the model the
    /// network serves. `downloads` is for when no node can coordinate and this
    /// PC answers itself ([`Asker::local`]).
    pub fn start(config: NodeConfig, fixed: Option<ModelId>, downloads: Downloads) -> Result<Self> {
        let (node, peers) = join_as_client(config)?;
        Ok(Self::new(node, peers, fixed, downloads))
    }

    /// An asker on `node`, which joined the network just now, its peers'
    /// announcements in `peers`.
    pub fn new(
        node: NodeHandle,
        peers: Arc<Mutex<PeerTable>>,
        fixed: Option<ModelId>,
        downloads: Downloads,
    ) -> Self {
        // One client can serve any known model: the panel changes the choice
        // without rebuilding the chain finders.
        let ids = ModelId::value_variants().iter().copied();
        let models = ids
            .map(|id| (id, ChainFinder::of_manifest(peers.clone(), id)))
            .collect();
        Self {
            node,
            peers,
            fixed: Arc::new(AtomicU8::new(Self::code(fixed))),
            network: Arc::new(NetworkModel::new(Ladder::builtin().clone())),
            models,
            downloads,
            asking: Semaphore::new(MAX_PARALLEL),
            discovering: Instant::now() + DISCOVERY,
            unreachable: Cooling::default(),
            busy_waits: &BUSY_WAITS,
            local: Mutex::new(None),
        }
    }

    /// The model a question goes with: `asked`, or the one `--model-id` fixed,
    /// or else the network's now (waiting until it can tell).
    pub async fn model(&self, asked: Option<ModelId>) -> ModelId {
        match asked.or_else(|| self.fixed()) {
            Some(model) => model,
            None => self.network.wait(&self.peers).await,
        }
    }

    /// The client of before on this asker's node: it generates here, loading
    /// (and downloading as the asker's downloads say) what a model needs. Made
    /// the first time, saying then if this machine's GPU stays idle (a light
    /// client prepares its CUDA libraries only with `--local`).
    pub fn local(&self) -> Arc<ChatClient> {
        let fixed = self.fixed();
        let mut local = self
            .local
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if local.as_ref().is_none_or(|(model, _)| *model != fixed) {
            if let Some(notice) = crate::cuda_libs::unprepared_notice() {
                eprintln!("{notice}");
            }
            *local = Some((
                fixed,
                Arc::new(
                    ChatClient::new(
                        fixed,
                        self.network.clone(),
                        self.downloads,
                        self.node.clone(),
                        self.peers.clone(),
                    )
                    .avoiding(self.unreachable.clone()),
                ),
            ));
        }
        local.as_ref().expect("just created").1.clone()
    }

    /// Latency to a connected node, if measured.
    pub fn rtt(&self, peer: &PeerId) -> Option<Duration> {
        lock(&self.peers).rtt(peer)
    }

    /// The node table, to read it from the API's state; never to change it or
    /// to wait for a node to arrive.
    pub(crate) fn peers(&self) -> &Arc<Mutex<PeerTable>> {
        &self.peers
    }

    /// This client's PeerId (public).
    pub(crate) fn me(&self) -> PeerId {
        self.node.peer_id()
    }

    /// The model chosen now: the fixed one or the one the network serves already.
    /// Unlike [`Asker::model`], it does not wait for a coordinator to appear.
    pub(crate) fn chosen(&self) -> Option<ModelId> {
        self.fixed().or_else(|| self.network.peek(&self.peers))
    }

    /// The model fixed now, ignoring what the network serves.
    pub(crate) fn fixed(&self) -> Option<ModelId> {
        Self::of_code(self.fixed.load(Ordering::Relaxed))
    }

    /// Fixes the model chosen from the panel, or goes back to following the network.
    pub(crate) fn set_fixed(&self, model: Option<ModelId>) {
        self.fixed.store(Self::code(model), Ordering::Relaxed);
    }

    fn finder(&self, model: ModelId) -> Result<&ChainFinder> {
        let found = self.models.iter().find(|(id, _)| *id == model);
        found
            .map(|(_, finder)| finder)
            .with_context(|| format!("this client does not ask for {model}"))
    }

    /// The nodes that could coordinate with `finder` now, the best first,
    /// but those that could not be reached lately.
    fn reachable(&self, finder: &ChainFinder) -> Vec<PeerId> {
        let mut found = finder.coordinators();
        found.retain(|peer| !self.unreachable.contains(peer));
        found
    }

    /// The nodes that could coordinate `model` now, the best first. With none,
    /// right after joining, waits for one up to [`DISCOVERY`] since then, and a
    /// little longer for better ones.
    pub async fn coordinators(&self, model: ModelId) -> Result<Vec<PeerId>> {
        let finder = self.finder(model)?;
        let mut found = self.reachable(finder);
        let mut waited = false;
        while found.is_empty() && Instant::now() < self.discovering {
            waited = true;
            tokio::time::sleep(POLL).await;
            found = self.reachable(finder);
        }
        if waited && !found.is_empty() {
            tokio::time::sleep(SETTLE).await;
            found = self.reachable(finder);
        }
        Ok(found)
    }

    /// Whether a node could coordinate `model` right now. Never waits.
    pub(crate) fn serves_now(&self, model: ModelId) -> bool {
        self.finder(model)
            .is_ok_and(|finder| !self.reachable(finder).is_empty())
    }

    /// Those of `among` the network serves whole right now, in the order given, but
    /// those whose every node could not be reached lately. Never waits.
    pub(crate) fn ready(&self, among: &[ModelId]) -> Vec<ModelId> {
        let served = |model: &ModelId| {
            self.finder(*model)
                .is_ok_and(|finder| finder.covered() && !self.reachable(finder).is_empty())
        };
        among.iter().copied().filter(served).collect()
    }

    /// Whether no node is connected, not even this PC's: neither a question
    /// nor a chain can come of waiting. A node that offers memory, or takes
    /// another model, may still take this one. Right after joining, waits for
    /// one up to [`DISCOVERY`] since then.
    pub async fn alone(&self) -> bool {
        let alone = || lock(&self.peers).chain_peers().next().is_none();
        while alone() && Instant::now() < self.discovering {
            tokio::time::sleep(POLL).await;
        }
        alone()
    }

    /// Asks the network `question`: [`Asker::ask_among`] the nodes that could
    /// coordinate it now.
    pub async fn ask(
        &self,
        question: Question<'_>,
        restart: Restart,
        on: &mut impl FnMut(Heard<'_>),
    ) -> Result<Answered> {
        let candidates = self.coordinators(question.model).await?;
        self.ask_among(candidates, question, restart, on).await
    }

    /// Asks the network `question`, trying each of `candidates` (and those that
    /// show up meanwhile), the best first, until one answers; one that fails
    /// mid-answer is left too, as `restart` says. `on` hears who is asked, who
    /// fails, and the text as it grows.
    ///
    /// Fails with [`NoCoordinator`] when no node could answer, with [`Uncovered`]
    /// when every one that answered found the model uncovered, as busy when
    /// those that could stayed busy, with [`ContextTooLong`] or [`NoRoom`] when
    /// the conversation does not fit (in the model's context, or in the memory
    /// of every chain tried), and with [`BadQuestion`] when it cannot be sent.
    pub async fn ask_among(
        &self,
        mut candidates: Vec<PeerId>,
        question: Question<'_>,
        restart: Restart,
        on: &mut impl FnMut(Heard<'_>),
    ) -> Result<Answered> {
        let model = question.model;
        let finder = self.finder(model)?;
        let request = ChatRequest {
            model: finder.model.clone(),
            messages: question.messages.iter().map(ChatMessage::from).collect(),
            max_tokens: (question.max_tokens).map(|n| u32::try_from(n).unwrap_or(u32::MAX)),
            stop: question.stop.to_vec(),
            conversation: question.conversation,
        };
        // No node could take it: none is to blame for it.
        request.check().map_err(|e| BadQuestion(format!("{e:#}")))?;
        let _turn = self.asking.acquire().await?;
        // Those asked already, and those busy since the last wait.
        let (mut tried, mut busy): (Vec<PeerId>, Vec<PeerId>) = Default::default();
        let mut waits = self.busy_waits.iter();
        let mut failures = Vec::new();
        // What the last node of a chain with no room for the conversation said.
        let mut no_room: Option<NoRoom> = None;
        // What the last coordinator that found the model uncovered said.
        let mut uncovered: Option<String> = None;
        loop {
            let next = (candidates.into_iter()).find(|p| !tried.contains(p) && !busy.contains(p));
            let Some(peer) = next else {
                let wait = match busy.is_empty() {
                    true => None,
                    false => waits.next(),
                };
                let Some(wait) = wait else {
                    if let Some(no_room) = no_room {
                        return Err(no_room.into());
                    }
                    if busy.is_empty() {
                        // Every one that answered said the model is not covered.
                        if let (true, Some(why)) = (failures.is_empty(), uncovered) {
                            return Err(Uncovered(why).into());
                        }
                        return Err(NoCoordinator { model, failures }.into());
                    }
                    bail!("every node that can answer with {model} is busy: try again in a while");
                };
                let note = format!(
                    "every coordinator is busy: asking again in {} s",
                    wait.as_secs_f64().ceil()
                );
                on(Heard::Waiting(&note));
                tokio::time::sleep(*wait).await;
                busy.clear();
                candidates = self.reachable(finder);
                continue;
            };
            on(Heard::Asking(peer));
            let (said, why) = match self.ask_one(peer, model, request.clone(), on).await {
                Outcome::Done(answered) => return Ok(answered),
                Outcome::TooLong(too_long) => return Err(too_long.into()),
                Outcome::Busy(why) => {
                    busy.push(peer);
                    (false, why)
                }
                Outcome::NoRoom(room) => {
                    tried.push(peer);
                    let why = room.to_string();
                    no_room = Some(room);
                    (false, why)
                }
                Outcome::Unable(why) => {
                    tried.push(peer);
                    failures.push(format!("{peer}: {why}"));
                    (false, why)
                }
                Outcome::Uncovered(why) => {
                    // What this coordinator reaches: another may reach more, and
                    // it is no node's fault.
                    tried.push(peer);
                    uncovered = Some(why.clone());
                    (false, why)
                }
                Outcome::Failed { said, why } => {
                    // It may have fallen (a dropped connection comes as an
                    // error too): neither the next question nor the reserve's
                    // chain picks it for a while, unless only it can.
                    self.unreachable.cool(peer);
                    tried.push(peer);
                    failures.push(format!("{peer}: {why}"));
                    (said, why)
                }
            };
            tracing::warn!(%peer, said, "a coordinator did not answer: {why}");
            on(Heard::Failed {
                peer,
                why: &why,
                said,
            });
            if said && restart == Restart::BeforeText {
                return Err(anyhow!(
                    "{peer}, which was writing the answer, stopped: {why}"
                ));
            }
            // What the network looks like now: who is gone, who came.
            candidates = self.reachable(finder);
        }
    }

    /// Asks `peer` to answer `request` of `model`.
    async fn ask_one(
        &self,
        peer: PeerId,
        model: ModelId,
        request: ChatRequest,
        on: &mut impl FnMut(Heard<'_>),
    ) -> Outcome {
        let started = Instant::now();
        let mut reply = match self.node.chat(peer, request).await {
            Ok(reply) => reply,
            Err(e) => {
                let why = format!("{e:#}");
                return Outcome::Failed { said: false, why };
            }
        };
        let mut text = String::new();
        loop {
            let next = reply.next().await;
            let said = !text.is_empty();
            let chunk = match next {
                Some(Ok(chunk)) => chunk,
                Some(Err(e)) => {
                    let why = format!("{e:#}");
                    return Outcome::Failed { said, why };
                }
                None => unreachable!("the reply ends with its last chunk"),
            };
            match chunk {
                ChatChunk::Text(piece) => {
                    on(Heard::Text(&piece));
                    text.push_str(&piece);
                }
                ChatChunk::Waiting(note) => on(Heard::Waiting(&note)),
                ChatChunk::Done {
                    prompt_tokens,
                    completion_tokens,
                    cached_tokens,
                    finish,
                } => {
                    let completion = Completion {
                        text,
                        model,
                        prompt_tokens: prompt_tokens as usize,
                        reused: cached_tokens as usize,
                        stats: GenStats {
                            tokens: completion_tokens as usize,
                            elapsed: started.elapsed(),
                            ..GenStats::default()
                        },
                        finished: finish == FinishReason::Stop,
                        chain: Vec::new(),
                        rebuilds: 0,
                        recomputed: None,
                        // The coordinator knows; it does not say.
                        whole: false,
                    };
                    return Outcome::Done(Answered {
                        completion,
                        by: peer,
                    });
                }
                ChatChunk::Error {
                    kind: ChatErrorKind::ContextTooLong,
                    message,
                } => return Outcome::TooLong(ContextTooLong(message)),
                ChatChunk::Error {
                    kind: ChatErrorKind::NoRoomCoordinator,
                    message,
                } if !said => return Outcome::Unable(message),
                ChatChunk::Error {
                    kind: ChatErrorKind::NoRoom,
                    message,
                } if !said => {
                    return match NoRoom::of(&message) {
                        Some(room) => Outcome::NoRoom(room),
                        None => Outcome::Busy(message),
                    };
                }
                ChatChunk::Error {
                    kind: ChatErrorKind::NotCovered,
                    message,
                } if !said => return Outcome::Uncovered(message),
                ChatChunk::Error { kind, message } => {
                    let why = format!("{message} ({kind:?})");
                    return Outcome::Failed { said, why };
                }
            }
        }
    }
}

/// The waits of a test's asker when every coordinator is busy.
#[cfg(test)]
const TEST_BUSY_WAITS: [Duration; 2] = [Duration::from_millis(50), Duration::from_millis(50)];

/// An asker of tiny models, for tests: nothing is downloaded.
#[cfg(test)]
impl Asker {
    /// An asker for `model` alone, announced as the tiny GGUF at `path` is, as
    /// `name`. It waits for no coordinator to show up.
    pub fn of_tiny_model(
        config: NodeConfig,
        model: ModelId,
        path: &std::path::Path,
        name: &str,
    ) -> Result<Self> {
        let (node, peers) = join_as_client(config)?;
        let config = iamule_model::ModelConfig::read(path)?;
        let finder = ChainFinder::of_config(peers.clone(), model, name.into(), &config);
        let asker = Self::new(node, peers, Some(model), Downloads::No);
        Ok(Self {
            models: vec![(model, finder)],
            discovering: Instant::now(),
            busy_waits: &TEST_BUSY_WAITS,
            ..asker
        })
    }

    /// As `of_tiny_model`, but following the network (no fixed model) and with every
    /// one of `models` announced as the same tiny GGUF: several ready models, simulated.
    pub fn of_tiny_models(
        config: NodeConfig,
        models: &[ModelId],
        path: &std::path::Path,
        name: &str,
    ) -> Result<Self> {
        let (node, peers) = join_as_client(config)?;
        let config = iamule_model::ModelConfig::read(path)?;
        let finders = models
            .iter()
            .map(|&model| {
                let finder = ChainFinder::of_config(peers.clone(), model, name.into(), &config);
                (model, finder)
            })
            .collect();
        let asker = Self::new(node, peers, None, Downloads::No);
        Ok(Self {
            models: finders,
            discovering: Instant::now(),
            busy_waits: &TEST_BUSY_WAITS,
            ..asker
        })
    }

    /// Whether it ever made the client of before, which loads the model.
    pub fn made_local(&self) -> bool {
        self.local
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .is_some()
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::collections::HashSet;
    use std::path::Path;

    use iamule_model::testing::{TINY_EXPERTS, TINY_LAYERS};
    use std::sync::atomic::{AtomicUsize, Ordering};

    use iamule_net::{Holdings, Multiaddr, NO_ROOM_MEMORY, NetEvent};
    use tokio::time::timeout;

    use super::*;
    use crate::bench::{listening_addr, loopback};
    use crate::coordinate::tests::{Coordinating, ask, coordinating, one, question};
    use crate::node::tests::{TINY, tiny_file, tramo};

    /// The model the tiny GGUF stands for.
    pub(crate) const MODEL: ModelId = ModelId::Qwen3_4b;

    /// An asker of the tiny model at `path`, once it heard each of `nodes` (their
    /// peer and address) say what it serves.
    pub(crate) async fn asker_of(nodes: &[(PeerId, Multiaddr)], path: &Path) -> Asker {
        let config = loopback(nodes.iter().map(|(_, addr)| addr.clone()).collect());
        let asker = Asker::of_tiny_model(config, MODEL, path, TINY).unwrap();
        hearing(asker, nodes).await
    }

    /// As [`asker_of`], also asking for `unserved`, a model no node of `nodes` holds.
    pub(crate) async fn asker_of_unserved(
        nodes: &[(PeerId, Multiaddr)],
        path: &Path,
        unserved: ModelId,
    ) -> Asker {
        let mut asker = asker_of(nodes, path).await;
        let config = iamule_model::ModelConfig::read(path).unwrap();
        let finder =
            ChainFinder::of_config(asker.peers.clone(), unserved, "unserved".into(), &config);
        asker.models.push((unserved, finder));
        asker
    }

    /// As [`asker_of`], following the network, with each of `models` announced as the
    /// tiny model.
    pub(crate) async fn asker_of_models(
        nodes: &[(PeerId, Multiaddr)],
        path: &Path,
        models: &[ModelId],
    ) -> Asker {
        let config = loopback(nodes.iter().map(|(_, addr)| addr.clone()).collect());
        let asker = Asker::of_tiny_models(config, models, path, TINY).unwrap();
        hearing(asker, nodes).await
    }

    /// `asker`, once it heard each of `nodes` say what it serves.
    async fn hearing(asker: Asker, nodes: &[(PeerId, Multiaddr)]) -> Asker {
        let hears = async {
            loop {
                let heard = {
                    let table = lock(&asker.peers);
                    let serves = |peer: &PeerId| {
                        let mut peers = table.peers();
                        peers.any(|(p, e)| p == peer && e.holds_something())
                    };
                    nodes.iter().all(|(peer, _)| serves(peer))
                };
                if heard {
                    return;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        };
        timeout(Duration::from_secs(30), hears)
            .await
            .expect("the asker hears what the nodes serve");
        asker
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn the_models_the_network_serves_whole_are_ready() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let node = coordinating(&path, 0..TINY_LAYERS).await;
        let both = [ModelId::Qwen3_14b, MODEL];
        let asker = asker_of_models(&[(node.peer, node.addr.clone())], &path, &both).await;
        assert_eq!(asker.ready(&both), both, "in the order given");
        assert_eq!(
            asker.ready(&[ModelId::Glm47Flash, MODEL]),
            [MODEL],
            "no finder, not ready"
        );
        assert_eq!(asker.fixed(), None);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_model_half_covered_is_not_ready() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let node = coordinating(&path, 0..TINY_LAYERS / 2).await;
        let asker = asker_of(&[(node.peer, node.addr.clone())], &path).await;
        assert!(asker.serves_now(MODEL), "it holds something of it");
        assert!(asker.ready(&[MODEL]).is_empty());
    }

    /// What `asker` says asked `messages`, restarting as `restart` says, and what it heard.
    async fn asks(
        asker: &Asker,
        messages: &[Message],
        restart: Restart,
    ) -> (Result<Answered>, Vec<String>) {
        let mut heard = Vec::new();
        let mut on = |h: Heard<'_>| {
            heard.push(match h {
                Heard::Asking(peer) => format!("asking {peer}"),
                Heard::Failed { peer, said, .. } => format!("{peer} failed, said {said}"),
                Heard::Text(text) => text.to_string(),
                Heard::Waiting(note) => format!("waiting: {note}"),
            })
        };
        let question = Question {
            model: MODEL,
            messages,
            max_tokens: Some(12),
            stop: &[],
            conversation: None,
        };
        let asking = asker.ask(question, restart, &mut on);
        let answered = timeout(Duration::from_secs(60), asking).await.unwrap();
        (answered, heard)
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_client_with_nothing_of_the_model_gets_its_answer() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let node = coordinating(&path, 0..TINY_LAYERS).await;
        let (want, _) = ask(&node, question(TINY, &one(), &[])).await;
        assert!(!want.is_empty());
        let asker = asker_of(&[(node.peer, node.addr.clone())], &path).await;
        let (answered, heard) = asks(&asker, &one(), Restart::Always).await;
        let answered = answered.unwrap();
        assert_eq!(answered.by, node.peer);
        let done = &answered.completion;
        assert_eq!((done.text.as_str(), done.model), (want.as_str(), MODEL));
        assert_eq!(done.stats.tokens, 12);
        assert_eq!(heard[0], format!("asking {}", node.peer));
        assert_eq!(heard[1..].concat(), want, "the text as it came");
        // Nothing of the model was loaded, nor downloaded: the client that would
        // have was never made.
        assert!(!asker.made_local());
    }

    /// How a fake coordinator answers.
    #[derive(Clone, Copy)]
    enum Fake {
        /// It writes a word, then drops the question.
        Drops,
        /// It writes a word, then its node stops: the connection goes.
        Dies,
        /// It has no turn for any question.
        Busy,
        /// A node of its chain has no memory for any conversation.
        NoRoom,
        /// Its own PC has no memory to coordinate.
        Unable,
        /// The nodes do not cover the model, it says after waiting.
        Uncovered,
        /// It says why it waits, then answers "hi".
        Notes,
    }

    /// A node that says it holds the tiny model whole, faster than any (so it
    /// is asked first), and answers as `fake` says; the questions it got.
    async fn fake(fake: Fake) -> (PeerId, Multiaddr, Arc<AtomicUsize>) {
        let mut config = loopback(vec![]);
        config.holdings = Some(Holdings {
            model: TINY.into(),
            tramos: vec![tramo(0..TINY_LAYERS, true, 0..TINY_EXPERTS)],
            layer_micros: 1,
            ..Default::default()
        });
        let (node, mut events) = iamule_net::spawn(config).unwrap();
        let addr = listening_addr(&mut events).await.unwrap();
        let peer = node.peer_id();
        let asked = Arc::new(AtomicUsize::new(0));
        let count = asked.clone();
        tokio::spawn(async move {
            let _node = node;
            while let Some(event) = events.recv().await {
                let NetEvent::ChatRequest { reply, .. } = event else {
                    continue;
                };
                count.fetch_add(1, Ordering::Relaxed);
                let busy = ChatChunk::Error {
                    kind: ChatErrorKind::NoRoom,
                    message: "busy".into(),
                };
                let no_room = ChatChunk::Error {
                    kind: ChatErrorKind::NoRoom,
                    message: format!("{NO_ROOM_MEMORY}: the turn needs 9 GB of cache"),
                };
                match fake {
                    Fake::Busy => drop(reply.send(busy).await),
                    Fake::NoRoom => drop(reply.send(no_room).await),
                    Fake::Unable => {
                        let unable = ChatChunk::Error {
                            kind: ChatErrorKind::NoRoomCoordinator,
                            message: "this PC has 1 GB free".into(),
                        };
                        drop(reply.send(unable).await);
                    }
                    Fake::Uncovered => {
                        let uncovered = ChatChunk::Error {
                            kind: ChatErrorKind::NotCovered,
                            message: "layer 3 is held by no node".into(),
                        };
                        drop(reply.send(uncovered).await);
                    }
                    Fake::Notes => {
                        let done = ChatChunk::Done {
                            prompt_tokens: 1,
                            completion_tokens: 1,
                            cached_tokens: 0,
                            finish: iamule_net::FinishReason::Stop,
                        };
                        for chunk in [
                            ChatChunk::Waiting("x".into()),
                            ChatChunk::Text("hi".into()),
                            done,
                        ] {
                            let _ = reply.send(chunk).await;
                        }
                    }
                    Fake::Drops => drop(reply.send(ChatChunk::Text("t9 ".into())).await),
                    Fake::Dies => {
                        let _ = reply.send(ChatChunk::Text("t9 ".into())).await;
                        tokio::time::sleep(Duration::from_millis(300)).await;
                        // Its handle and its events go: the node stops.
                        return;
                    }
                }
            }
        });
        (peer, addr, asked)
    }

    /// A coordinating node of the tiny model, a fake one that answers as `fake`
    /// says, an asker that heard both, and what the real node answers alone.
    async fn with_fake(
        fake_one: Fake,
        path: &Path,
    ) -> (Coordinating, PeerId, Arc<AtomicUsize>, Asker, String) {
        let node = coordinating(path, 0..TINY_LAYERS).await;
        let (want, _) = ask(&node, question(TINY, &one(), &[])).await;
        let (fake_peer, fake_at, asked) = fake(fake_one).await;
        let nodes = [(fake_peer, fake_at), (node.peer, node.addr.clone())];
        let asker = asker_of(&nodes, path).await;
        let found = asker.coordinators(MODEL).await.unwrap();
        assert_eq!(found, [fake_peer, node.peer], "the fake one looks the best");
        (node, fake_peer, asked, asker, want)
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_coordinator_that_fails_mid_answer_leaves_it_to_another() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        for how in [Fake::Drops, Fake::Dies] {
            let (node, dies, _, asker, want) = with_fake(how, &path).await;
            let (answered, heard) = asks(&asker, &one(), Restart::Always).await;
            let answered = answered.unwrap();
            assert_eq!(answered.by, node.peer);
            assert_eq!(answered.completion.text, want);
            let starts_over = [
                format!("asking {dies}"),
                "t9 ".into(),
                format!("{dies} failed, said true"),
                format!("asking {}", node.peer),
            ];
            assert_eq!(heard[..4], starts_over);
            assert_eq!(heard[4..].concat(), want);
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_fallen_coordinator_is_left_out_of_the_reserve_chains() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let (node, failed, _, asker, _) = with_fake(Fake::Dies, &path).await;
        assert!(asker.coordinators(MODEL).await.unwrap().contains(&failed));

        let (answered, _) = asks(&asker, &one(), Restart::Always).await;
        assert_eq!(answered.unwrap().by, node.peer);
        assert!(!asker.coordinators(MODEL).await.unwrap().contains(&failed));

        // The reserve the next request takes shares that cooling: it will not
        // chain through the node that just failed either.
        let reserve = asker.local();
        assert_eq!(
            reserve.cooling().without(),
            HashSet::from([crate::chain::LeftOut::Node(failed)])
        );
        asker.unreachable.cool(node.peer);
        assert!(
            reserve
                .cooling()
                .without()
                .contains(&crate::chain::LeftOut::Node(node.peer))
        );
    }
    #[tokio::test(flavor = "multi_thread")]
    async fn a_stream_that_went_out_does_not_start_over() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let (_node, _, _, asker, _) = with_fake(Fake::Drops, &path).await;
        let (answered, _) = asks(&asker, &one(), Restart::BeforeText).await;
        let e = answered.err().expect("it stopped mid-answer");
        assert!(!NoCoordinator::is_cause_of(&e), "{e}");
        assert!(e.to_string().contains("stopped"), "{e}");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_busy_coordinator_is_asked_again_and_never_answered_for() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        // Another that can answers meanwhile.
        let (node, _, _, asker, want) = with_fake(Fake::Busy, &path).await;
        let (answered, _) = asks(&asker, &one(), Restart::Always).await;
        assert_eq!(answered.unwrap().by, node.peer);
        assert_eq!(
            asks(&asker, &one(), Restart::Always)
                .await
                .0
                .unwrap()
                .completion
                .text,
            want
        );
        drop(node);

        // Busy alone: asked again after each wait, then the question fails as
        // busy, and this PC does not answer it.
        let (busy, at, asked) = fake(Fake::Busy).await;
        let asker = asker_of(&[(busy, at)], &path).await;
        let (answered, _) = asks(&asker, &one(), Restart::Always).await;
        let e = answered.err().expect("busy");
        assert!(e.to_string().contains("is busy"), "{e}");
        assert_eq!(asked.load(Ordering::Relaxed), 1 + asker.busy_waits.len());
        assert!(!asker.made_local());
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn the_asker_hears_why_the_coordinator_waits() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let (peer, at, _) = fake(Fake::Notes).await;
        let asker = asker_of(&[(peer, at)], &path).await;
        let (answered, heard) = asks(&asker, &one(), Restart::Always).await;
        answered.unwrap();
        assert_eq!(
            heard,
            [format!("asking {peer}"), "waiting: x".into(), "hi".into()]
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn busy_waits_are_heard() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let (busy, at, _) = fake(Fake::Busy).await;
        let asker = asker_of(&[(busy, at)], &path).await;
        let (answered, heard) = asks(&asker, &one(), Restart::Always).await;
        answered.err().expect("busy");
        let notes: Vec<_> = (heard.iter())
            .filter(|h| h.starts_with("waiting: every coordinator is busy"))
            .collect();
        assert_eq!(notes.len(), asker.busy_waits.len(), "{heard:?}");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn no_coordinator_when_no_node_holds_the_model() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let asker = asker_of(&[], &path).await;
        let (answered, heard) = asks(&asker, &one(), Restart::Always).await;
        let e = answered.err().expect("nobody to ask");
        assert!(NoCoordinator::is_cause_of(&e), "{e}");
        assert!(heard.is_empty());
        assert!(!asker.made_local());
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_connected_node_is_something_to_wait_for() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let (peer, addr, _) = fake(Fake::Busy).await;
        let asker = asker_of(&[(peer, addr)], &path).await;
        assert!(!asker.alone().await);
        let asker = asker_of(&[], &path).await;
        assert!(asker.alone().await);
    }

    /// Right after joining, no node connected yet is no answer: it
    /// waits for the network to show up first.
    #[tokio::test(start_paused = true)]
    async fn being_alone_waits_for_discovery() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let grace = Duration::from_millis(300);
        let asker = Asker {
            discovering: Instant::now() + grace,
            ..asker_of(&[], &path).await
        };
        let started = Instant::now();
        assert!(asker.alone().await);
        assert!(started.elapsed() >= grace - POLL);
    }

    /// A chain with no room for the conversation is no busy coordinator: the
    /// next is asked at once, and with none left the conversation does not fit.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_chain_with_no_room_leaves_it_to_another_then_does_not_fit() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let (node, _, asked, asker, want) = with_fake(Fake::NoRoom, &path).await;
        let (answered, _) = asks(&asker, &one(), Restart::Always).await;
        let answered = answered.unwrap();
        assert_eq!((answered.by, answered.completion.text), (node.peer, want));
        assert_eq!(
            asked.load(Ordering::Relaxed),
            1,
            "asked once, not waited for"
        );
        drop(node);

        let (full, at, asked) = fake(Fake::NoRoom).await;
        let asker = asker_of(&[(full, at)], &path).await;
        let (answered, _) = asks(&asker, &one(), Restart::Always).await;
        let e = answered.err().expect("no room");
        assert!(
            matches!(e.downcast_ref::<NoRoom>(), Some(NoRoom::Memory(_))),
            "{e}"
        );
        assert!(
            crate::client::unfit(&e).is_some(),
            "the API says it does not fit"
        );
        assert_eq!(asked.load(Ordering::Relaxed), 1);
        assert!(!asker.made_local());
    }

    /// A coordinator whose own PC lacks the memory is no chain short of room: the
    /// next is asked at once, it is not left out for a while, and with none left
    /// the user is told no node could coordinate, not that the context is too long.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_coordinator_without_memory_is_no_conversation_that_does_not_fit() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let (node, unable, asked, asker, want) = with_fake(Fake::Unable, &path).await;
        let (answered, _) = asks(&asker, &one(), Restart::Always).await;
        let answered = answered.unwrap();
        assert_eq!((answered.by, answered.completion.text), (node.peer, want));
        assert_eq!(
            asked.load(Ordering::Relaxed),
            1,
            "asked once, not waited for"
        );
        assert!(
            asker.coordinators(MODEL).await.unwrap().contains(&unable),
            "no node to blame: it is not cooled"
        );
        drop(node);

        let (only, at, asked) = fake(Fake::Unable).await;
        let asker = asker_of(&[(only, at)], &path).await;
        let (answered, _) = asks(&asker, &one(), Restart::Always).await;
        let e = answered.err().expect("no coordinator");
        assert!(NoCoordinator::is_cause_of(&e), "{e}");
        assert!(e.downcast_ref::<NoRoom>().is_none(), "{e}");
        assert!(crate::client::unfit(&e).is_none(), "{e}");
        assert_eq!(asked.load(Ordering::Relaxed), 1);
    }

    /// Coverage is what each coordinator reaches: one that found the model uncovered
    /// is left like any that fails, and the next may answer.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_coordinator_that_found_the_model_uncovered_leaves_it_to_another() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let (node, uncovered, asked, asker, want) = with_fake(Fake::Uncovered, &path).await;
        let (answered, _) = asks(&asker, &one(), Restart::Always).await;
        let answered = answered.unwrap();
        assert_eq!((answered.by, answered.completion.text), (node.peer, want));
        assert_eq!(asked.load(Ordering::Relaxed), 1);
        assert!(
            asker
                .coordinators(MODEL)
                .await
                .unwrap()
                .contains(&uncovered),
            "no node to blame: it is not cooled"
        );
        drop(node);

        // Every coordinator says so: the nodes do not cover the model.
        let (only, at, asked) = fake(Fake::Uncovered).await;
        let asker = asker_of(&[(only, at)], &path).await;
        let (answered, _) = asks(&asker, &one(), Restart::Always).await;
        let e = answered.err().expect("uncovered");
        assert!(crate::chain::Uncovered::is_cause_of(&e), "{e}");
        assert!(!NoCoordinator::is_cause_of(&e), "{e}");
        assert_eq!(asked.load(Ordering::Relaxed), 1);
    }

    /// A question no node could take fails as such, and no node is to blame:
    /// the next one goes as usual.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_question_that_cannot_be_sent_blames_no_node() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let node = coordinating(&path, 0..TINY_LAYERS).await;
        let asker = asker_of(&[(node.peer, node.addr.clone())], &path).await;
        let stops: Vec<String> = (0..1000).map(|i| format!("stop {i}")).collect();
        let (messages, mut quiet) = (one(), |_: Heard<'_>| {});
        let question = Question {
            model: MODEL,
            messages: &messages,
            max_tokens: Some(12),
            stop: &stops,
            conversation: None,
        };
        let asking = asker.ask(question, Restart::Always, &mut quiet);
        let e = timeout(Duration::from_secs(30), asking)
            .await
            .unwrap()
            .err();
        let e = e.expect("too many stop texts");
        assert!(e.downcast_ref::<BadQuestion>().is_some(), "{e}");
        assert_eq!(asker.coordinators(MODEL).await.unwrap(), [node.peer]);
        let (answered, _) = asks(&asker, &one(), Restart::Always).await;
        assert_eq!(answered.unwrap().by, node.peer);
    }
}
