//! The target model as seen from the client: embedding and LM head run
//! locally, every transformer block runs on a chain of remote stages.
//!
//! A chain can break in the middle of an answer: a node leaves, or gives its
//! layers back to the PC it runs on. [`Replaying`] then has the chain chosen
//! again and repeats, call by call, everything sent since the conversation
//! began, so the answer goes on with the very same tokens.

use std::collections::HashSet;
use std::fmt;
use std::ops::Range;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Result, bail};
use iamule_control::{READING_CONVERSATION, STARTING_OVER};
use iamule_model::{
    CHUNK, GreedyLm, HiddenDraft, LOOKUP_MAX, MediaRows, MtpDraft, Stage, computing_on,
};
use iamule_net::{
    Activations, Ledger, NodeHandle, PeerId, Scope, StageFailed, StagePositions, StageRequest,
    is_cache_lost, is_no_room_memory, is_no_room_quota, node_said,
};
use tokio::sync::{mpsc, oneshot};
use tracing::warn;

use crate::audit::Audit;
use crate::backlog::BUSY;
use crate::chain::{
    COVERAGE_WAIT, Chain, ChainFinder, Cooling, LeftOut, NoChain, Uncovered, first_only,
};
use crate::client::new_session;
use crate::llama::LlamaSession;
use crate::node::{Job, check_activations, lock, to_activations, to_stage_positions, to_tensor};
use crate::outward::INTERNAL;
use crate::whole::WholeLocal;

/// A question starts over at most this many times, however many calls it takes,
/// because its chain broke or a node lost what it had read. A call is also given up
/// after this many rebuilds for lack of room, counted apart.
pub const MAX_REBUILDS: usize = 3;
/// Pause before the n-th rebuild of a call (times n squared): a node that just
/// left is still listed for a moment, and choosing at once would pick it again.
const REBUILD_PAUSE: Duration = Duration::from_millis(500);

/// One node of a chain, and the layers the client expects it to run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hop {
    pub peer: PeerId,
    pub layers: Range<u32>,
    /// A disk tramo of the node detached from its trunk: a visit of its own, the
    /// chain's second to the node, which keeps its own caches there (the call's
    /// `visit` is 1).
    pub detached: bool,
}

impl Hop {
    /// What leaving this hop out of a chain leaves out: the node, or only its
    /// detached visit.
    pub fn left_out(&self) -> LeftOut {
        match self.detached {
            true => LeftOut::Detached(self.peer),
            false => LeftOut::Node(self.peer),
        }
    }
}

/// The hops of a chosen chain (a detached stop is a tramo of no trunk in it).
pub fn hops(chain: &Chain) -> Vec<Hop> {
    chain
        .iter()
        .map(|(peer, tramo)| Hop {
            peer: *peer,
            layers: tramo.layers.clone(),
            detached: !tramo.trunk,
        })
        .collect()
}

/// Marks an error as the chain's: a node did not answer, or answered that it
/// no longer holds the conversation. What the nodes held of it is gone, and
/// rebuilding the chain is worth a try.
#[derive(Debug)]
pub struct Broken;

impl fmt::Display for Broken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "the chain of nodes broke")
    }
}

/// A node said the conversation does not fit: never worth a plain rebuild.
/// Each carries the node's own words.
#[derive(Debug)]
pub enum NoRoom {
    /// It would take the PC past its share of the node's memory: another chain
    /// without it may take the turn.
    Quota(String),
    /// The node has no memory for it: another chain without it may.
    Memory(String),
}

impl fmt::Display for NoRoom {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NoRoom::Quota(said) | NoRoom::Memory(said) => write!(f, "{said}"),
        }
    }
}

impl std::error::Error for NoRoom {}

impl NoRoom {
    /// What a node `said` means, if it had no room for the turn.
    pub fn of(said: &str) -> Option<Self> {
        if is_no_room_quota(said) {
            Some(NoRoom::Quota(said.to_string()))
        } else if is_no_room_memory(said) {
            Some(NoRoom::Memory(said.to_string()))
        } else {
            None
        }
    }
}

/// Why a turn was computed in full instead of going on from what the nodes held.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Recomputed {
    /// The nodes never held it: a new conversation, or one this client forgot.
    NotHeld,
    /// A node went away or did not answer.
    ChainBroke,
    /// A node answered that it no longer held the conversation.
    CacheLost,
    /// A node had no room for the turn, and another chain was taken.
    NoRoomOnNode,
    /// The conversation went back further than the model's state can.
    CannotRewind,
}

impl fmt::Display for Recomputed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Recomputed::NotHeld => "not held on the nodes (new conversation)",
            Recomputed::ChainBroke => "the chain broke",
            Recomputed::CacheLost => "the nodes had dropped it (cache lost)",
            Recomputed::NoRoomOnNode => "a node had no room",
            Recomputed::CannotRewind => "the model cannot go back that far",
        })
    }
}

/// Why a failed call is worth a rebuild of the chain, if it is.
fn worth_rebuilding(e: &anyhow::Error) -> Option<Recomputed> {
    if e.is::<NoRoom>() {
        return Some(Recomputed::NoRoomOnNode);
    }
    if !e.is::<Broken>() {
        return None;
    }
    Some(if node_said(e).is_some_and(is_cache_lost) {
        Recomputed::CacheLost
    } else {
        Recomputed::ChainBroke
    })
}

/// Hears the notes of a turn that reads its conversation: again, as
/// [`STARTING_OVER`] begins them, or a long stretch of it, as
/// [`READING_CONVERSATION`] does.
#[derive(Clone)]
pub(crate) struct Restarts(Arc<dyn Fn(String) + Send + Sync>);

impl Restarts {
    pub(crate) fn new(tell: impl Fn(String) + Send + Sync + 'static) -> Self {
        Self(Arc::new(tell))
    }

    pub(crate) fn tell(&self, note: impl Into<String>) {
        (self.0)(note.into());
    }
}

impl fmt::Debug for Restarts {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Restarts")
    }
}

/// Positions past those reached that a turn under way asks for when no chain has
/// room for all it announced.
const LESS_MARGIN: u32 = 512;

/// What the client keeps of the turn in hand for the calls it makes: the
/// position announced, which hops of the chain were told, and which nodes
/// had no room for it.
#[derive(Debug, Default)]
pub struct TurnState {
    /// The position the turn reaches; 0 if it was not announced.
    until: u32,
    /// What it announced first; `until` goes below it when no chain has the room.
    announced: u32,
    /// The furthest position of a call of the turn.
    reached: u32,
    /// Where `reached` was when the turn last asked for less: once from each.
    asked_less_at: u32,
    /// Every hop answered a call of the turn: its answer may be on its way.
    started: bool,
    /// Hops of the current chain already told `until`.
    told: HashSet<usize>,
    /// Nodes that answered during this turn that they have no room for it.
    full: HashSet<LeftOut>,
    /// What the last of them said.
    refused: Option<String>,
    /// Hops of the current chain that answered a call of the turn.
    answered: HashSet<usize>,
    /// Hears once that every hop has: the nodes took the turn.
    taken: Option<oneshot::Sender<()>>,
    /// Hears that the turn reads the conversation, again or a long stretch of it.
    restarts: Option<Restarts>,
    /// The last percent of a long read told to `restarts`.
    read_told: Option<usize>,
    /// The calls made now repeat earlier ones on a rebuilt chain.
    repeating: bool,
    /// No llama.cpp session fit the GPU for this turn: its calls go on the chain, without
    /// asking the GPU's memory again at every token.
    chain_only: bool,
    /// The nodes that failed lately, shared with the client and kept from turn
    /// to turn.
    cooling: Cooling,
    /// Nodes whose lost cache, full queue or internal error was let pass once in
    /// this turn.
    forgiven: HashSet<PeerId>,
}

impl TurnState {
    /// Leaves in `cooling` the nodes that fail its calls, and spares them.
    pub fn avoiding(cooling: Cooling) -> Self {
        Self {
            cooling,
            ..Self::default()
        }
    }

    /// A new turn, reaching `until` positions. Whoever was to hear that it
    /// was taken still is.
    pub fn announce(&mut self, until: usize) {
        let until = u32::try_from(until).unwrap_or(u32::MAX);
        *self = Self {
            until,
            announced: until,
            taken: self.taken.take(),
            restarts: self.restarts.take(),
            cooling: self.cooling.clone(),
            ..Self::default()
        };
    }

    /// `restarts` hears each time the turn reads the conversation again, and how
    /// far a long read of it is; `None` lets go of whoever did.
    pub(crate) fn tell_restarts(&mut self, restarts: Option<Restarts>) {
        self.restarts = restarts;
    }

    /// A call has read `done` of the `total` positions it brings. Only a call that
    /// goes in several chunks is told, once per percent; a replay is not, as the
    /// note that the turn started over stands for it.
    fn reading(&mut self, done: usize, total: usize) {
        if total <= CHUNK || done >= total || self.repeating {
            return;
        }
        let percent = done * 100 / total;
        if self.read_told == Some(percent) {
            return;
        }
        self.read_told = Some(percent);
        if let Some(Restarts(tell)) = &self.restarts {
            tell(format!("{READING_CONVERSATION} ({percent}%)"));
        }
    }

    /// The chain broke and is chosen again, for the `attempt`th time in a question.
    fn restarted(&self, attempt: usize) {
        if let Some(Restarts(tell)) = &self.restarts {
            tell(format!("{STARTING_OVER} ({attempt} of {MAX_REBUILDS})"));
        }
    }

    /// `taken` hears once that every hop of the chain answered the turn's
    /// first call, where a node refuses a turn it has no room for.
    pub fn tell_when_taken(&mut self, taken: Option<oneshot::Sender<()>>) {
        self.taken = taken;
    }

    /// Whoever was to hear that the turn was taken, if not told yet: a turn that
    /// failed hands it on to the turn that goes again.
    pub fn untold(&mut self) -> Option<oneshot::Sender<()>> {
        self.taken.take()
    }

    /// Whether the turn's calls are to go on the chain, as no session fit the GPU.
    pub fn chain_only(&self) -> bool {
        self.chain_only
    }

    /// The turn's calls go on the chain from now on.
    pub fn stay_on_chain(&mut self) {
        self.chain_only = true;
    }

    /// The position the turn reaches; 0 if it was not announced.
    pub fn until(&self) -> usize {
        self.until as usize
    }

    /// Hop `hop` of the `hops` of the chain answered a call of the turn.
    pub fn answered(&mut self, hop: usize, hops: usize) {
        self.answered.insert(hop);
        if self.answered.len() == hops {
            self.started = true;
            if let Some(taken) = self.taken.take() {
                let _ = taken.send(());
            }
        }
    }

    /// The `until` of the next call to hop `hop`, which reaches position `end`:
    /// the turn's on the first call to it, 0 afterwards.
    pub fn until_for(&mut self, hop: usize, end: usize) -> u32 {
        self.reached = self.reached.max(u32::try_from(end).unwrap_or(u32::MAX));
        if self.told.insert(hop) { self.until } else { 0 }
    }

    /// What a failed call to a hop ([`Hop::left_out`]) means for the turn: a node
    /// with no room for it is a [`NoRoom`] (and is kept out of the next chains of
    /// the turn: the node, or only its detached visit); anything else broke the
    /// chain, and the node is left out for a while if another can do its work.
    pub fn failed(&mut self, visit: LeftOut, err: anyhow::Error) -> anyhow::Error {
        let Some(said) = node_said(&err) else {
            return err.context(Broken);
        };
        // Not cooled for having no room: a client that asks too much would push
        // nodes out for every question this PC coordinates.
        if let Some(room) = NoRoom::of(said) {
            self.full.insert(visit);
            self.refused = Some(said.to_string());
            return room.into();
        }
        let (LeftOut::Node(peer) | LeftOut::Detached(peer)) = visit;
        // Honest nodes answer these too (a session expired, a restart, many calls
        // waiting): the first one in a turn is let pass. So is a failure told by
        // number: older nodes answer that for a regenerated answer they cannot roll
        // back to.
        let passing = is_cache_lost(said) || said.starts_with(BUSY) || said.starts_with(INTERNAL);
        if !(passing && self.forgiven.insert(peer)) {
            self.cooling.cool(peer);
        }
        err.context(Broken)
    }

    /// For a turn under way that no chain has the memory for: announces only
    /// [`LESS_MARGIN`] past what it reached, to every node again. Calls past that
    /// go unannounced, admitted while they fit; one that does not comes back
    /// here from further on. False if there is nothing new to ask: a turn not
    /// started is the asker's to retry, and a quota is not a lack of memory.
    fn ask_less(&mut self) -> bool {
        let memory = self.refused.as_deref().is_some_and(|said| {
            is_no_room_memory(said) && !said.contains(iamule_control::CHANGING_MODELS)
        });
        let less = self.reached.saturating_add(LESS_MARGIN).min(self.announced);
        if !(self.started && memory && self.reached > self.asked_less_at && less != self.until) {
            return false;
        }
        warn!("no room for the whole turn: asking the nodes for up to position {less}");
        self.asked_less_at = self.reached;
        self.until = less;
        self.full.clear();
        true
    }

    /// A chain chosen again, without the nodes that had no room for the turn;
    /// its first call to each hop announces the turn again. `attempt` counts
    /// from 1, as in [`Rebuild::rebuild`]. If only those nodes
    /// could make a chain, a turn under way asks them for less
    /// ([`TurnState::ask_less`]); else it does not fit: [`NoRoom::Memory`].
    pub async fn rechoose(
        &mut self,
        finder: &ChainFinder,
        attempt: usize,
        why: Recomputed,
    ) -> Result<Vec<Hop>> {
        // A node with no room is full, not gone: there is nothing to wait
        // for, neither the pause for a leaving node to drop off the list nor
        // the network to cover the model again. Another chain is there now,
        // or the turn does not fit.
        let patience = if why == Recomputed::NoRoomOnNode {
            Duration::ZERO
        } else {
            tokio::time::sleep(REBUILD_PAUSE * (attempt * attempt) as u32).await;
            COVERAGE_WAIT
        };
        let cooling = self.cooling.clone();
        let chain = loop {
            let full = self.full.clone();
            let chain = finder
                .wait_without(
                    patience,
                    Duration::ZERO,
                    || finder.sparing(&full, &cooling),
                    first_only(|missing| {
                        warn!(
                            "waiting up to {} s (longer while nodes take pieces of it) for the network to cover the model again: {missing}",
                            COVERAGE_WAIT.as_secs()
                        );
                    }),
                )
                .await;
            match chain {
                Ok(chain) => break chain,
                Err(NoChain::OnlyThroughThem) => {
                    if why == Recomputed::NoRoomOnNode && self.ask_less() {
                        continue;
                    }
                    let said = self.refused.clone().unwrap_or_default();
                    // Not full, only changing models: said as layers nobody holds now.
                    if said.contains(iamule_control::CHANGING_MODELS) {
                        return Err(Uncovered(said).into());
                    }
                    return Err(NoRoom::of(&said).unwrap_or(NoRoom::Memory(said)).into());
                }
                Err(NoChain::Missing(missing)) => {
                    let said = format!("the network no longer covers the model: {missing}");
                    return Err(Uncovered(said).into());
                }
            }
        };
        self.told.clear();
        self.answered.clear();
        Ok(hops(&chain))
    }
}

/// Where a chain's stage calls go: to its nodes over the network, and, for the
/// coordinator of a node, the calls to that node itself straight to its work
/// loop, without the network.
#[derive(Clone)]
pub struct Stages {
    node: NodeHandle,
    /// The work loop of the node `node` is, if the calls to it go there. Weak:
    /// the work loop ends once the node is gone, whoever still holds this.
    own: Option<mpsc::WeakUnboundedSender<Job>>,
    /// The node's whole model in llama.cpp, for the turns its chain is all its own.
    whole: Option<Arc<WholeLocal>>,
}

impl From<NodeHandle> for Stages {
    fn from(node: NodeHandle) -> Self {
        Self {
            node,
            own: None,
            whole: None,
        }
    }
}

impl Stages {
    /// The calls of `node`'s own coordinator: those to `node` go to `jobs`, its work loop.
    pub(crate) fn of_node(node: NodeHandle, jobs: &mpsc::UnboundedSender<Job>) -> Self {
        Self {
            node,
            own: Some(jobs.downgrade()),
            whole: None,
        }
    }

    /// The same calls, reaching only what `scope` allows too.
    pub(crate) fn within(&self, scope: &Scope) -> Self {
        Self {
            node: self.node.within(scope),
            ..self.clone()
        }
    }

    /// The node they go out from.
    pub(crate) fn peer_id(&self) -> PeerId {
        self.node.peer_id()
    }

    /// The PCs these calls may reach.
    pub(crate) fn scope(&self) -> &Scope {
        self.node.scope()
    }

    /// What the node these calls go out from and each peer have done for each other.
    pub(crate) fn ledger(&self) -> &Ledger {
        self.node.ledger()
    }

    /// The same, its node's own whole turns going to `whole`.
    pub(crate) fn with_whole(self, whole: Option<Arc<WholeLocal>>) -> Self {
        Self { whole, ..self }
    }

    /// Whether every hop of `chain` is the node's own: its calls never leave the process.
    pub fn all_own(&self, chain: &[Hop]) -> bool {
        self.own.is_some() && chain.iter().all(|hop| hop.peer == self.node.peer_id())
    }

    /// Runs `request` on the stage of `peer`, as [`NodeHandle::forward_expecting`]
    /// does with `cols`.
    pub async fn forward(
        &self,
        peer: PeerId,
        request: StageRequest,
        cols: Option<usize>,
    ) -> Result<Activations> {
        let own = self.own.as_ref().filter(|_| peer == self.node.peer_id());
        let Some(own) = own else {
            // Another node learns who calls it, never whose question it is:
            // `asker` is not sent.
            let cols = cols.and_then(|cols| u32::try_from(cols).ok());
            return self.node.forward_expecting(peer, request, cols).await;
        };
        let stopped = || {
            anyhow::Error::from(StageFailed {
                peer,
                said: "the node stopped".into(),
            })
        };
        // The work loop takes it without the handle: it carries the scope from here.
        let request = StageRequest {
            scope: self.node.scope().narrowed(&request.scope),
            ..request
        };
        let (reply, response) = oneshot::channel();
        let job = Job::Stage {
            request: Box::new(request),
            reply,
            own: true,
        };
        let sent = own.upgrade().is_some_and(|jobs| jobs.send(job).is_ok());
        if !sent {
            return Err(stopped());
        }
        let response = response.await.map_err(|_| stopped())?;
        response.map_err(|said| StageFailed { peer, said }.into())
    }
}

pub struct RemoteTarget {
    /// Embedding + head only (no blocks). Peers never see token ids or logits.
    pub ends: Arc<Stage>,
    pub stages: Stages,
    /// The model, as nodes announce it.
    pub model: String,
    /// Peers serving consecutive layer ranges, in order. Each is told the layers
    /// expected of it: one whose holdings changed since answers `CACHE_LOST`.
    pub chain: Vec<Hop>,
    /// The PC whose question this is. Only the node on this PC is told it, to
    /// charge its quota; other nodes charge whoever calls them.
    pub asker: PeerId,
    /// Its conversation's id as this PC got it, `None` without one: with
    /// `asker`, who may go on from this conversation's caches.
    pub conversation: Option<u64>,
    pub session: u64,
    pub timing: Timing,
    /// Chooses the chain again when it breaks; `None` for a chain fixed by hand.
    pub finder: Option<ChainFinder>,
    /// The turn in hand, as announced.
    pub turn: TurnState,
    /// The conversation's MTP draft, if it drafts from the chain's hidden
    /// states: it takes in every chunk the last stage returns, in order, on
    /// the CPU.
    pub mtp: Option<Arc<Mutex<MtpDraft>>>,
    /// Optional sample verification of one hop against a verifier node.
    pub audit: Option<Audit>,
    /// Whether a chain chosen again is audited anew.
    pub audited: bool,
    /// The tokens embedded so far, in position order: a model with per-layer
    /// token embeddings picks a position's rows from the tokens before it.
    pub seen: Vec<u32>,
    /// What running whole in llama.cpp keeps between calls.
    pub whole: WholeRun,
    /// The pictures of the conversation and the rows they take; empty in a text one.
    pub media: Arc<MediaRows>,
}

impl Drop for RemoteTarget {
    /// A conversation that goes away (cut, failed or evicted) leaves nothing on its nodes.
    fn drop(&mut self) {
        self.turn_over(false);
    }
}

/// What runs a call: the llama.cpp session of the node, or the chain of stages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Ran {
    Whole,
    Chain,
}

/// Whether `chain` is one run of all `layers`, in order, none through disk.
fn covers_whole(chain: &[Hop], layers: usize) -> bool {
    let mut next = 0;
    for hop in chain {
        if hop.detached || hop.layers.start as usize != next {
            return false;
        }
        next = hop.layers.end as usize;
    }
    !chain.is_empty() && next == layers
}

/// What a [`RemoteTarget`] keeps when its node answers whole: the conversation's tokens
/// (kept only for a node with a whole model), its llama.cpp session and which engine ran
/// the last call.
#[derive(Default)]
pub struct WholeRun {
    history: Vec<u32>,
    seat: Option<LlamaSession>,
    ran: Option<Ran>,
}

/// Where the time of the calls to the target went.
#[derive(Debug, Clone, Default)]
pub struct Timing {
    pub calls: u32,
    /// Spent by the nodes computing, as they report it.
    pub node: Duration,
    /// Spent waiting for the nodes: computing plus the network.
    pub round_trips: Duration,
    /// Every call to every hop, only if asked for ([`Timing::logging`]).
    pub log: Option<Vec<HopCall>>,
}

/// One call to one hop of the chain.
#[derive(Debug, Clone)]
pub struct HopCall {
    pub peer: PeerId,
    pub layers: Range<u32>,
    /// The first position it computed.
    pub offset: usize,
    /// As the node reports it; `None` from one too old to say.
    pub computing: Option<Duration>,
    /// From sending the call to having its answer.
    pub round_trip: Duration,
    /// Its answer also waited for the verifier's ([`Audit`]).
    pub audited: bool,
}

impl Timing {
    /// Starts from zero, keeping each hop's calls if `log`.
    pub fn logging(log: bool) -> Self {
        Self {
            log: log.then(Vec::new),
            ..Self::default()
        }
    }

    /// Per call, in milliseconds: node computing, network, and everything
    /// this machine did itself during `elapsed`.
    pub fn per_call_ms(&self, elapsed: Duration) -> (f64, f64, f64) {
        let calls = f64::from(self.calls.max(1));
        let ms = |d: Duration| d.as_secs_f64() * 1e3 / calls;
        (
            ms(self.node),
            ms(self.round_trips.saturating_sub(self.node)),
            ms(elapsed.saturating_sub(self.round_trips)),
        )
    }
}

/// The order chunks go through the hops: in wave `w`, hop `h` runs chunk
/// `w - h`, as `(hop, chunk)`. Every hop gets the chunks in order, and while
/// one hop runs a chunk the hop before it already runs the next.
fn waves(chunks: usize, hops: usize) -> Vec<Vec<(usize, usize)>> {
    (0..chunks + hops.saturating_sub(1))
        .map(|w| {
            (0..hops)
                .filter(|&h| w >= h && w - h < chunks)
                .map(|h| (h, w - h))
                .collect()
        })
        .collect()
}

/// How long the "turn over" notice may take to reach a node: it only frees memory,
/// nothing waits for it.
const TURN_OVER_TIMEOUT: Duration = Duration::from_secs(10);

impl RemoteTarget {
    /// Tells `peer`, which ran the layers of `hop` as `session`, that the turn
    /// is over.
    fn say_over(
        &self,
        runtime: &tokio::runtime::Handle,
        peer: PeerId,
        hop: &Hop,
        session: u64,
        visit: u8,
        kept: bool,
    ) {
        let request = StageRequest {
            asker: self.asker,
            model: self.model.clone(),
            layers: hop.layers.clone(),
            session,
            visit,
            offset: u32::from(kept),
            until: 0,
            hidden: Activations::default(),
            positions: StagePositions::Run(0),
            scope: self.stages.scope().clone(),
        };
        let stages = self.stages.clone();
        runtime.spawn(async move {
            let _ =
                tokio::time::timeout(TURN_OVER_TIMEOUT, stages.forward(peer, request, None)).await;
        });
    }

    /// The same for the verifier's session, if the chain is audited.
    fn verifier_over(&self, runtime: &tokio::runtime::Handle, kept: bool) {
        let Some(audit) = &self.audit else {
            return;
        };
        if let Some(hop) = self.chain.get(audit.index()) {
            let (verifier, session) = audit.verifier();
            self.say_over(runtime, verifier, hop, session, 0, kept);
        }
    }

    /// Tells the nodes of the chain that the turn in hand is over, without waiting:
    /// with `kept` the conversation goes on and they only give back the room they
    /// reserved for the turn; otherwise they forget its caches too. A node that
    /// cannot take the notice (an older one, or gone) is left as it is, to expire.
    pub fn turn_over(&self, kept: bool) {
        // Dropped outside a runtime (a synchronous test): nobody to send it.
        let Ok(runtime) = tokio::runtime::Handle::try_current() else {
            return;
        };
        for hop in &self.chain {
            let visit = u8::from(hop.detached);
            self.say_over(&runtime, hop.peer, hop, self.session, visit, kept);
        }
        self.verifier_over(&runtime, kept);
        // The servers get a receipt for the work they did (best effort, like the
        // notice: an older node cannot take it).
        let servers: HashSet<PeerId> = self.chain.iter().map(|hop| hop.peer).collect();
        for peer in servers {
            let (node, model, session) =
                (self.stages.node.clone(), self.model.clone(), self.session);
            runtime.spawn(async move {
                let sent = node.send_receipt(peer, &model, session);
                match tokio::time::timeout(TURN_OVER_TIMEOUT, sent).await {
                    Ok(Ok(())) => {}
                    Ok(Err(e)) => tracing::debug!(%peer, "no receipt sent: {e:#}"),
                    Err(_) => tracing::debug!(%peer, "no receipt sent: timed out"),
                }
            });
        }
    }

    /// Whether nothing of the conversation itself keeps it off llama.cpp: no draft
    /// from the chain's states, no audit and no media.
    fn whole_allowed(&self) -> bool {
        self.mtp.is_none() && self.audit.is_none() && self.media.is_empty()
    }

    /// Whether its next call would run whole in llama.cpp.
    pub fn runs_whole(&self) -> bool {
        self.stages.whole.as_ref().is_some_and(|whole| {
            self.whole_allowed()
                && self.stages.all_own(&self.chain)
                && covers_whole(&self.chain, whole.layers())
                && whole.holds()
        })
    }

    /// Whether its last call ran whole in llama.cpp.
    pub fn answered_whole(&self) -> bool {
        self.whole.ran == Some(Ran::Whole)
    }

    /// Bytes its llama.cpp session takes on the GPU.
    pub fn seat_bytes(&self) -> u64 {
        let (whole, seat) = (self.stages.whole.as_ref(), self.whole.seat.as_ref());
        whole.zip(seat).map_or(0, |(whole, seat)| {
            whole.session_bytes(seat.n_ctx() as usize)
        })
    }

    /// The call in llama.cpp, or `None` when the chain must make it: no whole model, or
    /// no session that fits the GPU now.
    fn argmax_whole(&mut self, tokens: &[u32], offset: usize) -> Result<Option<Vec<u32>>> {
        let Some(whole) = self.stages.whole.clone() else {
            return Ok(None);
        };
        if self.turn.chain_only() || !self.runs_whole() || self.whole.history.len() < offset {
            return Ok(None);
        }
        let until = self.turn.until().max(offset + tokens.len());
        if !whole.fit(&mut self.whole.seat, until, LOOKUP_MAX) {
            self.turn.stay_on_chain();
            return Ok(None);
        }
        // Going whole starts a session of its own on the nodes, so they never reuse after it
        // the positions they hold from before. Coming back to the chain needs nothing: its
        // nodes answer `CACHE_LOST` for the positions they lack.
        if self.whole.ran == Some(Ran::Chain) {
            // The old session's nodes forget it now: nothing reaches it by its id later.
            self.turn_over(false);
            self.session = new_session();
        }
        let seat = self.whole.seat.as_mut().expect("fit left a session");
        let before = &self.whole.history[..offset];
        let sent = Instant::now();
        let turn = &mut self.turn;
        let predicted = computing_on(self.ends.device(), || {
            seat.argmax_after(before, tokens, offset, &mut |done, total| {
                turn.reading(done, total)
            })
        })?;
        let took = sent.elapsed();
        for hop in 0..self.chain.len() {
            self.turn.answered(hop, self.chain.len());
        }
        self.timing.calls += 1;
        self.timing.node += took;
        self.timing.round_trips += took;
        Ok(Some(predicted))
    }
}

impl GreedyLm for RemoteTarget {
    async fn argmax(&mut self, tokens: &[u32], offset: usize) -> Result<Vec<u32>> {
        let (predicted, ran) = match self.argmax_whole(tokens, offset)? {
            Some(predicted) => (predicted, Ran::Whole),
            None => (self.argmax_chain(tokens, offset).await?, Ran::Chain),
        };
        self.whole.ran = Some(ran);
        // Kept whatever the mode: llama.cpp may take over later and needs what came before.
        if self.whole.history.len() < offset {
            self.whole.history.clear();
        } else {
            self.whole.history.truncate(offset);
            self.whole.history.extend_from_slice(tokens);
        }
        Ok(predicted)
    }
}

impl RemoteTarget {
    /// The call to hop `h` of the chain for the rows `hidden` holds, from row `from`.
    fn stage_request(&mut self, h: usize, from: usize, hidden: Activations) -> StageRequest {
        let rows = from..from + hidden.rows as usize;
        let hop = &self.chain[h];
        let end = rows.end;
        StageRequest {
            asker: self.asker,
            model: self.model.clone(),
            layers: hop.layers.clone(),
            session: self.session,
            visit: u8::from(hop.detached),
            offset: from as u32,
            until: self.turn.until_for(h, end),
            hidden,
            positions: to_stage_positions(self.media.positions().of(rows)),
            scope: self.stages.scope().clone(),
        }
    }

    async fn argmax_chain(&mut self, tokens: &[u32], offset: usize) -> Result<Vec<u32>> {
        let chunks: Vec<&[u32]> = tokens.chunks(CHUNK).collect();
        self.ends.remember(&mut self.seen, tokens, offset)?;
        // Each chunk's hidden states between hops; a chunk is embedded when
        // the first hop takes it, not all of them before anything is sent.
        let mut hidden: Vec<_> = chunks.iter().map(|_| None).collect();
        let mut predicted = Vec::new();
        let last = self.chain.len().saturating_sub(1);
        // The width of what hop `h` answers: what the next one takes in. The last
        // hop's is the ends' to judge (`predict` refuses a wrong one).
        let width_after: Vec<Option<usize>> = (self.chain.iter().enumerate())
            .map(|(h, hop)| {
                let end = hop.layers.end as usize;
                (h < last).then(|| self.ends.config().width_entering(end))
            })
            .collect();
        self.turn.reading(0, tokens.len());
        for wave in waves(chunks.len(), self.chain.len()) {
            for &(h, c) in &wave {
                if h == 0 {
                    let ends = &self.ends;
                    let seen = &self.seen;
                    let media = &self.media;
                    let from = offset + c * CHUNK;
                    let embed = || to_activations(&ends.embed_media(seen, from, chunks[c], media)?);
                    hidden[c] = Some(computing_on(ends.device(), embed)?);
                }
            }
            let mut prepared = Vec::with_capacity(wave.len());
            for &(h, c) in &wave {
                let states = hidden[c]
                    .take()
                    .expect("each chunk is in one call at a time");
                let request = self.stage_request(h, offset + c * CHUNK, states);
                prepared.push((h, c, self.chain[h].peer, request));
            }
            let sent = Instant::now();
            // The audited hop's call, if this wave has it, goes apart with its position.
            let audited = self.audit.as_mut().filter(|a| a.is_on()).and_then(|a| {
                let at = prepared.iter().position(|(h, ..)| *h == a.index())?;
                Some((at, prepared.remove(at), a))
            });
            let stages = &self.stages;
            let widths = &width_after;
            let plain = prepared
                .into_iter()
                .map(move |(h, c, peer, request)| async move {
                    let sent = Instant::now();
                    let answer = stages.forward(peer, request, widths[h]).await;
                    ((h, c), (sent.elapsed(), false), answer)
                });
            // The verifier's answer is held to the width, the last hop's too.
            let config = self.ends.config();
            let chain = &self.chain;
            let audited_call = async move {
                let (at, (h, c, _, request), audit) = audited?;
                let width = config.width_entering(chain[h].layers.end as usize);
                let send = move |peer, request| stages.forward(peer, request, widths[h]);
                let sent = Instant::now();
                let answer = audit.check(request, width, send).await;
                Some((at, ((h, c), (sent.elapsed(), true), answer)))
            };
            let (mut answers, audited) =
                tokio::join!(futures::future::join_all(plain), audited_call);
            if let Some((at, answer)) = audited {
                answers.insert(at, answer);
            }
            self.timing.round_trips += sent.elapsed();
            let mut computing = 0;
            for ((h, c), (round_trip, audited), answer) in answers {
                let hop = &self.chain[h];
                let left_out = hop.left_out();
                let width = width_after[h];
                let answer = answer
                    .and_then(|a| answered_states(hop.peer, a, chunks[c].len(), width))
                    .map_err(|e| self.turn.failed(left_out, e))?;
                self.turn.answered(h, self.chain.len());
                computing = computing.max(answer.compute_micros);
                if let Some(log) = &mut self.timing.log {
                    let micros = answer.compute_micros;
                    log.push(HopCall {
                        peer: hop.peer,
                        layers: hop.layers.clone(),
                        offset: offset + c * CHUNK,
                        computing: (micros > 0).then(|| Duration::from_micros(micros.into())),
                        round_trip,
                        audited,
                    });
                }
                if h < last {
                    hidden[c] = Some(answer);
                    continue;
                }
                self.turn.reading(c * CHUNK + chunks[c].len(), tokens.len());
                // A call repeated after a rebuild gives the states the draft took in already.
                let draft = self.mtp.as_ref().filter(|_| !self.turn.repeating);
                // Only the last chunk's predictions are wanted (see `GreedyLm`).
                let wanted = c + 1 == chunks.len();
                if draft.is_none() && !wanted {
                    continue;
                }
                let ends = &self.ends;
                let take_in = || -> Result<()> {
                    let states = to_tensor(answer, ends.device())?;
                    if let Some(draft) = draft {
                        // The token after each position, where this call has it.
                        let first = c * CHUNK;
                        let next = &tokens[first + 1..(first + CHUNK + 1).min(tokens.len())];
                        lock(draft).absorb(offset + first, &states, next)?;
                    }
                    if wanted {
                        predicted = ends.predict(&states)?;
                    }
                    Ok(())
                };
                computing_on(ends.device(), take_in)?;
            }
            self.timing.node += Duration::from_micros(computing.into());
        }
        self.timing.calls += 1;
        Ok(predicted)
    }
}

/// The hidden states `peer` answered for a call of `rows` positions, if they
/// are that: `rows × cols`, every value finite. Anything else, from a broken or
/// hostile node, fails the call like any other error of that node.
fn answered_states(
    peer: PeerId,
    answer: Activations,
    rows: usize,
    cols: Option<usize>,
) -> Result<Activations> {
    let shape = (answer.rows as usize, answer.cols as usize);
    let expected = (rows, cols.unwrap_or(shape.1));
    let checked = if shape != expected {
        Err(format!(
            "answered {}x{} hidden states, sent {}x{}",
            shape.0, shape.1, expected.0, expected.1
        ))
    } else {
        check_activations(&answer).map_err(|e| e.to_string())
    };
    match checked {
        Ok(()) => Ok(answer),
        Err(said) => Err(StageFailed { peer, said }.into()),
    }
}

/// A new check of one hop of `chain`, in a session of the verifier's own.
pub(crate) fn audit_of(
    finder: &ChainFinder,
    chain: &[Hop],
    stages: &Stages,
    cooling: Cooling,
) -> Option<Audit> {
    let ledger = stages.ledger().clone();
    let (model, peers, scope) = (&finder.model, &finder.peers, &finder.scope);
    Audit::maybe_new(chain, model, peers, scope, cooling, new_session(), ledger)
}

/// A target that can be put together again after it broke.
pub trait Rebuild: GreedyLm {
    /// Makes the target usable again, with nothing cached. `why` says what broke,
    /// and `attempt` counts from 1: the restarts of the question for a broken chain
    /// or a lost cache, the rebuilds of the call in hand for anything else.
    fn rebuild(&mut self, attempt: usize, why: Recomputed) -> impl Future<Output = Result<()>>;

    /// The turn about to start reaches `until` positions; the first call to
    /// each stage says so.
    fn announce(&mut self, _until: usize) {}

    /// How far back the target's caches can go
    /// ([`iamule_model::ModelConfig::rewind_window`]).
    fn rewind_window(&self) -> Option<usize> {
        None
    }

    /// While `on`, the calls made repeat earlier ones on a rebuilt target,
    /// for the nodes' caches only: whatever else the target did with their
    /// results (hand its states to a draft) it did the first time.
    fn repeating(&mut self, _on: bool) {}
}

impl Rebuild for RemoteTarget {
    async fn rebuild(&mut self, attempt: usize, why: Recomputed) -> Result<()> {
        let Some(finder) = &self.finder else {
            bail!("this chain of nodes was fixed by hand")
        };
        // The old verifier's cache goes with the old chain.
        if let Ok(runtime) = tokio::runtime::Handle::try_current() {
            self.verifier_over(&runtime, false);
        }
        self.audit = None;
        if matches!(why, Recomputed::ChainBroke | Recomputed::CacheLost) {
            self.turn.restarted(attempt);
        }
        self.chain = self.turn.rechoose(finder, attempt, why).await?;
        if self.audited {
            let cooling = self.turn.cooling.clone();
            self.audit = audit_of(finder, &self.chain, &self.stages, cooling);
        }
        Ok(())
    }

    fn announce(&mut self, until: usize) {
        self.turn.announce(until);
    }

    fn rewind_window(&self) -> Option<usize> {
        // llama.cpp minds its own session.
        if self.runs_whole() {
            None
        } else {
            self.ends.config().rewind_window()
        }
    }

    fn repeating(&mut self, on: bool) {
        self.turn.repeating = on;
    }
}

/// A target whose calls are remembered and, when it breaks, made again on the
/// rebuilt target before going on.
///
/// The calls are repeated as they were made, with the same tokens in each: a
/// position computed in another batch could round differently and tip the
/// choice between two tokens, so only the same batches give the same answer.
/// The exception is the prefix of earlier turns ([`Replaying::assume`]),
/// computed again in one batch, as a first turn would.
pub struct Replaying<T> {
    pub inner: T,
    /// `(offset, tokens)` of every call since the last one at offset 0, or
    /// since the prefix [`Replaying::assume`] took as held.
    calls: Vec<(usize, Vec<u32>)>,
    /// Rebuilds made so far, over all calls.
    pub rebuilds: usize,
    /// Why the last rebuild was made.
    pub cause: Option<Recomputed>,
    /// Times the question in hand started over ([`MAX_REBUILDS`]).
    restarts: usize,
    /// The lowest offset the target's caches can go back to; 0 if any.
    floor: usize,
}

impl<T> Replaying<T> {
    pub fn new(inner: T) -> Self {
        Self {
            inner,
            calls: Vec::new(),
            rebuilds: 0,
            cause: None,
            restarts: 0,
            floor: 0,
        }
    }

    /// A new question: it has its own count of restarts.
    pub fn new_question(&mut self) {
        self.restarts = 0;
    }

    /// The lowest offset a call can start at without the target refusing it,
    /// other than 0, which starts the conversation over.
    pub fn floor(&self) -> usize {
        self.floor
    }

    /// Takes it that the nodes hold `prefix` at positions `0..prefix.len()`,
    /// from earlier turns of the conversation. If the chain breaks, the replay
    /// sends `prefix` again in one call, as a first turn would, rather than the
    /// many calls it was first computed in.
    pub fn assume(&mut self, prefix: &[u32]) {
        self.calls.clear();
        if !prefix.is_empty() {
            self.calls.push((0, prefix.to_vec()));
        }
    }
}

impl<T: Rebuild> Replaying<T> {
    /// The recorded calls again, then the one in hand.
    async fn replay(&mut self, tokens: &[u32], offset: usize) -> Result<Vec<u32>> {
        // A call at offset 0 starts the conversation over by itself.
        if offset > 0 {
            self.inner.repeating(true);
            let mut repeated = Ok(());
            for (at, sent) in &self.calls {
                if let Err(e) = self.inner.argmax(sent, *at).await {
                    repeated = Err(e);
                    break;
                }
            }
            self.inner.repeating(false);
            repeated?;
        }
        self.inner.argmax(tokens, offset).await
    }
}

impl<T: Rebuild> GreedyLm for Replaying<T> {
    async fn argmax(&mut self, tokens: &[u32], offset: usize) -> Result<Vec<u32>> {
        let mut result = self.inner.argmax(tokens, offset).await;
        let mut for_room = 0;
        loop {
            match result {
                Ok(predicted) => {
                    if offset == 0 {
                        self.calls.clear();
                    }
                    self.calls.push((offset, tokens.to_vec()));
                    self.floor = self.inner.rewind_window().map_or(0, |window| {
                        // A long call goes to the nodes in chunks: the last one counts.
                        let last = tokens.len().saturating_sub(1) % CHUNK + 1;
                        offset + tokens.len() - if last <= window { last } else { 0 }
                    });
                    return Ok(predicted);
                }
                Err(e) => {
                    let Some(why) = worth_rebuilding(&e) else {
                        return Err(e);
                    };
                    let starts_over = matches!(why, Recomputed::ChainBroke | Recomputed::CacheLost);
                    let made = if starts_over {
                        &mut self.restarts
                    } else {
                        &mut for_room
                    };
                    if *made == MAX_REBUILDS {
                        return Err(if starts_over {
                            e.context(format!(
                                "the answer started over {MAX_REBUILDS} times and was given up: \
                                 ask again"
                            ))
                        } else {
                            e
                        });
                    }
                    *made += 1;
                    let attempt = *made;
                    self.rebuilds += 1;
                    self.cause = Some(why);
                    warn!("{e:#}; choosing the nodes again ({attempt} of {MAX_REBUILDS})");
                    if let Err(failed) = self.inner.rebuild(attempt, why).await {
                        // The turn does not fit (no chain without the full nodes):
                        // said as the node said it.
                        if failed.is::<NoRoom>() {
                            return Err(failed);
                        }
                        return Err(failed.context(format!("after: {e:#}")));
                    }
                    result = self.replay(tokens, offset).await;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench::loopback;
    use crate::node::tests::{TINY, hidden, request_for, stage};
    use iamule_model::testing::{TINY_LAYERS, TINY_VOCAB, tiny_qwen35_mrope_gguf};
    use iamule_model::{EncodedImage, media_ids};
    use iamule_net::StagePositions;

    /// The work loop takes the calls of its own node without the handle that
    /// would write the scope into them.
    #[tokio::test]
    async fn a_call_to_the_own_node_carries_the_scope_too() {
        let (node, _events) = iamule_net::spawn(loopback(vec![])).unwrap();
        let me = node.peer_id();
        let (jobs, mut queue) = mpsc::unbounded_channel();
        let scope = Scope::only([me]);
        let stages = super::Stages::of_node(node, &jobs).within(&scope);
        let call = request_for(0..1, 1, 0, hidden(1, 1));
        tokio::spawn(async move { stages.forward(me, call, None).await });
        let Some(Job::Stage { request, own, .. }) = queue.recv().await else {
            panic!("the call never reached the work loop");
        };
        assert!(own);
        assert_eq!(request.scope, scope);
    }

    #[test]
    fn a_chain_is_whole_only_as_one_run_of_every_layer() {
        let me = PeerId::random();
        let hop = |layers: Range<u32>, detached| Hop {
            peer: me,
            layers,
            detached,
        };
        assert!(covers_whole(&[hop(0..36, false)], 36));
        assert!(covers_whole(&[hop(0..20, false), hop(20..36, false)], 36));
        assert!(!covers_whole(&[hop(0..20, false)], 36));
        assert!(!covers_whole(&[hop(0..20, false), hop(20..36, true)], 36)); // through disk
        assert!(!covers_whole(&[], 36));
    }

    /// A target on the ends of a tiny model with M-RoPE, its chain this node's
    /// own, whose work loop the test plays: every call of rows it gets.
    fn tiny_target() -> (
        RemoteTarget,
        mpsc::UnboundedReceiver<(u32, u32, StagePositions)>,
        mpsc::UnboundedSender<Job>,
    ) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("mrope.gguf");
        std::fs::write(&path, tiny_qwen35_mrope_gguf()).unwrap();
        let ends = stage(&path, 0..0, 0..0, true);
        let (node, _events) = iamule_net::spawn(loopback(vec![])).unwrap();
        let (jobs, mut queue) = mpsc::unbounded_channel();
        let (seen, calls) = mpsc::unbounded_channel();
        tokio::spawn(async move {
            while let Some(job) = queue.recv().await {
                if let Job::Stage { request, reply, .. } = job {
                    let (rows, cols) = (request.hidden.rows, request.hidden.cols);
                    let _ = reply.send(Ok(Activations {
                        rows,
                        cols,
                        data: vec![0.5; (rows * cols) as usize],
                        compute_micros: 0,
                    }));
                    if rows > 0 {
                        let _ = seen.send((request.offset, rows, request.positions));
                    }
                }
            }
        });
        let stages = super::Stages::of_node(node.clone(), &jobs);
        let target = RemoteTarget {
            ends: Arc::new(ends),
            stages,
            model: TINY.into(),
            chain: vec![Hop {
                peer: node.peer_id(),
                layers: 0..TINY_LAYERS,
                detached: false,
            }],
            asker: PeerId::random(),
            conversation: None,
            session: 1,
            timing: Default::default(),
            finder: None,
            turn: Default::default(),
            mtp: None,
            audit: None,
            audited: false,
            seen: Vec::new(),
            whole: Default::default(),
            media: Default::default(),
        };
        // The work loop lasts as long as its sender.
        (target, calls, jobs)
    }

    /// The 640x448 picture measured with mtmd, at row `start`.
    fn picture_at(target: &mut RemoteTarget, start: usize) {
        let width = target.ends.config().hidden_size;
        let image = EncodedImage {
            width,
            rows: vec![0.25; 280 * width],
            positions: (0..280).map(|i| [0, i / 20, i % 20]).collect(),
            advance: 20,
        };
        let mut media = MediaRows::default();
        media.push(start, Arc::new(image)).unwrap();
        target.media = Arc::new(media);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_target_with_pictures_never_runs_whole() {
        let (mut target, _calls, _jobs) = tiny_target();
        assert!(target.whole_allowed());
        picture_at(&mut target, 4);
        assert!(!target.whole_allowed());
    }

    /// Every chunk says where its rows sit: after a picture, not where they are
    /// cached.
    #[tokio::test(flavor = "multi_thread")]
    async fn chunks_carry_the_positions_of_a_picture() {
        let (mut target, mut calls, _jobs) = tiny_target();
        // Rows 400..680 are the picture: the cut at `CHUNK` (512) falls inside it.
        picture_at(&mut target, 400);

        let mut tokens: Vec<u32> = (0..700).map(|i| i % TINY_VOCAB as u32).collect();
        for (at, id) in media_ids(&[7; 32], 280).enumerate() {
            tokens[400 + at] = id;
        }
        target.argmax(&tokens, 0).await.unwrap();

        let (offset, rows, positions) = calls.recv().await.unwrap();
        assert_eq!((offset, rows), (0, 512));
        let StagePositions::Grid(grid) = positions else {
            panic!("the first chunk reaches the picture: {positions:?}")
        };
        assert_eq!(grid.len(), 512);
        assert_eq!((grid[399], grid[400]), ([399; 3], [400; 3]));
        assert_eq!(grid[511], [400, 405, 411]);

        let (offset, rows, positions) = calls.recv().await.unwrap();
        assert_eq!((offset, rows), (512, 188));
        let StagePositions::Grid(grid) = positions else {
            panic!("the second chunk starts inside the picture: {positions:?}")
        };
        assert_eq!(grid.len(), 188);
        assert_eq!((grid[0], grid[167]), ([400, 405, 412], [400, 413, 419]));
        // Text again, 20 positions past the picture's base.
        assert_eq!((grid[168], grid[187]), ([420; 3], [439; 3]));

        // A step of text after it says one position, not its row.
        target.argmax(&tokens[..1], 700).await.unwrap();
        let (offset, rows, positions) = calls.recv().await.unwrap();
        assert_eq!(
            (offset, rows, positions),
            (700, 1, StagePositions::Run(440))
        );
    }

    /// A call read in several chunks says how far it is, in order; one that fits
    /// a chunk says nothing.
    #[tokio::test(flavor = "multi_thread")]
    async fn only_a_long_read_says_how_far_it_is() {
        let (mut target, _calls, _jobs) = tiny_target();
        let heard = Arc::new(std::sync::Mutex::new(Vec::new()));
        let notes = heard.clone();
        let restarts = Restarts::new(move |note| lock(&notes).push(note));
        target.turn.tell_restarts(Some(restarts));
        let tokens: Vec<u32> = (0..1100).map(|i| i % TINY_VOCAB as u32).collect();

        target.argmax(&tokens[..CHUNK], 0).await.unwrap();
        assert!(lock(&heard).is_empty());
        target.argmax(&tokens, 0).await.unwrap();
        let said = [0, 46, 93].map(|p| format!("{READING_CONVERSATION} ({p}%)"));
        assert_eq!(*lock(&heard), said);
    }

    /// What a hop answers reaches the head only as the hidden states sent for:
    /// as many rows, as wide, all finite. Anything else fails the hop.
    #[test]
    fn an_answer_that_is_not_the_states_sent_for_fails_the_hop() {
        let peer = PeerId::random();
        let states = |rows: u32, cols: u32, value: f32| Activations {
            rows,
            cols,
            data: vec![value; (rows * cols) as usize],
            compute_micros: 0,
        };
        assert!(answered_states(peer, states(3, 4, 0.5), 3, Some(4)).is_ok());
        // The last hop: any width, the rows and values still checked.
        assert!(answered_states(peer, states(3, 7, 0.5), 3, None).is_ok());
        assert!(answered_states(peer, states(0, 7, 0.5), 3, None).is_err());
        for bad in [
            states(0, 4, 0.5),
            states(2, 4, 0.5),
            states(3, 5, 0.5),
            states(3, 4, f32::NAN),
            states(3, 4, f32::INFINITY),
        ] {
            let err = answered_states(peer, bad, 3, Some(4)).unwrap_err();
            assert!(node_said(&err).is_some(), "{err}");
        }
    }

    use std::collections::HashMap;

    use iamule_model::testing::{HiddenSumLm, SumDraft, SumLm};
    use iamule_model::{generate, generate_speculative};
    use iamule_net::{
        NO_ROOM_MEMORY, NO_ROOM_QUOTA, NetEvent, StageFailed, is_no_room_memory, is_no_room_quota,
    };

    use crate::conversation::{Conversation, Hidden};
    use crate::node::lock;

    /// A toy model (the next token is a function of the last one) behind a
    /// chain that breaks at the calls numbered in `breaks`, losing its cache,
    /// and whose node goes away without a word at the calls in `gone`.
    struct Flaky {
        rule: fn(u32) -> u32,
        cache: Vec<u32>,
        calls: usize,
        breaks: Vec<usize>,
        gone: Vec<usize>,
        rebuilt: usize,
        /// The batches the cache was built from, as `(offset, len)`.
        batches: Vec<(usize, usize)>,
    }

    impl Flaky {
        fn new(rule: fn(u32) -> u32, breaks: &[usize]) -> Self {
            Self {
                rule,
                cache: Vec::new(),
                calls: 0,
                breaks: breaks.to_vec(),
                gone: Vec::new(),
                rebuilt: 0,
                batches: Vec::new(),
            }
        }

        fn lose(&mut self, error: anyhow::Error) -> anyhow::Error {
            self.cache.clear();
            self.batches.clear();
            error.context(Broken)
        }
    }

    /// A stage call that failed with `text`, as [`NodeHandle::forward`] fails.
    fn said(text: &str) -> anyhow::Error {
        StageFailed {
            peer: PeerId::random(),
            said: text.into(),
        }
        .into()
    }

    impl GreedyLm for Flaky {
        async fn argmax(&mut self, tokens: &[u32], offset: usize) -> Result<Vec<u32>> {
            self.calls += 1;
            if self.breaks.contains(&self.calls) {
                return Err(self.lose(said("cache-lost: the node let go of its layers")));
            }
            if self.gone.contains(&self.calls) {
                return Err(self.lose(said("the connection closed")));
            }
            // What a node answers when it does not hold the conversation.
            if offset > self.cache.len() {
                return Err(self.lose(said(&format!(
                    "cache-lost: offset {offset} beyond the cache"
                ))));
            }
            self.cache.truncate(offset);
            self.cache.extend_from_slice(tokens);
            self.batches.retain(|(at, _)| *at < offset);
            self.batches.push((offset, tokens.len()));
            Ok(tokens.iter().map(|&t| (self.rule)(t)).collect())
        }
    }

    impl Rebuild for Flaky {
        async fn rebuild(&mut self, _attempt: usize, _why: Recomputed) -> Result<()> {
            self.rebuilt += 1;
            Ok(())
        }
    }

    fn target_rule(t: u32) -> u32 {
        (t * 7 + 3) % 101
    }

    /// Agrees with the target except when the input is divisible by 5.
    fn sloppy_rule(t: u32) -> u32 {
        if t.is_multiple_of(5) {
            0
        } else {
            target_rule(t)
        }
    }

    fn block_on<F: Future>(f: F) -> F::Output {
        tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap()
            .block_on(f)
    }

    const PROMPT: &[u32] = &[1, 2, 3];

    /// Speculative generation of 24 tokens through a chain that breaks at `breaks`.
    fn run(breaks: &[usize]) -> (Result<Vec<u32>>, Replaying<Flaky>) {
        let mut target = Replaying::new(Flaky::new(target_rule, breaks));
        let mut draft = Flaky::new(sloppy_rule, &[]);
        let out = block_on(generate_speculative(
            &mut target,
            &mut draft,
            PROMPT,
            24,
            4,
            &[],
        ));
        (out.map(|(tokens, _)| tokens), target)
    }

    #[test]
    fn replaying_the_calls_rebuilds_the_same_tokens() {
        let (unbroken, quiet) = run(&[]);
        let unbroken = unbroken.unwrap();
        assert_eq!(quiet.rebuilds, 0);
        // Breaking at the first call, in the middle, and more than once.
        for breaks in [&[1][..], &[4], &[3, 9], &[5, 12, 20]] {
            let (tokens, target) = run(breaks);
            assert_eq!(tokens.unwrap(), unbroken, "breaks at {breaks:?}");
            assert_eq!(target.rebuilds, breaks.len(), "breaks at {breaks:?}");
            assert_eq!(target.inner.rebuilt, breaks.len());
            // The nodes hold the conversation in the batches it was first sent in.
            assert_eq!(
                target.inner.batches, quiet.inner.batches,
                "breaks at {breaks:?}"
            );
        }
    }

    /// [`HiddenSumLm`] behind a chain that breaks at the calls numbered in
    /// `breaks`, losing the nodes' cache. As [`RemoteTarget`], it hands the
    /// draft its states in every call but those repeated after a rebuild.
    struct FlakyHidden {
        target: HiddenSumLm<SumDraft>,
        breaks: Vec<usize>,
        calls: usize,
        repeating: bool,
    }

    impl GreedyLm for FlakyHidden {
        async fn argmax(&mut self, tokens: &[u32], offset: usize) -> Result<Vec<u32>> {
            self.calls += 1;
            if self.breaks.contains(&self.calls) {
                self.target.inner.cache.clear();
                return Err(said("cache-lost: the node let go of its layers").context(Broken));
            }
            if self.repeating {
                self.target.inner.argmax(tokens, offset).await
            } else {
                self.target.argmax(tokens, offset).await
            }
        }
    }

    impl Rebuild for FlakyHidden {
        async fn rebuild(&mut self, _attempt: usize, _why: Recomputed) -> Result<()> {
            Ok(())
        }

        fn repeating(&mut self, on: bool) {
            self.repeating = on;
        }
    }

    #[test]
    fn a_rebuilt_chain_keeps_hidden_drafting_exact() {
        let plain = |prompt: &[u32]| {
            block_on(generate(&mut SumLm::new(false, 0), prompt, 24, &[]))
                .unwrap()
                .0
        };
        let prompt1: Vec<u32> = (1..=20).collect();
        let guesses: [fn(u32) -> u32; 2] = [|t| t, |t| if t.is_multiple_of(5) { 0 } else { t }];
        for guess in guesses {
            // At the prefill, in the middle, during a replay, and more than once.
            for breaks in [&[1][..], &[3], &[2, 7], &[4, 5], &[4, 6, 11]] {
                let draft = Arc::new(Mutex::new(SumDraft::new(guess)));
                let target = FlakyHidden {
                    target: HiddenSumLm {
                        inner: SumLm::new(false, 0),
                        draft: draft.clone(),
                    },
                    breaks: breaks.to_vec(),
                    calls: 0,
                    repeating: false,
                };
                let mut c = Conversation::new(target, Hidden(draft));
                let first = block_on(c.turn(
                    &prompt1,
                    17,
                    24,
                    iamule_model::Pace::Fixed(3),
                    0,
                    &[],
                    |_| {},
                ))
                .unwrap();
                assert_eq!(first.tokens, plain(&prompt1), "breaks at {breaks:?}");
                assert_eq!(first.rebuilds, breaks.len(), "breaks at {breaks:?}");
                // The draft still holds the conversation: the next turn goes on.
                let mut prompt2 = prompt1.clone();
                prompt2.extend(&first.tokens);
                prompt2.extend([60, 61]);
                let second = block_on(c.turn(
                    &prompt2,
                    prompt2.len() - 2,
                    24,
                    iamule_model::Pace::Fixed(3),
                    0,
                    &[],
                    |_| {},
                ))
                .unwrap();
                assert_eq!(second.tokens, plain(&prompt2), "breaks at {breaks:?}");
                assert!(second.reused > prompt1.len(), "breaks at {breaks:?}");
            }
        }
    }

    #[test]
    fn waves_keep_every_hop_in_order_and_busy() {
        assert_eq!(
            waves(3, 2),
            vec![
                vec![(0, 0)],
                vec![(0, 1), (1, 0)],
                vec![(0, 2), (1, 1)],
                vec![(1, 2)],
            ]
        );
        // One chunk goes through the hops one after the other, as before.
        assert_eq!(waves(1, 3), vec![vec![(0, 0)], vec![(1, 0)], vec![(2, 0)]]);
    }

    /// A Flaky that already holds `prefix`, as nodes do after earlier turns.
    fn holding(prefix: &[u32], breaks: &[usize]) -> Replaying<Flaky> {
        let mut inner = Flaky::new(target_rule, breaks);
        inner.cache = prefix.to_vec();
        inner.batches = vec![(0, prefix.len())];
        Replaying::new(inner)
    }

    #[test]
    fn a_break_after_assume_recomputes_the_prefix_in_one_call() {
        let prefix: Vec<u32> = (1..=10).collect();
        let mut target = holding(&prefix, &[1]);
        target.assume(&prefix);
        let got = block_on(target.argmax(&[11, 12], 10)).unwrap();
        assert_eq!(got, vec![target_rule(11), target_rule(12)]);
        assert_eq!(target.rebuilds, 1);
        assert_eq!(target.inner.batches, vec![(0, 10), (10, 2)]);
    }

    #[test]
    fn a_break_during_the_replay_is_one_more_rebuild() {
        let (unbroken, _) = run(&[]);
        // Call 4 breaks; its replay starts at call 5 and breaks at call 6.
        let (tokens, target) = run(&[4, 6]);
        assert_eq!(tokens.unwrap(), unbroken.unwrap());
        assert_eq!(target.rebuilds, 2);
    }

    #[test]
    fn gives_up_after_three_rebuilds() {
        // The call fails, and so does the first call of each of its replays.
        let mut target = Replaying::new(Flaky::new(target_rule, &[1, 2, 3, 4]));
        let err = block_on(generate(&mut target, PROMPT, 4, &[])).unwrap_err();
        assert!(err.is::<Broken>(), "{err:#}");
        assert_eq!(target.rebuilds, MAX_REBUILDS);
        assert_eq!(target.inner.calls, 1 + MAX_REBUILDS);
    }

    #[test]
    fn a_question_starts_over_only_so_many_times() {
        // Once in the first call, then three times in the second one.
        let mut target = Replaying::new(Flaky::new(target_rule, &[1, 3, 5, 7]));
        block_on(target.argmax(PROMPT, 0)).unwrap();
        let err = block_on(target.argmax(&[4], PROMPT.len())).unwrap_err();
        assert!(err.is::<Broken>(), "{err:#}");
        assert_eq!(target.rebuilds, MAX_REBUILDS);
        assert_eq!(target.inner.calls, 7);
    }

    #[test]
    fn the_next_question_has_its_own_count() {
        let mut target = Replaying::new(Flaky::new(target_rule, &[1, 2, 3, 5]));
        block_on(target.argmax(PROMPT, 0)).unwrap();
        target.new_question();
        block_on(target.argmax(&[4], PROMPT.len())).unwrap();
        assert_eq!(target.rebuilds, 4);
    }

    #[test]
    fn running_out_of_restarts_says_so() {
        let mut target = Replaying::new(Flaky::new(target_rule, &[1, 2, 3, 4]));
        let err = block_on(target.argmax(PROMPT, 0)).unwrap_err();
        assert!(err.to_string().contains("started over 3 times"), "{err:#}");
    }

    #[test]
    fn an_error_of_this_machine_is_not_retried() {
        struct Local;
        impl GreedyLm for Local {
            async fn argmax(&mut self, _: &[u32], _: usize) -> Result<Vec<u32>> {
                bail!("token out of range")
            }
        }
        impl Rebuild for Local {
            async fn rebuild(&mut self, _: usize, _: Recomputed) -> Result<()> {
                panic!("nothing to rebuild")
            }
        }
        let mut target = Replaying::new(Local);
        let err = block_on(generate(&mut target, PROMPT, 4, &[])).unwrap_err();
        assert_eq!(err.to_string(), "token out of range");
        assert_eq!(target.rebuilds, 0);
    }

    #[test]
    fn a_turn_says_why_it_was_recomputed() {
        let mut c = Conversation::new(Flaky::new(target_rule, &[]), Flaky::new(sloppy_rule, &[]));
        let mut prompt: Vec<u32> = (1..=40).collect();
        let mut say = |c: &mut Conversation<Flaky, Flaky>| {
            let turn = block_on(c.turn(
                &prompt,
                prompt.len() - 3,
                6,
                iamule_model::Pace::Fixed(4),
                0,
                &[],
                |_| {},
            ))
            .unwrap();
            prompt.extend(&turn.tokens);
            prompt.extend([50, 51, 52]);
            turn.recomputed
        };
        assert_eq!(say(&mut c), Some(Recomputed::NotHeld));
        assert_eq!(say(&mut c), None);
        c.target.inner.breaks = vec![c.target.inner.calls + 1];
        assert_eq!(say(&mut c), Some(Recomputed::CacheLost));
        c.target.inner.gone = vec![c.target.inner.calls + 1];
        assert_eq!(say(&mut c), Some(Recomputed::ChainBroke));
    }

    /// A node asked to run layers learns who calls it, never whose question it is.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_call_to_another_node_names_the_caller_and_not_the_client() {
        use crate::bench::{listening_addr, loopback, wait_connected};
        use iamule_net::{NetEvent, Protocol, StageRequest};
        let (other, mut heard) = iamule_net::spawn(loopback(vec![])).unwrap();
        let addr = listening_addr(&mut heard).await.unwrap();
        let addr = addr.with(Protocol::P2p(other.peer_id()));
        let (caller, mut events) = iamule_net::spawn(loopback(vec![addr])).unwrap();
        wait_connected(&mut events, &[other.peer_id()])
            .await
            .unwrap();
        tokio::spawn(async move { while events.recv().await.is_some() {} });
        let (seen, asker) = tokio::sync::oneshot::channel();
        tokio::spawn(async move {
            while let Some(event) = heard.recv().await {
                if let NetEvent::StageRequest { request, reply, .. } = event {
                    let _ = seen.send(request.asker);
                    let _ = reply.send(Err("enough".into()));
                    break;
                }
            }
            std::future::pending::<()>().await;
        });
        let request = StageRequest {
            asker: PeerId::random(),
            model: "m.gguf".into(),
            layers: 0..1,
            session: 1,
            visit: 0,
            offset: 0,
            until: 0,
            hidden: Default::default(),
            positions: StagePositions::Run(0),
            scope: Scope::Everyone,
        };
        let stages: super::Stages = caller.clone().into();
        let _ = stages.forward(other.peer_id(), request, None).await;
        assert_eq!(asker.await.unwrap(), caller.peer_id());
    }

    /// The stages of a toy model on the nodes `finder` knows. Each call goes
    /// through the hops of `chain` in waves, as [`RemoteTarget`] sends it, and
    /// a node in `refusing` answers the first call of a turn with its error.
    struct Stages {
        finder: ChainFinder,
        chain: Vec<Hop>,
        turn: TurnState,
        refusing: HashMap<LeftOut, &'static str>,
        /// The largest `until` a node in `refusing` still takes.
        room: u32,
        /// Refused like that once, then served.
        once: HashMap<LeftOut, &'static str>,
        /// Calls (counted from 1) at which the chain breaks.
        breaks: Vec<usize>,
        calls: usize,
        /// Every stage call, as `(node, until)`.
        sent: Vec<(PeerId, u32)>,
    }

    impl GreedyLm for Stages {
        async fn argmax(&mut self, tokens: &[u32], offset: usize) -> Result<Vec<u32>> {
            self.calls += 1;
            if self.breaks.contains(&self.calls) {
                return Err(said("the connection closed").context(Broken));
            }
            for wave in waves(tokens.len().div_ceil(CHUNK), self.chain.len()) {
                for (h, _) in wave {
                    let peer = self.chain[h].peer;
                    let until = self.turn.until_for(h, offset + tokens.len());
                    self.sent.push((peer, until));
                    let visit = self.chain[h].left_out();
                    if let Some(refusal) = self.once.remove(&visit) {
                        let said = StageFailed {
                            peer,
                            said: refusal.into(),
                        };
                        return Err(self.turn.failed(visit, said.into()));
                    }
                    if let Some(refusal) = self.refusing.get(&visit)
                        && until > self.room
                    {
                        let said = StageFailed {
                            peer,
                            said: format!("{refusal}: no room for {until}"),
                        };
                        return Err(self.turn.failed(visit, said.into()));
                    }
                    self.turn.answered(h, self.chain.len());
                }
            }
            Ok(tokens.iter().map(|&t| target_rule(t)).collect())
        }
    }

    impl Rebuild for Stages {
        async fn rebuild(&mut self, attempt: usize, why: Recomputed) -> Result<()> {
            self.chain = self.turn.rechoose(&self.finder, attempt, why).await?;
            Ok(())
        }

        fn announce(&mut self, until: usize) {
            self.turn.announce(until);
        }
    }

    /// Stages on dense nodes, each `(peer, layers, rtt in ms)`, along the
    /// chain the client would choose.
    fn stages(nodes: &[(PeerId, Range<u32>, u64)]) -> Replaying<Stages> {
        let finder = ChainFinder::over(36, nodes);
        let chain = hops(&finder.find(&HashSet::new()).unwrap());
        Replaying::new(Stages {
            finder,
            chain,
            turn: TurnState::default(),
            refusing: HashMap::new(),
            room: 0,
            once: HashMap::new(),
            breaks: Vec::new(),
            calls: 0,
            sent: Vec::new(),
        })
    }

    fn nodes_of(target: &Replaying<Stages>) -> Vec<PeerId> {
        target.inner.chain.iter().map(|hop| hop.peer).collect()
    }

    #[tokio::test(start_paused = true)]
    async fn the_first_call_of_a_turn_to_each_stage_announces_until() {
        let (a, b) = (PeerId::random(), PeerId::random());
        let mut target = stages(&[(a, 0..18, 1), (b, 18..36, 1)]);
        assert_eq!(nodes_of(&target), vec![a, b]);
        // Two chunks of prompt, then one token.
        let prompt: Vec<u32> = (0..CHUNK as u32 + 1).collect();
        target.inner.announce(prompt.len() + 4);
        let until = (prompt.len() + 4) as u32;
        target.argmax(&prompt, 0).await.unwrap();
        target.argmax(&[7], prompt.len()).await.unwrap();
        let turn = vec![(a, until), (a, 0), (b, until), (b, 0), (a, 0), (b, 0)];
        assert_eq!(target.inner.sent, turn);
        // The chain breaks: the replay along the new chain announces the turn again.
        target.inner.breaks = vec![target.inner.calls + 1];
        target.inner.sent.clear();
        target.argmax(&[8], prompt.len() + 1).await.unwrap();
        assert_eq!(target.rebuilds, 1);
        let replayed: Vec<_> = turn.into_iter().chain([(a, 0), (b, 0)]).collect();
        assert_eq!(target.inner.sent, replayed);
    }

    /// A on a chain twice: its trunk and, detached, its disk tramo `disk` (30..36
    /// after the trunk 0..18, or 0..10 before the trunk 18..36); B holds what is
    /// between. The stages along the chain chosen, which visits A twice.
    fn a_twice(a: PeerId, b: PeerId, disk: Range<u32>) -> Replaying<Stages> {
        use crate::node::tests::{hear, rtt, tramo};
        let (trunk, between) = if disk.start == 0 {
            (18..36, 10..18)
        } else {
            (0..18, 18..30)
        };
        let finder = ChainFinder::over(36, &[(b, between, 1)]);
        let a_holds = iamule_net::Holdings {
            model: "m.gguf".into(),
            tramos: vec![tramo(trunk, true, 0..0)],
            disk: vec![disk],
            ..Default::default()
        };
        hear(&mut lock(&finder.peers), a, Some(a_holds));
        rtt(&mut lock(&finder.peers), a, 1);
        let chain = hops(&finder.find(&HashSet::new()).unwrap());
        Replaying::new(Stages {
            finder,
            chain,
            turn: TurnState::default(),
            refusing: HashMap::new(),
            room: 0,
            once: HashMap::new(),
            breaks: Vec::new(),
            calls: 0,
            sent: Vec::new(),
        })
    }

    /// A turn of 4 tokens on `target`, which must answer them.
    async fn four_tokens(target: &mut Replaying<Stages>) {
        target.inner.announce(PROMPT.len() + 4);
        let (tokens, _) = generate(target, PROMPT, 4, &[]).await.unwrap();
        let want: Vec<u32> = std::iter::successors(Some(3), |&t| Some(target_rule(t)))
            .skip(1)
            .take(4)
            .collect();
        assert_eq!(tokens, want);
    }

    /// `peer` runs disk tramo `disk` and nothing else, as `finder` sees it.
    fn disk_only(finder: &ChainFinder, peer: PeerId, disk: Range<u32>) {
        let holds = iamule_net::Holdings {
            model: "m.gguf".into(),
            disk: vec![disk],
            ..Default::default()
        };
        crate::node::tests::hear(&mut lock(&finder.peers), peer, Some(holds));
    }

    /// A chain through a node twice (A's trunk, then A's disk tramo detached from it)
    /// breaks: the chain chosen again visits A twice too, and the answer goes on.
    #[tokio::test(start_paused = true)]
    async fn a_chain_through_a_node_twice_is_rebuilt_and_replayed() {
        let (a, b) = (PeerId::random(), PeerId::random());
        let mut target = a_twice(a, b, 30..36);
        assert_eq!(nodes_of(&target), vec![a, b, a]);
        let detached: Vec<bool> = target.inner.chain.iter().map(|h| h.detached).collect();
        assert_eq!(detached, [false, false, true]);
        target.inner.breaks = vec![2];
        four_tokens(&mut target).await;
        assert_eq!(target.rebuilds, 1);
        assert_eq!(nodes_of(&target), vec![a, b, a]);
    }

    /// A's detached visit has no room for the turn: the chain chosen again leaves
    /// out only that visit, and still goes through A's trunk.
    #[tokio::test(start_paused = true)]
    async fn no_room_on_a_detached_visit_leaves_out_only_that_visit() {
        let (a, b, c) = (PeerId::random(), PeerId::random(), PeerId::random());
        let mut target = a_twice(a, b, 30..36);
        // A node without a trunk runs 30..36 too, once the chain was chosen.
        disk_only(&target.inner.finder, c, 30..36);
        target.inner.refusing = HashMap::from([(LeftOut::Detached(a), NO_ROOM_MEMORY)]);
        four_tokens(&mut target).await;
        assert_eq!(nodes_of(&target), vec![a, b, c]);
        assert_eq!(target.cause, Some(Recomputed::NoRoomOnNode));
    }

    /// The detached tramo comes first, below A's trunk: A's trunk visit, the
    /// chain's second to A, has no room, and the chain chosen again leaves out A.
    #[tokio::test(start_paused = true)]
    async fn no_room_on_a_trunk_after_its_detached_tramo_leaves_out_the_node() {
        use crate::node::tests::{announce, rtt, tramo};
        let [a, b, c, d] = [(); 4].map(|_| PeerId::random());
        let mut target = a_twice(a, b, 0..10);
        assert_eq!(nodes_of(&target), vec![a, b, a]);
        // Others run 0..10 on disk and 18..36 in memory, C slower than A.
        disk_only(&target.inner.finder, d, 0..10);
        {
            let mut peers = lock(&target.inner.finder.peers);
            announce(&mut peers, c, "m.gguf", vec![tramo(18..36, true, 0..0)]);
            rtt(&mut peers, c, 9);
        }
        target.inner.refusing = HashMap::from([(LeftOut::Node(a), NO_ROOM_MEMORY)]);
        four_tokens(&mut target).await;
        assert_eq!(nodes_of(&target), vec![d, b, c]);
    }

    /// The only node, its cache lost half way through an answer, has no room for
    /// all the turn announced: the turn asks for less and goes on.
    #[tokio::test(start_paused = true)]
    async fn a_turn_under_way_with_no_room_asks_for_less() {
        let a = PeerId::random();
        let mut target = stages(&[(a, 0..36, 1)]);
        target.inner.announce(4096);
        let prompt: Vec<u32> = (0..8).collect();
        target.argmax(&prompt, 0).await.unwrap();
        target
            .inner
            .refusing
            .insert(LeftOut::Node(a), NO_ROOM_MEMORY);
        target.inner.room = 1000;
        target.inner.breaks = vec![target.inner.calls + 1];
        target.inner.sent.clear();
        target.argmax(&[7], prompt.len()).await.unwrap();
        let less = prompt.len() as u32 + LESS_MARGIN;
        assert_eq!(target.inner.sent, [(a, 4096), (a, less), (a, 0)]);
    }

    /// Less is asked for once, not for ever, and not at all by a turn that no
    /// node has taken yet.
    #[tokio::test(start_paused = true)]
    async fn no_room_for_less_either_ends_the_turn() {
        let a = PeerId::random();
        let prompt: Vec<u32> = (0..8).collect();
        let less = prompt.len() as u32 + LESS_MARGIN;
        for under_way in [true, false] {
            let mut target = stages(&[(a, 0..36, 1)]);
            target.inner.announce(4096);
            if under_way {
                target.argmax(&prompt, 0).await.unwrap();
                target.inner.breaks = vec![target.inner.calls + 1];
            }
            target
                .inner
                .refusing
                .insert(LeftOut::Node(a), NO_ROOM_MEMORY);
            target.inner.sent.clear();
            let offset = if under_way { prompt.len() } else { 0 };
            let err = target.argmax(&prompt, offset).await.unwrap_err();
            assert!(
                matches!(err.downcast_ref::<NoRoom>(), Some(NoRoom::Memory(_))),
                "{err:#}"
            );
            let asked: &[_] = if under_way {
                &[(a, 4096), (a, less)]
            } else {
                &[(a, 4096)]
            };
            assert_eq!(target.inner.sent, asked);
        }
    }

    /// A node that fails every call is left out of the chain chosen again.
    #[tokio::test(start_paused = true)]
    async fn a_node_that_keeps_failing_is_left_out() {
        for said in ["boom", "cache-lost: again", "busy: again"] {
            let (bad, good) = (PeerId::random(), PeerId::random());
            let mut target = stages(&[(bad, 0..36, 1), (good, 0..36, 9)]);
            target.inner.refusing.insert(LeftOut::Node(bad), said);
            four_tokens(&mut target).await;
            assert_eq!(nodes_of(&target), vec![good], "{said}");
        }
    }

    /// A lost cache or a busy node happens to honest ones: once, the same is taken
    /// again. And the only node with a layer is used whatever it did.
    #[tokio::test(start_paused = true)]
    async fn a_node_that_failed_once_may_be_taken_again() {
        let (near, far) = (PeerId::random(), PeerId::random());
        let mut target = stages(&[(near, 0..36, 1), (far, 0..36, 9)]);
        target
            .inner
            .once
            .insert(LeftOut::Node(near), "cache-lost: expired");
        four_tokens(&mut target).await;
        assert_eq!(nodes_of(&target), vec![near]);
        let mut alone = stages(&[(near, 0..36, 1)]);
        alone.inner.once.insert(LeftOut::Node(near), "boom");
        four_tokens(&mut alone).await;
        assert_eq!(nodes_of(&alone), vec![near]);
    }

    /// What a 0.12.2 node answers when it cannot roll a cache back: the first one in a
    /// turn is let pass, a second one cools the node.
    #[tokio::test(start_paused = true)]
    async fn the_first_internal_error_of_a_turn_does_not_cool_the_node() {
        let (near, far) = (PeerId::random(), PeerId::random());
        let said = "internal error 7 (details in that node's log)";
        let mut target = stages(&[(near, 0..36, 1), (far, 0..36, 9)]);
        target.inner.once.insert(LeftOut::Node(near), said);
        four_tokens(&mut target).await;
        assert_eq!(nodes_of(&target), vec![near]);
        assert_eq!(target.rebuilds, 1);

        let again = StageFailed {
            peer: near,
            said: said.into(),
        };
        target.inner.turn.failed(LeftOut::Node(near), again.into());
        assert!(target.inner.turn.cooling.contains(&near));
    }

    /// A node whose quota the turn is past is left out of this turn: another is
    /// taken, and with none the turn fails with the node's words.
    #[tokio::test(start_paused = true)]
    async fn no_room_quota_leaves_the_node_out_of_the_turn() {
        let (a, b) = (PeerId::random(), PeerId::random());
        let mut target = stages(&[(a, 0..36, 1), (b, 0..36, 9)]);
        target
            .inner
            .refusing
            .insert(LeftOut::Node(a), NO_ROOM_QUOTA);
        four_tokens(&mut target).await;
        assert_eq!(nodes_of(&target), vec![b]);

        let mut target = stages(&[(a, 0..36, 1)]);
        target
            .inner
            .refusing
            .insert(LeftOut::Node(a), NO_ROOM_QUOTA);
        target.inner.announce(PROMPT.len() + 4);
        let err = generate(&mut target, PROMPT, 4, &[]).await.unwrap_err();
        assert!(
            matches!(err.downcast_ref::<NoRoom>(), Some(NoRoom::Quota(said)) if is_no_room_quota(said)),
            "{err:#}"
        );
        assert_eq!(target.inner.calls, 1);
    }

    #[tokio::test(start_paused = true)]
    async fn no_room_memory_changes_chain_without_that_node() {
        let (full, roomy) = (PeerId::random(), PeerId::random());
        let mut target = stages(&[(full, 0..36, 1), (roomy, 0..36, 9)]);
        assert_eq!(nodes_of(&target), vec![full]);
        target
            .inner
            .refusing
            .insert(LeftOut::Node(full), NO_ROOM_MEMORY);
        target.inner.announce(PROMPT.len() + 4);
        let (tokens, _) = generate(&mut target, PROMPT, 4, &[]).await.unwrap();
        let want: Vec<u32> = std::iter::successors(Some(3), |&t| Some(target_rule(t)))
            .skip(1)
            .take(4)
            .collect();
        assert_eq!(tokens, want);
        assert_eq!(nodes_of(&target), vec![roomy]);
        assert_eq!(target.rebuilds, 1);
        assert_eq!(target.cause, Some(Recomputed::NoRoomOnNode));
    }

    #[tokio::test(start_paused = true)]
    async fn no_chain_without_full_nodes_is_no_room() {
        let full = PeerId::random();
        let mut target = stages(&[(full, 0..36, 1)]);
        target
            .inner
            .refusing
            .insert(LeftOut::Node(full), NO_ROOM_MEMORY);
        target.inner.announce(PROMPT.len() + 4);
        let started = tokio::time::Instant::now();
        let err = generate(&mut target, PROMPT, 4, &[]).await.unwrap_err();
        assert!(
            matches!(err.downcast_ref::<NoRoom>(), Some(NoRoom::Memory(said)) if is_no_room_memory(said)),
            "{err:#}"
        );
        // No pause before the rebuild, no wait for the network: the node is
        // full, not gone, and another chain is there or it is not.
        assert_eq!(started.elapsed(), Duration::ZERO);
        assert_eq!(target.inner.calls, 1);
    }

    #[tokio::test(start_paused = true)]
    async fn a_break_after_a_full_node_is_no_room_not_a_wait() {
        let (full, roomy) = (PeerId::random(), PeerId::random());
        let mut target = stages(&[(full, 0..36, 1), (roomy, 0..36, 9)]);
        target
            .inner
            .refusing
            .insert(LeftOut::Node(full), NO_ROOM_MEMORY);
        target.inner.announce(PROMPT.len() + 4);
        target.argmax(PROMPT, 0).await.unwrap();
        assert_eq!(nodes_of(&target), vec![roomy]);
        // The node with room leaves, breaking the chain. As on a real network,
        // the call fails before the node drops off the list: it goes a moment
        // later. Then only the full node is left: the turn does not fit, and
        // there is nothing to wait for.
        let peers = target.inner.finder.peers.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(100)).await;
            lock(&peers).apply(&NetEvent::PeerDisconnected(roomy));
        });
        target.inner.breaks = vec![target.inner.calls + 1];
        let started = tokio::time::Instant::now();
        let err = target.argmax(&[7], PROMPT.len()).await.unwrap_err();
        assert!(
            matches!(err.downcast_ref::<NoRoom>(), Some(NoRoom::Memory(said)) if is_no_room_memory(said)),
            "{err:#}"
        );
        assert!(
            started.elapsed() < Duration::from_secs(1),
            "{:?}",
            started.elapsed()
        );
    }

    #[test]
    fn the_turn_is_taken_once_every_hop_answered_its_first_call() {
        let mut turn = TurnState::default();
        let (taken, mut told) = tokio::sync::oneshot::channel();
        turn.tell_when_taken(Some(taken));
        turn.announce(10);
        turn.answered(0, 2);
        turn.answered(0, 2);
        assert!(told.try_recv().is_err(), "the second hop has not answered");
        turn.answered(1, 2);
        assert_eq!(told.try_recv(), Ok(()));
        assert!(turn.untold().is_none(), "told once");
    }

    /// A turn that failed before it was taken hands on whoever was to hear it.
    #[test]
    fn a_turn_not_taken_hands_on_who_waits_for_it() {
        let mut turn = TurnState::default();
        let (taken, mut told) = tokio::sync::oneshot::channel();
        turn.tell_when_taken(Some(taken));
        turn.announce(10);
        turn.answered(0, 2);
        let mut again = TurnState::default();
        again.tell_when_taken(turn.untold());
        again.answered(0, 1);
        assert_eq!(told.try_recv(), Ok(()));
    }

    #[tokio::test(start_paused = true)]
    async fn a_turn_refused_by_a_node_is_taken_by_the_chain_without_it() {
        let (full, a, b) = (PeerId::random(), PeerId::random(), PeerId::random());
        let mut target = stages(&[(full, 0..36, 1), (a, 0..18, 30), (b, 18..36, 30)]);
        assert_eq!(nodes_of(&target), vec![full]);
        target
            .inner
            .refusing
            .insert(LeftOut::Node(full), NO_ROOM_MEMORY);
        let (taken, mut told) = tokio::sync::oneshot::channel();
        target.inner.turn.tell_when_taken(Some(taken));
        target.inner.announce(PROMPT.len() + 4);
        target.argmax(PROMPT, 0).await.unwrap();
        assert_eq!(nodes_of(&target), vec![a, b]);
        assert_eq!(told.try_recv(), Ok(()));
    }

    /// The ends of the tiny PLE model, whole (its blocks are not run here).
    fn ple_ends(tag: &str) -> (iamule_model::testing::TempFile, Stage) {
        use iamule_model::testing::{TempFile, tiny_qwen4exp_ple_gguf};
        use iamule_model::{GgufFile, ModelConfig, StageSpec};

        let file = TempFile::new(tag, &tiny_qwen4exp_ple_gguf());
        let spec = StageSpec::full(&ModelConfig::read(&file.0).unwrap());
        let stage = Stage::load(
            &mut GgufFile::open(&file.0).unwrap(),
            spec,
            &candle_core::Device::Cpu,
        )
        .unwrap();
        (file, stage)
    }

    #[test]
    fn a_remote_target_embeds_with_the_tokens_before_the_chunk() {
        use iamule_model::testing::bits;

        let (_file, ends) = ple_ends("remote-embed");
        let tokens = [3, 1, 7, 4, 1, 5, 9, 2, 6];
        let mut seen = Vec::new();
        // The first call takes five tokens, the next the other four.
        ends.remember(&mut seen, &tokens[..5], 0).unwrap();
        ends.remember(&mut seen, &tokens[5..], 5).unwrap();
        assert_eq!(seen, tokens);
        let whole = ends.embed(&tokens).unwrap();
        let tail = ends.embed_chunk(&seen, 5, &tokens[5..]).unwrap();
        assert_eq!(
            bits(&tail),
            bits(&whole.narrow(1, 5, 4).unwrap().contiguous().unwrap())
        );
        // A call that repeats positions (a rebuilt chain) replaces them.
        ends.remember(&mut seen, &tokens[3..6], 3).unwrap();
        assert_eq!(seen, tokens[..6]);
    }

    #[test]
    fn a_remote_target_refuses_an_offset_past_what_it_has_seen() {
        let (_file, ends) = ple_ends("remote-refuse");
        let mut seen = vec![1, 2, 3];
        let err = ends.remember(&mut seen, &[4], 5).unwrap_err().to_string();
        assert!(err.contains("tokens before position 5"), "{err}");
        assert_eq!(seen, [1, 2, 3], "nothing was taken in");
    }

    /// A node that refuses because it is changing models is not a full one: said as
    /// layers nobody holds now.
    #[tokio::test(start_paused = true)]
    async fn a_chain_lost_to_a_change_of_models_is_uncovered_not_full() {
        let only = PeerId::random();
        let mut target = stages(&[(only, 0..36, 1)]);
        let said: &'static str =
            format!("{NO_ROOM_MEMORY}: {}", iamule_control::CHANGING_MODELS).leak();
        target.inner.refusing.insert(LeftOut::Node(only), said);
        target.inner.announce(PROMPT.len() + 4);
        let err = generate(&mut target, PROMPT, 4, &[]).await.unwrap_err();
        assert!(Uncovered::is_cause_of(&err), "{err:#}");
        assert!(err.downcast_ref::<NoRoom>().is_none(), "{err:#}");
    }
}
