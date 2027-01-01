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
//! - **Which PCs it may reach** ([`Level`], saved beside the node's status and
//!   read at every question): at a closed one only the listed PCs that
//!   qualify are asked, through the node on this PC, which carries the question
//!   as itself; with none the question fails ([`NoAllowedPcs`]) and this
//!   machine never answers it with the network instead.
//! - **Its share**: [`MAX_PARALLEL`] questions asked at once, the share of one
//!   PC on a coordinator; the others wait their turn here.

use std::collections::{BTreeSet, HashSet};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail};
use clap::ValueEnum;
use iamule_control::{CHANGING_MODELS, Level, NO_LONGER_ALLOWED, read_level};
use iamule_model::GenStats;
use iamule_net::{
    ChatChunk, ChatErrorKind, ChatMessage, ChatRequest, FinishReason, NodeConfig, NodeHandle,
    NotSent, PeerId, Scope,
};
use sha2::{Digest, Sha256};
use tokio::sync::Semaphore;
use tokio::time::Instant;

use crate::chain::{ChainFinder, Cooling, POLL, Uncovered};
use crate::client::{
    ChatClient, Completion, ContextTooLong, DEFAULT_MAX_TOKENS, DISCOVERY, Downloads, MAX_PARALLEL,
    Message, SETTLE, join_as_client,
};
use crate::follow::NetworkModel;
use crate::ladder::Ladder;
use crate::models::ModelId;
use crate::node::lock;
use crate::peers::{PeerTable, own_gpu_node, own_node};
use crate::preference::{Arrival, Draw, Preference, Speed, Tier};
use crate::remote::NoRoom;

/// Makes of a conversation's id another for each peer that hears it, so that
/// two of them cannot tell they serve one chat, nor when it was started (the
/// app's ids are times). The same peer hears the same id on every turn, for as
/// long as this lives. A conversation asked with another scope is another to
/// them: what ends the old one leaves the new one's caches alone.
pub(crate) struct Aliases([u8; 32]);

impl Aliases {
    pub(crate) fn new() -> Self {
        let mut secret = [0; 32];
        getrandom::fill(&mut secret).expect("the system's random source works");
        Self(secret)
    }

    /// The id `peer` knows conversation `id` of `scope` by.
    pub(crate) fn of(&self, peer: &PeerId, id: u64, scope: &Scope) -> u64 {
        let mut digest = Sha256::new()
            .chain_update(self.0)
            .chain_update(peer.to_bytes())
            .chain_update(id.to_le_bytes());
        if let Scope::Only(peers) | Scope::Except(peers) = scope {
            digest.update(if scope.is_closed() {
                &b"only"[..]
            } else {
                &b"except"[..]
            });
            for listed in peers.iter() {
                digest.update(listed.to_bytes());
            }
        }
        let digest = digest.finalize();
        u64::from_le_bytes(digest[..8].try_into().expect("8 of 32 bytes"))
    }
}

/// The most a coordinator's answer comes to: this many bytes per token asked for,
/// far above what tokens take, and a margin for notes. A chunk counts at least
/// [`CHUNK_COST`], so empty ones end too.
const MOST_BYTES_PER_TOKEN: usize = 64;
const ANSWER_MARGIN: usize = 64 << 10;
const CHUNK_COST: usize = 16;
/// The longest answer there is room to count for, whatever was asked.
const MOST_ASKED: usize = 1 << 18;
/// How long a question waits for the coordinators that are changing models: what they
/// give their answers under way, and a little more.
const CHANGING_PATIENCE: Duration = Duration::from_secs(150);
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
    /// The id of this conversation on this PC, so later turns go on from the
    /// caches of this one: each coordinator hears another made of it
    /// ([`Aliases`]). `None` when the client has no id to give.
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

/// No connected node reads images for the model; what each one tried said.
#[derive(Debug)]
pub struct NobodySees {
    pub model: ModelId,
    pub failures: Vec<String>,
}

impl std::fmt::Display for NobodySees {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} for {} right now",
            iamule_control::NOBODY_SEES,
            self.model
        )?;
        if !self.failures.is_empty() {
            write!(f, " ({})", self.failures.join("; "))?;
        }
        Ok(())
    }
}

impl std::error::Error for NobodySees {}

/// A question of a closed level that no PC it may reach could answer. Never
/// left to this machine, which would reach past the level to do it.
#[derive(Debug)]
pub struct NoAllowedPcs {
    pub level: Level,
    pub why: WhyNot,
}

#[derive(Debug, PartialEq, Eq)]
pub enum WhyNot {
    /// The node on this PC, which carries closed questions, is not running.
    NoNode,
    /// The level is this PC's owner's PCs and none is listed.
    EmptyList,
    /// These do not list this PC as one of theirs.
    NotListed(Vec<PeerId>),
    /// The PCs allowed do not hold the whole model between them.
    NotCovered(String),
    /// None could be reached or answered: off, not updated, or unable; what
    /// each one tried said.
    Unreachable(Vec<String>),
}

impl std::fmt::Display for NoAllowedPcs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let level = match self.level {
            Level::ThisPc => "this PC only",
            Level::MyPcs => "my PCs only",
            Level::Network => "the whole network",
        };
        write!(f, "no PC can answer with {level}: ")?;
        match &self.why {
            WhyNot::NoNode => f.write_str("start IAMule on this PC"),
            WhyNot::EmptyList => f.write_str("no other PC is listed as yours"),
            // Said so to who is not told the codes.
            WhyNot::NotListed(peers) if peers.is_empty() => {
                f.write_str("add this PC to their list too")
            }
            WhyNot::NotListed(peers) => {
                let peers: Vec<String> = peers.iter().map(PeerId::to_string).collect();
                let peers = peers.join(", ");
                write!(f, "add this PC to the list of {peers} too")
            }
            WhyNot::NotCovered(missing) => {
                write!(f, "they do not serve the whole model: {missing}")
            }
            WhyNot::Unreachable(failures) if failures.is_empty() => {
                f.write_str("none of them is connected")
            }
            WhyNot::Unreachable(failures) => f.write_str(&failures.join("; ")),
        }
    }
}

impl std::error::Error for NoAllowedPcs {}

/// Leave to reach the whole network: what generates on this machine, sharing the
/// layers with any node, asks for it, and only [`Level::Network`] gives it.
#[derive(Debug, Clone, Copy)]
pub struct WholeNetwork(());

impl WholeNetwork {
    pub fn of(level: Level) -> Option<Self> {
        (level == Level::Network).then_some(Self(()))
    }
}

impl WhyNot {
    /// The word the app tells this cause by.
    pub fn code(&self) -> &'static str {
        match self {
            Self::NoNode => iamule_control::NO_NODE_CAUSE,
            Self::EmptyList => iamule_control::EMPTY_LIST_CAUSE,
            Self::NotListed(_) => iamule_control::NOT_LISTED_CAUSE,
            Self::NotCovered(_) => iamule_control::NOT_COVERED_CAUSE,
            Self::Unreachable(_) => iamule_control::UNREACHABLE_CAUSE,
        }
    }
}

/// What a level lets a question reach. Read as the question starts
/// ([`Asker::reach`]) and again at each step that chooses whom to ask
/// ([`Asker::again`]), which can only narrow it.
#[derive(Debug, Clone)]
pub struct Reach {
    level: Level,
    /// The level saved in the app when it was read.
    saved: Level,
    /// The listed PCs it takes; `None` for the whole network.
    listed: Option<BTreeSet<PeerId>>,
    scope: Scope,
    /// This PC's node, which carries a closed question to whoever answers it.
    via: Option<PeerId>,
    /// That node is needed and is not running: nothing is reached.
    no_node: bool,
    /// The level counts listed PCs and there is none.
    empty_list: bool,
}

impl Reach {
    /// The whole network's.
    pub(crate) fn network() -> Self {
        Self {
            level: Level::Network,
            saved: Level::Network,
            listed: None,
            scope: Scope::Everyone,
            via: None,
            no_node: false,
            empty_list: false,
        }
    }

    pub(crate) fn level(&self) -> Level {
        self.level
    }

    /// Why no question can be asked of it, whatever the model.
    pub(crate) fn blocked(&self) -> Option<WhyNot> {
        if self.no_node {
            Some(WhyNot::NoNode)
        } else {
            self.empty_list.then_some(WhyNot::EmptyList)
        }
    }

    /// Fails if nothing can carry a question.
    fn carrier(&self) -> Result<(), NoAllowedPcs> {
        match self.no_node {
            true => Err(NoAllowedPcs {
                level: self.level,
                why: WhyNot::NoNode,
            }),
            false => Ok(()),
        }
    }
}

/// The longest it takes to join the group of another PC.
const JOIN_TIMEOUT: Duration = Duration::from_secs(20);

/// Why this PC did not join the group of another.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum JoinError {
    /// The invitation was used, took too long or is another's.
    Over,
    /// That PC was not reached, or does not know of invitations.
    Unreachable,
}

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
    /// Answered, and the speed its answer showed, if long enough to tell.
    Done(Box<Answered>, Option<Speed>),
    /// The conversation does not fit: no other node would take it either.
    TooLong(ContextTooLong),
    /// An image of it cannot be read: no other node would read it either.
    BadImage(String),
    /// It has no turn free now, or is changing models.
    Busy(String),
    /// A node of its chain had no room for the conversation: another
    /// coordinator, with another chain, may.
    NoRoom(NoRoom),
    /// Its own PC has no memory to coordinate, or cannot read images: no fault
    /// of the conversation, nor of the node.
    Unable(String),
    /// It waited for the nodes to cover the model and gave up: another coordinator,
    /// which reaches other nodes, may still cover it.
    Uncovered(String),
    /// It does not take closed questions from this PC.
    NotListed(String),
    /// It refused or failed, `said` text first.
    Failed { said: bool, why: String },
    /// Dropped: a PC it could reach is no longer allowed.
    Cut,
}

/// How often it is seen whether the PCs a question may reach still are allowed.
const ALLOWED_EVERY: Duration = Duration::from_millis(500);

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
    /// The PCs whose last word was that they do not list this one.
    unlisted_by: Mutex<BTreeSet<PeerId>>,
    /// How long it waits each time every coordinator was busy.
    busy_waits: &'static [Duration],
    /// The ids coordinators know conversations by.
    aliases: Aliases,
    /// Which coordinator to ask first.
    preference: Preference,
    /// The status file of the node on this PC, to know what it runs on its GPU.
    node_status: Option<PathBuf>,
    /// How long a coordinator changing models is waited for.
    changing_patience: Duration,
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
            unlisted_by: Mutex::default(),
            busy_waits: &BUSY_WAITS,
            aliases: Aliases::new(),
            preference: Preference::default(),
            node_status: None,
            changing_patience: CHANGING_PATIENCE,
            local: Mutex::new(None),
        }
    }

    /// The same, asking first the node on this PC (the one whose status file
    /// is `status`) when it has the whole model on its GPU.
    pub(crate) fn on_node(self, status: &Path) -> Self {
        Self {
            node_status: Some(status.to_path_buf()),
            ..self
        }
    }

    /// The level saved for the questions of this PC.
    pub(crate) fn level(&self) -> Level {
        let status = self.node_status.as_deref();
        status.map_or(Level::Network, read_level)
    }

    /// What `level` lets a question reach now, by the list and this PC's node
    /// as they are.
    pub(crate) fn reach(&self, level: Level) -> Reach {
        self.read_reach(level, self.level(), None)
    }

    /// `started`, read again and narrowed to what is allowed now: a PC taken off
    /// the list or a lower level saved since then counts, one added or a higher
    /// level does not. This PC's node is the one running now.
    pub(crate) fn again(&self, started: &Reach) -> Reach {
        let saved = self.level();
        let level = match saved < started.saved {
            true => started.level.min(saved),
            false => started.level,
        };
        self.read_reach(level, started.saved, started.listed.as_ref())
    }

    /// [`Asker::reach`], taking of the listed PCs only those `kept`, if given.
    fn read_reach(&self, level: Level, saved: Level, kept: Option<&BTreeSet<PeerId>>) -> Reach {
        if level == Level::Network {
            return Reach {
                saved,
                ..Reach::network()
            };
        }
        let status = self.node_status.as_deref();
        let node = status.and_then(own_node);
        let mut listed = match (level, status) {
            (Level::MyPcs, Some(status)) => {
                crate::own_peers::ids_of_groups_on(&crate::own_peers::file(status))
            }
            _ => BTreeSet::new(),
        };
        if let Some(kept) = kept {
            listed.retain(|peer| kept.contains(peer));
        }
        let scope = match node {
            Some(node) => crate::own_peers::scope_of(level, &listed, node),
            None => Scope::only([]),
        };
        Reach {
            level,
            saved,
            empty_list: level == Level::MyPcs && listed.is_empty(),
            listed: Some(listed),
            scope,
            via: node,
            no_node: node.is_none(),
        }
    }

    /// Ends once `reach` allows less than it did: the level was lowered, a group turned
    /// off, or a PC taken off. Which PCs answer is not known here, only which may.
    async fn no_longer_allowed(&self, reach: &Reach) {
        let lost = || {
            let now = self.again(reach);
            let left = match (&reach.listed, &now.listed) {
                (Some(listed), Some(left)) => listed.is_subset(left),
                // The whole network lists none.
                _ => true,
            };
            now.level < reach.level || !left
        };
        loop {
            tokio::time::sleep(ALLOWED_EVERY).await;
            if lost() {
                // Seen twice: a file being replaced may fail to be read once.
                tokio::time::sleep(ALLOWED_EVERY / 10).await;
                if lost() {
                    return;
                }
            }
        }
    }

    /// Whether PCs are listed and none of them is connected.
    fn all_away(&self, reach: &Reach) -> bool {
        let Scope::Only(allowed) = &reach.scope else {
            return false;
        };
        let mut listed = allowed
            .iter()
            .filter(|peer| Some(**peer) != reach.via)
            .peekable();
        let table = lock(&self.peers);
        listed.peek().is_some() && !listed.any(|peer| table.is_connected(peer))
    }

    /// The error of a question no PC of a closed `reach` answered. One with
    /// images (`sees`), where they hold the model and none reads pictures, is
    /// [`NobodySees`]: they are not off.
    #[allow(clippy::too_many_arguments)]
    fn refusal(
        &self,
        reach: &Reach,
        finder: &ChainFinder,
        model: ModelId,
        sees: bool,
        not_listed: Vec<PeerId>,
        uncovered: Option<String>,
        failures: Vec<String>,
    ) -> anyhow::Error {
        let carried = reach.via.is_some();
        if sees
            && not_listed.is_empty()
            && finder.covered()
            && !self.reachable(finder, false, carried).is_empty()
            && self.reachable(finder, true, carried).is_empty()
        {
            return NobodySees { model, failures }.into();
        }
        self.nobody(reach, finder, not_listed, uncovered, failures)
            .into()
    }

    /// Why no PC of a closed `reach` answered, `finder` seeing only those.
    fn nobody(
        &self,
        reach: &Reach,
        finder: &ChainFinder,
        not_listed: Vec<PeerId>,
        uncovered: Option<String>,
        failures: Vec<String>,
    ) -> NoAllowedPcs {
        let why = if !not_listed.is_empty() {
            WhyNot::NotListed(not_listed)
        } else if reach.empty_list {
            WhyNot::EmptyList
        } else if self.all_away(reach) {
            // Off, or not connected to this PC: what they hold is not known.
            WhyNot::Unreachable(failures)
        } else if let Some(said) = uncovered {
            WhyNot::NotCovered(said)
        } else if let Err(missing) = finder.find(&HashSet::new()) {
            WhyNot::NotCovered(missing.to_string())
        } else {
            WhyNot::Unreachable(failures)
        };
        NoAllowedPcs {
            level: reach.level,
            why,
        }
    }

    /// `candidates`, coordinators of `model` as `finder` sees them, in the order
    /// to ask them ([`Preference::order`]).
    fn ordered(
        &self,
        model: ModelId,
        finder: &ChainFinder,
        candidates: &[(PeerId, Tier)],
        draw: Draw,
    ) -> Vec<PeerId> {
        let own = self.node_status.as_deref().and_then(own_gpu_node);
        let whole = own.filter(|(_, runs)| {
            (0..finder.layers).all(|layer| runs.iter().any(|run| run.contains(&layer)))
        });
        let own = whole.map(|(peer, _)| peer);
        self.preference.order(model, candidates, own, draw)
    }

    /// Takes the network as just joined, for `grace` more.
    #[cfg(test)]
    pub(crate) fn discovering_for(&mut self, grace: Duration) {
        self.discovering = Instant::now() + grace;
    }

    /// Whether it joined just now: the network may still be showing up.
    pub(crate) fn discovering(&self) -> bool {
        Instant::now() < self.discovering
    }

    /// The model a question goes with: `asked`, or the one `--model-id` fixed,
    /// or else the network's now (waiting until it can tell).
    pub async fn model(&self, asked: Option<ModelId>) -> ModelId {
        match asked.or_else(|| self.fixed()) {
            Some(model) => model,
            None => self.network.wait(&self.peers).await,
        }
    }

    /// [`Asker::model`] for a question of `reach`: at a closed one, one the PCs
    /// it allows serve, the first of `among` (the best first) they hold whole.
    /// With none, the network's: asking for it says why nobody answers.
    pub async fn model_at(
        &self,
        reach: &Reach,
        asked: Option<ModelId>,
        among: &[ModelId],
    ) -> ModelId {
        if let Some(model) = asked.or_else(|| self.fixed()) {
            return model;
        }
        if reach.level != Level::Network {
            loop {
                if let Some(&model) = self.ready_at(reach, among, false).first() {
                    return model;
                }
                if Instant::now() >= self.discovering || reach.blocked().is_some() {
                    break;
                }
                tokio::time::sleep(POLL).await;
            }
        }
        self.network.wait(&self.peers).await
    }

    /// The client of before on this asker's node: it generates here, loading
    /// (and downloading as the asker's downloads say) what a model needs. Made
    /// the first time, saying then if this machine's GPU stays idle (a light
    /// client prepares its CUDA libraries only with `--local`).
    pub fn local(&self, _: WholeNetwork) -> Arc<ChatClient> {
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

    /// Brings `secret` to `peer`, which invited this PC to its group, through `me`, this
    /// PC's node: `peer` then lists it.
    pub(crate) async fn join(
        &self,
        me: PeerId,
        peer: PeerId,
        secret: &str,
    ) -> Result<(), JoinError> {
        let request = ChatRequest {
            model: crate::own_peers::JOIN_MODEL.into(),
            messages: vec![ChatMessage {
                role: "user".into(),
                content: secret.into(),
                reasoning_content: None,
                images: Vec::new(),
            }],
            max_tokens: None,
            stop: Vec::new(),
            conversation: None,
            scope: Scope::only([me, peer]),
            to: Some(peer),
        };
        let joining = async {
            let sent = again_if_not_sent(RECONNECT_WAIT, || self.node.chat(me, request.clone()));
            let mut reply = sent.await?;
            while let Some(chunk) = reply.next().await {
                match chunk? {
                    ChatChunk::Done { .. } => return Ok(true),
                    ChatChunk::Error {
                        kind: ChatErrorKind::NotListed,
                        ..
                    } => return Ok(false),
                    ChatChunk::Error { message, .. } => bail!(message),
                    ChatChunk::Text(_) | ChatChunk::Waiting(_) => {}
                }
            }
            bail!("no answer")
        };
        match tokio::time::timeout(JOIN_TIMEOUT, joining).await {
            Ok(Ok(true)) => {
                lock(&self.unlisted_by).remove(&peer);
                Ok(())
            }
            Ok(Ok(false)) => Err(JoinError::Over),
            Ok(Err(e)) => {
                tracing::warn!(%peer, "could not join that PC's group: {e:#}");
                Err(JoinError::Unreachable)
            }
            Err(_) => Err(JoinError::Unreachable),
        }
    }

    /// Forgets what `peer` said of its list: it was taken off this PC's.
    pub(crate) fn forget_unlisted(&self, peer: &PeerId) {
        lock(&self.unlisted_by).remove(peer);
    }

    /// Whether `peer` last said that it does not have this PC on its list.
    pub(crate) fn unlisted_by(&self, peer: &PeerId) -> bool {
        lock(&self.unlisted_by).contains(peer)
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

    /// The model chosen now: the fixed one; else the one Auto sends to (the first
    /// ready one, [`Asker::ready_for`]), or with none ready the one the network
    /// serves. Unlike [`Asker::model`], it does not wait for a coordinator to appear.
    pub(crate) fn chosen(&self) -> Option<ModelId> {
        self.fixed()
            .or_else(|| {
                let ready = self.ready_for(&self.network.ladder.ids(), false);
                ready.first().copied()
            })
            .or_else(|| self.network.peek(&self.peers))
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

    /// The nodes that could coordinate with `finder` now, the best first, but
    /// those that could not be reached lately and, unless this PC's node
    /// `carried` the question, those known to have no direct connection to this
    /// process (a chat needs it). With `sees`, only those that say
    /// they read images: a picture goes to no other node.
    fn reachable(&self, finder: &ChainFinder, sees: bool, carried: bool) -> Vec<(PeerId, Tier)> {
        let mut found = finder.coordinators_by_tier();
        let table = lock(&self.peers);
        found.retain(|(peer, _)| {
            !self.unreachable.contains(peer) && (carried || !table.no_direct(peer))
        });
        if sees {
            let says: HashSet<PeerId> = (table.chain_peers())
                .filter(|(_, entry)| {
                    matches!(&entry.holdings, Some(Some(h)) if h.vision && h.model == finder.model)
                })
                .map(|(peer, _)| *peer)
                .collect();
            found.retain(|(peer, _)| says.contains(peer));
        }
        drop(table);
        found
    }

    /// The nodes that could coordinate `model` now, the best first, each with
    /// its [`Tier`]. With none, right after joining, waits for one up to
    /// [`DISCOVERY`] since then, and a little longer for better ones. To tell,
    /// not to ask: with none the list is empty at every level.
    pub async fn coordinators(&self, model: ModelId) -> Result<Vec<(PeerId, Tier)>> {
        match self.coordinators_for(model, false).await {
            Err(e) if e.is::<NoAllowedPcs>() => Ok(Vec::new()),
            found => found,
        }
    }

    /// [`Asker::coordinators`], only those that say they read images if `sees`.
    /// At a closed level with none, fails with [`NoAllowedPcs`], or with
    /// [`NobodySees`] if those allowed only cannot read the images.
    pub async fn coordinators_for(
        &self,
        model: ModelId,
        sees: bool,
    ) -> Result<Vec<(PeerId, Tier)>> {
        let reach = self.reach(self.level());
        self.coordinators_at(&reach, model, sees).await
    }

    /// [`Asker::coordinators_for`] among the PCs of `reach`.
    pub async fn coordinators_at(
        &self,
        reach: &Reach,
        model: ModelId,
        sees: bool,
    ) -> Result<Vec<(PeerId, Tier)>> {
        reach.carrier()?;
        let finder = self.finder(model)?.within(&reach.scope);
        let carried = reach.via.is_some();
        let mut found = self.reachable(&finder, sees, carried);
        let mut waited = false;
        while found.is_empty() && Instant::now() < self.discovering {
            waited = true;
            tokio::time::sleep(POLL).await;
            found = self.reachable(&finder, sees, carried);
        }
        if waited && !found.is_empty() {
            tokio::time::sleep(SETTLE).await;
            found = self.reachable(&finder, sees, carried);
        }
        if found.is_empty() && carried {
            return Err(self.refusal(reach, &finder, model, sees, Vec::new(), None, Vec::new()));
        }
        Ok(found)
    }

    /// Whether a node of `reach` could coordinate `model` right now: a closed
    /// one also needs its PCs to hold the whole model. Never waits.
    pub(crate) fn serves_at(&self, reach: &Reach, model: ModelId) -> bool {
        if reach.no_node {
            return false;
        }
        let carried = reach.via.is_some();
        self.finder(model).is_ok_and(|finder| {
            let finder = finder.within(&reach.scope);
            (!carried || finder.covered()) && !self.reachable(&finder, false, carried).is_empty()
        })
    }

    /// The models it can ask for, in the ladder or not.
    pub(crate) fn models(&self) -> impl Iterator<Item = ModelId> + '_ {
        self.models.iter().map(|&(id, _)| id)
    }

    /// [`Asker::ready_for`] a question with no images.
    #[cfg(test)]
    pub(crate) fn ready(&self, among: &[ModelId]) -> Vec<ModelId> {
        self.ready_for(among, false)
    }

    /// Those of `among` the network serves whole right now, in the order given but
    /// those that need layers from disk last, and none whose every node could not
    /// be reached lately; with `sees`, only
    /// counting nodes that say they read images. Never waits.
    pub(crate) fn ready_for(&self, among: &[ModelId], sees: bool) -> Vec<ModelId> {
        self.ready_at(&self.reach(self.level()), among, sees)
    }

    /// [`Asker::ready_for`] counting only the PCs of `reach`.
    pub(crate) fn ready_at(&self, reach: &Reach, among: &[ModelId], sees: bool) -> Vec<ModelId> {
        if reach.no_node {
            return Vec::new();
        }
        let carried = reach.via.is_some();
        let within = |model| self.finder(model).map(|finder| finder.within(&reach.scope));
        let served = |model: &ModelId| {
            within(*model).is_ok_and(|finder| {
                finder.covered() && !self.reachable(&finder, sees, carried).is_empty()
            })
        };
        let mut ready: Vec<ModelId> = among.iter().copied().filter(served).collect();
        ready.sort_by_cached_key(|model| {
            !within(*model).is_ok_and(|finder| finder.covered_in_memory())
        });
        ready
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

    /// Asks the network `question`: [`Asker::ask_among_at`] the nodes that could
    /// coordinate it now.
    pub async fn ask(
        &self,
        question: Question<'_>,
        restart: Restart,
        on: &mut impl FnMut(Heard<'_>),
    ) -> Result<Answered> {
        let reach = self.reach(self.level());
        self.ask_at(&reach, question, restart, on).await
    }

    /// [`Asker::ask`] among the PCs of `reach` rather than the saved level's.
    pub async fn ask_at(
        &self,
        reach: &Reach,
        question: Question<'_>,
        restart: Restart,
        on: &mut impl FnMut(Heard<'_>),
    ) -> Result<Answered> {
        let sees = question.messages.iter().any(|m| !m.images.is_empty());
        let candidates = self.coordinators_at(reach, question.model, sees).await?;
        self.ask_among_at(reach, candidates, question, restart, on)
            .await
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
    ///
    /// With images only nodes that say they read them are asked, and with none
    /// left the error is [`NobodySees`], with what each one tried said.
    ///
    /// At a closed `reach` only the candidates it
    /// allows are asked, through this PC's node, and what would be
    /// [`NoCoordinator`] or [`Uncovered`] is [`NoAllowedPcs`].
    pub async fn ask_among_at(
        &self,
        reach: &Reach,
        mut candidates: Vec<(PeerId, Tier)>,
        question: Question<'_>,
        restart: Restart,
        on: &mut impl FnMut(Heard<'_>),
    ) -> Result<Answered> {
        let (model, started) = (question.model, reach);
        started.carrier()?;
        let whole = self.finder(model)?;
        let finder = &whole.within(&started.scope);
        let carried = started.via.is_some();
        candidates.retain(|(peer, _)| started.scope.allows(peer));
        let sees = question.messages.iter().any(|m| !m.images.is_empty());
        // Whoever chose them: a picture goes only to nodes that say they read it.
        if sees {
            let able = self.reachable(finder, sees, carried);
            candidates.retain(|(peer, _)| able.iter().any(|(sees, _)| sees == peer));
        }
        let request = ChatRequest {
            model: finder.model.clone(),
            messages: question.messages.iter().map(ChatMessage::from).collect(),
            max_tokens: (question.max_tokens).map(|n| u32::try_from(n).unwrap_or(u32::MAX)),
            stop: question.stop.to_vec(),
            conversation: question.conversation,
            scope: started.scope.clone(),
            to: None,
        };
        // No node could take it: none is to blame for it.
        request.check().map_err(|e| BadQuestion(format!("{e:#}")))?;
        // Held while a coordinator is asked, not while waiting to ask again.
        let mut turn = self.asking.acquire().await?;
        let roll = getrandom::u64().expect("the system's random source works");
        let draw = self.preference.draw(model, chat_key(&question), roll);
        let mut candidates = self.ordered(model, finder, &candidates, draw);
        // Those asked already, and those busy since the last wait.
        let (mut tried, mut busy): (Vec<PeerId>, Vec<PeerId>) = Default::default();
        let mut waits = self.busy_waits.iter();
        // Since when a coordinator says it is changing models, and whether one did
        // in this round.
        let mut changing_since: Option<Instant> = None;
        let mut changing = false;
        let mut failures = Vec::new();
        // What the last node of a chain with no room for the conversation said.
        let mut no_room: Option<NoRoom> = None;
        // What the last coordinator that found the model uncovered said.
        let mut uncovered: Option<String> = None;
        // Those that do not list this PC.
        let mut not_listed = Vec::new();
        // Whether to look again for who can answer.
        let mut look = false;
        loop {
            // Each turn of the loop chooses whom to ask: what is allowed is read
            // once for it.
            let reach = self.again(started);
            reach.carrier()?;
            let finder = &whole.within(&reach.scope);
            let node = self.node.within(&reach.scope);
            let carried = reach.via.is_some();
            if std::mem::take(&mut look) {
                let found = self.reachable(finder, sees, carried);
                candidates = self.ordered(model, finder, &found, draw);
            }
            let next = (candidates.iter().copied())
                .find(|p| reach.scope.allows(p) && !tried.contains(p) && !busy.contains(p));
            let Some(peer) = next else {
                let wait = match busy.is_empty() {
                    true => None,
                    false => waits.next().copied().or_else(|| {
                        // Past the waits of a busy one: a change takes longer.
                        let since = changing_since?;
                        let goes_on = changing && since.elapsed() < self.changing_patience;
                        goes_on.then(|| self.busy_waits.last().copied()).flatten()
                    }),
                };
                let Some(wait) = wait else {
                    if let Some(no_room) = no_room {
                        return Err(no_room.into());
                    }
                    // After a change of models this machine does not step in.
                    if busy.is_empty() && changing_since.is_none() {
                        if carried {
                            let why = self.refusal(
                                &reach, finder, model, sees, not_listed, uncovered, failures,
                            );
                            return Err(why);
                        }
                        // Every one that answered said the model is not covered.
                        if let (true, Some(why)) = (failures.is_empty(), uncovered) {
                            return Err(Uncovered(why).into());
                        }
                        // Never left to this machine: its picture stays unread.
                        if sees {
                            return Err(NobodySees { model, failures }.into());
                        }
                        return Err(NoCoordinator { model, failures }.into());
                    }
                    let why = match changing_since {
                        Some(_) => format!(" ({CHANGING_MODELS})"),
                        None => String::new(),
                    };
                    bail!(
                        "every node that can answer with {model} is busy{why}: try again in a while"
                    );
                };
                let why = match changing {
                    true => CHANGING_MODELS,
                    false => "every coordinator is busy",
                };
                let note = format!("{why}: asking again in {} s", wait.as_secs_f64().ceil());
                on(Heard::Waiting(&note));
                drop(turn);
                tokio::time::sleep(wait).await;
                turn = self.asking.acquire().await?;
                busy.clear();
                changing = false;
                look = true;
                continue;
            };
            on(Heard::Asking(peer));
            let mut request = request.clone();
            request.scope = reach.scope.clone();
            request.conversation =
                (request.conversation).map(|id| self.aliases.of(&peer, id, &reach.scope));
            let at = reach.via.unwrap_or(peer);
            request.to = (at != peer).then_some(peer);
            let mut wrote = false;
            let mut hears = |heard: Heard<'_>| {
                wrote |= matches!(heard, Heard::Text(_));
                on(heard);
            };
            // Dropping it closes its stream, and whoever answers stops.
            let outcome = tokio::select! {
                outcome = self.ask_one(&node, at, peer, model, request, &mut hears) => outcome,
                () = self.no_longer_allowed(&reach) => Outcome::Cut,
            };
            let (said, why) = match outcome {
                // It did not fail: it may be asked again, with those left.
                Outcome::Cut => (wrote, NO_LONGER_ALLOWED.to_string()),
                Outcome::Done(answered, speed) => {
                    self.preference.answered(model, draw, peer, speed);
                    lock(&self.unlisted_by).remove(&peer);
                    return Ok(*answered);
                }
                Outcome::TooLong(too_long) => return Err(too_long.into()),
                Outcome::BadImage(why) => return Err(BadQuestion(why).into()),
                Outcome::Busy(why) => {
                    busy.push(peer);
                    if why.contains(CHANGING_MODELS) {
                        changing = true;
                        changing_since.get_or_insert_with(Instant::now);
                    }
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
                Outcome::NotListed(why) => {
                    tried.push(peer);
                    not_listed.push(peer);
                    lock(&self.unlisted_by).insert(peer);
                    (false, why)
                }
                Outcome::Failed { said, why } => {
                    // It may have fallen (a dropped connection comes as an
                    // error too): neither the next question nor the reserve's
                    // chain picks it for a while, unless only it can.
                    // Carried by this PC's node, it says nothing of whether
                    // this process reaches it.
                    if !carried {
                        self.unreachable.cool(peer);
                    }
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
            look = true;
        }
    }

    /// Asks `peer` to answer `request` of `model` through `node`, sending it to
    /// `at`: itself, or the node that carries it.
    async fn ask_one(
        &self,
        node: &NodeHandle,
        at: PeerId,
        peer: PeerId,
        model: ModelId,
        request: ChatRequest,
        on: &mut impl FnMut(Heard<'_>),
    ) -> Outcome {
        let started = Instant::now();
        // A coordinator sends no more than it was asked for: what an answer may come to.
        let asked = (request.max_tokens).map_or(DEFAULT_MAX_TOKENS, |n| n as usize);
        let most = asked.min(MOST_ASKED) * MOST_BYTES_PER_TOKEN + ANSWER_MARGIN;
        // What it has sent counted against `most`, and whether any text chunk came.
        let (mut heard, mut spoke) = (0usize, false);
        // A node that just started over leaves a dead connection behind.
        let sent = again_if_not_sent(RECONNECT_WAIT, || node.chat(at, request.clone()));
        let mut reply = match sent.await {
            Ok(reply) => reply,
            Err(e) => {
                let why = format!("{e:#}");
                return Outcome::Failed { said: false, why };
            }
        };
        let mut text = String::new();
        let mut arrival = Arrival::default();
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
            // Every chunk counts, empty ones and late notes too: they would keep the
            // question open for ever.
            match &chunk {
                ChatChunk::Text(piece) => {
                    spoke = true;
                    heard += piece.len().max(CHUNK_COST);
                }
                ChatChunk::Waiting(_) if spoke => heard += CHUNK_COST,
                _ => {}
            }
            if heard > most {
                let why = "it wrote far more than was asked for".to_string();
                return Outcome::Failed { said: spoke, why };
            }
            match chunk {
                ChatChunk::Text(piece) => {
                    arrival.text(piece.len());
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
                        timing: Default::default(),
                    };
                    let speed = arrival.speed(started);
                    let by = peer;
                    return Outcome::Done(Box::new(Answered { completion, by }), speed);
                }
                ChatChunk::Error {
                    kind: ChatErrorKind::ContextTooLong,
                    message,
                } => return Outcome::TooLong(ContextTooLong(message)),
                ChatChunk::Error {
                    kind: ChatErrorKind::BadImage,
                    message,
                } => return Outcome::BadImage(message),
                ChatChunk::Error {
                    kind: ChatErrorKind::NotListed,
                    message,
                } if !said => return Outcome::NotListed(message),
                ChatChunk::Error {
                    kind: ChatErrorKind::NoRoomCoordinator | ChatErrorKind::CannotSee,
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
                // Layers that are only changing models will be there, or not, in a
                // while: waited for as a busy coordinator.
                ChatChunk::Error {
                    kind: ChatErrorKind::NotCovered,
                    message,
                } if !said && message.contains(CHANGING_MODELS) => return Outcome::Busy(message),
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

/// How long before asking again a node the question never reached.
const RECONNECT_WAIT: Duration = Duration::from_secs(2);

/// `send`, and once more after `wait` if the first time nothing was sent: a question
/// that got to the node is never asked twice.
async fn again_if_not_sent<T, F, Fut>(wait: Duration, mut send: F) -> Result<T>
where
    F: FnMut() -> Fut,
    Fut: std::future::Future<Output = Result<T>>,
{
    match send().await {
        Err(e) if e.is::<NotSent>() => {
            tokio::time::sleep(wait).await;
            send().await
        }
        sent => sent,
    }
}

/// What tells a conversation apart to keep it with its coordinator: its id, or
/// without one, how it starts, up to the first thing its user said.
fn chat_key(question: &Question<'_>) -> u64 {
    question.conversation.unwrap_or_else(|| {
        let mut hasher = DefaultHasher::new();
        for message in question.messages {
            (&message.role, &message.content).hash(&mut hasher);
            if message.role == "user" {
                break;
            }
        }
        hasher.finish()
    })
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
            changing_patience: Duration::from_secs(2),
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
            changing_patience: Duration::from_secs(2),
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

    use iamule_control::{status_json_file, write_level};
    use iamule_net::{Gateway, Holdings, Multiaddr, NO_ROOM_MEMORY, NetEvent};
    use tokio::time::timeout;

    use super::*;

    #[tokio::test]
    async fn a_coordinator_that_started_over_is_asked_again_once() {
        // The first question finds the connection of before, dead; the next, the node.
        let mut sent = 0;
        let reply = again_if_not_sent(Duration::ZERO, || {
            sent += 1;
            let first = sent == 1;
            async move {
                match first {
                    true => Err(NotSent::new("connection lost").into()),
                    false => Ok("answer"),
                }
            }
        });
        assert_eq!(reply.await.unwrap(), "answer");
        assert_eq!(sent, 2);
        // One that may have arrived is not sent again.
        let mut sent = 0;
        let reply: Result<()> = again_if_not_sent(Duration::ZERO, || {
            sent += 1;
            async { Err(anyhow!("cut off")) }
        })
        .await;
        assert!(reply.is_err());
        assert_eq!(sent, 1);
    }
    use crate::bench::{listening_addr, loopback};
    use crate::coordinate::tests::{Coordinating, ask, coordinating, one, question};
    use crate::node::tests::{TINY, tiny_file, tramo};

    /// The model the tiny GGUF stands for.
    pub(crate) const MODEL: ModelId = ModelId::Qwen3_4b;

    /// The tier of a node holding the model whole.
    const WHOLE: Tier = (0, 0, 0);

    /// The nodes `asker` could ask about [`MODEL`], the best first.
    async fn found(asker: &Asker) -> Vec<PeerId> {
        let found = asker.coordinators(MODEL).await.unwrap();
        found.into_iter().map(|(peer, _)| peer).collect()
    }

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
    async fn a_node_with_no_direct_connection_is_no_coordinator() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let node = coordinating(&path, 0..TINY_LAYERS).await;
        let asker = asker_of(&[(node.peer, node.addr.clone())], &path).await;
        // Not tried is not unreachable.
        assert_eq!(found(&asker).await, [node.peer]);
        lock(&asker.peers).apply(&NetEvent::Link {
            peer: node.peer,
            link: iamule_net::Link::RelayOnly { error: None },
        });
        assert!(found(&asker).await.is_empty());
        assert!(!asker.serves_at(&Reach::network(), MODEL));
        assert!(asker.ready(&[MODEL]).is_empty());
        // A direct connection comes up.
        lock(&asker.peers).apply(&NetEvent::PeerConnected(node.peer));
        assert_eq!(asker.ready(&[MODEL]), [MODEL]);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_model_half_covered_is_not_ready() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let node = coordinating(&path, 0..TINY_LAYERS / 2).await;
        let asker = asker_of(&[(node.peer, node.addr.clone())], &path).await;
        assert!(
            asker.serves_at(&Reach::network(), MODEL),
            "it holds something of it"
        );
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
    pub(crate) enum Fake {
        /// It writes a word, then drops the question.
        Drops,
        /// It writes a word, then its node stops: the connection goes.
        Dies,
        /// It writes a word and nothing else until the question is dropped, which it
        /// counts as one more asked.
        Stalls,
        /// It has no turn for any question.
        Busy,
        /// It is changing models for this many questions, then answers "hi".
        Changes(usize),
        /// The nodes of its chain are changing models.
        UncoveredChanging,
        /// It is changing models for this many questions, then its nodes do not cover
        /// the model: the change is over and it serves another.
        ChangesAway(usize),
        /// A node of its chain has no memory for any conversation.
        NoRoom,
        /// Its own PC has no memory to coordinate.
        Unable,
        /// The nodes do not cover the model, it says after waiting.
        Uncovered,
        /// It does not list who asks the first time, then answers "hi".
        ListsLater,
        /// It says why it waits, then answers "hi".
        Notes,
        /// It writes a long text all at once.
        AtOnce,
        /// It writes ten pieces, one every 40 ms, and says they were billions
        /// of tokens.
        Boasts,
        /// It writes pieces of 1 KiB and never says it is done.
        Endless,
        /// The same with empty pieces.
        Silent,
        /// It cannot read images for the model.
        CannotSee,
        /// An image of the question cannot be read.
        BadImage,
    }

    /// A node that says it holds the tiny model whole, faster than any (so it
    /// is asked first), and answers as `fake` says; the questions it got.
    async fn fake(fake: Fake) -> (PeerId, Multiaddr, Arc<AtomicUsize>) {
        fake_saying(fake, false).await
    }

    /// As [`fake`], also noting the conversation id of each question.
    async fn noting(fake: Fake) -> Noting {
        noting_saying(fake, false).await
    }

    /// A node that says it reads images, and hands over every question as it
    /// came off the network.
    pub(crate) async fn recording() -> (
        PeerId,
        Multiaddr,
        tokio::sync::mpsc::UnboundedReceiver<ChatRequest>,
    ) {
        let mut config = loopback(vec![]);
        config.holdings = Some(Holdings {
            model: TINY.into(),
            tramos: vec![tramo(0..TINY_LAYERS, true, 0..TINY_EXPERTS)],
            layer_micros: 1,
            vision: true,
            ..Default::default()
        });
        let (node, mut events) = iamule_net::spawn(config).unwrap();
        let addr = listening_addr(&mut events).await.unwrap();
        let peer = node.peer_id();
        let (questions, got) = tokio::sync::mpsc::unbounded_channel();
        tokio::spawn(async move {
            let _node = node;
            while let Some(event) = events.recv().await {
                let NetEvent::ChatRequest { request, reply, .. } = event else {
                    continue;
                };
                let _ = questions.send(request);
                let done = ChatChunk::Done {
                    prompt_tokens: 1,
                    completion_tokens: 1,
                    cached_tokens: 0,
                    finish: iamule_net::FinishReason::Stop,
                };
                let _ = reply.send(done).await;
            }
        });
        (peer, addr, got)
    }

    /// [`fake`], saying it reads images if `vision`.
    pub(crate) async fn fake_saying(
        fake: Fake,
        vision: bool,
    ) -> (PeerId, Multiaddr, Arc<AtomicUsize>) {
        let (peer, addr, asked, _) = noting_saying(fake, vision).await;
        (peer, addr, asked)
    }

    /// A fake coordinator, the questions it got and the conversation id of each.
    type Noting = (
        PeerId,
        Multiaddr,
        Arc<AtomicUsize>,
        Arc<Mutex<Vec<Option<u64>>>>,
    );

    async fn noting_saying(fake: Fake, vision: bool) -> Noting {
        let mut config = loopback(vec![]);
        config.holdings = Some(Holdings {
            model: TINY.into(),
            tramos: vec![tramo(0..TINY_LAYERS, true, 0..TINY_EXPERTS)],
            layer_micros: 1,
            vision,
            ..Default::default()
        });
        let (node, mut events) = iamule_net::spawn(config).unwrap();
        let addr = listening_addr(&mut events).await.unwrap();
        let peer = node.peer_id();
        let asked = Arc::new(AtomicUsize::new(0));
        let count = asked.clone();
        let ids = Arc::new(Mutex::new(Vec::new()));
        let noted = ids.clone();
        tokio::spawn(async move {
            let _node = node;
            while let Some(event) = events.recv().await {
                let NetEvent::ChatRequest { request, reply, .. } = event else {
                    continue;
                };
                lock(&noted).push(request.conversation);
                let before = count.fetch_add(1, Ordering::Relaxed);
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
                    Fake::ListsLater if before == 0 => {
                        let unlisted = ChatChunk::Error {
                            kind: ChatErrorKind::NotListed,
                            message: "not one of mine".into(),
                        };
                        drop(reply.send(unlisted).await);
                    }
                    Fake::Notes | Fake::ListsLater => {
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
                    Fake::AtOnce | Fake::Boasts => {
                        let (pieces, len) = match fake {
                            Fake::AtOnce => (1, 400),
                            _ => (10, 20),
                        };
                        for _ in 0..pieces {
                            let _ = reply.send(ChatChunk::Text("x".repeat(len))).await;
                            tokio::time::sleep(Duration::from_millis(40)).await;
                        }
                        let done = ChatChunk::Done {
                            prompt_tokens: 1,
                            completion_tokens: u32::MAX,
                            cached_tokens: 0,
                            finish: iamule_net::FinishReason::Stop,
                        };
                        let _ = reply.send(done).await;
                    }
                    Fake::Changes(n) | Fake::ChangesAway(n) if before < n => {
                        let changing = ChatChunk::Error {
                            kind: ChatErrorKind::NoRoom,
                            message: iamule_control::CHANGING_MODELS.into(),
                        };
                        drop(reply.send(changing).await);
                    }
                    Fake::ChangesAway(_) => {
                        let gone = ChatChunk::Error {
                            kind: ChatErrorKind::NotCovered,
                            message: "nobody holds layer 0".into(),
                        };
                        drop(reply.send(gone).await);
                    }
                    Fake::Changes(_) => {
                        let done = ChatChunk::Done {
                            prompt_tokens: 1,
                            completion_tokens: 1,
                            cached_tokens: 0,
                            finish: iamule_net::FinishReason::Stop,
                        };
                        for chunk in [ChatChunk::Text("hi".into()), done] {
                            let _ = reply.send(chunk).await;
                        }
                    }
                    Fake::UncoveredChanging => {
                        let uncovered = ChatChunk::Error {
                            kind: ChatErrorKind::NotCovered,
                            message: iamule_control::CHANGING_MODELS.into(),
                        };
                        drop(reply.send(uncovered).await);
                    }
                    Fake::Endless | Fake::Silent => {
                        let len = if matches!(fake, Fake::Endless) {
                            1024
                        } else {
                            0
                        };
                        for _ in 0..9000 {
                            let piece = ChatChunk::Text("x".repeat(len));
                            if reply.send(piece).await.is_err() {
                                break;
                            }
                        }
                    }
                    Fake::CannotSee | Fake::BadImage => {
                        let kind = match fake {
                            Fake::BadImage => ChatErrorKind::BadImage,
                            _ => ChatErrorKind::CannotSee,
                        };
                        let refused = ChatChunk::Error {
                            kind,
                            message: "not this picture".into(),
                        };
                        drop(reply.send(refused).await);
                    }
                    Fake::Stalls => {
                        let _ = reply.send(ChatChunk::Text("t9 ".into())).await;
                        reply.closed().await;
                        count.fetch_add(1, Ordering::Relaxed);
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
        (peer, addr, asked, ids)
    }

    /// A coordinator cannot make its answer grow, or go on, without end.
    #[tokio::test(flavor = "multi_thread")]
    async fn an_answer_far_longer_than_asked_is_cut_off() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        for how in [Fake::Endless, Fake::Silent] {
            let (_node, _, _, asker, _) = with_fake(how, &path).await;
            let (answered, heard) = asks(&asker, &one(), Restart::BeforeText).await;
            assert!(answered.is_err());
            let bytes: usize = heard.iter().map(String::len).sum();
            assert!(bytes < 128 << 10, "{bytes} bytes heard");
            assert!(heard.len() < 6000, "{} pieces heard", heard.len());
        }
    }

    /// Coordinators cannot tell by the id that two of them serve one chat, nor
    /// when the chat was started.
    #[tokio::test(flavor = "multi_thread")]
    async fn each_coordinator_knows_a_conversation_by_an_id_of_its_own() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let (a, a_at, _, a_ids) = noting(Fake::Changes(0)).await;
        let (b, b_at, _, b_ids) = noting(Fake::Changes(0)).await;
        let asker = asker_of(&[(a, a_at), (b, b_at)], &path).await;
        let messages = one();
        let question = Question {
            model: MODEL,
            messages: &messages,
            max_tokens: Some(12),
            stop: &[],
            conversation: Some(7),
        };
        for peer in [a, a, b] {
            let mut quiet = |_: Heard<'_>| {};
            let reach = Reach::network();
            let asking = asker.ask_among_at(
                &reach,
                vec![(peer, WHOLE)],
                question,
                Restart::Always,
                &mut quiet,
            );
            timeout(Duration::from_secs(60), asking)
                .await
                .unwrap()
                .unwrap();
        }
        let (a_ids, b_ids) = (lock(&a_ids).clone(), lock(&b_ids).clone());
        assert_eq!(a_ids.len(), 2);
        assert_eq!(a_ids[0], a_ids[1], "the next turn keeps its id");
        assert_ne!(a_ids[0], b_ids[0]);
        assert!(a_ids[0].is_some() && a_ids[0] != Some(7) && b_ids[0] != Some(7));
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
        let mut asker = asker_of(&nodes, path).await;
        asker.preference.explore_every = u64::MAX;
        let fast = Speed {
            first_word: Duration::from_millis(1),
            tokens_per_sec: 1e9,
        };
        let draw = asker.preference.draw(MODEL, u64::MAX, 1);
        asker
            .preference
            .answered(MODEL, draw, fake_peer, Some(fast));
        // As they are asked: `found` goes by the latency measured, a draw between two
        // nodes of one busy PC.
        let candidates = asker.coordinators(MODEL).await.unwrap();
        let finder = asker.finder(MODEL).unwrap();
        let another = asker.preference.draw(MODEL, 1, 1);
        assert_eq!(
            asker.ordered(MODEL, finder, &candidates, another),
            [fake_peer, node.peer],
            "the fake one looks the best"
        );
        (node, fake_peer, asked, asker, want)
    }

    /// The speed this PC measured of a coordinator that answers as `how` says.
    async fn measured(how: Fake) -> Option<Speed> {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let (peer, at, _) = fake(how).await;
        let asker = asker_of(&[(peer, at)], &path).await;
        let messages = one();
        let question = Question {
            model: MODEL,
            messages: &messages,
            max_tokens: Some(12),
            stop: &[],
            conversation: None,
        };
        let mut quiet = |_: Heard<'_>| {};
        let reach = Reach::network();
        let asking = asker.ask_among_at(
            &reach,
            vec![(peer, WHOLE)],
            question,
            Restart::Always,
            &mut quiet,
        );
        timeout(Duration::from_secs(60), asking)
            .await
            .unwrap()
            .unwrap();
        asker.preference.speed_of(MODEL, peer)
    }

    /// 180 characters came after the first piece, over 360 ms or more: what the
    /// coordinator says it generated counts for nothing.
    #[tokio::test(flavor = "multi_thread")]
    async fn speed_is_measured_from_what_arrives_not_from_what_is_declared() {
        let speed = measured(Fake::Boasts).await.expect("measured");
        assert!(speed.tokens_per_sec <= 130.0, "{}", speed.tokens_per_sec);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn an_answer_in_one_piece_measures_nothing() {
        assert_eq!(measured(Fake::AtOnce).await, None);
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
        assert!(found(&asker).await.contains(&failed));

        let (answered, _) = asks(&asker, &one(), Restart::Always).await;
        assert_eq!(answered.unwrap().by, node.peer);
        assert!(!found(&asker).await.contains(&failed));

        // The reserve the next request takes shares that cooling: it will not
        // chain through the node that just failed either.
        let reserve = asker.local(WholeNetwork::of(Level::Network).unwrap());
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
            found(&asker).await.contains(&unable),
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

    /// A PC that does not list this one is told apart until it answers.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_pc_that_does_not_list_this_one_is_known_until_it_answers() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let (pc, at, asked) = fake(Fake::ListsLater).await;
        let asker = asker_of(&[(pc, at)], &path).await;
        assert!(!asker.unlisted_by(&pc));
        let (answered, _) = asks(&asker, &one(), Restart::Always).await;
        assert!(answered.is_err());
        assert!(asker.unlisted_by(&pc));
        let (answered, _) = asks(&asker, &one(), Restart::Always).await;
        assert_eq!(answered.unwrap().by, pc);
        assert!(!asker.unlisted_by(&pc));
        assert_eq!(asked.load(Ordering::Relaxed), 2);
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
            found(&asker).await.contains(&uncovered),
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
        assert_eq!(found(&asker).await, [node.peer]);
        let (answered, _) = asks(&asker, &one(), Restart::Always).await;
        assert_eq!(answered.unwrap().by, node.peer);
    }

    /// A change of models takes minutes: waited for past the waits of a busy one.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_coordinator_changing_models_is_waited_for() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let (peer, at, asked) = fake(Fake::Changes(10)).await;
        let asker = asker_of(&[(peer, at)], &path).await;
        let (answered, _) = asks(&asker, &one(), Restart::Always).await;
        assert_eq!(answered.expect("waited for").completion.text, "hi");
        assert_eq!(asked.load(Ordering::Relaxed), 11);
    }

    /// Nodes changing models are waited for and, past that, said as such: this
    /// machine does not try to answer in their place.
    #[tokio::test(flavor = "multi_thread")]
    async fn layers_lost_to_a_change_of_models_are_not_left_to_this_machine() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let (peer, at, _) = fake(Fake::UncoveredChanging).await;
        let asker = asker_of(&[(peer, at)], &path).await;
        let (answered, _) = asks(&asker, &one(), Restart::Always).await;
        let e = answered.err().expect("nobody answers");
        assert!(!is_left_to_this_machine(&e), "{e}");
        let said = e.to_string();
        assert!(said.contains(iamule_control::CHANGING_MODELS), "{said}");
    }

    /// The nodes end their change and serve something else: still a change of models to
    /// whoever waited, never a question for this machine to answer.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_model_gone_after_a_change_is_not_left_to_this_machine() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let (peer, at, _) = fake(Fake::ChangesAway(3)).await;
        let asker = asker_of(&[(peer, at)], &path).await;
        let (answered, _) = asks(&asker, &one(), Restart::Always).await;
        let e = answered.err().expect("nobody answers");
        assert!(!is_left_to_this_machine(&e), "{e}");
        let said = e.to_string();
        assert!(said.contains(iamule_control::CHANGING_MODELS), "{said}");
    }

    /// Questions waiting for a node that changes models leave the asker's turns free.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_wait_for_a_change_of_models_holds_no_turn() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let (peer, at, asked) = fake(Fake::Changes(MAX_PARALLEL)).await;
        let mut asker = asker_of(&[(peer, at)], &path).await;
        static LONG: [Duration; 1] = [Duration::from_secs(20)];
        asker.busy_waits = &LONG;
        let messages = one();
        let waiting = futures::future::join_all((0..MAX_PARALLEL).map(|i| {
            let (asker, messages, asked) = (&asker, &messages, &asked);
            async move {
                // One after another: a node takes only two arriving at once from one
                // peer, and tells the others it is busy.
                while asked.load(Ordering::Relaxed) < i {
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
                asks(asker, messages, Restart::Always).await
            }
        }));
        let another = async {
            while asked.load(Ordering::Relaxed) < MAX_PARALLEL {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            timeout(
                Duration::from_secs(10),
                asks(&asker, &messages, Restart::Always),
            )
            .await
        };
        tokio::select! {
            another = another => {
                let (answered, _) = another.expect("not held back by those waiting");
                assert_eq!(answered.unwrap().completion.text, "hi");
            }
            _ = waiting => panic!("they were to be waiting still"),
        }
    }

    fn with_picture() -> Vec<Message> {
        vec![Message {
            role: "user".into(),
            content: iamule_net::IMAGE_MARK.to_string(),
            reasoning_content: None,
            images: vec![vec![1u8, 2, 3].into()],
        }]
    }

    /// Fake coordinators, whether each says it reads images, and an asker that
    /// heard them all.
    async fn fakes(
        saying: &[(Fake, bool)],
        path: &Path,
    ) -> (Vec<PeerId>, Vec<Arc<AtomicUsize>>, Asker) {
        let (mut nodes, mut asked) = (Vec::new(), Vec::new());
        for &(how, vision) in saying {
            let (peer, at, count) = fake_saying(how, vision).await;
            nodes.push((peer, at));
            asked.push(count);
        }
        let asker = asker_of(&nodes, path).await;
        (nodes.iter().map(|(peer, _)| *peer).collect(), asked, asker)
    }

    fn peers_of(coordinators: &[(PeerId, Tier)]) -> Vec<PeerId> {
        coordinators.iter().map(|(peer, _)| *peer).collect()
    }

    fn count(asked: &[Arc<AtomicUsize>]) -> Vec<usize> {
        asked.iter().map(|a| a.load(Ordering::Relaxed)).collect()
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_question_with_images_goes_only_to_nodes_that_say_they_read_them() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let (peers, asked, asker) =
            fakes(&[(Fake::Notes, false), (Fake::Notes, true)], &path).await;
        assert_eq!(
            peers_of(&asker.coordinators_for(MODEL, true).await.unwrap()),
            [peers[1]]
        );
        assert_eq!(asker.coordinators(MODEL).await.unwrap().len(), 2);
        let (answered, _) = asks(&asker, &with_picture(), Restart::Always).await;
        assert_eq!(answered.unwrap().by, peers[1]);
        assert_eq!(count(&asked), [0, 1]);

        // Nor when the one that reads them fails.
        let (_, asked, asker) = fakes(&[(Fake::Notes, false), (Fake::Drops, true)], &path).await;
        let (answered, _) = asks(&asker, &with_picture(), Restart::Always).await;
        let e = answered.err().expect("nobody else reads images");
        assert!(e.downcast_ref::<NobodySees>().is_some(), "{e:#}");
        assert!(!is_left_to_this_machine(&e));
        assert_eq!(count(&asked), [0, 1]);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_coordinator_that_cannot_read_images_leaves_them_to_another() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let (peers, asked, asker) =
            fakes(&[(Fake::CannotSee, true), (Fake::Notes, true)], &path).await;
        // Worse placed, the second is asked after the first: equals are drawn.
        let later = (WHOLE.0, WHOLE.1 + 1, WHOLE.2);
        let candidates = vec![(peers[0], WHOLE), (peers[1], later)];
        let messages = with_picture();
        let question = Question {
            model: MODEL,
            messages: &messages,
            max_tokens: Some(12),
            stop: &[],
            conversation: None,
        };
        let answered = asker
            .ask_among_at(
                &Reach::network(),
                candidates,
                question,
                Restart::Always,
                &mut |_| {},
            )
            .await
            .unwrap();
        assert_eq!(answered.by, peers[1]);
        assert_eq!(count(&asked), [1, 1]);
        // It is not to blame: it is asked again for what it can do.
        assert!(!asker.unreachable.contains(&peers[0]));
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn with_nobody_to_read_images_the_question_fails_without_leaving_this_machine() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let (peers, asked, asker) = fakes(&[(Fake::Notes, false)], &path).await;
        assert!(asker.ready_for(&[MODEL], true).is_empty());
        assert_eq!(asker.ready(&[MODEL]), [MODEL]);
        // Even given to a candidate that does not say it, it is not sent there.
        for candidates in [Vec::new(), vec![(peers[0], WHOLE)]] {
            let messages = with_picture();
            let question = Question {
                model: MODEL,
                messages: &messages,
                max_tokens: Some(12),
                stop: &[],
                conversation: None,
            };
            let e = asker
                .ask_among_at(
                    &Reach::network(),
                    candidates,
                    question,
                    Restart::Always,
                    &mut |_| {},
                )
                .await
                .err()
                .expect("nobody reads images");
            assert!(e.downcast_ref::<NobodySees>().is_some(), "{e:#}");
        }
        assert_eq!(count(&asked), [0]);
        assert!(!asker.made_local());
    }

    /// `asker` at `level` with this PC's node `node`, listing `listed`.
    pub(crate) fn at_level(
        asker: Asker,
        dir: &Path,
        level: Level,
        node: PeerId,
        listed: &[PeerId],
    ) -> Asker {
        let status = dir.join("identity.status");
        let json = serde_json::json!({ "node": node.to_string(), "updated": crate::unix_now() });
        std::fs::write(status_json_file(&status), json.to_string()).unwrap();
        write_level(&status, level).unwrap();
        let list = crate::own_peers::file(&status);
        for peer in listed {
            crate::own_peers::add(&list, None, &peer.to_string(), "", node).unwrap();
        }
        asker.on_node(&status)
    }

    fn not_allowed(failed: Result<Answered>) -> WhyNot {
        let e = failed.err().expect("no allowed PC answers");
        assert!(!is_left_to_this_machine(&e), "{e:#}");
        e.downcast::<NoAllowedPcs>().unwrap().why
    }

    /// The other PC of the owner is connected to this PC's node alone, as two
    /// PCs in different homes can be: the question still gets there.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_other_own_pc_is_reached_through_the_node() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let mut config = loopback(vec![]);
        config.gateway = Gateway::Serve;
        let (node, mut events) = iamule_net::spawn(config).unwrap();
        let addr = listening_addr(&mut events).await.unwrap();
        let me = node.peer_id();
        tokio::spawn(async move { while events.recv().await.is_some() {} });

        // It listens nowhere: only its own dial to the node reaches anyone.
        let mut config = loopback(vec![addr.clone()]);
        config.listen = Vec::new();
        config.dht_server = false;
        config.holdings = Some(Holdings {
            model: TINY.into(),
            tramos: vec![tramo(0..TINY_LAYERS, true, 0..TINY_EXPERTS)],
            layer_micros: 1,
            ..Default::default()
        });
        let (other, mut events) = iamule_net::spawn(config).unwrap();
        let other_id = other.peer_id();
        tokio::spawn(async move {
            let _other = other;
            while let Some(event) = events.recv().await {
                let NetEvent::ChatRequest { reply, .. } = event else {
                    continue;
                };
                let done = ChatChunk::Done {
                    prompt_tokens: 1,
                    completion_tokens: 1,
                    cached_tokens: 0,
                    finish: iamule_net::FinishReason::Stop,
                };
                let _ = reply.send(done).await;
            }
        });

        let mut config = loopback(vec![addr.clone()]);
        config.gateway = Gateway::Use;
        let asker = Asker::of_tiny_model(config, MODEL, &path, TINY).unwrap();
        let asker = hearing(asker, &[(other_id, addr)]).await;
        timeout(Duration::from_secs(30), async {
            while !lock(&asker.peers).no_direct(&other_id) {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .expect("the asker has no way of its own to it");
        let asker = at_level(asker, dir.path(), Level::MyPcs, me, &[other_id]);
        let (answered, _) = asks(&asker, &one(), Restart::Always).await;
        assert_eq!(answered.unwrap().by, other_id);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_closed_question_with_nobody_fails_and_asks_no_one() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let (_, asked, asker) = fakes(&[(Fake::Notes, false)], &path).await;
        let asker = at_level(asker, dir.path(), Level::MyPcs, PeerId::random(), &[]);
        let (answered, heard) = asks(&asker, &one(), Restart::Always).await;
        assert_eq!(not_allowed(answered), WhyNot::EmptyList);
        assert!(heard.is_empty(), "{heard:?}");
        assert_eq!(count(&asked), [0]);
        assert!(!asker.made_local());
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn this_pc_asks_only_its_own_node() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let (peers, asked, asker) =
            fakes(&[(Fake::Notes, false), (Fake::Notes, false)], &path).await;
        let asker = at_level(asker, dir.path(), Level::ThisPc, peers[1], &[]);
        let (answered, _) = asks(&asker, &one(), Restart::Always).await;
        assert_eq!(answered.unwrap().by, peers[1]);
        assert_eq!(count(&asked), [0, 1]);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn removing_a_pc_takes_effect_on_the_next_question() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let (peers, asked, asker) = fakes(&[(Fake::Notes, false)], &path).await;
        let node = PeerId::random();
        let asker = at_level(asker, dir.path(), Level::MyPcs, node, &[peers[0]]);
        assert_eq!(
            peers_of(&asker.coordinators(MODEL).await.unwrap()),
            [peers[0]]
        );
        let list = crate::own_peers::file(&dir.path().join("identity.status"));
        assert!(crate::own_peers::remove(&list, None, &peers[0].to_string()).unwrap());
        let (answered, _) = asks(&asker, &one(), Restart::Always).await;
        assert_eq!(not_allowed(answered), WhyNot::EmptyList);
        assert_eq!(count(&asked), [0]);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_group_turned_off_gets_no_question() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let (peers, asked, asker) = fakes(&[(Fake::Notes, false)], &path).await;
        let node = PeerId::random();
        let asker = at_level(asker, dir.path(), Level::MyPcs, node, &[peers[0]]);
        let list = crate::own_peers::file(&dir.path().join("identity.status"));
        crate::own_peers::change_group(&list, 1, None, Some(false)).unwrap();
        let (answered, _) = asks(&asker, &one(), Restart::Always).await;
        assert_eq!(not_allowed(answered), WhyNot::EmptyList);
        assert_eq!(count(&asked), [0]);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn turning_a_group_off_cuts_the_answer_being_written() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        // This PC's node, which carries the question, and a PC of the group.
        let (peers, asked, asker) = fakes(&[(Fake::Stalls, false); 2], &path).await;
        let asker = at_level(asker, dir.path(), Level::MyPcs, peers[0], &[peers[1]]);
        let list = crate::own_peers::file(&dir.path().join("identity.status"));
        let messages = one();
        let question = Question {
            model: MODEL,
            messages: &messages,
            max_tokens: Some(12),
            stop: &[],
            conversation: None,
        };
        let mut on = |heard: Heard<'_>| {
            if let Heard::Text(_) = heard {
                crate::own_peers::change_group(&list, 1, None, Some(false)).unwrap();
            }
        };
        let asking = asker.ask(question, Restart::BeforeText, &mut on);
        let answered = timeout(Duration::from_secs(30), asking).await.expect("cut");
        let why = format!("{:#}", answered.err().expect("it does not go on"));
        assert!(why.contains(NO_LONGER_ALLOWED), "{why}");
        // Whoever was writing hears it.
        timeout(Duration::from_secs(10), async {
            while count(&asked) != [2, 0] {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .expect("its stream is closed");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn lowering_the_level_cuts_an_answer_of_the_network() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let (_, _, asker) = fakes(&[(Fake::Stalls, false)], &path).await;
        let asker = at_level(asker, dir.path(), Level::Network, PeerId::random(), &[]);
        let status = dir.path().join("identity.status");
        let messages = one();
        let question = Question {
            model: MODEL,
            messages: &messages,
            max_tokens: Some(12),
            stop: &[],
            conversation: None,
        };
        let mut on = |heard: Heard<'_>| {
            if let Heard::Text(_) = heard {
                write_level(&status, Level::MyPcs).unwrap();
            }
        };
        let asking = asker.ask(question, Restart::BeforeText, &mut on);
        let answered = timeout(Duration::from_secs(30), asking).await.expect("cut");
        let why = format!("{:#}", answered.err().expect("it does not go on"));
        assert!(why.contains(NO_LONGER_ALLOWED), "{why}");
    }

    /// Asks at "my PCs" with every coordinator unable, changing the list as the
    /// first one is asked: who was asked, and why nobody answered.
    async fn asked_while_the_list_changes(
        listed: usize,
        change: impl Fn(&Path, PeerId, &[PeerId]),
    ) -> (PeerId, Vec<PeerId>, WhyNot) {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        // This PC's node, which carries the question, two PCs and one more.
        let (peers, _, asker) = fakes(&[(Fake::Unable, false); 4], &path).await;
        let node = peers[0];
        let asker = at_level(asker, dir.path(), Level::MyPcs, node, &peers[1..1 + listed]);
        let list = crate::own_peers::file(&dir.path().join("identity.status"));
        let messages = one();
        let question = Question {
            model: MODEL,
            messages: &messages,
            max_tokens: Some(12),
            stop: &[],
            conversation: None,
        };
        let mut asked = Vec::new();
        let mut on = |heard: Heard<'_>| {
            if let Heard::Asking(peer) = heard {
                if asked.is_empty() {
                    change(&list, node, &peers[1..]);
                }
                asked.push(peer);
            }
        };
        let answered = asker.ask(question, Restart::Always, &mut on).await;
        (node, asked, not_allowed(answered))
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_pc_removed_before_the_retry_gets_nothing() {
        let (node, asked, why) = asked_while_the_list_changes(2, |list, _, pcs| {
            for pc in &pcs[..2] {
                assert!(crate::own_peers::remove(list, None, &pc.to_string()).unwrap());
            }
        })
        .await;
        assert_eq!(why, WhyNot::EmptyList);
        // Past the first one, only this PC's node is left.
        assert!(asked[1..].iter().all(|peer| *peer == node), "{asked:?}");
        assert!(asked.contains(&node), "{asked:?}");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_pc_added_before_the_retry_gets_nothing() {
        let added = Mutex::new(None);
        let (_, asked, _) = asked_while_the_list_changes(1, |list, node, pcs| {
            crate::own_peers::add(list, None, &pcs[1].to_string(), "", node).unwrap();
            *lock(&added) = Some(pcs[1]);
        })
        .await;
        let added = lock(&added).expect("a PC was added");
        assert_eq!(asked.len(), 2, "{asked:?}");
        assert!(!asked.contains(&added), "{asked:?}");
    }

    #[tokio::test]
    async fn a_reach_read_again_is_only_ever_narrower() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let [node, pc, restarted] = [(); 3].map(|_| PeerId::random());
        let status = dir.path().join("identity.status");
        let asker = Asker::of_tiny_model(loopback(vec![]), MODEL, &path, TINY).unwrap();
        let asker = at_level(asker, dir.path(), Level::MyPcs, node, &[pc]);
        let started = asker.reach(Level::MyPcs);
        // A higher level saved changes nothing; a lower one counts.
        write_level(&status, Level::Network).unwrap();
        assert_eq!(asker.again(&started).scope, Scope::only([node, pc]));
        write_level(&status, Level::ThisPc).unwrap();
        assert_eq!(asker.again(&started).scope, Scope::only([node]));
        // Its node, started again, is the one that counts.
        write_level(&status, Level::MyPcs).unwrap();
        let json =
            serde_json::json!({ "node": restarted.to_string(), "updated": crate::unix_now() });
        std::fs::write(status_json_file(&status), json.to_string()).unwrap();
        assert_eq!(asker.again(&started).scope, Scope::only([restarted, pc]));
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_text_question_goes_to_any_node() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let (peers, asked, asker) = fakes(&[(Fake::Notes, false)], &path).await;
        let (answered, _) = asks(&asker, &one(), Restart::Always).await;
        assert_eq!(answered.unwrap().by, peers[0]);
        assert_eq!(count(&asked), [1]);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn with_nobody_left_to_read_images_it_says_what_each_one_said() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let (peers, _, asker) = fakes(&[(Fake::CannotSee, true)], &path).await;
        let (answered, _) = asks(&asker, &with_picture(), Restart::Always).await;
        let e = answered.err().expect("it cannot see");
        assert!(e.downcast_ref::<NobodySees>().is_some(), "{e:#}");
        let said = format!("({}: not this picture)", peers[0]);
        assert!(e.to_string().ends_with(&said), "{e:#}");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_closed_question_with_images_that_no_allowed_pc_reads_says_so() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let (peers, asked, asker) = fakes(&[(Fake::Notes, false)], &path).await;
        let node = PeerId::random();
        let asker = at_level(asker, dir.path(), Level::MyPcs, node, &[peers[0]]);
        let e = (asker.coordinators_for(MODEL, true).await).expect_err("it cannot see");
        assert!(e.downcast_ref::<NobodySees>().is_some(), "{e:#}");
        let (answered, _) = asks(&asker, &with_picture(), Restart::Always).await;
        let e = answered.err().expect("it cannot see");
        assert!(e.downcast_ref::<NobodySees>().is_some(), "{e:#}");
        assert!(!is_left_to_this_machine(&e), "{e:#}");
        assert_eq!(count(&asked), [0]);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_broken_image_is_not_asked_twice() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let (_, asked, asker) =
            fakes(&[(Fake::BadImage, true), (Fake::BadImage, true)], &path).await;
        let (answered, _) = asks(&asker, &with_picture(), Restart::Always).await;
        let e = answered.err().expect("a broken image");
        assert!(e.downcast_ref::<BadQuestion>().is_some(), "{e:#}");
        assert_eq!(count(&asked).iter().sum::<usize>(), 1);
    }
}
