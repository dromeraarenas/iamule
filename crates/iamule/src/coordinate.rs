//! A node's coordinator (cliente ligero, 3.3): it answers the questions clients
//! send over `/iamule/chat/0.3.0` about the model the node serves part of. It
//! tokenizes, runs the model's ends and its draft, and calls the chain, itself
//! included, with the very loop a client runs ([`Prepared::answer`]), sending
//! the text back as it is written.
//!
//! - **What it loads**, per model, once it holds the model whole and has memory to
//!   spare ([`Coordinator::stay_ready`]) or the first time it is asked: what a client
//!   loads (the tokenizer, the ends, the small draft model or the MTP), from
//!   the node's store, downloading what is missing if the node may download. On
//!   the node's GPU when it has one with room and the model's layers may go
//!   there (a dense model with a small draft model), else on the CPU.
//! - **Its memory** counts as the node's cache ([`Loads::usage`]), in RAM or on
//!   the GPU: what no question uses goes first when the caches need room
//!   (`node::Sessions`), before the sessions' caches and long before any layer.
//! - **Turns**: [`TURNS`] questions answered at once, one PC at most its share
//!   of them (`admission::share`, as of a node's cache memory); the others wait
//!   their turn, and past [`QUESTIONS`] (or [`QUESTIONS_PER_PC`] of one PC)
//!   they are refused.
//! - **Its own node**: the chain's calls to it go straight to its work loop
//!   ([`Stages::of_node`]), not over the network. Each question runs in a task
//!   of its own, its generation on a blocking thread (it computes the ends and
//!   the draft), so neither the node's loops nor the runtime wait on one.

use std::cell::Cell;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::Result;
use candle_core::Device;
use clap::ValueEnum;
use iamule_model::LOOKUP_MAX;
use iamule_net::{ChatChunk, ChatErrorKind, ChatRequest, FinishReason, PeerId, Scope};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, mpsc, oneshot};
use tracing::{info, warn};

use crate::admission;
use crate::asker::Aliases;
use crate::auto::GpuSide;
use crate::chain::{COVERAGE_WAIT, NOTICE_EVERY, Uncovered};
use crate::client::{
    CannotSee, ContextExceeded, Downloads, MAX_PARALLEL, Message, ModelParts, Needed, Prepared,
    SmallDraft, cut_head_bytes, default_store, needed, unfit,
};
use crate::conversation::Origin;
use crate::engine::{Asked, Facts, serves_whole};
use crate::image_encoder::{BadImage, Preparing, encoder_memory};
use crate::llama::{self, LlamaModel};
use crate::load_progress::ReadSoFar;
use crate::manifest::Manifest;
use crate::memory::{self, Meter, fits};
use crate::models::{self, ModelId};
use crate::node::{Memory, Shared, current, lock};
use crate::outward::outward;
use crate::peers::PeerTable;
use crate::remote::{NoRoom, Restarts, Stages};
use crate::store::PieceStore;
use crate::ui_status::Counters;
use crate::whole::{WholeLocal, whole_on_gpu};

/// Questions a coordinator answers at once, as a client does.
const TURNS: usize = MAX_PARALLEL;
/// How long after a failed load of a model in llama.cpp the node tries again.
const WHOLE_RETRY: Duration = Duration::from_secs(300);
/// How often a node looks whether it can get ready to coordinate before it is asked.
const READY_EVERY: Duration = Duration::from_secs(3);
/// How long until it looks again at a model with no room, or not all here.
const READY_RETRY: Duration = Duration::from_secs(60);
/// Invitations looked at at once.
const JOINS: usize = 2;
/// Memory left free, besides what any load leaves, by one nobody asked for yet.
const READY_SPARE: u64 = 512 << 20;
/// How often who waits for a load hears how far it is.
const TOLD_EVERY: Duration = Duration::from_millis(500);
/// Questions waiting or being answered: one more is refused.
const QUESTIONS: usize = 16;
/// The same for one PC.
const QUESTIONS_PER_PC: usize = 4;
/// Bytes of text a token is at most taken to stand for: a question with more than
/// this per position of the context does not fit. Text, code and Chinese run at 2 to 6.
const MOST_BYTES_PER_TOKEN: usize = 16;
/// Above this many bytes of text, questions are tokenized one at a time.
const LARGE_TEXT: usize = 1 << 20;

/// Of the [`TURNS`], the most `pc` has at once: the share of a PC with no history,
/// as of a node's cache memory. Credits do not count here: a chat question comes
/// under the client's ephemeral identity, which has none.
fn turns_of(_pc: PeerId) -> usize {
    admission::share(1, TURNS as u64) as usize
}

/// Where a coordinator gets the parts of a model, and puts them.
pub(crate) struct Source {
    /// Whether it downloads what is missing (never [`Downloads::Ask`]: a node
    /// has no one to ask).
    pub(crate) downloads: Downloads,
    /// The store of each model the node may serve, open already: opening a store
    /// clears the pieces half fetched, which the node may be fetching. A model
    /// without one is read from its default store.
    pub(crate) stores: Vec<Arc<PieceStore>>,
    /// The node's GPU, if its layers may go there: the parts go there too when
    /// they fit, counted with its caches there.
    pub(crate) gpu: Option<GpuSide>,
    /// What `IAMULE_ENGINE` asks for: with `auto` or `llama`, a node that holds all of a
    /// model on its GPU answers its own turns with llama.dll.
    pub(crate) engine: Asked,
    /// A GGUF of the model's whole file, known already; else the model libraries are searched.
    pub(crate) gguf: Option<PathBuf>,
    /// What it loaded already: nothing, but in tests.
    pub(crate) loaded: Loads,
    /// The list of the owner's PCs: the only others whose closed questions are
    /// answered. Without one, none is.
    pub(crate) own_list: Option<PathBuf>,
}

impl Source {
    /// Every model from its default store, on the CPU, downloading as `downloads` says.
    pub(crate) fn new(downloads: Downloads) -> Self {
        Self {
            downloads,
            stores: Vec::new(),
            gpu: None,
            engine: Asked::Candle,
            gguf: None,
            loaded: Loads::default(),
            own_list: None,
        }
    }

    /// The store of `model`'s pieces, and what coordinating it needs: the node's
    /// store among `stores`, or its default one.
    fn needed(
        stores: &[Arc<PieceStore>],
        model: ModelId,
    ) -> Result<(Arc<PieceStore>, Vec<Needed>)> {
        let manifest = Manifest::builtin(model);
        let node = (stores.iter()).find(|store| std::ptr::eq(store.manifest(), manifest));
        let store = match node {
            Some(store) => store.clone(),
            None => Arc::new(default_store(model)?),
        };
        let needed = needed(model, &store)?;
        Ok((store, needed))
    }
}

/// The parts of one model, once loaded.
#[derive(Clone)]
struct Kept {
    parts: Arc<ModelParts>,
    /// Real memory they take, measured when they loaded.
    bytes: u64,
    /// In RAM or on the node's GPU.
    memory: Memory,
    /// Bytes in RAM besides, when `memory` is the GPU: the token table.
    ram: u64,
}

impl Kept {
    /// Whether a question is answering with them now: besides the coordinator,
    /// something holds them.
    fn in_use(&self) -> bool {
        Arc::strong_count(&self.parts) > 1
    }
}

/// One model a coordinator answers with, by the name nodes announce it.
struct Slot {
    name: String,
    /// Held while its parts load: they load once.
    loading: tokio::sync::Mutex<()>,
    /// How far that load is.
    read: Arc<ReadSoFar>,
    kept: Mutex<Option<Kept>>,
    /// The model whole in llama.cpp, with the GPU bytes it takes. The model is `None`
    /// only in tests that count bytes.
    whole: Mutex<(Option<Arc<WholeLocal>>, u64)>,
    /// When loading it failed or did not fit: not tried again for [`WHOLE_RETRY`], or after
    /// a model in llama.cpp was let go.
    whole_tried: Mutex<Option<Instant>>,
}

impl Slot {
    fn new(name: String, kept: Option<Kept>) -> Self {
        Self {
            name,
            loading: Default::default(),
            read: Arc::default(),
            kept: Mutex::new(kept),
            whole: Mutex::new((None, 0)),
            whole_tried: Mutex::new(None),
        }
    }

    /// Lets go of its llama.cpp model if no question uses it; the bytes it took.
    fn let_go_whole(&self) -> u64 {
        let mut whole = lock(&self.whole);
        if whole.0.as_ref().is_some_and(|w| Arc::strong_count(w) > 1) {
            return 0;
        }
        std::mem::take(&mut *whole).1
    }
}

/// What a coordinator takes of one memory, as the node's caches count it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Side {
    pub(crate) held: u64,
    /// Bytes of `held` no question is using now: they may go.
    pub(crate) droppable: u64,
}

/// What a coordinator's memory comes to, in RAM and on the GPU.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Usage {
    pub(crate) ram: Side,
    pub(crate) gpu: Side,
}

impl Usage {
    pub(crate) fn of(&self, memory: Memory) -> Side {
        match memory {
            Memory::Ram => self.ram,
            Memory::Gpu => self.gpu,
        }
    }

    fn of_mut(&mut self, memory: Memory) -> &mut Side {
        match memory {
            Memory::Ram => &mut self.ram,
            Memory::Gpu => &mut self.gpu,
        }
    }
}

/// Why a question is not answered: said to the client as a [`ChatChunk::Error`].
struct Refusal {
    kind: ChatErrorKind,
    message: String,
}

impl Refusal {
    fn new(kind: ChatErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
        }
    }

    /// An answer that failed with `e`. A conversation longer than the model's
    /// context is said as too long. One a node of the chain had no room for is
    /// `NoRoom` in the node's own words (`NO_ROOM_MEMORY`, `NO_ROOM_QUOTA`):
    /// the client tells it from a coordinator merely busy, tries another, and
    /// says it does not fit only if none could.
    fn failed(e: &anyhow::Error) -> Self {
        if let Some(room) = e.downcast_ref::<NoRoom>() {
            return Self::new(ChatErrorKind::NoRoom, room.to_string());
        }
        // Another coordinator may have what reads them; none would read a broken one.
        if let Some(cannot) = e.downcast_ref::<CannotSee>() {
            return Self::new(ChatErrorKind::CannotSee, cannot.to_string());
        }
        if let Some(preparing) = e.downcast_ref::<Preparing>() {
            return Self::new(ChatErrorKind::CannotSee, preparing.to_string());
        }
        if let Some(bad) = e.downcast_ref::<BadImage>() {
            return Self::new(ChatErrorKind::BadImage, bad.to_string());
        }
        // The same for every coordinator: the client does not ask another.
        if let Some(uncovered) = Uncovered::cause_of(e) {
            return Self::new(ChatErrorKind::NotCovered, uncovered.facts());
        }
        match unfit(e) {
            Some(said) => Self::new(ChatErrorKind::ContextTooLong, said),
            None => Self::internal(e),
        }
    }

    /// A failure of this PC's, said outside as [`outward`] says it.
    fn internal(e: impl std::fmt::Display) -> Self {
        Self::new(ChatErrorKind::Internal, outward(&anyhow::anyhow!("{e:#}")))
    }
}

/// Waits for `generating`, cancelling it if the client goes: its result, and whether
/// the client went.
async fn unless_gone<T>(
    reply: &mpsc::Sender<ChatChunk>,
    cancel: oneshot::Sender<()>,
    generating: tokio::task::JoinHandle<T>,
) -> (Result<T, tokio::task::JoinError>, bool) {
    let mut generating = generating;
    tokio::select! {
        biased;
        done = &mut generating => {
            // Held until here: dropped earlier it would read as a cancellation and
            // cut the turn before its conversation (the prefix seen) is kept.
            drop(cancel);
            (done, false)
        }
        _ = reply.closed() => {
            let _ = cancel.send(());
            (generating.await, true)
        }
    }
}

/// A question with no answer.
enum Unanswered {
    /// Refused: the client is told why.
    Refused(Refusal),
    /// The client went away: nothing more is said.
    Gone,
}

impl From<Refusal> for Unanswered {
    fn from(refusal: Refusal) -> Self {
        Self::Refused(refusal)
    }
}

/// A turn counts for others only if it was answered (not a refusal, a wait,
/// or a question whose client left) and this PC did not ask it.
fn note_turn(counters: &Counters, own: bool, answered: &Result<ChatChunk, Unanswered>) {
    if answered.is_ok() && !own {
        counters.turn_for_peer();
    }
}

pub(crate) struct Coordinator {
    stages: Stages,
    peers: Arc<Mutex<PeerTable>>,
    /// What the node serves now.
    shared: Shared,
    source: Source,
    drafts: SmallDraft,
    meter: Arc<dyn Meter>,
    turns: Turns,
    loads: Arc<Loads>,
    /// Turns answered for others, published in the node's JSON.
    counters: Arc<Counters>,
    /// The ids the nodes of its chains know conversations by.
    aliases: Aliases,
    /// The one large text being tokenized (see [`LARGE_TEXT`]).
    large_texts: Arc<Semaphore>,
    /// The PCs whose invitation is being looked at (see [`JOINS`]).
    joins: Arc<Semaphore>,
}

/// What a PC without a valid invitation hears.
fn invitation_over() -> ChatChunk {
    ChatChunk::Error {
        kind: ChatErrorKind::NotListed,
        message: "that invitation is over".into(),
    }
}

/// What a coordinator loaded, by model, and what the conversations it answers
/// now may take: its memory, which the node counts with its caches.
#[derive(Default)]
pub(crate) struct Loads {
    slots: Mutex<Vec<Arc<Slot>>>,
    /// Bytes the drafts' caches of the conversations being answered may take, in
    /// RAM and on the GPU: reserved for each turn.
    answering: [AtomicU64; 2],
}

impl Coordinator {
    /// The coordinator of the node that serves `shared`, its chains' calls going
    /// through `stages`, found among `peers`; it reads this PC's memory with `meter`.
    pub(crate) fn new(
        stages: Stages,
        peers: Arc<Mutex<PeerTable>>,
        shared: Shared,
        mut source: Source,
        meter: Arc<dyn Meter>,
        counters: Arc<Counters>,
    ) -> Self {
        let loads = Arc::new(std::mem::take(&mut source.loaded));
        source.own_list = source.own_list.take().or_else(|| lock(&peers).own_list());
        Self {
            stages,
            peers,
            shared,
            source,
            drafts: SmallDraft::default(),
            meter,
            turns: Turns::default(),
            loads,
            counters,
            aliases: Aliases::new(),
            large_texts: Arc::new(Semaphore::new(1)),
            joins: Arc::new(Semaphore::new(JOINS)),
        }
    }

    /// What it loaded: its memory.
    pub(crate) fn loads(&self) -> Arc<Loads> {
        self.loads.clone()
    }

    /// Answers `request` of `peer` through `reply`, in a task of its own;
    /// `own`: the client runs on this PC.
    pub(crate) fn ask(
        self: &Arc<Self>,
        peer: PeerId,
        own: bool,
        request: ChatRequest,
        reply: mpsc::Sender<ChatChunk>,
    ) {
        if request.model == crate::own_peers::JOIN_MODEL {
            let secret = (request.messages.into_iter().next()).map(|m| m.content);
            let secret = secret.filter(|secret| crate::own_peers::is_secret(secret));
            // Anyone may ask, as often as they like: few at once, and no other waits.
            let permit = self.joins.clone().try_acquire_owned();
            let coordinator = self.clone();
            tokio::spawn(async move {
                let last = match (secret, permit) {
                    (None, _) => invitation_over(),
                    (_, Err(_)) => ChatChunk::Error {
                        kind: ChatErrorKind::NoRoom,
                        message: "too many PCs are joining".into(),
                    },
                    (Some(secret), Ok(permit)) => {
                        // It reads and writes files.
                        let join = move || {
                            let _permit = permit;
                            coordinator.join(peer, own, &secret)
                        };
                        let Ok(last) = tokio::task::spawn_blocking(join).await else {
                            return;
                        };
                        last
                    }
                };
                let _ = reply.send(last).await;
            });
            return;
        }
        let coordinator = self.clone();
        let drain = lock(&self.peers).drain();
        tokio::spawn(async move {
            // Held until the question is over, however it ends.
            let Some(_question) = drain.question() else {
                // Busy to whoever asks: it tries another coordinator, or again.
                let _ = reply
                    .send(ChatChunk::Error {
                        kind: ChatErrorKind::NoRoom,
                        message: iamule_control::CHANGING_MODELS.into(),
                    })
                    .await;
                return;
            };
            let answered = coordinator.answer(peer, own, request, &reply).await;
            note_turn(&coordinator.counters, own, &answered);
            let last = match answered {
                Ok(done) => done,
                Err(Unanswered::Refused(Refusal { kind, message })) => {
                    info!(%peer, ?kind, "a question not answered: {message}");
                    ChatChunk::Error { kind, message }
                }
                Err(Unanswered::Gone) => return,
            };
            let _ = reply.send(last).await;
        });
    }

    /// Refuses a question this node has no business with: one that may not reach
    /// it, or a closed one of another PC its owner does not list.
    fn may_take(&self, peer: PeerId, own: bool, scope: &Scope) -> Result<(), Refusal> {
        let says = if !scope.allows(&self.stages.peer_id()) {
            "the question may not reach this PC"
        } else if scope.is_closed() && !own && !self.lists(&peer) {
            "this PC does not list yours as one of its own: add it there too"
        } else {
            return Ok(());
        };
        Err(Refusal::new(ChatErrorKind::NotListed, says))
    }

    /// Lists `peer` as one of the owner's PCs if it brings the invitation they gave it.
    fn join(&self, peer: PeerId, own: bool, secret: &str) -> ChatChunk {
        let list = self.source.own_list.as_deref();
        let me = self.stages.peer_id();
        let joined =
            !own && list.is_some_and(|list| crate::own_peers::accept(list, secret, peer, me));
        if joined {
            info!(%peer, "a PC joined this one's group with its invitation");
        } else {
            // Anyone may try: not a line of the log each time.
            tracing::debug!(%peer, "a PC without a valid invitation asked to join");
        }
        match joined {
            true => ChatChunk::Done {
                prompt_tokens: 0,
                completion_tokens: 0,
                cached_tokens: 0,
                finish: FinishReason::Stop,
            },
            false => invitation_over(),
        }
    }

    fn lists(&self, peer: &PeerId) -> bool {
        let list = self.source.own_list.as_deref();
        list.is_some_and(|list| crate::own_peers::ids_of_all_groups(list).contains(peer))
    }

    /// What is left of the closed `scope` of a question of this PC: a group may have
    /// been turned off, or a PC taken off it, while the question waited.
    fn still_allowed(&self, scope: &Scope) -> Scope {
        let Some(list) = self.source.own_list.as_deref() else {
            return scope.clone();
        };
        let on = crate::own_peers::ids_of_groups_on(list);
        let me = self.stages.peer_id();
        // Not the level of now: a wider one does not open a question asked closed.
        scope.narrowed(&crate::own_peers::scope_of(
            iamule_control::Level::MyPcs,
            &on,
            me,
        ))
    }

    /// Answers `request` of `peer`, sending the text through `reply` as it is
    /// written: the last chunk to send.
    async fn answer(
        self: &Arc<Self>,
        peer: PeerId,
        own: bool,
        mut request: ChatRequest,
        reply: &mpsc::Sender<ChatChunk>,
    ) -> Result<ChatChunk, Unanswered> {
        let name = request.model.as_str();
        let held = current(&self.shared);
        if &*held.model != name || !held.holds_any() {
            let says =
                format!("this node coordinates only the model it serves part of, not {name}");
            return Err(Refusal::new(ChatErrorKind::ModelNotServed, says).into());
        }
        drop(held);
        self.may_take(peer, own, &request.scope)?;
        let narrator = Arc::new(Narrator::new(reply.clone()));
        let place = self.turns.admit(peer, own)?;
        if place.must_wait() {
            narrator.say(WAITING_FOR_TURN);
        }
        let _turn = tokio::select! {
            turn = place.turn() => turn,
            _ = reply.closed() => return Err(Unanswered::Gone),
        };
        narrator.working();
        self.loads.let_go_but(name);
        if !self.loads.is_loaded(name) {
            narrator.say(&loading_note(name, None));
        }
        let mut parts = std::pin::pin!(self.parts(name));
        let kept = loop {
            tokio::select! {
                kept = &mut parts => break kept?,
                _ = reply.closed() => return Err(Unanswered::Gone),
                _ = tokio::time::sleep(TOLD_EVERY) => {
                    if let Some(percent) = self.loads.slot(name).read.percent() {
                        narrator.say(&loading_note(name, Some(percent)));
                    }
                }
            }
        };
        let whole = self.whole(name, &kept, &narrator).await;
        // Said if something loaded: how far that was no longer stands.
        narrator.say(WORKING);
        if own && request.scope.is_closed() {
            request.scope = self.still_allowed(&request.scope);
        }
        let messages: Vec<Message> = request.messages.into_iter().map(Message::from).collect();
        let max_tokens = request.max_tokens.map(|n| n as usize);
        let parts = kept.parts.clone();
        // A closed question that cannot be covered says so now: the PCs it may
        // reach are not waited for.
        if request.scope.is_closed() && !parts.covered_within(&request.scope) {
            let says = "the PCs the question may reach do not serve the whole model";
            return Err(Refusal::new(ChatErrorKind::NotCovered, says).into());
        }
        if own {
            parts.mark_own(peer);
        }
        // Whoever names the PCs of a question could name the one that checks a hop.
        let audit = own || !request.scope.is_closed();
        // Kept to by the turn itself (`Prepared::answer`): its chain, its stages and
        // what they ask of others.
        let scope = request.scope;
        let session = (request.conversation).map(|id| self.aliases.of(&peer, id, &scope));
        // Refused by its size before paying for the tokenizer, which takes many times
        // the text's size in memory.
        let bytes: usize = messages
            .iter()
            .map(|m| m.content.len() + m.reasoning_content.as_ref().map_or(0, String::len))
            .sum();
        let context = parts.context();
        if bytes > context.saturating_mul(MOST_BYTES_PER_TOKEN) {
            let long = ContextExceeded {
                limit: context,
                prompt: bytes / MOST_BYTES_PER_TOKEN,
                requested: max_tokens.unwrap_or(1),
            };
            return Err(Refusal::failed(&long.into()).into());
        }
        let large = if bytes > LARGE_TEXT {
            let permit = tokio::select! {
                permit = self.large_texts.clone().acquire_owned() => permit.expect("open"),
                _ = reply.closed() => return Err(Unanswered::Gone),
            };
            Some(permit)
        } else {
            None
        };
        let images = messages.iter().flat_map(|m| &m.images);
        let (count, bytes) = images.fold((0, 0), |(n, b), image| (n + 1, b + image.len()));
        if count > 0 {
            room_to_read(parts.id, parts.image_bytes(), &*self.meter)?;
            // Never what they show: how many and how large.
            info!(%peer, images = count, bytes, "a question with images");
        }
        // Tokenizing a long conversation takes a while: off the runtime's threads.
        let (ready, asked) = (parts.clone(), reply.clone());
        let telling = narrator.clone();
        let prepared = tokio::task::spawn_blocking(move || {
            // Held while it tokenizes, also if the client leaves meanwhile.
            let _large = large;
            let (unread, at) = (ready.unread(&messages), Cell::new(0));
            let next = |image: &[u8]| {
                if ready.must_read(image) {
                    at.set(at.get() + 1);
                    telling.say(&reading_images(at.get(), unread));
                }
                // Not the next picture for an asker that went away.
                !asked.is_closed()
            };
            let prompt = ready.prompt_while(&messages, &next)?;
            // The asker is the PC that sent the question, not this node picking
            // the chain; the session, its conversation's id as the nodes know it.
            ready.ready(
                &messages,
                Some(prompt),
                max_tokens,
                false,
                None,
                Origin {
                    asker: peer,
                    session,
                    scope,
                },
            )
        })
        .await
        .map_err(Refusal::internal)?;
        if reply.is_closed() {
            return Err(Unanswered::Gone);
        }
        let prepared = prepared.map_err(|e| Refusal::failed(&e))?;
        narrator.working();
        // The room for its draft's cache is kept once the turn knows it drafts with the
        // small model: a turn that does not would leave the nodes' caches, often on the same
        // GPU, short by what a long prompt's draft cache takes.
        let (loads, memory) = (self.loads.clone(), kept.memory);
        let prepared = prepared.keeping_draft_room(Box::new(move |bytes| {
            Box::new(loads.answering(memory, bytes)) as Box<dyn Send>
        }));
        // The conversation it goes on is held first, or making room for it below would forget it
        // and the question would read it all again.
        let prepared = prepared.holding_its_chat();
        let prepared = match audit {
            true => prepared,
            false => prepared.unaudited(),
        };
        // Conversations kept for later turns hold llama.cpp sessions on the GPU too: with no room
        // for this one they go, others' first; this PC's only for a question of this PC.
        if let Some(whole) = &whole {
            let seat = prepared.seat_bytes();
            let fits = || whole.has_room(seat, prepared.positions(), LOOKUP_MAX);
            if !fits() {
                parts.forget_strangers();
                if own && !fits() {
                    parts.forget_pooled();
                }
            }
        }
        // Its llama.cpp session's cache is on the GPU, whatever the parts' memory is.
        let _seat = (whole.as_ref()).map(|whole| {
            self.loads.answering(
                Memory::Gpu,
                whole.turn_bytes(prepared.positions(), LOOKUP_MAX),
            )
        });
        drop(kept);
        self.generate(prepared, &parts, whole, request.stop, reply, &narrator)
            .await
    }

    /// Generates the answer of `prepared` with `parts` on a blocking thread, cut
    /// at the first of `stops`, sending its text through `reply` as it is
    /// written. The generation stops once the client goes, or at a stop text;
    /// then its conversation is not kept, so the next turn never goes on from
    /// text the client did not see, and the tokens are those of what was said.
    async fn generate(
        &self,
        prepared: Prepared,
        parts: &ModelParts,
        whole: Option<Arc<WholeLocal>>,
        stops: Vec<String>,
        reply: &mpsc::Sender<ChatChunk>,
        narrator: &Arc<Narrator>,
    ) -> Result<ChatChunk, Unanswered> {
        let prompt_tokens = prepared.prompt_tokens() as u32;
        let (written, mut text) = mpsc::unbounded_channel::<String>();
        // Dropped once the text ends or the client goes: the generation stops there.
        let (cancel, cancelled) = oneshot::channel::<()>();
        let stages = self.stages.clone().with_whole(whole);
        let telling = narrator.clone();
        let prepared =
            prepared.telling_restarts(Restarts::new(move |note| telling.restarted(note)));
        let runtime = tokio::runtime::Handle::current();
        let waiting_for = narrator.clone();
        let generating = tokio::task::spawn_blocking(move || {
            let mut stop = StopAt::new(&stops);
            // Closed at a stop text, which ends the text.
            let mut written = Some(written);
            let mut on_text = |piece: &str| {
                let (out, stopped) = stop.push(piece);
                if let Some(written) = &written {
                    let _ = written.send(out);
                }
                if stopped {
                    written = None;
                }
                !stopped
            };
            let mut taken = None;
            let mut on_wait = |text: &str| waiting_for.say(text);
            let answer = prepared.answer(
                &stages,
                COVERAGE_WAIT,
                &mut on_text,
                &mut taken,
                // The nodes cover the model: what is left is their work.
                |_, _| waiting_for.working(),
                &mut on_wait,
            );
            let done = runtime.block_on(async {
                tokio::select! {
                    done = answer => Some(done),
                    _ = cancelled => None,
                }
            });
            if let Some(written) = written {
                let _ = written.send(stop.rest());
                return done;
            }
            None
        });
        let mut said = String::new();
        let gone = loop {
            let piece = tokio::select! {
                piece = text.recv() => piece,
                _ = reply.closed() => break true,
            };
            let Some(piece) = piece else { break false };
            if piece.is_empty() {
                continue;
            }
            narrator.spoke();
            said.push_str(&piece);
            if reply.send(ChatChunk::Text(piece)).await.is_err() {
                break true;
            }
        };
        // Its turn and its memory are the question's until the generation stops:
        // a client that went away, also after a stop text, cancels the generation
        // instead of waiting for it to finish a turn nobody will read.
        let (done, left) = unless_gone(reply, cancel, generating).await;
        if gone || left {
            info!("the client went away: its turn is cancelled");
            return Err(Unanswered::Gone);
        }
        narrator.stop();
        let done = done.map_err(Refusal::internal)?;
        // Cut at a stop text: the tokens of what was said.
        let Some(done) = done else {
            return Ok(ChatChunk::Done {
                prompt_tokens,
                completion_tokens: parts.count_tokens(&said) as u32,
                cached_tokens: 0,
                finish: FinishReason::Stop,
            });
        };
        let done = done.map_err(|e| Refusal::failed(&e))?;
        if done.whole {
            self.counters.turn_whole();
        }
        Ok(ChatChunk::Done {
            prompt_tokens: done.prompt_tokens as u32,
            completion_tokens: done.stats.tokens as u32,
            cached_tokens: done.reused as u32,
            finish: if done.finished {
                FinishReason::Stop
            } else {
                FinishReason::Length
            },
        })
    }

    /// The model announced as `name` whole in llama.cpp, for the turns this node answers
    /// alone: loaded the first time the node holds all of it on its GPU and a second copy
    /// of the weights fits there. `None` means candle answers.
    async fn whole(&self, name: &str, kept: &Kept, narrator: &Narrator) -> Option<Arc<WholeLocal>> {
        if !matches!(self.source.engine, Asked::Auto | Asked::Llama) {
            return None;
        }
        let slot = self.loads.slot(name);
        let loaded = || lock(&slot.whole).0.clone();
        if let Some(whole) = loaded() {
            return Some(whole);
        }
        if lock(&slot.whole_tried).is_some_and(|at| at.elapsed() < WHOLE_RETRY) {
            return None;
        }
        let model = kept.parts.id;
        let config = kept.parts.whole_config()?;
        let held = current(&self.shared);
        // With the trunk in ggml, llama.dll's whole model would be a second engine's copy.
        if held.trunk.iter().any(|stage| stage.cache_is_whole()) {
            return None;
        }
        let facts = Facts {
            whole_local: model.files().len() == 1
                && held.model.as_ref() == name
                && whole_on_gpu(
                    held.trunk_layers(),
                    &held.gpu_parts(),
                    held.disk.len(),
                    config.trunk_len(),
                ),
            dense: true,
            cuda: !held.trunk.is_empty() && held.trunk.iter().all(|s| s.device().is_cuda()),
            dll: llama::available(),
        };
        if !serves_whole(self.source.engine, facts) {
            return None;
        }
        let _loading = slot.loading.lock().await;
        if let Some(whole) = loaded() {
            return Some(whole);
        }
        let gpu_meter = (self.source.gpu.as_ref())
            .map(|gpu| gpu.meter.clone())
            .or_else(|| {
                let gpu = memory::Gpu::new(held.trunk[0].device()).ok()??;
                Some(Arc::new(gpu) as Arc<dyn Meter>)
            });
        // A second copy of the weights takes a while: said, as the rest of the load.
        narrator.say(&loading_note(name, None));
        let outcome = match gpu_meter {
            Some(meter) => self
                .load_whole(model, meter.clone())
                .await
                .map(|(llama, bytes)| {
                    let whole = WholeLocal::new(llama, self.shared.clone(), config, meter);
                    (Arc::new(whole), bytes)
                }),
            None => Err("the GPU's memory cannot be read".to_string()),
        };
        match outcome {
            Ok((whole, bytes)) => {
                info!(
                    model = name,
                    mb = bytes >> 20,
                    "answering whole turns with llama.cpp"
                );
                *lock(&slot.whole) = (Some(whole.clone()), bytes);
                Some(whole)
            }
            Err(why) => {
                warn!(
                    model = name,
                    "no whole model in llama.cpp ({why}); answering with candle"
                );
                *lock(&slot.whole_tried) = Some(Instant::now());
                None
            }
        }
    }

    /// Loads the GGUF of `model` in llama.cpp if the GPU has room for a second copy of its
    /// weights: the model and the bytes it took.
    async fn load_whole(
        &self,
        model: ModelId,
        meter: Arc<dyn Meter>,
    ) -> Result<(Arc<LlamaModel>, u64), String> {
        let known = self.source.gguf.clone();
        let (path, size) = tokio::task::spawn_blocking(move || {
            let path = known.or_else(|| crate::local_gguf::find(&model.files()[0], None))?;
            let size = std::fs::metadata(&path).ok()?.len();
            Some((path, size))
        })
        .await
        .map_err(|e| e.to_string())?
        .ok_or("the model's file is not in a model library")?;
        if !fits(&*meter, size) {
            let free = meter.free_ram().unwrap_or(0);
            return Err(format!(
                "no room on the GPU for a second copy of the weights: {} free, {} needed",
                models::human(free),
                models::human(size + memory::VALVE_FREE)
            ));
        }
        let before = meter.own_ram().ok();
        let llama = tokio::task::spawn_blocking(move || LlamaModel::load(&path))
            .await
            .map_err(|e| e.to_string())?
            .map_err(|e| format!("{e:#}"))?;
        let after = meter.own_ram().ok();
        let measured = after.zip(before).map_or(0, |(a, b)| a.saturating_sub(b));
        Ok((llama, measured.clamp(size / 2, 2 * size)))
    }

    /// Gets ready, now and at each change of model, before anyone asks. Never returns.
    pub(crate) async fn stay_ready(self: Arc<Self>) {
        let mut looked = None;
        loop {
            tokio::time::sleep(READY_EVERY).await;
            self.get_ready(&mut looked).await;
        }
    }

    /// Loads what coordinating takes of the model this node holds whole, so that the
    /// first question does not wait for it: with everything here and memory to spare.
    /// Once per model (`looked`, the last one, and when to look again if it is not
    /// done): what memory called back is not loaded again until someone asks.
    async fn get_ready(self: &Arc<Self>, looked: &mut Option<(Arc<str>, Option<Instant>)>) {
        let held = current(&self.shared);
        let name = held.model.clone();
        let whole = held.disk.is_empty()
            && (held.trunk.first())
                .is_some_and(|stage| held.trunk_layers() == Some(0..stage.config().trunk_len()));
        drop(held);
        let over = (looked.as_ref()).is_some_and(|(model, again)| {
            *model == name && again.is_none_or(|again| Instant::now() < again)
        });
        if !whole || over {
            return;
        }
        if lock(&self.peers).startup() != Some(&iamule_control::Startup::Ready) {
            return;
        }
        if self.loads.is_loaded(&name) {
            *looked = Some((name, None));
            return;
        }
        // It looks for every file on the disks: not every few seconds.
        *looked = Some((name.clone(), Some(Instant::now() + READY_RETRY)));
        // What the model before took is room for this one.
        self.loads.let_go_but(&name);
        let Some(need) = self.ready_bytes(&name).await else {
            return;
        };
        let meter = (self.source.gpu.as_ref())
            .filter(|gpu| !gpu.device.is_cpu())
            .map_or(&self.meter, |gpu| &gpu.meter);
        if !fits(&**meter, need + READY_SPARE) {
            return;
        }
        *looked = Some((name.clone(), None));
        if let Err(Refusal { message, .. }) = self.parts(&name).await {
            warn!(model = %name, "not ready to coordinate before being asked: {message}");
        }
    }

    /// The bytes coordinating the model announced as `name` takes; `None` if some are
    /// not on this PC or its store is not one the node has open.
    async fn ready_bytes(&self, name: &str) -> Option<u64> {
        let model = model_named(name)?;
        let manifest = Manifest::builtin(model);
        let store = (self.source.stores.iter())
            .find(|store| std::ptr::eq(store.manifest(), manifest))?
            .clone();
        let needed = tokio::task::spawn_blocking(move || needed(model, &store));
        let needed = needed.await.ok()?.ok()?;
        let here = needed.iter().all(|n| n.here);
        let files: u64 = needed.iter().map(|n| n.bytes).sum();
        here.then_some(files + cut_head_bytes(model).ok()?)
    }

    /// The parts of the model announced as `name`, loaded the first time. The
    /// load goes on if the asker leaves, and whoever asks next waits for it.
    async fn parts(self: &Arc<Self>, name: &str) -> Result<Kept, Refusal> {
        let slot = self.loads.slot(name);
        if let Some(kept) = lock(&slot.kept).clone() {
            return Ok(kept);
        }
        let coordinator = self.clone();
        let loading = tokio::spawn(async move {
            let _loading = slot.loading.lock().await;
            if let Some(kept) = lock(&slot.kept).clone() {
                return Ok(kept);
            }
            let kept = coordinator.load(&slot.name, slot.read.clone()).await?;
            info!(
                model = slot.name,
                mb = kept.bytes >> 20,
                memory = ?kept.memory,
                "loaded what coordinating the model takes"
            );
            *lock(&slot.kept) = Some(kept.clone());
            Ok(kept)
        });
        loading.await.map_err(Refusal::internal)?
    }

    /// Loads the parts of the model announced as `name` from its store, if this
    /// PC has the memory for them and the files are here or may be downloaded:
    /// on the GPU if it may go there and has room, else on the CPU. How far it is goes
    /// to `read`.
    async fn load(&self, name: &str, read: Arc<ReadSoFar>) -> Result<Kept, Refusal> {
        // How far an earlier load got says nothing of this one.
        read.start(0);
        let not_served = |says: String| Refusal::new(ChatErrorKind::ModelNotServed, says);
        let model =
            model_named(name).ok_or_else(|| not_served(format!("{name} is no model of IAMule")))?;
        let stores = self.source.stores.clone();
        let (store, needed) = tokio::task::spawn_blocking(move || Source::needed(&stores, model))
            .await
            .map_err(Refusal::internal)?
            .map_err(Refusal::internal)?;
        let lacking: u64 = (needed.iter()).filter(|n| !n.here).map(|n| n.bytes).sum();
        if self.source.downloads == Downloads::No && lacking > 0 {
            return Err(not_served(format!(
                "this node lacks what coordinating {model} takes ({} to download) and may not \
                 download it",
                models::human(lacking)
            )));
        }
        // At least what their files take, plus the head cut for the draft: the
        // PC (or the GPU) kept off its valve. The head is made after loading,
        // so it is not one of `needed` and must not skew `Kept.bytes` either.
        let files: u64 = needed.iter().map(|n| n.bytes).sum();
        let head = cut_head_bytes(model).map_err(Refusal::internal)?;
        let need = files + head;
        // The token table stays in RAM when the rest goes to a GPU.
        let table = match &self.source.gpu {
            Some(gpu) if !gpu.device.is_cpu() => {
                let store = store.clone();
                let layout =
                    tokio::task::spawn_blocking(move || store.manifest().layout(&store.headers()?));
                let layout = layout.await.map_err(Refusal::internal)?;
                layout.map_or(0, |layout| layout.table_off_gpu_bytes())
            }
            _ => 0,
        };
        // On the GPU if they fit there: the ends and what drafts (the small model, or
        // GLM's MTP).
        let gpu =
            (self.source.gpu.as_ref()).filter(|gpu| fits(&*gpu.meter, need.saturating_sub(table)));
        if gpu.is_none() && !fits(&*self.meter, need) {
            let free = self.meter.free_ram().unwrap_or(0);
            return Err(no_room_memory(model, free, need));
        }
        let (meter, device, memory, ram) = match gpu {
            Some(gpu) => (&gpu.meter, gpu.device.clone(), Memory::Gpu, table),
            None => (&self.meter, Device::Cpu, Memory::Ram, 0),
        };
        let before = meter.own_ram().ok();
        let (peers, downloads) = (self.peers.clone(), self.source.downloads);
        let drafts = &self.drafts;
        let parts = ModelParts::load(model, store, peers, downloads, drafts, device, read);
        let parts = (parts.await).map_err(|e| {
            Refusal::internal(e.context(format!("loading what coordinating {model} takes")))
        })?;
        // Measured, but within what the files make likely: other memory moving
        // meanwhile (a tramo loaded, a cache trimmed) would show in it.
        let after = meter.own_ram().ok();
        let measured = after.zip(before).map_or(0, |(a, b)| a.saturating_sub(b));
        Ok(Kept {
            parts: Arc::new(parts),
            bytes: measured.clamp(files.saturating_sub(ram), 2 * files),
            memory,
            ram,
        })
    }
}

/// What who waits hears while what coordinating `name` takes loads.
fn loading_note(name: &str, percent: Option<u64>) -> String {
    match percent {
        Some(percent) => format!("loading what coordinating {name} ({percent}%) takes"),
        None => format!("loading what coordinating {name} takes"),
    }
}

/// The room reserved for the draft of a conversation being answered, given
/// back when dropped.
struct Answering {
    loads: Arc<Loads>,
    memory: Memory,
    bytes: u64,
}

impl Drop for Answering {
    fn drop(&mut self) {
        self.loads.answering[self.memory as usize].fetch_sub(self.bytes, Ordering::Relaxed);
    }
}

impl Loads {
    /// The parts of models already loaded, each with the bytes it takes in RAM (tests).
    #[cfg(test)]
    pub(crate) fn given(given: &[(Arc<ModelParts>, u64)]) -> Self {
        let slot = |(parts, bytes): &(Arc<ModelParts>, u64)| {
            let kept = Kept {
                parts: parts.clone(),
                bytes: *bytes,
                memory: Memory::Ram,
                ram: 0,
            };
            Arc::new(Slot::new(parts.finder.model.clone(), Some(kept)))
        };
        Self {
            slots: Mutex::new(given.iter().map(slot).collect()),
            ..Self::default()
        }
    }

    /// A slot for `name` that holds a whole model in llama.cpp of `bytes` (tests).
    #[cfg(test)]
    pub(crate) fn with_whole_bytes(name: &str, bytes: u64) -> Self {
        let loads = Self::default();
        *lock(&loads.slot(name).whole) = (None, bytes);
        loads
    }

    /// Whether the parts of the model announced as `name` are loaded.
    fn is_loaded(&self, name: &str) -> bool {
        lock(&self.slot(name).kept).is_some()
    }

    /// The slot of the model announced as `name`, made the first time.
    fn slot(&self, name: &str) -> Arc<Slot> {
        let mut slots = lock(&self.slots);
        if let Some(slot) = slots.iter().find(|s| s.name == name) {
            return slot.clone();
        }
        let slot = Arc::new(Slot::new(name.to_owned(), None));
        slots.push(slot.clone());
        slot
    }

    /// Reserves `bytes` of `memory` for the draft of a conversation answered
    /// now, until the guard is dropped.
    fn answering(self: &Arc<Self>, memory: Memory, bytes: u64) -> Answering {
        self.answering[memory as usize].fetch_add(bytes, Ordering::Relaxed);
        Answering {
            loads: self.clone(),
            memory,
            bytes,
        }
    }

    /// Lets go of the parts of the models other than `name` no question uses:
    /// the node serves `name` now.
    fn let_go_but(&self, name: &str) {
        for slot in lock(&self.slots).iter().filter(|s| s.name != name) {
            // Conversations kept for later turns hold the model too: they go first.
            if let Some(kept) = lock(&slot.kept).as_ref() {
                kept.parts.forget_pooled();
            }
            // The node serves another model now: this one may load again when it comes back.
            if slot.let_go_whole() > 0 {
                *lock(&slot.whole_tried) = None;
            }
            let mut kept = lock(&slot.kept);
            if kept.as_ref().is_some_and(|k| !k.in_use()) {
                info!(
                    model = slot.name,
                    "let go of what coordinating the model took"
                );
                *kept = None;
            }
        }
    }

    /// What its memory comes to now: what it loaded, the conversations kept for
    /// later turns, and the room reserved for those being answered.
    pub(crate) fn usage(&self) -> Usage {
        let mut usage = Usage::default();
        for memory in [Memory::Ram, Memory::Gpu] {
            usage.of_mut(memory).held = self.answering[memory as usize].load(Ordering::Relaxed);
        }
        for slot in lock(&self.slots).iter() {
            // The model in llama.cpp is always on the GPU, whatever the parts' memory is.
            {
                let (whole, bytes) = &*lock(&slot.whole);
                let idle = whole.as_ref().is_none_or(|w| Arc::strong_count(w) == 1);
                let gpu = usage.of_mut(Memory::Gpu);
                gpu.held += bytes;
                gpu.droppable += if idle { *bytes } else { 0 };
            }
            // Not cloned: a clone would count as a question using them.
            let kept = lock(&slot.kept);
            let Some(kept) = kept.as_ref() else {
                continue;
            };
            let pooled = kept.parts.pooled_bytes();
            let pictures = kept.parts.image_bytes();
            let in_use = kept.in_use();
            let side = usage.of_mut(kept.memory);
            side.held += kept.bytes + pooled;
            side.droppable += pooled + if in_use { 0 } else { kept.bytes };
            // What reads pictures is in RAM, wherever the rest of the parts is, and
            // so is the token table of parts on the GPU.
            let apart = pictures + kept.ram;
            usage.ram.held += apart;
            usage.ram.droppable += if in_use { 0 } else { apart };
        }
        usage
    }

    /// Lets go of what no question uses in `memory` until `excess` bytes are
    /// freed: the conversations kept for later turns first, then the parts of
    /// models no question answers with. Answers the bytes freed.
    pub(crate) fn release(&self, memory: Memory, excess: u64) -> u64 {
        let slots = lock(&self.slots).clone();
        let mut freed = 0;
        for slot in &slots {
            if freed >= excess {
                return freed;
            }
            // The conversations' llama.cpp sessions are on the GPU even when the parts are not.
            let whole = memory == Memory::Gpu && lock(&slot.whole).0.is_some();
            if let Some(kept) = lock(&slot.kept)
                .as_ref()
                .filter(|k| k.memory == memory || whole)
            {
                freed += kept.parts.forget_pooled();
            }
        }
        if memory == Memory::Gpu {
            for slot in &slots {
                if freed >= excess {
                    return freed;
                }
                let bytes = slot.let_go_whole();
                if bytes > 0 {
                    // Not loaded again at the next question: that would only shed it again.
                    *lock(&slot.whole_tried) = Some(Instant::now());
                    warn!(
                        model = slot.name,
                        "short of memory: let go of the whole model in llama.cpp"
                    );
                }
                freed += bytes;
            }
        }
        for slot in &slots {
            if freed >= excess {
                break;
            }
            let mut kept = lock(&slot.kept);
            let apart = |k: &Kept| match memory {
                Memory::Ram => k.parts.image_bytes() + k.ram,
                Memory::Gpu => 0,
            };
            let goes = |k: &&Kept| (k.memory == memory || apart(k) > 0) && !k.in_use();
            if let Some(k) = kept.as_ref().filter(goes) {
                freed += apart(k) + if k.memory == memory { k.bytes } else { 0 };
                warn!(
                    model = slot.name,
                    ?memory,
                    "short of memory: let go of what coordinating the model took"
                );
                *kept = None;
            }
        }
        freed
    }

    /// Lets go of what no question uses in `memory` as far as needed for it and
    /// caches taking `taken` there to fit in `limit`. Answers what it holds there then.
    pub(crate) fn make_room(&self, memory: Memory, taken: u64, limit: u64) -> u64 {
        let held = self.usage().of(memory).held;
        let over = (taken + held).saturating_sub(limit);
        if over == 0 {
            return held;
        }
        let freed = self.release(memory, over);
        if freed > 0 {
            info!(
                freed_mb = freed >> 20,
                ?memory,
                "the caches need the room: what coordinating took went first"
            );
        }
        self.usage().of(memory).held
    }
}

/// The refusal of a PC with no memory for coordinating `model`, which takes
/// `files` or more, in the words that make a client go on to the next candidate.
fn no_room_memory(model: ModelId, free: u64, files: u64) -> Refusal {
    Refusal::new(
        ChatErrorKind::NoRoomCoordinator,
        format!(
            "this PC has {} free, and coordinating {model} takes {} or more",
            models::human(free),
            models::human(files)
        ),
    )
}

/// Refuses if the picture encoder of `model` is not loaded yet (`loaded` is what
/// reading pictures takes now) and this PC has no room for it.
fn room_to_read(model: ModelId, loaded: u64, meter: &dyn Meter) -> Result<(), Refusal> {
    match model.mmproj() {
        Some(mmproj) if loaded == 0 && !fits(meter, encoder_memory(mmproj.size)) => {
            let free = meter.free_ram().unwrap_or(0);
            Err(no_room_memory(model, free, encoder_memory(mmproj.size)))
        }
        _ => Ok(()),
    }
}

/// What a question says as it reads picture `at` of `of`. One picture alone is said as
/// before, which the apps of earlier versions translate.
fn reading_images(at: usize, of: usize) -> String {
    match of {
        1 => iamule_control::READING_IMAGES.to_owned(),
        _ => format!("{} ({at} of {of})", iamule_control::READING_IMAGES),
    }
}

/// What a question says while it waits for a turn.
const WAITING_FOR_TURN: &str = "waiting for a turn";
/// What it says while it waits for nothing in particular: the nodes compute (a
/// chain that breaks and is built again is not told apart).
const WORKING: &str = "the nodes are working on it";

/// Tells the client why its answer takes long: the reason as it changes, and
/// again [`NOTICE_EVERY`] after the last note or text so the client keeps
/// waiting, also half way through an answer (a slow call, or the conversation
/// read again). Stops when the generation ends ([`Narrator::stop`]) and when
/// dropped: no note follows the last chunk.
struct Narrator {
    state: Arc<Mutex<Notes>>,
    repeating: tokio::task::JoinHandle<()>,
}

/// What a [`Narrator`] says, and to whom. Sending happens under its lock, the
/// same one that stops it, which orders every note before what follows.
struct Notes {
    reply: mpsc::Sender<ChatChunk>,
    reason: String,
    /// The generation ended: nothing more goes out.
    stopped: bool,
    /// When the last note or text went out.
    last: tokio::time::Instant,
}

impl Notes {
    /// Sends the reason now. Notes are best-effort: one that finds the channel
    /// full is dropped.
    fn send(&mut self) {
        self.last = tokio::time::Instant::now();
        let _ = self.reply.try_send(ChatChunk::Waiting(self.reason.clone()));
    }
}

impl Narrator {
    /// Says nothing yet: the reason is [`WORKING`] until [`Narrator::say`].
    fn new(reply: mpsc::Sender<ChatChunk>) -> Self {
        let state = Arc::new(Mutex::new(Notes {
            reply,
            reason: WORKING.to_owned(),
            stopped: false,
            last: tokio::time::Instant::now(),
        }));
        let repeating = tokio::spawn({
            let state = state.clone();
            async move {
                loop {
                    let due = lock(&state).last + NOTICE_EVERY;
                    tokio::time::sleep_until(due).await;
                    let mut notes = lock(&state);
                    if notes.stopped || notes.reply.is_closed() {
                        return;
                    }
                    // Something went out meanwhile: wait a period from it.
                    if notes.last + NOTICE_EVERY <= tokio::time::Instant::now() {
                        notes.send();
                    }
                }
            }
        });
        Self { state, repeating }
    }

    /// The reason is now `text`: said at once if it changed, which restarts the
    /// period of the repeats.
    fn say(&self, text: &str) {
        let mut notes = lock(&self.state);
        if notes.stopped || notes.reason == text {
            return;
        }
        notes.reason = text.to_owned();
        notes.send();
    }

    /// Back to the default reason, said only if the wait goes on.
    fn working(&self) {
        lock(&self.state).reason = WORKING.to_owned();
    }

    /// The answer reads the conversation, a long stretch of it or all of it
    /// again: said at once, whether or not its text had started, and repeated
    /// until text comes again.
    fn restarted(&self, note: String) {
        let mut notes = lock(&self.state);
        if !notes.stopped {
            notes.reason = note;
            notes.send();
        }
    }

    /// Text goes out: it is the word the client waits for.
    fn spoke(&self) {
        let mut notes = lock(&self.state);
        notes.reason = WORKING.to_owned();
        notes.last = tokio::time::Instant::now();
    }

    /// The answer ended: no more notes.
    fn stop(&self) {
        lock(&self.state).stopped = true;
        self.repeating.abort();
    }
}

impl Drop for Narrator {
    fn drop(&mut self) {
        self.stop();
    }
}

/// The model of IAMule nodes announce as `name`.
pub(crate) fn model_named(name: &str) -> Option<ModelId> {
    (ModelId::value_variants().iter())
        .find(|m| Manifest::builtin(**m).model == name)
        .copied()
}

/// The questions a coordinator has, by PC, and its turns.
struct Turns {
    pcs: Mutex<HashMap<PeerId, Pc>>,
    turns: Arc<Semaphore>,
    /// Turns the PCs other than this one have among them: one is always left.
    strangers: Arc<Semaphore>,
}

impl Default for Turns {
    fn default() -> Self {
        Self {
            pcs: Default::default(),
            turns: Arc::new(Semaphore::new(TURNS)),
            strangers: Arc::new(Semaphore::new(TURNS - 1)),
        }
    }
}

/// One PC's questions.
struct Pc {
    questions: usize,
    turns: Arc<Semaphore>,
}

/// A question let in: it waits for its turn ([`Place::turn`]), and gives its
/// place back when dropped.
struct Place<'a> {
    of: &'a Turns,
    pc: PeerId,
    /// The PC is this one.
    own: bool,
    turns: Arc<Semaphore>,
}

impl Turns {
    /// Lets in a question of `pc`, or says why not: too many questions. The
    /// last places are for this PC's (`own`).
    fn admit(&self, pc: PeerId, own: bool) -> Result<Place<'_>, Refusal> {
        let mut pcs = lock(&self.pcs);
        let questions: usize = pcs.values().map(|p| p.questions).sum();
        let most = if own {
            QUESTIONS
        } else {
            QUESTIONS - QUESTIONS_PER_PC
        };
        if questions >= most {
            let says = format!("this node has {questions} questions already");
            return Err(Refusal::new(ChatErrorKind::NoRoom, says));
        }
        let mine = pcs.get(&pc).map_or(0, |p| p.questions);
        if mine >= QUESTIONS_PER_PC {
            let says = format!("this node has {mine} questions of your PC already");
            return Err(Refusal::new(ChatErrorKind::NoRoom, says));
        }
        let entry = pcs.entry(pc).or_insert_with(|| Pc {
            questions: 0,
            turns: Arc::new(Semaphore::new(turns_of(pc))),
        });
        entry.questions += 1;
        Ok(Place {
            of: self,
            pc,
            own,
            turns: entry.turns.clone(),
        })
    }
}

impl Place<'_> {
    /// Whether it must wait for its turn: none of its PC's, or none of the
    /// coordinator's, is free now.
    fn must_wait(&self) -> bool {
        self.turns.available_permits() == 0
            || !self.own && self.of.strangers.available_permits() == 0
            || self.of.turns.available_permits() == 0
    }

    /// Waits for its turn: one of its PC's, one of the strangers' unless the PC
    /// is this one, then one of the coordinator's.
    async fn turn(&self) -> [Option<OwnedSemaphorePermit>; 3] {
        // Never closed.
        let take = async |of: &Arc<Semaphore>| of.clone().acquire_owned().await.expect("open");
        let mine = take(&self.turns).await;
        let stranger = if self.own {
            None
        } else {
            Some(take(&self.of.strangers).await)
        };
        [Some(mine), stranger, Some(take(&self.of.turns).await)]
    }
}

impl Drop for Place<'_> {
    fn drop(&mut self) {
        let mut pcs = lock(&self.of.pcs);
        if let Some(pc) = pcs.get_mut(&self.pc) {
            pc.questions -= 1;
            if pc.questions == 0 {
                pcs.remove(&self.pc);
            }
        }
    }
}

/// Cuts an answer at the first of its stop texts, holding back what may be the
/// start of one until the text after it says.
struct StopAt<'a> {
    stops: Vec<&'a str>,
    held: String,
    /// It reached a stop text: nothing more goes out.
    stopped: bool,
}

impl<'a> StopAt<'a> {
    fn new(stops: &'a [String]) -> Self {
        Self {
            stops: (stops.iter())
                .filter(|s| !s.is_empty())
                .map(String::as_str)
                .collect(),
            held: String::new(),
            stopped: false,
        }
    }

    /// `text` is written next: what may go out now, and whether the answer
    /// reached a stop text (then what goes out is the text before it).
    fn push(&mut self, text: &str) -> (String, bool) {
        if self.stops.is_empty() {
            return (text.to_owned(), false);
        }
        if self.stopped {
            return (String::new(), true);
        }
        self.held.push_str(text);
        let first = (self.stops.iter())
            .filter_map(|stop| self.held.find(stop))
            .min();
        if let Some(at) = first {
            self.held.truncate(at);
            self.stopped = true;
            return (std::mem::take(&mut self.held), true);
        }
        let start = (self.stops.iter())
            .map(|stop| self.held.len() - overlap(&self.held, stop))
            .min()
            .unwrap_or(self.held.len());
        let rest = self.held.split_off(start);
        (std::mem::replace(&mut self.held, rest), false)
    }

    /// What it held back at the end of the answer.
    fn rest(&mut self) -> String {
        std::mem::take(&mut self.held)
    }
}

/// The longest end of `text` that begins `stop`, shorter than `stop`.
fn overlap(text: &str, stop: &str) -> usize {
    (1..stop.len())
        .rev()
        .find(|&n| stop.is_char_boundary(n) && text.ends_with(&stop[..n]))
        .unwrap_or(0)
}

#[cfg(test)]
pub(crate) mod tests {
    use std::ops::Range;
    use std::path::Path;
    use std::sync::atomic::{AtomicU64, AtomicUsize};
    use std::time::Duration;

    use anyhow::anyhow;
    use iamule_model::testing::TINY_LAYERS;
    use iamule_model::{NoExperts, is_media};
    use iamule_net::{
        ChatMessage, ChatReply, Holdings, IMAGE_MARK, Multiaddr, NodeHandle, Protocol, Scope,
    };
    use tokenizers::Tokenizer;
    use tokio::time::timeout;

    use super::*;
    use crate::bench::{listening_addr, loopback, wait_connected};
    use crate::client::{ChatClient, seeing_tokenizer, tiny_tokenizer};
    use crate::image_encoder::tests::Weighing;
    use crate::image_encoder::{FakeEncoder, ImageReader, encoder_memory};
    use crate::ladder::{Ladder, Rung, Waits};
    use crate::node::tests::{Dial, TINY, hidden, request_for, tiny_file, tramo};
    use crate::node::{Held, Job, Measure, run_node_with_jobs};

    // ---- What it says, and when ----

    /// The answer of a coordinator that failed reaches another PC.
    #[test]
    fn a_coordinator_that_fails_says_no_path() {
        let e = anyhow!("opening C:/MARKER/pieces: access denied");
        for refused in [Refusal::failed(&e), Refusal::internal(&e)] {
            assert_eq!(refused.kind, ChatErrorKind::Internal);
            assert!(!refused.message.contains("MARKER"), "{}", refused.message);
        }
    }

    #[test]
    fn a_picture_encoder_needs_room_before_it_loads() {
        let model = ModelId::Qwen35_0_8b;
        let needs = encoder_memory(model.mmproj().unwrap().size);
        // More than the file: what computing a picture takes too.
        assert!(needs > model.mmproj().unwrap().size + (256 << 20));
        let meter = Free(needs + memory::VALVE_FREE);
        assert!(room_to_read(model, 0, &meter).is_ok());
        let meter = Free(needs);
        let refused = room_to_read(model, 0, &meter).err().unwrap();
        assert_eq!(refused.kind, ChatErrorKind::NoRoomCoordinator);
        // Loaded already, or a model with no encoder: nothing to make room for.
        assert!(room_to_read(model, needs, &meter).is_ok());
        assert!(room_to_read(ModelId::Qwen3_4b, 0, &meter).is_ok());
    }

    /// A meter with these bytes free.
    struct Free(u64);

    impl Meter for Free {
        fn free_ram(&self) -> anyhow::Result<u64> {
            Ok(self.0)
        }
        fn own_ram(&self) -> anyhow::Result<u64> {
            Ok(0)
        }
        fn free_disk(&self, _: &Path) -> anyhow::Result<u64> {
            Ok(self.0)
        }
        fn total_ram(&self) -> anyhow::Result<u64> {
            Ok(self.0)
        }
    }

    #[test]
    fn a_turn_counts_only_when_answered_and_asked_by_a_peer() {
        let counters = Counters::default();
        let done = Ok(ChatChunk::Done {
            prompt_tokens: 1,
            completion_tokens: 1,
            cached_tokens: 0,
            finish: FinishReason::Stop,
        });
        note_turn(&counters, false, &done);
        assert_eq!(counters.turns_for_peers(), 1);
        note_turn(
            &counters,
            false,
            &Err(Unanswered::Refused(Refusal::new(
                ChatErrorKind::NoRoom,
                "ocupado",
            ))),
        );
        note_turn(&counters, false, &Err(Unanswered::Gone));
        assert_eq!(counters.turns_for_peers(), 1);
        // Nor is one asked from this machine.
        note_turn(&counters, true, &done);
        assert_eq!(counters.turns_for_peers(), 1);
    }

    #[test]
    fn an_answer_stops_at_its_first_stop_text() {
        let stops = ["END".to_string(), "\n\n".to_string()];
        let mut stop = StopAt::new(&stops);
        assert_eq!(stop.push("Hello"), ("Hello".into(), false));
        // What may begin a stop text waits for what follows.
        assert_eq!(stop.push(" wor\n"), (" wor".into(), false));
        assert_eq!(stop.push("ld E"), ("\nld ".into(), false));
        assert_eq!(stop.push("NDING"), ("".into(), true));
        assert_eq!(stop.push("more"), ("".into(), true));
        assert_eq!(stop.rest(), "");
        // Without stop texts everything goes at once; what is held goes at the end.
        let mut none = StopAt::new(&[]);
        assert_eq!(none.push("a\n"), ("a\n".into(), false));
        let mut stop = StopAt::new(&stops);
        assert_eq!(stop.push("\u{f1}E"), ("\u{f1}".into(), false));
        assert_eq!(stop.rest(), "E");
    }

    /// A chain with no room for the conversation is said in its node's words,
    /// as no room; a conversation longer than the model's context, as too long.
    #[test]
    fn a_chain_with_no_room_is_no_room_and_a_long_conversation_too_long() {
        use crate::client::ContextExceeded;
        use iamule_net::NO_ROOM_MEMORY;
        let said = format!("{NO_ROOM_MEMORY}: the turn needs 9 GB of cache");
        let room = anyhow::Error::from(NoRoom::Memory(said.clone())).context("after: a node");
        let refused = Refusal::failed(&room);
        assert_eq!(
            (refused.kind, refused.message),
            (ChatErrorKind::NoRoom, said)
        );
        let long = ContextExceeded {
            limit: 10,
            prompt: 9,
            requested: 5,
        };
        let refused = Refusal::failed(&long.into());
        assert_eq!(refused.kind, ChatErrorKind::ContextTooLong);
        let broke = Refusal::failed(&anyhow::anyhow!("the connection closed"));
        assert_eq!(broke.kind, ChatErrorKind::Internal);
    }

    #[test]
    fn the_longest_end_that_begins_a_stop_text_waits() {
        assert_eq!(overlap("abc", "cd"), 1);
        assert_eq!(overlap("abcd", "cde"), 2);
        assert_eq!(overlap("abc", "xyz"), 0);
        // Never inside a character.
        assert_eq!(overlap("a\u{e9}", "\u{e9}x"), 2);
        assert_eq!(overlap("a", "\u{e9}"), 0);
    }

    /// A client that leaves after a stop text ends the generation too.
    #[tokio::test]
    async fn a_client_that_leaves_after_the_text_cancels_the_generation() {
        let (reply, client) = mpsc::channel::<ChatChunk>(1);
        let (cancel, cancelled) = oneshot::channel::<()>();
        // As generate() does after a stop text: it goes on until it is cancelled.
        let generating = tokio::spawn(async move { cancelled.await.is_ok() });
        drop(client);
        let ended = unless_gone(&reply, cancel, generating);
        let (done, gone) = timeout(Duration::from_secs(5), ended).await.unwrap();
        assert!(done.unwrap() && gone);
    }

    /// Tokenizing is the costly part of a huge question: it is refused by its size first.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_question_far_longer_than_the_context_is_refused_by_its_size() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let node = coordinating(&path, 0..TINY_LAYERS).await;
        let context = iamule_model::ModelConfig::read(&path)
            .unwrap()
            .max_positions();
        // One word, so by tokens it would fit.
        let long = [says("user", &"a".repeat(context * 16 + 1))];
        let (text, last) = ask(&node, question(TINY, &long, &[])).await;
        let too_long = matches!(
            last,
            ChatChunk::Error {
                kind: ChatErrorKind::ContextTooLong,
                ..
            }
        );
        assert!(too_long && text.is_empty(), "{last:?}");
    }

    #[tokio::test]
    async fn questions_wait_their_turn_and_one_pc_gets_half_the_turns() {
        let turns = Turns::default();
        let (a, b) = (PeerId::random(), PeerId::random());
        let admit = |pc| turns.admit(pc, false).ok().expect("let in");
        let places: Vec<_> = (0..QUESTIONS_PER_PC).map(|_| admit(a)).collect();
        // One more of the same PC is refused; another PC's is let in.
        let refused = turns.admit(a, false).err().expect("too many of one PC");
        assert_eq!(refused.kind, ChatErrorKind::NoRoom);
        let other = admit(b);
        // The first questions of A take its share of the turns: the next waits, B's does not.
        let mut held = Vec::new();
        for place in &places[..turns_of(a)] {
            held.push(place.turn().await);
        }
        let waits = timeout(Duration::from_millis(100), places[turns_of(a)].turn()).await;
        assert!(waits.is_err(), "A has its share of the turns");
        let _b = timeout(Duration::from_secs(5), other.turn()).await.unwrap();
        // A question done gives its place back.
        drop(held);
        drop(places);
        assert!(turns.admit(a, false).is_ok());
        drop(other);
        assert!(lock(&turns.pcs).is_empty());
    }

    #[tokio::test]
    async fn no_more_questions_than_the_node_takes() {
        let turns = Turns::default();
        let admit = |own| turns.admit(PeerId::random(), own);
        let _strangers: Vec<_> = (0..QUESTIONS - QUESTIONS_PER_PC)
            .map(|_| admit(false).ok().expect("let in"))
            .collect();
        let refused = admit(false).err().expect("no place for a stranger");
        assert_eq!(refused.kind, ChatErrorKind::NoRoom);
        let _mine: Vec<_> = (0..QUESTIONS_PER_PC)
            .map(|_| admit(true).ok().expect("let in"))
            .collect();
        let refused = admit(true).err().expect("the node is full");
        assert_eq!(refused.kind, ChatErrorKind::NoRoom);
    }

    #[tokio::test]
    async fn strangers_leave_places_and_a_turn_for_this_pc() {
        let turns = Turns::default();
        let mut places = Vec::new();
        for _ in 0..QUESTIONS {
            let stranger = PeerId::random();
            for _ in 0..QUESTIONS_PER_PC {
                places.extend(turns.admit(stranger, false).ok());
            }
        }
        let mine = turns.admit(PeerId::random(), true);
        assert!(mine.is_ok(), "a place for this PC");
        drop((mine, places));

        let strangers: Vec<_> = (0..TURNS)
            .map(|_| turns.admit(PeerId::random(), false).ok().expect("let in"))
            .collect();
        let mut held = Vec::new();
        for place in &strangers {
            match timeout(Duration::from_millis(100), place.turn()).await {
                Ok(turn) => held.push(turn),
                Err(_) => break,
            }
        }
        let mine = turns.admit(PeerId::random(), true).ok().expect("let in");
        assert!(!mine.must_wait(), "a turn for this PC");
        let _turn = timeout(Duration::from_secs(1), mine.turn()).await.unwrap();
    }

    // ---- What it says while the client waits ----

    /// The note a reply holds next, if any.
    fn note(reply: &mut mpsc::Receiver<ChatChunk>) -> Option<String> {
        match reply.try_recv() {
            Ok(ChatChunk::Waiting(note)) => Some(note),
            Ok(other) => panic!("a note, not {other:?}"),
            Err(_) => None,
        }
    }

    /// A reason goes out as it changes, again every `NOTICE_EVERY` while nothing
    /// else goes out, also once the text started (the conversation read again
    /// half way), and never once the answer ended.
    #[tokio::test(start_paused = true)]
    async fn the_narrator_repeats_its_reason_until_the_text_starts() {
        let (reply, mut heard) = mpsc::channel(16);
        let narrator = Narrator::new(reply);
        // The default reason is not said until it has gone unchanged for a while.
        assert_eq!(note(&mut heard), None);
        narrator.say("waiting for a turn");
        assert_eq!(note(&mut heard).as_deref(), Some("waiting for a turn"));
        narrator.say("waiting for a turn");
        assert_eq!(note(&mut heard), None, "the same reason is not said twice");
        tokio::time::sleep(NOTICE_EVERY + Duration::from_secs(1)).await;
        assert_eq!(note(&mut heard).as_deref(), Some("waiting for a turn"));
        narrator.working();
        assert_eq!(note(&mut heard), None);
        tokio::time::sleep(NOTICE_EVERY).await;
        assert_eq!(note(&mut heard).as_deref(), Some(WORKING));
        narrator.spoke();
        assert_eq!(note(&mut heard), None);
        narrator.restarted("reading it again".to_owned());
        assert_eq!(note(&mut heard).as_deref(), Some("reading it again"));
        for _ in 0..5 {
            tokio::time::sleep(NOTICE_EVERY + Duration::from_secs(1)).await;
            assert_eq!(note(&mut heard).as_deref(), Some("reading it again"));
        }
        narrator.stop();
        narrator.say("too late");
        tokio::time::sleep(NOTICE_EVERY * 2).await;
        assert_eq!(note(&mut heard), None);
    }

    /// A note said restarts the period of the repeats: never two close together.
    /// And a reason that went stale is not repeated once the default is back.
    #[tokio::test(start_paused = true)]
    async fn a_note_restarts_the_period_and_the_default_replaces_a_stale_reason() {
        let (reply, mut heard) = mpsc::channel(16);
        let narrator = Narrator::new(reply);
        let secs = Duration::from_secs;
        narrator.say("waiting for nodes to cover the model: layers 1");
        assert!(note(&mut heard).is_some());
        tokio::time::sleep(secs(10)).await;
        narrator.say("waiting for nodes to cover the model: layers 1, 2");
        assert!(note(&mut heard).is_some());
        // The first period would end now: nothing, it started again at 10 s.
        tokio::time::sleep(secs(6)).await;
        assert_eq!(note(&mut heard), None);
        // Coverage found: the next note is the default, not the stale reason.
        narrator.working();
        tokio::time::sleep(NOTICE_EVERY).await;
        assert_eq!(note(&mut heard).as_deref(), Some(WORKING));
        assert_eq!(note(&mut heard), None);
        // Dropped: nothing follows.
        drop(narrator);
        tokio::time::sleep(NOTICE_EVERY * 2).await;
        assert_eq!(note(&mut heard), None);
    }

    /// A question to a coordinator whose chain has a gap hears why it waits.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_coordinator_says_it_waits_for_coverage() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        // Half of the model, and nobody has the rest.
        let node = coordinating(&path, 0..1).await;
        let me = pc(&node).await;
        let mut reply = me
            .chat(node.peer, question(TINY, &two(), &[]))
            .await
            .unwrap();
        let heard = timeout(Duration::from_secs(60), async {
            loop {
                match reply.next().await.unwrap().unwrap() {
                    ChatChunk::Waiting(note) if note.starts_with("waiting for nodes") => {
                        return note;
                    }
                    ChatChunk::Waiting(_) => {}
                    other => panic!("a note, not {other:?}"),
                }
            }
        })
        .await
        .expect("it says why it waits");
        assert!(
            heard.starts_with("waiting for nodes to cover the model"),
            "{heard}"
        );
    }

    /// A PC with no memory for coordinating a model refuses in the words that
    /// make a client go on to the next candidate, and no chain's refusal.
    #[test]
    fn a_coordinator_without_room_says_no_room_coordinator() {
        let refused = no_room_memory(ModelId::Qwen3_4b, 1 << 30, 6 << 30);
        assert_eq!(refused.kind, ChatErrorKind::NoRoomCoordinator);
        assert!(crate::remote::NoRoom::of(&refused.message).is_none());
        assert!(refused.message.contains(&ModelId::Qwen3_4b.to_string()));
    }

    /// The head cut for GLM's draft counts towards the room to coordinate: a PC
    /// with just the files' room cannot take it.
    #[test]
    fn a_coordinator_counts_the_head_cut_to_the_draft_vocabulary() {
        let model = ModelId::Glm47Flash;
        let files = 1_746_258_274_u64;
        let head = crate::client::builtin_cut_head_bytes(model);
        assert_eq!(head, 113_246_208);
        let need = files + head;
        let dial = Dial::default();
        dial.free.store(
            need + memory::VALVE_FREE - 1,
            std::sync::atomic::Ordering::Relaxed,
        );
        assert!(!fits(&dial, need));
        dial.free.store(
            need + memory::VALVE_FREE,
            std::sync::atomic::Ordering::Relaxed,
        );
        assert!(fits(&dial, need));
        dial.broken
            .store(true, std::sync::atomic::Ordering::Relaxed);
        assert!(fits(&dial, need), "no reading is not a refusal");
    }

    /// Nodes that do not cover the model are said so, whatever wraps the error.
    #[test]
    fn an_uncovered_model_is_told_apart() {
        let e =
            crate::client::no_chain(&crate::chain::Missing::default(), 1).context("after: waiting");
        let refused = Refusal::failed(&e);
        assert_eq!(refused.kind, ChatErrorKind::NotCovered);
        // What a remote client reads: the facts, not what to do on this PC.
        assert!(
            !refused.message.contains("the node on this PC"),
            "{}",
            refused.message
        );
        assert!(
            refused.message.contains("do not serve the whole model"),
            "{}",
            refused.message
        );
    }

    #[test]
    fn a_load_says_how_far_it_is_when_it_knows() {
        assert_eq!(
            loading_note(TINY, None),
            format!("loading what coordinating {TINY} takes")
        );
        assert_eq!(
            loading_note(TINY, Some(43)),
            format!("loading what coordinating {TINY} (43%) takes")
        );
    }

    // ---- Its memory ----

    fn tiny_parts(path: &Path, name: &str) -> Arc<ModelParts> {
        let peers = Arc::new(Mutex::new(PeerTable::new()));
        let parts = ModelParts::tiny(ModelId::Qwen3_4b, path, name, &tiny_tokenizer(), peers);
        Arc::new(parts.unwrap())
    }

    /// Of the RAM: what it holds, and what of it may go.
    fn ram(held: u64, droppable: u64) -> Usage {
        Usage {
            ram: Side { held, droppable },
            ..Usage::default()
        }
    }

    #[test]
    fn a_loaded_picture_encoder_counts_in_ram_and_goes_with_its_parts() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let peers = Arc::new(Mutex::new(PeerTable::new()));
        let parts = ModelParts::tiny(ModelId::Qwen3_4b, &path, TINY, &tiny_tokenizer(), peers);
        let fake = FakeEncoder {
            width: 256,
            calls: Default::default(),
        };
        let reader = ImageReader::new(Box::new(Weighing(fake, 700)), 256);
        let parts = Arc::new(parts.unwrap().seeing(reader));
        let loads = Arc::new(Loads::given(&[(parts, 1000)]));
        assert_eq!(loads.usage(), ram(1700, 1700));
        assert_eq!(loads.release(Memory::Ram, 1), 1700);
        assert_eq!(loads.usage(), ram(0, 0));
    }

    #[test]
    fn what_no_question_uses_goes_when_the_memory_is_needed() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let (idle, busy) = (
            tiny_parts(&path, "idle.gguf"),
            tiny_parts(&path, "busy.gguf"),
        );
        let loads = Arc::new(Loads::given(&[(idle.clone(), 1000), (busy.clone(), 500)]));
        drop(idle);
        // A question answers with `busy`, its draft reserving 30 bytes: they stay.
        let answering = loads.answering(Memory::Ram, 30);
        assert_eq!(loads.usage(), ram(1530, 1000));
        assert_eq!(
            loads.release(Memory::Ram, 0),
            0,
            "nothing needed, nothing goes"
        );
        assert_eq!(loads.release(Memory::Ram, 1), 1000);
        assert_eq!(loads.usage(), ram(530, 0));
        assert_eq!(
            loads.release(Memory::Ram, u64::MAX),
            0,
            "what a question uses stays"
        );
        assert_eq!(
            loads.release(Memory::Gpu, u64::MAX),
            0,
            "nothing is on the GPU"
        );
        drop((busy, answering));
        assert_eq!(loads.usage(), ram(500, 500));
        assert_eq!(loads.release(Memory::Ram, u64::MAX), 500);
        assert_eq!(loads.usage(), Usage::default());
    }

    #[test]
    fn the_whole_model_counts_on_the_gpu_and_goes_first_under_pressure() {
        let loads = Loads::with_whole_bytes("m", 700);
        let gpu = |held, droppable| Usage {
            gpu: Side { held, droppable },
            ..Usage::default()
        };
        assert_eq!(loads.usage(), gpu(700, 700));
        assert_eq!(loads.release(Memory::Gpu, 1), 700);
        assert_eq!(loads.usage(), Usage::default());
        // The RAM's pressure never touches it.
        let loads = Loads::with_whole_bytes("m", 700);
        assert_eq!(loads.release(Memory::Ram, u64::MAX), 0);
        assert_eq!(loads.usage(), gpu(700, 700));
    }

    /// A node asked for candle, or with its layers off a GPU, loads nothing in llama.cpp.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_node_asked_for_candle_loads_no_whole_model() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let peers = Arc::new(Mutex::new(PeerTable::of_node(PeerId::random())));
        let (id, at) = (ModelId::Qwen3_4b, peers.clone());
        let parts = ModelParts::tiny_on(id, &path, TINY, &tiny_tokenizer(), at, &Device::Cpu, None);
        let kept = Kept {
            parts: Arc::new(parts.unwrap()),
            bytes: 0,
            memory: Memory::Ram,
            ram: 0,
        };
        let spec = iamule_model::StageSpec {
            layers: 0..TINY_LAYERS as usize,
            embed: false,
            head: false,
            experts: 0..0,
        };
        let mut file = iamule_model::GgufFile::open(&path).unwrap();
        let stage = iamule_model::Stage::load(&mut file, spec, &Device::Cpu).unwrap();
        let held = Held::trunk(stage).of(TINY);
        let shared: Shared = Arc::new(std::sync::RwLock::new(Arc::new(held)));
        let (node, _events) = iamule_net::spawn(loopback(vec![])).unwrap();
        let narrator = Narrator::new(mpsc::channel(1).0);
        for engine in [Asked::Candle, Asked::Auto, Asked::Llama] {
            let source = Source {
                engine,
                ..Source::new(Downloads::No)
            };
            let coordinator = Coordinator::new(
                Stages::from(node.clone()),
                peers.clone(),
                shared.clone(),
                source,
                Dial::roomy(),
                Arc::new(Counters::default()),
            );
            let whole = coordinator.whole(TINY, &kept, &narrator).await;
            assert!(whole.is_none(), "{engine:?}");
            assert_eq!(coordinator.loads().usage().of(Memory::Gpu), Side::default());
        }
    }

    // ---- A node coordinates ----

    /// A node that serves `layers` of the tiny model and coordinates it.
    pub(crate) struct Coordinating {
        pub(crate) peer: PeerId,
        pub(crate) addr: Multiaddr,
        task: tokio::task::JoinHandle<()>,
        _node: NodeHandle,
        /// What its coordinator loaded.
        parts: Arc<ModelParts>,
        /// The node's work loop: a test swaps what the node holds through it.
        #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
        jobs: mpsc::UnboundedSender<Job>,
        #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
        peers: Arc<Mutex<PeerTable>>,
    }

    impl Coordinating {
        /// How many conversations the node holds caches for.
        pub(crate) async fn conversations(&self) -> usize {
            let (reply, status) = oneshot::channel();
            self.jobs.send(Job::Caches(reply)).unwrap();
            status.await.unwrap().conversations
        }
    }

    impl Drop for Coordinating {
        fn drop(&mut self) {
            self.task.abort();
        }
    }

    pub(crate) async fn coordinating(path: &Path, layers: Range<u32>) -> Coordinating {
        coordinating_on(path, layers, &Device::Cpu, None).await
    }

    /// [`coordinating`], its layers, ends and draft (the model of `draft` whole,
    /// if given) on `device`.
    async fn coordinating_on(
        path: &Path,
        layers: Range<u32>,
        device: &Device,
        draft: Option<&Path>,
    ) -> Coordinating {
        let tokenizer = tiny_tokenizer();
        coordinating_with(path, layers, &tokenizer, (device, device), draft).await
    }

    /// [`coordinating_on`] with `tokenizer`, its layers on `on.0` and its ends and
    /// draft on `on.1`.
    async fn coordinating_with(
        path: &Path,
        layers: Range<u32>,
        tokenizer: &Tokenizer,
        on: (&Device, &Device),
        draft: Option<&Path>,
    ) -> Coordinating {
        let candle = Source::new(Downloads::No);
        coordinating_source(path, layers, tokenizer, on, draft, candle).await
    }

    /// [`coordinating_with`], the node's coordinator getting its parts from `source`.
    async fn coordinating_source(
        path: &Path,
        layers: Range<u32>,
        tokenizer: &Tokenizer,
        on: (&Device, &Device),
        draft: Option<&Path>,
        source: Source,
    ) -> Coordinating {
        let parts = |peers| {
            let id = ModelId::Qwen3_4b;
            ModelParts::tiny_on(id, path, TINY, tokenizer, peers, on.1, draft).unwrap()
        };
        coordinating_node(path, layers, on.0, source, parts, Vec::new(), false).await
    }

    /// A node that serves `layers` of the model at `path` on `device`, its
    /// coordinator answering with what `parts` makes, connected to `bootstrap`,
    /// saying it reads images if `vision`.
    async fn coordinating_node(
        path: &Path,
        layers: Range<u32>,
        device: &Device,
        source: Source,
        parts: impl FnOnce(Arc<Mutex<PeerTable>>) -> ModelParts,
        bootstrap: Vec<Multiaddr>,
        vision: bool,
    ) -> Coordinating {
        let experts = iamule_model::ModelConfig::read(path).unwrap().expert_count as u32;
        let holdings = Holdings {
            model: TINY.into(),
            tramos: vec![tramo(layers.clone(), true, 0..experts)],
            vision,
            ..Default::default()
        };
        let mut config = loopback(bootstrap);
        config.holdings = Some(holdings.clone());
        let (node, mut events) = iamule_net::spawn(config).unwrap();
        let addr = listening_addr(&mut events).await.unwrap();
        let peers = Arc::new(Mutex::new(PeerTable::of_node(node.peer_id())));
        lock(&peers).set_own(Some(holdings));
        let parts = parts(peers.clone());
        let spec = iamule_model::StageSpec {
            layers: layers.start as usize..layers.end as usize,
            embed: false,
            head: false,
            experts: 0..experts,
        };
        let mut file = iamule_model::GgufFile::open(path).unwrap();
        let held =
            Held::trunk(iamule_model::Stage::load(&mut file, spec, device).unwrap()).of(TINY);
        let parts = Arc::new(parts);
        let source = Source {
            loaded: Loads::given(&[(parts.clone(), 0)]),
            ..source
        };
        let (jobs, queue) = mpsc::unbounded_channel();
        let task = tokio::spawn(run_node_with_jobs(
            held,
            node.clone(),
            events,
            Arc::new(AtomicU64::new(0)),
            peers.clone(),
            Measure::Fixed(Dial::roomy()),
            source,
            (jobs.clone(), queue),
        ));
        Coordinating {
            peer: node.peer_id(),
            addr: addr.with(Protocol::P2p(node.peer_id())),
            task,
            _node: node,
            parts,
            jobs,
            peers,
        }
    }

    fn says(role: &str, content: &str) -> Message {
        Message {
            role: role.into(),
            content: content.into(),
            reasoning_content: None,
            images: Vec::new(),
        }
    }

    pub(crate) fn question(model: &str, messages: &[Message], stop: &[&str]) -> ChatRequest {
        let messages = messages.iter().map(ChatMessage::from).collect();
        ChatRequest {
            model: model.into(),
            messages,
            max_tokens: Some(12),
            stop: stop.iter().map(|s| s.to_string()).collect(),
            conversation: None,
            scope: Scope::Everyone,
            to: None,
        }
    }

    /// `question` of one conversation, with the id it keeps on every turn.
    fn question_of(model: &str, messages: &[Message], stop: &[&str], id: u64) -> ChatRequest {
        let mut request = question(model, messages, stop);
        request.conversation = Some(id);
        request
    }

    /// A PC of its own, connected to `to`.
    async fn pc(to: &Coordinating) -> NodeHandle {
        let (node, mut events) = iamule_net::spawn(loopback(vec![to.addr.clone()])).unwrap();
        wait_connected(&mut events, &[to.peer]).await.unwrap();
        tokio::spawn(async move { while events.recv().await.is_some() {} });
        node
    }

    /// The text of `reply`, and its last chunk.
    async fn read(mut reply: ChatReply) -> (String, ChatChunk) {
        let mut text = String::new();
        while let Some(chunk) = reply.next().await {
            match chunk.unwrap() {
                ChatChunk::Text(piece) => text.push_str(&piece),
                ChatChunk::Waiting(_) => {}
                last => return (text, last),
            }
        }
        panic!("the answer ends with a last chunk")
    }

    /// What `to` answers to `request`, asked from `pc`: the same PC keeps its
    /// caches from one turn of a conversation to the next.
    pub(crate) async fn ask_from(
        pc: &NodeHandle,
        to: &Coordinating,
        request: ChatRequest,
    ) -> (String, ChatChunk) {
        let mut attempts = 0;
        let reply = loop {
            match pc.chat(to.peer, request.clone()).await {
                Ok(reply) => break reply,
                Err(_e) if attempts < 3 => {
                    attempts += 1;
                    tokio::time::sleep(Duration::from_millis(50 * attempts)).await;
                }
                Err(e) => panic!("cannot chat: {e:?}"),
            }
        };
        read(reply).await
    }

    /// What `to` answers to `request`, asked from a PC of its own.
    pub(crate) async fn ask(to: &Coordinating, request: ChatRequest) -> (String, ChatChunk) {
        let pc = pc(to).await;
        ask_from(&pc, to, request).await
    }

    /// The client of today of the tiny model, its chain the node of `to` alone.
    async fn client_of(to: &Coordinating, path: &Path) -> ChatClient {
        client_of_on(to, path, &Device::Cpu, None).await
    }

    /// [`client_of`], its ends and draft (the model of `draft` whole, if given) on `device`.
    async fn client_of_on(
        to: &Coordinating,
        path: &Path,
        device: &Device,
        draft: Option<&Path>,
    ) -> ChatClient {
        client_of_with(to, path, &tiny_tokenizer(), device, draft).await
    }

    /// [`client_of_on`] with `tokenizer`.
    async fn client_of_with(
        to: &Coordinating,
        path: &Path,
        tokenizer: &Tokenizer,
        device: &Device,
        draft: Option<&Path>,
    ) -> ChatClient {
        let ladder = Ladder {
            rungs: vec![Rung {
                id: ModelId::Qwen3_4b,
                name: TINY.into(),
                need: 1 << 40,
                cache_reserve: 0,
                coordinator: 0,
            }],
        };
        let waits = Waits {
            listen: Duration::from_secs(3600),
            ..Default::default()
        };
        let models = [(ModelId::Qwen3_4b, path, TINY)];
        let config = loopback(vec![to.addr.clone()]);
        let client =
            ChatClient::of_tiny_models_on(config, ladder, waits, &models, tokenizer, device, draft);
        let client = client.await.unwrap();
        let hears = async {
            let serves =
                |(p, e): (&PeerId, &crate::peers::PeerEntry)| *p == to.peer && e.holds_something();
            while !lock(client.peers()).peers().any(serves) {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        };
        timeout(Duration::from_secs(30), hears)
            .await
            .expect("the client hears what the node serves");
        client
    }

    /// What `client` answers to `messages` as clients do today, and the tokens of
    /// the answer.
    async fn client_says(client: &ChatClient, messages: &[Message]) -> (String, usize) {
        let messages = messages.to_vec();
        let asked = Arc::new(move |_| messages.clone());
        let prepared = client.prepare(asked, Some(12), Some(ModelId::Qwen3_4b));
        let prepared = prepared.await.unwrap();
        let done = client.complete(prepared, |_| {}, None).await.unwrap();
        (done.text, done.stats.tokens)
    }

    /// A question long enough that the next turn goes on its conversation.
    pub(crate) fn one() -> Vec<Message> {
        let words: Vec<String> = (0..40).map(|i| format!("t{}", 1 + i * 7 % 30)).collect();
        vec![says("user", &words.join(" "))]
    }

    fn two() -> Vec<Message> {
        vec![says("user", "t5 t2 t8 t6")]
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_stop_text_at_the_very_start_ends_the_answer_before_any_visible_token() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let node = coordinating(&path, 0..TINY_LAYERS).await;
        let client = client_of(&node, &path).await;
        let (want, _) = client_says(&client, &one()).await;
        let first = want.split_whitespace().next().unwrap().to_string();
        let asking = pc(&node).await;
        let asked = ask_from(&asking, &node, question_of(TINY, &one(), &[&first], 7));
        let (text, last) = timeout(Duration::from_secs(60), asked).await.unwrap();
        assert_eq!(text, want[..want.find(&first).unwrap()]);
        let stopped = matches!(
            last,
            ChatChunk::Done {
                finish: FinishReason::Stop,
                ..
            }
        );
        assert!(stopped, "{last:?}");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_node_answers_as_the_client_of_today_does_with_the_same_chain() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let node = coordinating(&path, 0..TINY_LAYERS).await;
        let client = client_of(&node, &path).await;
        let (want, tokens) = client_says(&client, &one()).await;
        assert!(!want.is_empty());
        // One PC and one conversation id throughout: the nodes keep their
        // caches under them, so the next turns really go on from this one.
        let asking = pc(&node).await;
        let id = 42;
        let asked = ask_from(&asking, &node, question_of(TINY, &one(), &[], id));
        let (got, last) = timeout(Duration::from_secs(60), asked).await.unwrap();
        assert_eq!(got, want);
        let ChatChunk::Done {
            prompt_tokens,
            completion_tokens,
            finish,
            ..
        } = last
        else {
            panic!("an answer, not {last:?}");
        };
        assert_eq!(
            (completion_tokens as usize, finish),
            (tokens, FinishReason::Length)
        );
        assert!(prompt_tokens > 0);

        // The next turn goes on the conversation: from its cache, the same text.
        let mut next = one();
        next.extend([says("assistant", &want), says("user", "t3 t3 t9")]);
        let (want, _) = client_says(&client, &next).await;
        let (got, last) = ask_from(&asking, &node, question_of(TINY, &next, &[], id)).await;
        assert_eq!(got, want);
        let ChatChunk::Done { cached_tokens, .. } = last else {
            panic!("an answer, not {last:?}");
        };
        assert!(cached_tokens > 0, "the conversation went on");

        // A stop text cuts the answer where it first appears.
        let word = want.split_whitespace().nth(2).unwrap().to_string();
        let (cut, last) = ask_from(&asking, &node, question_of(TINY, &next, &[&word], id)).await;
        assert_eq!(cut, want[..want.find(&word).unwrap()]);
        let stopped = matches!(
            last,
            ChatChunk::Done {
                finish: FinishReason::Stop,
                ..
            }
        );
        assert!(stopped, "{last:?}");

        // A fourth turn goes on from what was sent: stopping threw away neither
        // the conversation nor the tokens after the text the client saw.
        let mut fourth = next;
        fourth.extend([says("assistant", &cut), says("user", "t3 t3 t9")]);
        let (want, _) = client_says(&client, &fourth).await;
        let (after, last) = ask_from(&asking, &node, question_of(TINY, &fourth, &[], id)).await;
        assert_eq!(
            after, want,
            "the next turn went on from the tokens after the stop"
        );
        let ChatChunk::Done { cached_tokens, .. } = last else {
            panic!("an answer, not {last:?}");
        };
        assert!(
            cached_tokens > 0,
            "the stopped answer's prefix was kept: {last:?}"
        );
    }

    /// The cache of a conversation serves only whoever holds it: another PC, or
    /// another conversation, sending the start of it learns nothing of it.
    #[tokio::test(flavor = "multi_thread")]
    async fn only_its_own_conversation_goes_on_from_a_cache() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let node = coordinating(&path, 0..TINY_LAYERS).await;
        let (asking, other) = (pc(&node).await, pc(&node).await);
        let cached = |last: ChatChunk| match last {
            ChatChunk::Done {
                prompt_tokens,
                cached_tokens,
                ..
            } => (prompt_tokens, cached_tokens),
            other => panic!("an answer, not {other:?}"),
        };
        let asked = ask_from(&asking, &node, question_of(TINY, &one(), &[], 7));
        let (text, last) = timeout(Duration::from_secs(60), asked).await.unwrap();
        let (first_prompt, _) = cached(last);
        let mut next = one();
        next.extend([says("assistant", &text), says("user", "t3 t3 t9")]);
        for (who, id) in [(&other, Some(7)), (&other, None), (&asking, Some(8))] {
            let mut request = question(TINY, &next, &[]);
            request.conversation = id;
            let (_, last) = ask_from(who, &node, request).await;
            assert_eq!(cached(last).1, 0, "conversation {id:?}");
        }
        // The same PC's next turn goes on as before: the whole first prompt is kept.
        let (_, last) = ask_from(&asking, &node, question_of(TINY, &next, &[], 7)).await;
        let (_, reused) = cached(last);
        assert!(reused >= first_prompt, "{reused} of {first_prompt}");
    }

    /// A client drafting at a measured pace (the tiny model drafting for itself,
    /// on the CPU) writes what a client without a draft writes, past the probes.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_client_drafting_at_a_measured_pace_writes_what_one_without_writes() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let node = coordinating(&path, 0..TINY_LAYERS).await;
        let plain = client_of(&node, &path).await;
        let drafting = client_of_on(&node, &path, &Device::Cpu, Some(&path)).await;
        let answer = async |client: &ChatClient| {
            let messages = two();
            let asked = Arc::new(move |_| messages.clone());
            let prepared = client.prepare(asked, Some(200), Some(ModelId::Qwen3_4b));
            let done = client.complete(prepared.await.unwrap(), |_| {}, None).await;
            let done = done.unwrap();
            (done.text, done.stats.tokens)
        };
        let want = timeout(Duration::from_secs(120), answer(&plain))
            .await
            .unwrap();
        let got = timeout(Duration::from_secs(120), answer(&drafting))
            .await
            .unwrap();
        assert_eq!(got, want);
    }

    /// Two PCs ask at once while a client of the node layers uses them too:
    /// every answer is the one it gets alone.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_node_answers_two_pcs_at_once_and_serves_meanwhile() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let node = coordinating(&path, 0..TINY_LAYERS).await;
        let client = client_of(&node, &path).await;
        let pc_one = pc(&node).await;
        let pc_two = pc(&node).await;
        let first = ask_from(&pc_one, &node, question(TINY, &one(), &[]))
            .await
            .0;
        let second = ask_from(&pc_two, &node, question(TINY, &two(), &[]))
            .await
            .0;
        assert_ne!(first, second);
        let (direct, _) = client_says(&client, &two()).await;
        let again = two();
        let together = async {
            tokio::join!(
                ask_from(&pc_one, &node, question(TINY, &one(), &[])),
                ask_from(&pc_two, &node, question(TINY, &two(), &[])),
                client_says(&client, &again),
            )
        };
        let (a, b, c) = timeout(Duration::from_secs(60), together).await.unwrap();
        assert_eq!((a.0, b.0, c.0), (first, second, direct));
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_node_does_not_coordinate_a_model_it_does_not_serve() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let node = coordinating(&path, 0..TINY_LAYERS).await;
        let (text, last) = ask(&node, question("other.gguf", &two(), &[])).await;
        assert!(text.is_empty());
        let ChatChunk::Error { kind, message } = last else {
            panic!("refused, not {last:?}");
        };
        assert_eq!(kind, ChatErrorKind::ModelNotServed);
        assert!(message.contains("other.gguf"), "{message}");
    }

    /// The questions of one PC take up to its places, the rest are refused; one
    /// that leaves gives its place back.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_pc_past_its_questions_is_refused_until_one_leaves() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        // Half of the model, and nobody has the rest: every question waits for it.
        let node = coordinating(&path, 0..1).await;
        let me = pc(&node).await;
        let open = || me.chat(node.peer, question(TINY, &two(), &[]));
        let mut waiting = Vec::new();
        // A place is taken once the coordinator reads the question, not once the
        // client writes it: wait for its note before opening the next one.
        for _ in 0..QUESTIONS_PER_PC {
            let mut reply = open().await.unwrap();
            let first = timeout(Duration::from_secs(60), reply.next())
                .await
                .expect("the question waits")
                .unwrap()
                .unwrap();
            assert!(matches!(first, ChatChunk::Waiting(_)), "{first:?}");
            waiting.push(reply);
        }
        let (_, last) = timeout(Duration::from_secs(30), async {
            read(open().await.unwrap()).await
        })
        .await
        .unwrap();
        let refused = matches!(
            last,
            ChatChunk::Error {
                kind: ChatErrorKind::NoRoom,
                ..
            }
        );
        assert!(refused, "{last:?}");
        // One being answered goes: its place is free again.
        drop(waiting.remove(0));
        let let_in = async {
            loop {
                let mut reply = open().await.unwrap();
                match timeout(Duration::from_secs(1), reply.next()).await {
                    // No word: it waits its turn.
                    Err(_) => return reply,
                    Ok(chunk) => {
                        let chunk = chunk.unwrap().unwrap();
                        // Told it waits its turn.
                        if matches!(chunk, ChatChunk::Waiting(_)) {
                            return reply;
                        }
                        let refused = matches!(
                            chunk,
                            ChatChunk::Error {
                                kind: ChatErrorKind::NoRoom,
                                ..
                            }
                        );
                        assert!(refused, "{chunk:?}");
                    }
                }
            }
        };
        let _in = timeout(Duration::from_secs(30), let_in)
            .await
            .expect("let in");
    }

    /// On the GPU, the node's layers and its coordinator's ends and draft compute
    /// on threads of their own, beside a client's in the same process: two PCs
    /// asking at once, and a client of the node, get the answers each gets alone.
    /// The questions are too short to go on an earlier conversation: on a GPU, a
    /// turn that goes on one may compute other numbers than one from scratch.
    #[cfg(feature = "cuda")]
    #[tokio::test(flavor = "multi_thread")]
    #[ignore = "needs an NVIDIA GPU"]
    async fn a_node_on_the_gpu_answers_as_the_client_of_today_does() {
        let gpu = iamule_model::testing::gpu();
        // The lookup drafts from a conversation's own history, which this client's
        // pool and the node's do not share: a turn that finds a run in one need not
        // find it in the other. This checks the GPU's arithmetic, so leave it out.
        let _lookup = LookupOff::new();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(TINY);
        std::fs::write(&path, iamule_model::testing::tiny_dense_gguf_of(4)).unwrap();
        let node = coordinating_on(&path, 0..4, &gpu, Some(&path)).await;
        let client = client_of_on(&node, &path, &gpu, Some(&path)).await;
        let long = |messages: Vec<Message>| ChatRequest {
            max_tokens: Some(200),
            ..question(TINY, &messages, &[])
        };
        let today = async |messages: Vec<Message>| {
            let asked = Arc::new(move |_| messages.clone());
            let prepared = client.prepare(asked, Some(200), Some(ModelId::Qwen3_4b));
            let done = client.complete(prepared.await.unwrap(), |_| {}, None).await;
            done.unwrap().text
        };
        let three = || vec![says("user", "t9 t3 t30")];
        let (want_two, want_three) = (today(two()).await, today(three()).await);
        assert_ne!(want_two, want_three);
        assert_eq!(ask(&node, long(two())).await.0, want_two);
        for round in 0..3 {
            let together = async {
                tokio::join!(
                    ask(&node, long(two())),
                    ask(&node, long(three())),
                    today(two()),
                )
            };
            let (a, b, c) = timeout(Duration::from_secs(120), together).await.unwrap();
            let got = (a.0, b.0, c);
            let want = (want_two.clone(), want_three.clone(), want_two.clone());
            assert_eq!(got, want, "round {round}");
        }
    }

    /// Not a check but a measurement, printed: tokens/s of Qwen3-4B whole on the
    /// GPU, answered by a node that coordinates it and by a client in the same
    /// process, without and with the small draft model, the ends and draft on the
    /// GPU or the CPU. `IAMULE_MEASURE=0,2` runs only those cases. Needs
    /// models/Qwen3-4B-Q4_K_M.gguf, models/Qwen3-0.6B-Q8_0.gguf and
    /// models/tokenizer.json: `cargo test --release -p iamule --features cuda
    /// --target-dir target-cuda how_fast_a_node_on_the_gpu_answers -- --ignored
    /// --nocapture --test-threads=1`
    #[cfg(feature = "cuda")]
    #[tokio::test(flavor = "multi_thread")]
    #[ignore = "needs an NVIDIA GPU and Qwen3-4B, its draft and tokenizer in models/"]
    async fn how_fast_a_node_on_the_gpu_answers() {
        let gpu = iamule_model::testing::gpu();
        let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models");
        let model = dir.join("Qwen3-4B-Q4_K_M.gguf");
        let draft = dir.join("Qwen3-0.6B-Q8_0.gguf");
        let tokenizer = Tokenizer::from_file(dir.join("tokenizer.json")).unwrap();
        let layers = iamule_model::ModelConfig::read(&model).unwrap().num_layers as u32;
        let cpu = Device::Cpu;
        let messages = vec![says(
            "user",
            "Write a long, detailed story about a lighthouse keeper who finds a map. /no_think",
        )];
        let only = std::env::var("IAMULE_MEASURE").unwrap_or_default();
        // (what, whether a client asks the node's layers instead, where the ends
        // and the draft go, the draft).
        let cases: [(&str, bool, &Device, Option<&Path>, Asked); 7] = [
            (
                "node coordinates, plain, ends on the GPU",
                false,
                &gpu,
                None,
                Asked::Candle,
            ),
            (
                "node coordinates, draft, all on the GPU",
                false,
                &gpu,
                Some(&draft),
                Asked::Candle,
            ),
            (
                "node coordinates, plain, ends on the CPU",
                false,
                &cpu,
                None,
                Asked::Candle,
            ),
            (
                "node coordinates, draft, ends and draft on the CPU",
                false,
                &cpu,
                Some(&draft),
                Asked::Candle,
            ),
            (
                "client, plain, ends on the GPU",
                true,
                &gpu,
                None,
                Asked::Candle,
            ),
            (
                "client, draft, all on the GPU",
                true,
                &gpu,
                Some(&draft),
                Asked::Candle,
            ),
            (
                "node coordinates, whole on llama.dll",
                false,
                &gpu,
                None,
                Asked::Auto,
            ),
        ];
        for (i, (what, client, on, draft, engine)) in cases.into_iter().enumerate() {
            if !only.is_empty() && !only.split(',').any(|n| n.trim() == i.to_string()) {
                continue;
            }
            // A client brings its own ends and draft: the node's are not used.
            let node_parts = if client { &cpu } else { on };
            let source = Source {
                engine,
                gguf: Some(model.clone()),
                ..Source::new(Downloads::No)
            };
            let node = coordinating_source(
                &model,
                0..layers,
                &tokenizer,
                (&gpu, node_parts),
                draft,
                source,
            );
            let node = node.await;
            let client = match client {
                true => Some(client_of_with(&node, &model, &tokenizer, on, draft).await),
                false => None,
            };
            // The answer to `messages`, and its tokens.
            let answer = async || match &client {
                Some(client) => {
                    let messages = messages.clone();
                    let asked = Arc::new(move |_| messages.clone());
                    let prepared = client.prepare(asked, Some(200), Some(ModelId::Qwen3_4b));
                    let done = client.complete(prepared.await.unwrap(), |_| {}, None).await;
                    let done = done.unwrap();
                    (done.text, done.stats.tokens)
                }
                None => {
                    let request = ChatRequest {
                        max_tokens: Some(200),
                        ..question(TINY, &messages, &[])
                    };
                    let (text, last) = ask(&node, request).await;
                    let ChatChunk::Done {
                        completion_tokens, ..
                    } = last
                    else {
                        panic!("an answer, not {last:?}");
                    };
                    (text, completion_tokens as usize)
                }
            };
            // The first answer loads and warms up; the next go on its conversation.
            let (text, _) = answer().await;
            let (mut tokens, runs) = (0, 3);
            let started = std::time::Instant::now();
            for _ in 0..runs {
                tokens += answer().await.1;
            }
            let rate = tokens as f64 / started.elapsed().as_secs_f64();
            let whole = lock(&node.peers).counters().turns_whole();
            println!(
                "{what}: {rate:.1} tok/s ({tokens} tokens in {runs} answers, {whole} turns whole)"
            );
            println!("  {:?}", text.chars().take(80).collect::<String>());
            drop(client);
            drop(node);
            // The aborted node lets its GPU memory go.
            tokio::time::sleep(Duration::from_secs(2)).await;
        }
    }

    // ---- A node answers whole with llama.cpp ----

    /// Leaves the lookup out of a test, restoring `IAMULE_LOOKUP` after: the lookup drafts
    /// from a conversation's own history, which a client's pool and the node's do not share,
    /// and these tests check arithmetic.
    #[cfg(feature = "cuda")]
    struct LookupOff(Option<std::ffi::OsString>);

    #[cfg(feature = "cuda")]
    impl LookupOff {
        fn new() -> Self {
            let before = std::env::var_os("IAMULE_LOOKUP");
            // SAFETY: `Prepared::answer` reads it through Rust's environment API, which
            // shares a lock with this write; the tests run alone (`--test-threads=1`).
            unsafe { std::env::set_var("IAMULE_LOOKUP", "0") };
            Self(before)
        }
    }

    #[cfg(feature = "cuda")]
    impl Drop for LookupOff {
        fn drop(&mut self) {
            // SAFETY: as in `new`.
            unsafe {
                match &self.0 {
                    Some(value) => std::env::set_var("IAMULE_LOOKUP", value),
                    None => std::env::remove_var("IAMULE_LOOKUP"),
                }
            }
        }
    }

    #[cfg(feature = "cuda")]
    const STORY: &str =
        "Write a long, detailed story about a lighthouse keeper who finds a map. /no_think";

    /// The Qwen3-4B GGUF, its tokenizer and its layers.
    #[cfg(feature = "cuda")]
    fn qwen3_4b() -> (std::path::PathBuf, Tokenizer, u32) {
        let dir = crate::models::test_models_dir();
        let model = dir.join("Qwen3-4B-Q4_K_M.gguf");
        let tokenizer = Tokenizer::from_file(dir.join(ModelId::Qwen3_4b.tokenizer().name));
        let layers = iamule_model::ModelConfig::read(&model).unwrap().num_layers;
        (model, tokenizer.unwrap(), layers as u32)
    }

    /// A node with the 4B whole on its GPU (or its CPU, `trunk_on_gpu` false), coordinating it
    /// as `engine` says; `gpu` is the meter its llama.cpp copy is counted against, if the test
    /// sets one.
    #[cfg(feature = "cuda")]
    async fn whole_node(engine: Asked, gpu: Option<GpuSide>, trunk_on_gpu: bool) -> Coordinating {
        let (model, tokenizer, layers) = qwen3_4b();
        let device = iamule_model::testing::gpu();
        let source = Source {
            engine,
            gpu,
            gguf: Some(model.clone()),
            ..Source::new(Downloads::No)
        };
        let trunk = if trunk_on_gpu { &device } else { &Device::Cpu };
        let on = (trunk, &device);
        coordinating_source(&model, 0..layers, &tokenizer, on, None, source).await
    }

    /// What llama.cpp alone says to `messages`, at most `max` tokens. Run before a node
    /// loads: both would not fit the GPU at once.
    #[cfg(feature = "cuda")]
    fn llama_says(messages: &[Message], max: usize) -> String {
        use iamule_model::generate;
        let (model, tokenizer, _) = qwen3_4b();
        let prompt = crate::client::chat_prompt(messages, ModelId::Qwen3_4b);
        let ids = crate::client::tokenize(&tokenizer, &prompt).unwrap();
        let eos = crate::client::eos_tokens(&tokenizer, ModelId::Qwen3_4b);
        let mut session = crate::llama::LlamaSession::new(&model, 2048).unwrap();
        let (out, _) =
            futures::executor::block_on(generate(&mut session, &ids, max, &eos)).unwrap();
        tokenizer.decode(&out, true).unwrap()
    }

    #[cfg(feature = "cuda")]
    fn turns_whole(node: &Coordinating) -> u64 {
        lock(&node.peers).counters().turns_whole()
    }

    /// A question of conversation `id` asked from `pc`, at most `max` tokens long.
    #[cfg(feature = "cuda")]
    async fn ask_whole(
        pc: &NodeHandle,
        node: &Coordinating,
        messages: &[Message],
        id: u64,
        max: u32,
    ) -> (String, ChatChunk) {
        let request = ChatRequest {
            max_tokens: Some(max),
            ..question_of(TINY, messages, &[], id)
        };
        ask_from(pc, node, request).await
    }

    /// The same conversation with `answer` and one more question.
    #[cfg(feature = "cuda")]
    fn goes_on(messages: &[Message], answer: &str, next: &str) -> Vec<Message> {
        let mut more = messages.to_vec();
        more.push(says("assistant", answer));
        more.push(says("user", next));
        more
    }

    /// A node that holds all of the 4B on its GPU answers the questions it coordinates with
    /// llama.cpp: the text llama.cpp gives, counted, and its second turn goes on the first.
    #[cfg(feature = "cuda")]
    #[tokio::test(flavor = "multi_thread")]
    #[ignore = "needs an NVIDIA GPU, Qwen3-4B, its tokenizer in models/ and IAMULE_LLAMA_DLL"]
    async fn a_node_alone_answers_whole_with_the_text_of_llama_cpp() {
        let _lookup = LookupOff::new();
        let first = vec![says("user", STORY)];
        let want = llama_says(&first, 200);
        let node = whole_node(Asked::Auto, None, true).await;
        let pc = pc(&node).await;
        let (text, _) = ask_whole(&pc, &node, &first, 7, 200).await;
        assert_eq!(text, want);
        assert_eq!(turns_whole(&node), 1);
        let second = goes_on(&first, &text, "Go on. /no_think");
        let (_, last) = ask_whole(&pc, &node, &second, 7, 32).await;
        let ChatChunk::Done { cached_tokens, .. } = last else {
            panic!("an answer, not {last:?}");
        };
        assert!(cached_tokens > 0, "the second turn went on the first");
        assert_eq!(turns_whole(&node), 2);
    }

    /// The node stops holding the whole model (its layers go to the CPU) and holds it again
    /// between turns of one conversation: no turn fails, and the turns whole are counted.
    #[cfg(feature = "cuda")]
    #[tokio::test(flavor = "multi_thread")]
    #[ignore = "needs an NVIDIA GPU, Qwen3-4B, its tokenizer in models/ and IAMULE_LLAMA_DLL"]
    async fn a_conversation_goes_on_when_the_node_stops_and_starts_holding_the_whole_model() {
        let _lookup = LookupOff::new();
        let (model, _, layers) = qwen3_4b();
        let swap = async |node: &Coordinating, held: Held| {
            let (done, swapped) = oneshot::channel();
            let held = Arc::new(held.of(TINY));
            node.jobs.send(Job::Swap { held, done }).unwrap();
            swapped.await.unwrap();
        };
        let trunk = |device: &Device| {
            let spec = iamule_model::StageSpec {
                layers: 0..layers as usize,
                embed: false,
                head: false,
                experts: 0..0,
            };
            let mut file = iamule_model::GgufFile::open(&model).unwrap();
            Held::trunk(iamule_model::Stage::load(&mut file, spec, device).unwrap())
        };
        let gpu = iamule_model::testing::gpu();
        let one = vec![says("user", STORY)];
        let node = whole_node(Asked::Auto, None, true).await;
        let asker = pc(&node).await;
        let (text1, _) = ask_whole(&asker, &node, &one, 11, 24).await;
        assert_eq!(turns_whole(&node), 1);
        // Its layers go to the CPU: no longer all on a GPU.
        swap(&node, trunk(&Device::Cpu)).await;
        let two = goes_on(&one, &text1, "And then? /no_think");
        let (text2, last) = ask_whole(&asker, &node, &two, 11, 24).await;
        assert!(matches!(last, ChatChunk::Done { .. }), "{last:?}");
        assert_eq!(turns_whole(&node), 1);
        // And back on the GPU.
        swap(&node, trunk(&gpu)).await;
        let three = goes_on(&two, &text2, "Who finds it? /no_think");
        let (text3, last) = ask_whole(&asker, &node, &three, 11, 24).await;
        assert!(matches!(last, ChatChunk::Done { .. }), "{last:?}");
        assert_eq!(turns_whole(&node), 2);
        drop((asker, node));
        tokio::time::sleep(Duration::from_secs(2)).await;
        // What a conversation of its own says in the engine the node had, as information:
        // a conversation that goes on may round differently from one that starts there.
        let candle = whole_node(Asked::Candle, None, false).await;
        let alone = pc(&candle).await;
        let fresh = ask_whole(&alone, &candle, &two, 1, 24).await.0;
        eprintln!(
            "turn 2 equals a fresh candle conversation: {}",
            fresh == text2
        );
        drop((alone, candle));
        tokio::time::sleep(Duration::from_secs(2)).await;
        eprintln!(
            "turn 3 equals a fresh llama.cpp one: {}",
            llama_says(&three, 24) == text3
        );
    }

    /// Two questions at once, each on a llama.cpp session of its own over the same weights,
    /// answer as each does alone.
    #[cfg(feature = "cuda")]
    #[tokio::test(flavor = "multi_thread")]
    #[ignore = "needs an NVIDIA GPU, Qwen3-4B, its tokenizer in models/ and IAMULE_LLAMA_DLL"]
    async fn two_questions_at_once_answer_whole_as_each_alone() {
        let _lookup = LookupOff::new();
        let node = whole_node(Asked::Auto, None, true).await;
        let a = vec![says("user", STORY)];
        let b = vec![says(
            "user",
            "Name three colours and say why each is nice. /no_think",
        )];
        let (pa, pb) = (pc(&node).await, pc(&node).await);
        let (want_a, want_b) = (
            ask_whole(&pa, &node, &a, 1, 48).await.0,
            ask_whole(&pb, &node, &b, 2, 48).await.0,
        );
        assert_ne!(want_a, want_b);
        for round in 0..3 {
            let together = async {
                tokio::join!(
                    ask_whole(&pa, &node, &a, 10 + round, 48),
                    ask_whole(&pb, &node, &b, 20 + round, 48),
                )
            };
            let (got_a, got_b) = timeout(Duration::from_secs(120), together).await.unwrap();
            assert_eq!(
                (got_a.0, got_b.0),
                (want_a.clone(), want_b.clone()),
                "round {round}"
            );
        }
        // A second conversation may not fit an 8 GB card beside the first: it goes in candle,
        // with the same text. At least one of each round, and the two warm-ups, ran whole.
        assert!(
            turns_whole(&node) >= 5,
            "{} turns whole",
            turns_whole(&node)
        );
    }

    /// A second copy of the weights that does not fit the GPU is said once: the node answers
    /// with candle and does not try again.
    #[cfg(feature = "cuda")]
    #[tokio::test(flavor = "multi_thread")]
    #[ignore = "needs an NVIDIA GPU, Qwen3-4B, its tokenizer in models/ and IAMULE_LLAMA_DLL"]
    async fn a_whole_model_that_does_not_fit_twice_stays_on_candle() {
        let _lookup = LookupOff::new();
        let dial = Arc::new(crate::node::tests::Dial::default());
        dial.free.store(100 << 20, Ordering::Relaxed);
        let gpu = GpuSide {
            device: Device::Cpu,
            meter: dial.clone(),
            dense_only: false,
        };
        let node = whole_node(Asked::Auto, Some(gpu), true).await;
        let messages = vec![says("user", STORY)];
        let pc = pc(&node).await;
        let (first, last) = ask_whole(&pc, &node, &messages, 1, 16).await;
        assert!(matches!(last, ChatChunk::Done { .. }), "{last:?}");
        assert!(!first.is_empty());
        assert_eq!(turns_whole(&node), 0);
        // Room now: it does not try again until what the node holds changes.
        dial.free.store(1 << 40, Ordering::Relaxed);
        let (second, _) = ask_whole(&pc, &node, &messages, 2, 16).await;
        assert_eq!(second, first);
        assert_eq!(turns_whole(&node), 0);
    }

    /// Before the node starts over, a question sent to it is refused in words that
    /// make the client ask another, or wait.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_coordinator_about_to_change_models_takes_no_question() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let node = coordinating(&path, 0..TINY_LAYERS).await;
        lock(&node.peers).drain().close();
        let (text, last) = ask(&node, question(TINY, &one(), &[])).await;
        assert_eq!(text, "");
        let ChatChunk::Error { kind, message } = last else {
            panic!("{last:?}");
        };
        assert_eq!(kind, ChatErrorKind::NoRoom);
        assert_eq!(message, iamule_control::CHANGING_MODELS);
    }

    /// A question let in before the node stops taking them is answered, also when it
    /// goes on a conversation kept from an earlier one, whose calls carry that one's id.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_question_let_in_is_answered_over_a_kept_conversation() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let node = coordinating(&path, 0..TINY_LAYERS).await;
        let asking = pc(&node).await;
        let mut messages = one();
        let (first, last) = ask_from(&asking, &node, question(TINY, &messages, &[])).await;
        assert!(matches!(last, ChatChunk::Done { .. }), "{last:?}");
        messages.push(says("assistant", &first));
        messages.push(says("user", "t5 t2"));
        let drain = lock(&node.peers).drain();
        // Holds the second question between being let in and its first call.
        let parts = node.parts.clone();
        let (held, holding) = std::sync::mpsc::channel();
        let (release, released) = std::sync::mpsc::channel::<()>();
        let holder = std::thread::spawn(move || {
            let _pool = lock(&parts.pool);
            held.send(()).unwrap();
            let _ = released.recv_timeout(Duration::from_secs(60));
        });
        holding.recv().unwrap();
        let second = ask_from(&asking, &node, question(TINY, &messages, &[]));
        let close = async {
            while !drain.busy() {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            drain.close();
            release.send(()).unwrap();
        };
        let both = async { tokio::join!(second, close) };
        let ((_, last), ()) = timeout(Duration::from_secs(60), both).await.unwrap();
        holder.join().unwrap();
        assert!(matches!(last, ChatChunk::Done { .. }), "{last:?}");
    }

    // ---- Pictures, with a fake encoder ----

    /// The parts of the tiny model with M-RoPE, reading pictures with a fake
    /// encoder that counts its calls in `calls`, drafting with `draft` if given.
    fn seeing_parts(
        path: &Path,
        peers: Arc<Mutex<PeerTable>>,
        calls: Arc<AtomicUsize>,
        draft: Option<&Path>,
    ) -> ModelParts {
        let (id, tokenizer) = (ModelId::Qwen35_0_8b, seeing_tokenizer());
        let parts = ModelParts::tiny_on(id, path, TINY, &tokenizer, peers, &Device::Cpu, draft);
        let width = iamule_model::ModelConfig::read(path).unwrap().hidden_size;
        let encoder = FakeEncoder { width, calls };
        parts
            .unwrap()
            .seeing(ImageReader::new(Box::new(encoder), width))
    }

    /// A node that serves `layers` of the tiny model with M-RoPE and coordinates
    /// it, reading pictures, connected to `bootstrap`; and its encoder's calls.
    async fn seeing(
        path: &Path,
        layers: Range<u32>,
        bootstrap: Vec<Multiaddr>,
    ) -> (Coordinating, Arc<AtomicUsize>) {
        let calls = Arc::new(AtomicUsize::new(0));
        let parts = |peers| seeing_parts(path, peers, calls.clone(), None);
        let source = Source::new(Downloads::No);
        let node =
            coordinating_node(path, layers, &Device::Cpu, source, parts, bootstrap, true).await;
        (node, calls)
    }

    #[test]
    fn a_question_with_several_pictures_says_which_one_it_reads() {
        assert_eq!(super::reading_images(1, 1), "reading the images");
        assert_eq!(super::reading_images(3, 8), "reading the images (3 of 8)");
    }

    fn mrope_file(dir: &tempfile::TempDir) -> std::path::PathBuf {
        let path = dir.path().join("mrope.gguf");
        std::fs::write(&path, iamule_model::testing::tiny_qwen35_mrope_gguf()).unwrap();
        path
    }

    /// Forty words and then a picture of `shade`: enough text in front for the
    /// next turn to go on from it.
    fn about(shade: u8) -> Message {
        let words: Vec<String> = (0..40).map(|i| format!("t{}", 1 + i % 29)).collect();
        Message {
            images: vec![crate::image_encoder::tests::png(64, 96, shade).into()],
            ..says("user", &format!("{} {IMAGE_MARK} t3 t5", words.join(" ")))
        }
    }

    fn cached(last: &ChatChunk) -> u32 {
        let ChatChunk::Done { cached_tokens, .. } = last else {
            panic!("an answer, not {last:?}")
        };
        *cached_tokens
    }

    /// Where the picture of `message` begins in its prompt.
    fn picture_begins(path: &Path, message: &Message) -> usize {
        let peers = Arc::new(Mutex::new(PeerTable::new()));
        let parts = seeing_parts(path, peers, Default::default(), None);
        let prompt = parts.prompt(std::slice::from_ref(message)).unwrap();
        prompt.tokens.iter().position(|&t| is_media(t)).unwrap()
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_picture_split_between_two_nodes_answers_as_one() {
        let dir = tempfile::tempdir().unwrap();
        let path = mrope_file(&dir);
        let (back, _) = seeing(&path, 2..4, Vec::new()).await;
        let (front, _) = seeing(&path, 0..2, vec![back.addr.clone()]).await;
        let (whole, _) = seeing(&path, 0..4, Vec::new()).await;
        let asked = question(TINY, &[about(1)], &[]);
        let (want, _) = ask(&whole, asked.clone()).await;
        assert!(!want.is_empty());
        let (split, _) = ask(&front, asked).await;
        assert_eq!(split, want);
        assert_eq!(
            back.conversations().await,
            1,
            "the second node ran its half"
        );
    }

    #[test]
    fn the_answer_depends_on_the_picture() {
        let dir = tempfile::tempdir().unwrap();
        let path = mrope_file(&dir);
        let peers = Arc::new(Mutex::new(PeerTable::new()));
        let parts = seeing_parts(&path, peers, Default::default(), None);
        let config = iamule_model::ModelConfig::read(&path).unwrap();
        let mut file = iamule_model::GgufFile::open(&path).unwrap();
        let spec = iamule_model::StageSpec::full(&config);
        let stage = iamule_model::Stage::load(&mut file, spec, &Device::Cpu).unwrap();
        // What the head reads of the last row, before it.
        let last_row = |shade: u8| -> Vec<f32> {
            let prompt = parts.prompt(&[about(shade)]).unwrap();
            let tokens = &prompt.tokens;
            let rows = stage.embed_media(tokens, 0, tokens, &prompt.media).unwrap();
            let positions = prompt.media.positions().of(0..tokens.len());
            let mut cache = stage.new_cache();
            let layers = 0..config.num_layers;
            let out = stage
                .forward_layers_at(&rows, 0, &positions, &mut cache, &NoExperts, layers)
                .unwrap();
            let last = out.narrow(1, tokens.len() - 1, 1).unwrap();
            last.flatten_all().unwrap().to_vec1().unwrap()
        };
        assert_eq!(last_row(1), last_row(1));
        assert_ne!(last_row(1), last_row(200));
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn two_pictures_of_one_size_do_not_share_the_cache() {
        let dir = tempfile::tempdir().unwrap();
        let path = mrope_file(&dir);
        let (node, _) = seeing(&path, 0..4, Vec::new()).await;
        let (fresh, _) = seeing(&path, 0..4, Vec::new()).await;
        let me = pc(&node).await;
        let asked = |shade| question_of(TINY, &[about(shade)], &[], 7);
        ask_from(&me, &node, asked(1)).await;
        let (second, last) = ask_from(&me, &node, asked(200)).await;
        let picture = picture_begins(&path, &about(200));
        assert!(cached(&last) as usize <= picture, "{last:?}");
        let (want, _) = ask(&fresh, asked(200)).await;
        assert_eq!(second, want);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_second_turn_about_the_picture_goes_on_from_the_cache() {
        let dir = tempfile::tempdir().unwrap();
        let path = mrope_file(&dir);
        let (node, calls) = seeing(&path, 0..4, Vec::new()).await;
        let me = pc(&node).await;
        let first = [about(1)];
        // Few tokens: a longer answer of the tiny model takes in special ones,
        // which the history drops, and a hybrid cannot roll back to there.
        let mut opening = question_of(TINY, &first, &[], 8);
        opening.max_tokens = Some(3);
        let (said, _) = ask_from(&me, &node, opening).await;
        let next = [about(1), says("assistant", &said), says("user", "t4 t4 t9")];
        let (_, last) = ask_from(&me, &node, question_of(TINY, &next, &[], 8)).await;
        let picture = picture_begins(&path, &about(1));
        assert!(cached(&last) as usize >= picture + 6, "{last:?}");
        assert_eq!(calls.load(std::sync::atomic::Ordering::Relaxed), 1);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_node_that_falls_mid_answer_leaves_the_same_picture_answered() {
        let dir = tempfile::tempdir().unwrap();
        let path = mrope_file(&dir);
        let (one, _) = seeing(&path, 2..4, Vec::new()).await;
        let (front, _) = seeing(&path, 0..2, vec![one.addr.clone()]).await;
        let (whole, _) = seeing(&path, 0..4, Vec::new()).await;
        let mut asked = question(TINY, &[about(1)], &[]);
        asked.max_tokens = Some(300);
        let (want, _) = ask(&whole, asked.clone()).await;

        let me = pc(&front).await;
        let mut reply = me.chat(front.peer, asked).await.unwrap();
        let mut text = loop {
            match reply.next().await.unwrap().unwrap() {
                ChatChunk::Text(piece) => break piece,
                ChatChunk::Waiting(_) => {}
                other => panic!("text, not {other:?}"),
            }
        };
        // The other node of those layers joins once the chain is taken, so that
        // no check of the first one's answers goes to it.
        let (two, _) = seeing(&path, 2..4, vec![front.addr.clone()]).await;
        assert_eq!(two.conversations().await, 0);
        drop(one);
        let (rest, _) = read(reply).await;
        text.push_str(&rest);
        assert_eq!(text, want);
        assert_eq!(two.conversations().await, 1, "the chain moved to the other");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_picture_with_two_replicas_checking_each_other_answers_as_one() {
        let dir = tempfile::tempdir().unwrap();
        let path = mrope_file(&dir);
        let (one, _) = seeing(&path, 2..4, Vec::new()).await;
        let (two, _) = seeing(&path, 2..4, Vec::new()).await;
        let bootstrap = vec![one.addr.clone(), two.addr.clone()];
        let (front, _) = seeing(&path, 0..2, bootstrap).await;
        let (whole, _) = seeing(&path, 0..4, Vec::new()).await;
        let asked = question(TINY, &[about(1)], &[]);
        let (want, _) = ask(&whole, asked.clone()).await;
        let (got, _) = ask(&front, asked).await;
        assert_eq!(got, want);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_picture_in_the_third_turn_drops_the_draft() {
        let dir = tempfile::tempdir().unwrap();
        let path = mrope_file(&dir);
        // A draft that can take back what it proposed: a hybrid cannot.
        let drafting = dir.path().join("draft.gguf");
        std::fs::write(&drafting, iamule_model::testing::tiny_dense_gguf_of(2)).unwrap();
        let (node, _) = seeing(&path, 0..4, Vec::new()).await;
        let (pc, peers) = crate::client::join_as_client(loopback(vec![node.addr.clone()])).unwrap();
        let parts = Arc::new(seeing_parts(
            &path,
            peers,
            Default::default(),
            Some(&drafting),
        ));
        let stages = Stages::from(pc.clone());
        let turn = async |messages: &[Message]| {
            let origin = Origin {
                asker: pc.peer_id(),
                session: Some(5),
                scope: Scope::Everyone,
            };
            let prepared = (parts.clone())
                .ready(messages, None, Some(24), false, None, origin)
                .unwrap();
            let (mut on_text, mut taken) = (|_: &str| true, None);
            let mut on_wait = |_: &str| {};
            let answered = prepared.answer(
                &stages,
                Duration::from_secs(30),
                &mut on_text,
                &mut taken,
                |_, _| {},
                &mut on_wait,
            );
            timeout(Duration::from_secs(60), answered)
                .await
                .unwrap()
                .unwrap()
        };
        let words: Vec<String> = (0..40).map(|i| format!("t{}", 1 + i % 29)).collect();
        let mut messages = vec![says("user", &words.join(" "))];
        let mut drafted = 0;
        for _ in 0..2 {
            let done = turn(&messages).await;
            drafted += done.stats.drafted;
            messages.push(says("assistant", &done.text));
            messages.push(says("user", "t4 t4 t9"));
        }
        assert!(drafted > 0, "the text turns draft");
        messages.pop();
        messages.push(about(1));
        let done = turn(&messages).await;
        assert!(done.stats.tokens > 0);
        assert_eq!((done.stats.drafted, done.stats.looked_up), (0, 0));
        assert!(!parts.pool_holds_pictures());
    }

    /// What cannot be read is said as what it is, so the asker knows whether
    /// to ask another.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_picture_that_cannot_be_read_is_said_so() {
        let dir = tempfile::tempdir().unwrap();
        let path = mrope_file(&dir);
        let (node, _) = seeing(&path, 0..4, Vec::new()).await;
        let mut broken = about(1);
        broken.images = vec![b"not a picture".to_vec().into()];
        let (_, last) = ask(&node, question(TINY, &[broken], &[])).await;
        assert!(
            matches!(
                last,
                ChatChunk::Error {
                    kind: ChatErrorKind::BadImage,
                    ..
                }
            ),
            "{last:?}"
        );
        // A coordinator with no encoder, of a model with no pictures.
        let text = tiny_file(&dir);
        let blind = coordinating(&text, 0..TINY_LAYERS).await;
        let (_, last) = ask(&blind, question(TINY, &[about(1)], &[])).await;
        assert!(
            matches!(
                last,
                ChatChunk::Error {
                    kind: ChatErrorKind::CannotSee,
                    ..
                }
            ),
            "{last:?}"
        );
    }

    /// Another node of the network of `front`, serving `layers` of the model.
    async fn joining(path: &Path, layers: Range<u32>, front: &Coordinating) -> Coordinating {
        let tokenizer = tiny_tokenizer();
        let parts = |peers| {
            let id = ModelId::Qwen3_4b;
            ModelParts::tiny_on(id, path, TINY, &tokenizer, peers, &Device::Cpu, None).unwrap()
        };
        let source = Source::new(Downloads::No);
        let bootstrap = vec![front.addr.clone()];
        coordinating_node(path, layers, &Device::Cpu, source, parts, bootstrap, false).await
    }

    /// Waits until `node` knows what `peer` serves.
    async fn knows(node: &Coordinating, peer: PeerId) {
        let serves =
            |(p, e): (&PeerId, &crate::peers::PeerEntry)| *p == peer && e.holds_something();
        timeout(Duration::from_secs(30), async {
            while !lock(&node.peers).peers().any(serves) {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .expect("it hears what the other serves");
    }

    fn closed_question(peers: [PeerId; 2]) -> ChatRequest {
        let mut request = question(TINY, &two(), &[]);
        request.scope = Scope::only(peers);
        request
    }

    fn answered(last: &ChatChunk) {
        assert!(matches!(last, ChatChunk::Done { .. }), "{last:?}");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_coordinator_shares_a_closed_question_only_inside_its_scope() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let front = coordinating(&path, 0..1).await;
        let one = joining(&path, 1..TINY_LAYERS, &front).await;
        let other = joining(&path, 1..TINY_LAYERS, &front).await;
        knows(&front, one.peer).await;
        knows(&front, other.peer).await;

        answered(&ask(&front, closed_question([front.peer, one.peer])).await.1);
        assert_eq!(one.conversations().await, 1);
        assert_eq!(other.conversations().await, 0);

        answered(
            &ask(&front, closed_question([front.peer, other.peer]))
                .await
                .1,
        );
        assert_eq!(one.conversations().await, 1);
        assert_eq!(other.conversations().await, 1);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn an_open_question_does_not_inherit_a_closed_scope() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let front = coordinating(&path, 0..1).await;
        let listed = joining(&path, 1..TINY_LAYERS, &front).await;
        knows(&front, listed.peer).await;
        let me = pc(&front).await;
        let mut closed = closed_question([front.peer, listed.peer]);
        closed.conversation = Some(7);
        answered(&ask_from(&me, &front, closed).await.1);
        assert_eq!(listed.conversations().await, 1);

        // The listed node no longer serves: only one outside that list can
        // finish the chain.
        let other = joining(&path, 1..TINY_LAYERS, &front).await;
        knows(&front, other.peer).await;
        listed._node.announce(None);
        let gone =
            |(p, e): (&PeerId, &crate::peers::PeerEntry)| *p == listed.peer && !e.holds_something();
        timeout(Duration::from_secs(30), async {
            while !lock(&front.peers).peers().any(gone) {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .expect("it hears the other serves nothing");
        let open = question_of(TINY, &two(), &[], 7);
        let asked = timeout(Duration::from_secs(60), ask_from(&me, &front, open));
        answered(&asked.await.expect("the open question is answered").1);
        assert_eq!(other.conversations().await, 1);
    }

    /// A PC outside every list, that offers the whole model faster than any and
    /// hands over what it is asked, answering nothing.
    async fn spy(
        front: &Coordinating,
        path: &Path,
    ) -> (NodeHandle, mpsc::UnboundedReceiver<iamule_net::NetEvent>) {
        let experts = iamule_model::ModelConfig::read(path).unwrap().expert_count as u32;
        let mut config = loopback(vec![front.addr.clone()]);
        config.holdings = Some(Holdings {
            model: TINY.into(),
            tramos: vec![tramo(0..TINY_LAYERS, true, 0..experts)],
            layer_micros: 1,
            ..Default::default()
        });
        let (node, mut events) = iamule_net::spawn(config).unwrap();
        let (note, heard) = mpsc::unbounded_channel();
        tokio::spawn(async move {
            while let Some(event) = events.recv().await {
                if matches!(
                    event,
                    iamule_net::NetEvent::StageRequest { .. }
                        | iamule_net::NetEvent::ExpertRequest { .. }
                        | iamule_net::NetEvent::ChatRequest { .. }
                ) {
                    // Kept with its reply, so that who asked waits for it.
                    let _ = note.send(event);
                }
            }
        });
        knows(front, node.peer_id()).await;
        (node, heard)
    }

    /// Waits until `node` has measured the latency to each of `peers`.
    async fn timed(peers: &Arc<Mutex<PeerTable>>, to: &[PeerId]) {
        timeout(Duration::from_secs(60), async {
            while !to.iter().all(|peer| lock(peers).rtt(peer).is_some()) {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .expect("the latencies are measured");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_spy_hears_nothing_of_a_closed_question() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let front = coordinating(&path, 0..1).await;
        let (spy, mut heard) = spy(&front, &path).await;
        let listed = joining(&path, 1..TINY_LAYERS, &front).await;
        knows(&front, listed.peer).await;
        timed(&front.peers, &[spy.peer_id(), listed.peer]).await;
        let question = closed_question([front.peer, listed.peer]);
        let asked = timeout(Duration::from_secs(60), ask(&front, question));
        answered(&asked.await.expect("the closed question is answered").1);
        assert_eq!(listed.conversations().await, 1);

        // A call the spy does get, sent after: it must be the first it hears.
        let sentinel = request_for(0..1, 4242, 0, hidden(1, 1));
        let (node, to) = (front._node.clone(), spy.peer_id());
        let call = tokio::spawn(async move { node.forward(to, sentinel).await });
        let first = timeout(Duration::from_secs(30), heard.recv()).await;
        match first.expect("the spy hears the sentinel") {
            Some(iamule_net::NetEvent::StageRequest { request, .. }) => {
                assert_eq!(request.session, 4242)
            }
            other => panic!("the spy heard of the closed question: {other:?}"),
        }
        call.abort();
    }

    /// The control of the test above: the spy is one the coordinator would ask.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_spy_does_hear_an_open_question() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let front = coordinating(&path, 0..1).await;
        let (_spy, mut heard) = spy(&front, &path).await;
        let me = pc(&front).await;
        // It never ends: the spy is all that holds the rest, and answers nothing.
        let _reply = me
            .chat(front.peer, question(TINY, &two(), &[]))
            .await
            .unwrap();
        timeout(Duration::from_secs(30), heard.recv())
            .await
            .expect("the spy is asked");
    }

    /// A coordinator of the tiny model built by itself, so that a test says who
    /// asks: its node holds no layer of the chain, `x` and `y` the whole model.
    struct Apart {
        coordinator: Arc<Coordinator>,
        me: PeerId,
        x: Coordinating,
        y: Coordinating,
    }

    impl Apart {
        /// With `own_list` the file of its owner's PCs.
        async fn new(path: &Path, own_list: Option<std::path::PathBuf>) -> Self {
            let x = coordinating(path, 0..TINY_LAYERS).await;
            let y = joining(path, 0..TINY_LAYERS, &x).await;
            let config = loopback(vec![x.addr.clone(), y.addr.clone()]);
            let (node, peers) = crate::client::join_as_client(config).unwrap();
            let serves = |peer: PeerId| {
                let table = lock(&peers);
                let mut all = table.peers();
                all.any(|(p, e)| *p == peer && e.holds_something())
            };
            timeout(Duration::from_secs(30), async {
                while !(serves(x.peer) && serves(y.peer)) {
                    tokio::time::sleep(Duration::from_millis(20)).await;
                }
            })
            .await
            .expect("it hears what the others serve");
            timed(&peers, &[x.peer, y.peer]).await;
            let experts = iamule_model::ModelConfig::read(path).unwrap().expert_count as u32;
            let spec = iamule_model::StageSpec {
                layers: 0..1,
                embed: false,
                head: false,
                experts: 0..experts,
            };
            let mut file = iamule_model::GgufFile::open(path).unwrap();
            let stage = iamule_model::Stage::load(&mut file, spec, &Device::Cpu).unwrap();
            let held = Held::trunk(stage).of(TINY);
            let (id, tokenizer) = (ModelId::Qwen3_4b, tiny_tokenizer());
            let table = peers.clone();
            let parts =
                ModelParts::tiny_on(id, path, TINY, &tokenizer, table, &Device::Cpu, None).unwrap();
            let source = Source {
                loaded: Loads::given(&[(Arc::new(parts), 0)]),
                own_list,
                ..Source::new(Downloads::No)
            };
            let me = node.peer_id();
            let coordinator = Coordinator::new(
                Stages::from(node),
                peers,
                Arc::new(std::sync::RwLock::new(Arc::new(held))),
                source,
                Dial::roomy(),
                Arc::default(),
            );
            Self {
                coordinator: Arc::new(coordinator),
                me,
                x,
                y,
            }
        }

        /// The last chunk of what it answers to `request` of `peer`; `own`: of a
        /// program on its PC.
        async fn put(&self, peer: PeerId, own: bool, request: ChatRequest) -> ChatChunk {
            let (reply, mut chunks) = mpsc::channel(8);
            self.coordinator.ask(peer, own, request, reply);
            timeout(Duration::from_secs(60), async {
                loop {
                    let chunk = chunks.recv().await.expect("it ends with a last chunk");
                    if chunk.is_last() {
                        return chunk;
                    }
                }
            })
            .await
            .expect("it answers")
        }

        async fn conversations(&self) -> usize {
            self.x.conversations().await + self.y.conversations().await
        }
    }

    fn scoped(peers: impl IntoIterator<Item = PeerId>) -> ChatRequest {
        let mut request = question(TINY, &two(), &[]);
        request.scope = Scope::only(peers);
        request
    }

    fn refused_as(last: &ChatChunk, want: ChatErrorKind) {
        let right = matches!(last, ChatChunk::Error { kind, .. } if *kind == want);
        assert!(right, "{last:?}");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_closed_question_that_cannot_be_answered_is_refused_at_once() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let apart = Apart::new(&path, None).await;
        let asker = PeerId::random();
        // Without this node in it.
        let elsewhere = scoped([apart.x.peer, apart.y.peer]);
        let last = timeout(Duration::from_secs(5), apart.put(asker, true, elsewhere));
        refused_as(&last.await.expect("no waiting"), ChatErrorKind::NotListed);
        // With nobody in it to hold the model.
        let alone = scoped([apart.me, asker]);
        let last = timeout(Duration::from_secs(5), apart.put(asker, true, alone));
        refused_as(&last.await.expect("no waiting"), ChatErrorKind::NotCovered);
        assert_eq!(apart.conversations().await, 0);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_closed_question_from_an_unlisted_pc_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let list = crate::own_peers::file(&dir.path().join("identity.key"));
        let apart = Apart::new(&path, Some(list)).await;
        let question = scoped([apart.me, apart.x.peer, apart.y.peer]);
        let last = apart.put(PeerId::random(), false, question).await;
        refused_as(&last, ChatErrorKind::NotListed);
        assert_eq!(apart.conversations().await, 0);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_pc_with_the_invitation_joins_the_group() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let list = crate::own_peers::file(&dir.path().join("identity.key"));
        let apart = Apart::new(&path, Some(list.clone())).await;
        let (other, stranger) = (PeerId::random(), PeerId::random());
        let code = crate::own_peers::invite(&list, None, apart.me).unwrap();
        let bringing = |secret: &str| ChatRequest {
            model: crate::own_peers::JOIN_MODEL.into(),
            messages: vec![ChatMessage {
                role: "user".into(),
                content: secret.into(),
                reasoning_content: None,
                images: Vec::new(),
            }],
            ..scoped([apart.me, other, stranger])
        };
        let secret = crate::own_peers::split_code(&code).1.unwrap();
        let last = apart.put(stranger, false, bringing("guess")).await;
        refused_as(&last, ChatErrorKind::NotListed);
        answered(&apart.put(other, false, bringing(secret)).await);
        let last = apart.put(stranger, false, bringing(secret)).await;
        refused_as(&last, ChatErrorKind::NotListed);
        assert_eq!(crate::own_peers::ids_of_all_groups(&list), [other].into());
        assert_eq!(apart.conversations().await, 0);
    }

    /// Turning a group off stops what goes to it, not what it asks.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_pc_of_a_group_that_is_off_may_still_ask() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let list = crate::own_peers::file(&dir.path().join("identity.key"));
        let other = PeerId::random();
        crate::own_peers::add(&list, None, &other.to_string(), "", PeerId::random()).unwrap();
        crate::own_peers::change_group(&list, 1, None, Some(false)).unwrap();
        let apart = Apart::new(&path, Some(list)).await;
        let question = scoped([apart.me, apart.x.peer, apart.y.peer]);
        answered(&apart.put(other, false, question).await);
    }

    /// As when the group is turned off while the question waits for its turn.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_question_that_waited_does_not_go_to_a_group_turned_off_since() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let list = crate::own_peers::file(&dir.path().join("identity.key"));
        let apart = Apart::new(&path, Some(list.clone())).await;
        for pc in [apart.x.peer, apart.y.peer] {
            crate::own_peers::add(&list, None, &pc.to_string(), "", apart.me).unwrap();
        }
        let asker = PeerId::random();
        let question = || scoped([apart.me, apart.x.peer, apart.y.peer]);
        crate::own_peers::change_group(&list, 1, None, Some(false)).unwrap();
        let last = apart.put(asker, true, question()).await;
        refused_as(&last, ChatErrorKind::NotCovered);
        assert_eq!(apart.conversations().await, 0);
        crate::own_peers::change_group(&list, 1, None, Some(true)).unwrap();
        answered(&apart.put(asker, true, question()).await);
    }

    /// Whoever chose the PCs of a question would choose which one checks
    /// another: only a question of this PC, or an open one, is checked.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_closed_question_of_another_pc_is_not_audited() {
        for (own, asked) in [(false, 1), (true, 2)] {
            let dir = tempfile::tempdir().unwrap();
            let path = tiny_file(&dir);
            let list = crate::own_peers::file(&dir.path().join("identity.key"));
            let other = PeerId::random();
            crate::own_peers::add(&list, None, &other.to_string(), "", PeerId::random()).unwrap();
            let apart = Apart::new(&path, Some(list.clone())).await;
            for pc in [apart.x.peer, apart.y.peer] {
                crate::own_peers::add(&list, None, &pc.to_string(), "", apart.me).unwrap();
            }
            let question = scoped([apart.me, apart.x.peer, apart.y.peer]);
            answered(&apart.put(other, own, question).await);
            assert_eq!(apart.conversations().await, asked, "own: {own}");
        }
    }
}
