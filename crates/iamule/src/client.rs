//! A chat client of the network: this machine keeps the tokenizer, the
//! embedding, the LM head and what drafts (a small model of the same family,
//! or the model's own MTP layer); every transformer layer of the target runs
//! on other nodes, which never see the text.
//!
//! `iamule ask` and the OpenAI-compatible endpoint fall back on it when no node
//! can coordinate (and use it with `--local`); a node's coordinator answers with
//! its loop ([`Prepared::answer`]).

use std::cell::OnceCell;
use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail};
use candle_core::Device;
use iamule_model::{
    CHECKED_MAX, Continued, DraftVocab, GenStats, GgufFile, GreedyLm, LOOKUP_MAX, MediaRows,
    ModelConfig, Mtp, MtpDraft, MtpSource, NoDraft, Pace, PieceId, Reuse, SharedLm, Stage,
    StageSpec, media_ids,
};
use iamule_net::{ChatMessage, IMAGE_MARK, NodeConfig, NodeHandle, PeerId, Scope};
use tokio::sync::{Semaphore, oneshot};

use tokenizers::Tokenizer;

use crate::backends::VISION;
use crate::chain::{
    COVERAGE_WAIT, Chain, ChainFinder, Cooling, LeftOut, Missing, NO_CHAIN_ADVICE, NoChain,
    Uncovered, first_only,
};
use crate::conversation::{Conversation, Draft, Hidden, Live, Origin, Pool, align};
use crate::draft_vocab;
use crate::follow::{NetworkModel, turn_model};
use crate::image_encoder::{self, BadImage, ImageReader, MtmdEncoder, Places};
use crate::ladder::Ladder;
use crate::load_progress::{ReadSoFar, Telling};
use crate::local_gguf::Shelf;
use crate::manifest::Manifest;
use crate::models::{self, ModelFile, ModelId};
use crate::node::lock;
use crate::peers::PeerTable;
use crate::remote::{
    Hop, Recomputed, RemoteTarget, Restarts, Stages, Timing, TurnState, audit_of, hops,
};
use crate::store::{self, PieceStore, StoreSource};
use crate::transfers::Why;

/// How long a command looks for nodes before saying what is missing.
pub const DISCOVERY: Duration = Duration::from_secs(8);
/// Once a chain is possible, keep listening this long for closer nodes.
pub(crate) const SETTLE: Duration = Duration::from_millis(1500);
/// Draft tokens proposed while one call to the nodes is in flight.
const AHEAD: usize = 8;
/// Positions of a conversation the draft model follows. Its cache takes
/// ~114 KB a position on this machine (f16), so a longer conversation goes
/// without it, one token per call: slower, but within this machine's memory.
pub const DRAFT_POSITIONS: usize = 16_384;

/// Draft tokens to propose ahead in a conversation of `positions`.
fn drafting(positions: usize) -> usize {
    if positions > DRAFT_POSITIONS {
        0
    } else {
        AHEAD
    }
}

/// The most draft tokens the MTP layer proposes per call to the nodes (fewer or
/// none if they do not pay, as measured), unless the environment variable
/// `IAMULE_MTP_DRAFT` says otherwise (0: no MTP at all).
pub const MTP_DRAFT: usize = 2;

/// How a client drafts the tokens the nodes check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DraftKind {
    /// With a small model of the same family ([`ModelId::draft`]): this file.
    SmallModel(ModelFile<'static>),
    /// With the model's own MTP layer, this many tokens per call.
    Mtp(usize),
    /// Not at all: one token per call.
    None,
}

/// How a client of `model` drafts, the MTP proposing `mtp_draft` tokens per call.
pub fn draft_kind(model: ModelId, mtp_draft: usize) -> DraftKind {
    if let Some(file) = model.draft() {
        DraftKind::SmallModel(file)
    } else if model.mtp().is_some() && mtp_draft > 0 {
        DraftKind::Mtp(mtp_draft)
    } else {
        DraftKind::None
    }
}

/// How a client of `model` on this machine drafts: [`draft_kind`], as
/// `IAMULE_MTP_DRAFT` says.
fn draft_kind_here(model: ModelId) -> Result<DraftKind> {
    let mtp = mtp_draft(std::env::var("IAMULE_MTP_DRAFT").ok().as_deref())?;
    Ok(draft_kind(model, mtp))
}

/// Bytes of the head cut to `model`'s built-in draft vocabulary, one row per
/// id in the GGUF's type; `0` when it has no such vocabulary. The environment's
/// switches are assumed on: this is the memory a rung must reserve, before any
/// client runs here.
pub(crate) fn builtin_cut_head_bytes(model: ModelId) -> u64 {
    draft_vocab::builtin(model).map_or(0, |v| v.ids().len() as u64 * model.head_row_bytes())
}

/// Bytes of the copy of the head cut to the draft vocabulary that `load` makes
/// alongside the files: `0` when no draft runs here or no vocabulary is in use.
pub(crate) fn cut_head_bytes(model: ModelId) -> Result<u64> {
    if matches!(draft_kind_here(model)?, DraftKind::None) {
        return Ok(0);
    }
    Ok(if draft_vocab::here(model)?.is_some() {
        builtin_cut_head_bytes(model)
    } else {
        0
    })
}

/// `name`, the environment variable whose value is `var`: tokens per call to
/// the nodes, 0 (none) to [`CHECKED_MAX`] (a check of them and the token
/// before them stays row by row, so the text is the same as without); `default`
/// without it.
fn per_call(name: &str, var: Option<&str>, default: usize) -> Result<usize> {
    let Some(var) = var else {
        return Ok(default);
    };
    let expected =
        || format!("{name} is {var:?}: expected tokens per call, 0 (none) to {CHECKED_MAX}");
    let n: usize = var.trim().parse().with_context(expected)?;
    if n > CHECKED_MAX {
        bail!(expected());
    }
    Ok(n)
}

/// The MTP's draft tokens per call: `IAMULE_MTP_DRAFT` (its value `var`) or
/// [`MTP_DRAFT`].
fn mtp_draft(var: Option<&str>) -> Result<usize> {
    per_call("IAMULE_MTP_DRAFT", var, MTP_DRAFT)
}

/// Whether a conversation may audit one hop: unless `IAMULE_AUDIT` (its value
/// `var`) is `0`.
fn audit_enabled(var: Option<&str>) -> bool {
    var != Some("0")
}

/// The most tokens per call proposed from the conversation itself:
/// `IAMULE_LOOKUP` (its value `var`) or [`LOOKUP_MAX`].
fn lookup_max(var: Option<&str>) -> Result<usize> {
    per_call("IAMULE_LOOKUP", var, LOOKUP_MAX)
}

/// One turn of a conversation.
#[derive(Debug, Clone, PartialEq)]
pub struct Message {
    /// `system`, `user` or `assistant`.
    pub role: String,
    pub content: String,
    pub reasoning_content: Option<String>,
    /// The pictures of the message as sent, one for each `IMAGE_MARK` of `content`.
    pub images: Vec<Arc<[u8]>>,
}

/// As a question to a coordinator carries it.
impl From<&Message> for ChatMessage {
    fn from(m: &Message) -> Self {
        ChatMessage {
            role: m.role.clone(),
            content: m.content.clone(),
            reasoning_content: m.reasoning_content.clone(),
            images: m.images.clone(),
        }
    }
}

impl From<ChatMessage> for Message {
    fn from(m: ChatMessage) -> Self {
        Message {
            role: m.role,
            content: m.content,
            reasoning_content: m.reasoning_content,
            images: m.images,
        }
    }
}

pub struct Completion {
    pub text: String,
    /// The model that wrote it.
    pub model: ModelId,
    pub prompt_tokens: usize,
    /// Tokens of the prompt the nodes held already from earlier turns.
    pub reused: usize,
    pub stats: GenStats,
    /// Whether the model ended its answer, rather than running out of tokens.
    pub finished: bool,
    /// The nodes that ran the layers at the end of the answer, in order.
    pub chain: Vec<Hop>,
    /// Times the chain had to be chosen again during the answer.
    pub rebuilds: usize,
    /// Why the prompt was computed in full; `None` if the nodes held part of it.
    pub recomputed: Option<Recomputed>,
    /// Whether the node answered it whole, with llama.cpp.
    pub whole: bool,
    /// Where the time of its calls went; each hop's calls only if asked for
    /// ([`Prepared::measured`]).
    pub timing: Box<Timing>,
}

impl Completion {
    /// Why the prompt was computed in full, in words to end a line with, and
    /// how many times the chain was chosen again; empty if it was not.
    pub fn recomputed_note(&self) -> String {
        match (self.recomputed, self.rebuilds) {
            (None, _) => String::new(),
            (Some(why), 0) => format!("; computed in full: {why}"),
            (Some(why), n) => format!("; computed again ({n}): {why}"),
        }
    }
}

/// A chain taken from the pool is only worth going on with if it avoids the
/// nodes a new chain would leave out: the turn would fail again at them.
fn avoids(chain: &[Hop], left_out: &HashSet<LeftOut>) -> bool {
    !chain
        .iter()
        .any(|hop| left_out.contains(&LeftOut::Node(hop.peer)))
}

/// The conversation `prompt` goes on, taken out of `pool`, unless its chain
/// passes through a node of `left_out`: then it is dropped and the caller builds
/// a new chain.
fn take_avoiding<C: Live>(
    pool: &mut Pool<C>,
    owner: Origin,
    prompt: &[u32],
    left_out: &HashSet<LeftOut>,
    chain: impl Fn(&C) -> &[Hop],
) -> Option<C> {
    pool.take(owner, prompt)
        .filter(|c| avoids(chain(c), left_out))
}

/// The store of `model`'s pieces in its default place.
pub(crate) fn default_store(model: ModelId) -> Result<PieceStore> {
    PieceStore::open(store::pieces_dir(model), Manifest::builtin(model))
}

/// Makes sure piece `id` is in `store` ([`ensure_pieces`] for one piece).
pub(crate) fn ensure_piece(
    store: &PieceStore,
    id: PieceId,
    what: &str,
    assume_yes: bool,
) -> Result<bool> {
    ensure_pieces(store, &[id], what, assume_yes)
}

/// The pieces a client reads to embed tokens: the ends plus, for a model with
/// per-layer token embeddings, every piece of that table.
pub(crate) fn embedding_pieces(manifest: &Manifest) -> Vec<PieceId> {
    std::iter::once(PieceId::Ends)
        .chain(manifest.ple_pieces())
        .collect()
}

/// Makes sure every piece of `ids` is in `store`: an exact local copy of the
/// GGUF is tried first, and otherwise what is missing is downloaded and
/// verified after one question on the console; `what` names them. Answers
/// whether they are all there: `false` if the user declined.
pub(crate) fn ensure_pieces(
    store: &PieceStore,
    ids: &[PieceId],
    what: &str,
    assume_yes: bool,
) -> Result<bool> {
    let manifest = store.manifest();
    let absent = || -> Vec<&PieceId> { ids.iter().filter(|id| !store.has(id)).collect() };
    if !absent().is_empty() {
        // An exact GGUF on this PC brings the pieces with no network request.
        let _ = store.import_local(Some(ids));
    }
    let missing = absent();
    if missing.is_empty() {
        return Ok(true);
    }
    let mut bytes = 0;
    for id in &missing {
        let entry = manifest
            .piece(id)
            .with_context(|| format!("the manifest has no {} piece", id.key()))?;
        bytes += entry.bytes();
    }
    eprintln!(
        "IAMule needs to download {what} of {} ({}) into {}.",
        manifest.model,
        models::human(bytes),
        store.dir().display()
    );
    if !assume_yes && !models::confirm("Download now? [Y/n] ")? {
        return Ok(false);
    }
    for id in missing {
        store
            .fetch(id)
            .with_context(|| format!("downloading {what} of the model"))?;
    }
    eprintln!("  done, verified");
    Ok(true)
}

/// The first and last step of `model` (token table, final norm and LM head),
/// which stay on the client: the `ends` piece of the model's store, downloaded
/// and verified on first use. `None` if the user declined the download.
pub fn load_ends(model: ModelId, assume_yes: bool) -> Result<Option<(Stage, ModelConfig)>> {
    // On the GPU, if this machine has one.
    let device = iamule_model::stage_device()?;
    load_ends_on(&default_store(model)?, assume_yes, &device, &mut |_| {})
}

/// [`load_ends`] from `store`, onto `device`, telling `tell` the bytes read so far.
fn load_ends_on(
    store: &PieceStore,
    assume_yes: bool,
    device: &Device,
    tell: &mut (dyn FnMut(u64) + Send),
) -> Result<Option<(Stage, ModelConfig)>> {
    let what = "the first and last step";
    let pieces = embedding_pieces(store.manifest());
    if !ensure_pieces(store, &pieces, what, assume_yes)? {
        return Ok(None);
    }
    let layout = store.manifest().layout(&store.headers()?)?;
    let config = ModelConfig::from_metadata(&layout.metadata)?;
    let spec = StageSpec {
        layers: 0..0,
        embed: true,
        head: true,
        experts: 0..0,
    };
    let mut source = StoreSource::new(store, &layout).telling(tell);
    let ends = Stage::load(&mut source, spec, device)?;
    Ok(Some((ends, config)))
}

/// The MTP layer of `model`, which drafts for it, onto `device` (that of the ends
/// it uses): the `mtp` piece of `store`, downloaded and verified on first use.
/// `None` if the user declined the download.
fn load_mtp(
    store: &PieceStore,
    assume_yes: bool,
    device: &Device,
    tell: &mut dyn FnMut(u64),
) -> Result<Option<Mtp>> {
    let what = "the layer that guesses ahead (MTP)";
    if !ensure_piece(store, PieceId::Mtp, what, assume_yes)? {
        return Ok(None);
    }
    let manifest = store.manifest();
    let layout = manifest.layout(&store.headers()?)?;
    let config = ModelConfig::from_metadata(&layout.metadata)?;
    let tensors = manifest.mtp_tensors(&store.mtp_headers()?)?;
    let piece = store.read_telling(&PieceId::Mtp, tell)?;
    // The MTP is the block after the model's last.
    let layer = config.num_layers as u32;
    let mut source = MtpSource::new(&piece, &tensors, layer, &layout.metadata)?;
    Ok(Some(Mtp::load(&mut source, &config, device)?))
}

/// The tokenizer of `model`, from `dir` (the models' directory).
pub fn load_tokenizer(model: ModelId) -> Result<Tokenizer> {
    Tokenizer::from_file(crate::models_dir::locate(&model.tokenizer()))
        .map_err(|e| anyhow!("loading the tokenizer: {e}"))
}

/// The token ids of `text`.
pub fn tokenize(tokenizer: &Tokenizer, text: &str) -> Result<Vec<u32>> {
    Ok(tokenizer
        .encode(text, false)
        .map_err(|e| anyhow!("tokenizing: {e}"))?
        .get_ids()
        .to_vec())
}

/// Each piece of `text` between its pictures, the marks of a picture written
/// around it.
pub(crate) fn written_pieces(text: &str) -> impl Iterator<Item = String> + '_ {
    let [start, end, ..] = VISION_MARKS;
    let mut pieces = text.split(IMAGE_MARK).enumerate().peekable();
    std::iter::from_fn(move || {
        let (at, piece) = pieces.next()?;
        let before = if at > 0 { end } else { "" };
        let after = if pieces.peek().is_some() { start } else { "" };
        Some(format!("{before}{piece}{after}"))
    })
}

/// The tokens that end an answer of `model`.
pub fn eos_tokens(tokenizer: &Tokenizer, model: ModelId) -> Vec<u32> {
    let ends: &[&str] = match model {
        model if model.is_glm() => &["<|endoftext|>", "<|user|>", "<|observation|>"],
        // Its end of sentence and its `eod_token_id`.
        ModelId::Hy3 => &["<｜hy_eos:opensource｜>", "<｜hy_place▁holder▁no▁8｜>"],
        // The three tokens llama.cpp stops at: end of turn, end of text, and the
        // start of a tool response (the model hands the turn to the tool).
        model if model.is_gemma() => &["<turn|>", "<eos>", "<|tool_response>"],
        ModelId::GptOss20b => &["<|return|>", "<|end|>", "<|call|>"],
        // Its two `eos_token_id`.
        ModelId::MiniCpm5_15bA2_5b => &["</s>", "<|im_end|>"],
        // End of turn and end of text; `<|eom|>` only separates the messages of a turn.
        ModelId::MuseGlimmer15_30b => &["<|eot|>", "<|end_of_text|>"],
        // Its end of sentence and the end of a chat turn (`eos_token_id` 2 and 200001).
        ModelId::MaxwellV1Flash => &["</s>", "<|maxwell_end|>"],
        _ => &["<|im_end|>", "<|endoftext|>"],
    };
    ends.iter()
        .filter_map(|t| tokenizer.token_to_id(t))
        .collect()
}

/// The text of an answer's `tokens`, without control marks. MiniCPM5's
/// tokenizer holds the marks of a call (`<function`, `<param`) as special
/// tokens: of its marks only those that end the answer are left out.
fn answer_text(
    tokenizer: &Tokenizer,
    model: ModelId,
    eos: &[u32],
    tokens: &[u32],
) -> tokenizers::Result<String> {
    if model != ModelId::MiniCpm5_15bA2_5b {
        return tokenizer.decode(tokens, true);
    }
    let kept: Vec<u32> = (tokens.iter().copied())
        .filter(|token| !eos.contains(token))
        .collect();
    tokenizer.decode(&kept, false)
}

/// A random session id: no other client is likely to pick it, and no peer can
/// guess it to reach another client's cache on a node.
pub fn new_session() -> u64 {
    getrandom::u64().expect("the system's random source works")
}

/// What a client is told while it waits for the nodes to cover the model.
fn coverage_note(missing: &Missing, assembling: bool) -> String {
    let taking = if assembling {
        " (nodes are taking them)"
    } else {
        ""
    };
    format!("waiting for nodes to cover the model: {missing}{taking}")
}

/// What a user is told when the nodes do not cover the model.
pub fn no_chain(missing: &Missing, connected: usize) -> anyhow::Error {
    Uncovered(format!(
        "the reachable nodes do not serve the whole model: {missing} ({connected} node{} \
         connected).{NO_CHAIN_ADVICE}",
        if connected == 1 { "" } else { "s" }
    ))
    .into()
}

/// Tokens of answer when a request does not say how many.
pub const DEFAULT_MAX_TOKENS: usize = 1024;

/// The parts of a model a turn goes with could not be loaded (its files, or a
/// download of them refused): the trouble is this machine's, not the request's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Unloaded(pub ModelId);

impl std::fmt::Display for Unloaded {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "cannot load {}", self.0)
    }
}

/// This machine lacks a part of the model that asking takes, and may not download it:
/// the API says so with its own `code`.
#[derive(Debug)]
pub struct NotDownloaded(pub String);

impl std::fmt::Display for NotDownloaded {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for NotDownloaded {}

/// What `e` says if it means the conversation does not fit, in the model's
/// context or in a node's memory for it.
pub fn unfit(e: &anyhow::Error) -> Option<String> {
    if let Some(exceeded) = e.downcast_ref::<ContextExceeded>() {
        return Some(exceeded.to_string());
    }
    if let Some(too_long) = e.downcast_ref::<ContextTooLong>() {
        return Some(too_long.to_string());
    }
    let room = e.downcast_ref::<crate::remote::NoRoom>()?;
    Some(room.to_string())
}

/// A coordinator refused the question: the conversation does not fit, in the
/// model's context or in the chain's memory for it. It says so as OpenAI does.
#[derive(Debug)]
pub struct ContextTooLong(pub String);

impl std::fmt::Display for ContextTooLong {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ContextTooLong {}

/// A request that does not fit in the model's context, said as OpenAI says
/// it: agents recognise it and shorten the conversation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContextExceeded {
    pub limit: usize,
    pub prompt: usize,
    pub requested: usize,
}

impl std::fmt::Display for ContextExceeded {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "This model's maximum context length is {} tokens. However, you requested {} \
             tokens ({} in the messages, {} in the completion). Please reduce the length of \
             the messages or completion.",
            self.limit,
            self.prompt + self.requested,
            self.prompt,
            self.requested
        )
    }
}

impl std::error::Error for ContextExceeded {}

/// The tokens of answer a prompt of `prompt` tokens gets in a context of
/// `limit`: as many as `requested`, or by default as many as fit up to
/// [`DEFAULT_MAX_TOKENS`]. A prompt that leaves no room for one token never fits.
pub fn fit(
    prompt: usize,
    requested: Option<usize>,
    limit: usize,
) -> Result<usize, ContextExceeded> {
    let room = limit.saturating_sub(prompt);
    let wanted = requested.unwrap_or(DEFAULT_MAX_TOKENS.min(room));
    if room == 0 || wanted > room {
        return Err(ContextExceeded {
            limit,
            prompt,
            requested: wanted.max(1),
        });
    }
    Ok(wanted)
}

/// How a turn drafts: never when `alone` (a small model drafting on the GPU
/// beside every layer of the chain, see [`Prepared::answer`]), plain first when
/// the draft is on a GPU other work computes on too, else up to `most` draft
/// tokens per call, or fewer or none as measured during the turn.
fn pace(alone: bool, on_gpu: bool, most: usize) -> Pace {
    if alone {
        Pace::Fixed(0)
    } else if on_gpu {
        Pace::MeasuredPlainFirst(most)
    } else {
        Pace::Measured(most)
    }
}

/// The bytes to keep for the draft's cache in a turn that drafts as `pace` says, its
/// small model's cache taking `draft` at most: none when the draft is never called
/// (`Pace::Fixed(0)`, as for a node's coordinator over its own whole chain on the GPU).
fn draft_room_bytes(pace: Pace, draft: u64) -> u64 {
    if pace == Pace::Fixed(0) { 0 } else { draft }
}

/// Keeps room for a turn's draft cache while the turn runs: called once the turn knows
/// how it drafts, with the bytes the draft's cache may take (0 if it does not draft);
/// what it answers keeps that room until dropped.
pub(crate) type DraftRoom = Box<dyn FnOnce(u64) -> Box<dyn Send> + Send>;

/// A conversation as the model reads it: its tokens and the pictures among them.
#[derive(Clone)]
pub(crate) struct Prompt {
    pub tokens: Vec<u32>,
    /// The text `tokens` were made from, a mark where each picture goes.
    text: String,
    pub media: Arc<MediaRows>,
}

/// This machine cannot read images for the model.
#[derive(Debug)]
pub struct CannotSee(pub ModelId);

impl std::fmt::Display for CannotSee {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "this machine cannot read images for {}", self.0)
    }
}

impl std::error::Error for CannotSee {}

/// A conversation tokenized and checked by [`ChatClient::prepare`].
pub struct Prepared {
    /// The model that answers it.
    parts: Arc<ModelParts>,
    origin: Origin,
    prompt: Prompt,
    /// The conversation it goes on, once taken: see [`Prepared::holding_its_chat`].
    chat: Option<Chat>,
    last_message: usize,
    max_tokens: usize,
    /// Whether the conversation moved to this model from another.
    moved: bool,
    /// Following the network: its messages and the tokens of answer asked for,
    /// to answer it again with another model if the network moves during it.
    again: Option<(Messages, Option<usize>)>,
    /// The model answering it: [`Prepared::model`], or the network's if the
    /// turn goes again with it (see [`ChatClient::complete`]).
    answering: Arc<Mutex<ModelId>>,
    /// Where a coordinator keeps room for its draft's cache, if it does.
    draft_room: Option<DraftRoom>,
    /// Hears that the turn reads the conversation again.
    restarts: Option<Restarts>,
    /// Whether its [`Completion::timing`] keeps every call to every hop.
    measured: bool,
    /// Whether another node checks a hop of its chain.
    audit: bool,
}

impl Prepared {
    /// The same, telling `restarts` each time it starts over.
    pub(crate) fn telling_restarts(self, restarts: Restarts) -> Self {
        Self {
            restarts: Some(restarts),
            ..self
        }
    }

    /// The same, keeping the time of every call to every node of the chain.
    pub(crate) fn measured(self) -> Self {
        Self {
            measured: true,
            ..self
        }
    }

    /// The same, keeping room for its draft's cache with `room` while it is answered.
    pub(crate) fn keeping_draft_room(self, room: DraftRoom) -> Self {
        Self {
            draft_room: Some(room),
            ..self
        }
    }

    /// The model that answers it, as prepared.
    #[cfg(test)]
    pub fn model(&self) -> ModelId {
        self.parts.id
    }

    /// The same, with no node checking another's calls: for a question whose
    /// scope was chosen by someone who could so choose the checker, and set it
    /// against a third PC.
    pub(crate) fn unaudited(self) -> Self {
        Self {
            audit: false,
            ..self
        }
    }

    /// The same, holding from now on the conversation kept from an earlier turn that it goes
    /// on, if any: out of the pool, nothing that makes room forgets it.
    pub(crate) fn holding_its_chat(self) -> Self {
        let chat = self.parts.pooled(self.origin.clone(), &self.prompt.tokens);
        Self { chat, ..self }
    }

    /// Bytes the llama.cpp session of the conversation it holds takes on the GPU.
    pub(crate) fn seat_bytes(&self) -> u64 {
        (self.chat.as_ref()).map_or(0, |chat| chat.target.inner.seat_bytes())
    }

    /// Tokens of its prompt.
    pub(crate) fn prompt_tokens(&self) -> usize {
        self.prompt.tokens.len()
    }

    /// Positions its conversation reaches at most: its prompt and its answer.
    pub(crate) fn positions(&self) -> usize {
        self.prompt.tokens.len() + self.max_tokens
    }

    /// The model answering it, as it is when read: the one prepared, or the
    /// network's if the turn went again with it before a word of its answer.
    pub fn answering(&self) -> Arc<Mutex<ModelId>> {
        self.answering.clone()
    }

    /// Whether the conversation moved to its model from another, starting again.
    #[cfg(test)]
    pub fn moved(&self) -> bool {
        self.moved
    }

    /// Answers it once, the chain's calls going through `stages`: the loop of
    /// [`ChatClient::complete`], which a node's coordinator runs too. A
    /// conversation answered before goes on where it was, along the same chain;
    /// a new one waits up to `coverage` for the nodes to cover the model, and
    /// `new_chain` hears the chain it takes. `on_text` receives the answer as
    /// it grows, and answers whether the conversation goes on after this turn:
    /// once it says no, its conversation is not kept for the next. `taken` is
    /// left as it was if the turn failed before the nodes took it. `on_wait`
    /// hears what a new conversation waits for while the nodes cover the model,
    /// every few seconds.
    pub(crate) async fn answer(
        self,
        stages: &Stages,
        coverage: Duration,
        on_text: &mut impl FnMut(&str) -> bool,
        taken: &mut Option<oneshot::Sender<()>>,
        new_chain: impl FnOnce(&ModelParts, &Chain),
        on_wait: &mut (dyn FnMut(&str) + Send),
    ) -> Result<Completion> {
        let Prepared {
            parts,
            origin,
            prompt,
            chat,
            last_message,
            max_tokens,
            moved,
            again: _,
            answering: _,
            draft_room,
            restarts,
            measured,
            audit,
        } = self;
        let Prompt {
            tokens: prompt,
            media,
            ..
        } = prompt;
        // With pictures nothing proposes tokens: what does reads their ids.
        let sees = !media.is_empty();
        // Lookups in the conversation run no model, so they go whatever drafts
        // (or nothing does: a node's coordinator on the GPU over itself). Models that
        // roll back inside the marks window of their last call
        // (`ModelId::rolls_back`) run lookup: a rejected proposal either rolls
        // the caches back or, beyond the window, replays from the start
        // (`Conversation::keep_prefix`). The models with Mamba2 blocks and
        // Inkling-2-Mini keep no marks, so they go with lookup 0.
        let lookup = if parts.id.rolls_back() && !sees {
            lookup_max(std::env::var("IAMULE_LOOKUP").ok().as_deref())?
        } else {
            0
        };
        // Nothing of the turn reaches a PC outside the question's scope.
        let stages = &stages.within(&origin.scope);
        // A cached chain through a node that has just failed would fail the
        // turn as well: drop it and wait for a chain that avoids that node.
        let mut chat = match chat.or_else(|| parts.pooled(origin.clone(), &prompt)) {
            Some(chat) => chat,
            None => {
                let (chat, chain) = parts
                    .new_chat(stages, coverage, moved, origin, on_wait)
                    .await?;
                new_chain(&parts, &chain);
                chat
            }
        };
        // A conversation kept from an earlier turn may hold stages without the whole model
        // that loaded since (or with one let go).
        chat.target.inner.stages = stages.clone();
        if !audit {
            chat.target.inner.audit = None;
            chat.target.inner.audited = false;
        }
        chat.target.inner.timing = Timing::logging(measured);
        chat.target.inner.turn.tell_when_taken(taken.take());
        chat.target.inner.turn.tell_restarts(restarts);
        chat.target.inner.media = media;
        if sees {
            chat.draft = Drafter::None;
            chat.target.inner.mtp = None;
        }
        // A small model drafting on the GPU that also runs every layer of the chain
        // (a node's coordinator over itself) costs about as much per token as the
        // layers, and the two take turns there: drafting makes the answer several
        // times slower (Qwen3-4B on an RTX 3060 Ti: 12 tok/s against 59 without).
        // Anywhere else whether drafting pays is measured during the turn: a draft
        // on a GPU another process computes on too (`ask --local` beside this PC's
        // node: 31 tok/s against ~56 without) or on a slow CPU may not.
        // A node answering whole in llama.cpp has no use for a small model either.
        let alone = parts.draft.on_gpu() && stages.all_own(&chat.target.inner.chain);
        let pace = if sees || chat.target.inner.runs_whole() {
            Pace::Fixed(0)
        } else {
            pace(
                alone,
                parts.draft.on_gpu(),
                parts.draft.ahead(prompt.len() + max_tokens),
            )
        };
        let draft = parts.draft_cache_bytes(prompt.len() + max_tokens);
        let _draft_room = draft_room.map(|keep| keep(draft_room_bytes(pace, draft)));
        let tokenizer = &parts.tokenizer;
        // Glimmer's answer is several messages, apart only by marks: what its
        // prompt leaves written of the first one says how to read it.
        let opening =
            (parts.id == ModelId::MuseGlimmer15_30b).then(|| glimmer_left_open(&prompt).to_vec());
        let mut sent = 0;
        let mut sent_tokens = 0;
        let mut text = String::new();
        let mut keep = true;
        // On an error the conversation is dropped: what its nodes hold is unknown.
        let turn = chat
            .turn(
                &prompt,
                last_message,
                max_tokens,
                pace,
                lookup,
                &parts.eos,
                |tokens| {
                    // Once the receiver said to stop, later tokens were never
                    // sent: freezing here keeps the next turn on what it saw.
                    if !keep {
                        return;
                    }
                    sent_tokens = tokens.len();
                    // Decode everything so far and pass on what is new; a trailing
                    // replacement character is half of a multi-byte character, so wait.
                    let decoded = match &opening {
                        Some(opening) => {
                            glimmer_visible(opening, tokens, |ids| tokenizer.decode(ids, false))
                        }
                        None => answer_text(tokenizer, parts.id, &parts.eos, tokens),
                    };
                    let Ok(decoded) = decoded else {
                        return;
                    };
                    if !decoded.ends_with('\u{fffd}')
                        && decoded.len() > sent
                        && decoded.is_char_boundary(sent)
                    {
                        keep &= on_text(&decoded[sent..]);
                        sent = decoded.len();
                        text = decoded;
                    }
                },
            )
            .await
            .inspect_err(|_| *taken = chat.target.inner.turn.untold())?;
        // The conversation may be kept for later turns: none of them tells this one.
        chat.target.inner.turn.tell_restarts(None);
        // Said in the text itself: a node that relays it needs to know nothing.
        if turn.looped && keep {
            keep &= on_text(iamule_control::LOOPING_NOTE);
            text.push_str(iamule_control::LOOPING_NOTE);
        }
        let completion = Completion {
            text,
            model: parts.id,
            prompt_tokens: prompt.len(),
            reused: turn.reused,
            // A loop cut short is an answer ended, not one out of tokens.
            finished: turn.looped || turn.tokens.last().is_some_and(|t| parts.eos.contains(t)),
            stats: turn.stats,
            chain: chat.target.inner.chain.clone(),
            rebuilds: turn.rebuilds,
            recomputed: turn.recomputed,
            whole: chat.target.inner.answered_whole(),
            timing: Box::new(std::mem::take(&mut chat.target.inner.timing)),
        };
        tracing::info!(
            tokens = completion.stats.tokens,
            tok_s = completion.stats.tokens_per_sec(),
            calls = completion.stats.target_calls,
            drafted = completion.stats.drafted,
            accepted = completion.stats.accepted,
            looked_up = completion.stats.looked_up,
            looked_up_accepted = completion.stats.looked_up_accepted,
            "answered a turn"
        );
        if !keep && sent_tokens > 0 {
            // A stop text cut the answer: keep the conversation, but only the
            // prefix the client saw, not the tokens generated after it.
            chat.keep_prefix(prompt.len() + sent_tokens);
        }
        if keep || sent_tokens > 0 {
            // The turn is over but the conversation goes on: its nodes give back
            // the room they reserved for it instead of holding it for a minute.
            chat.target.inner.turn_over(true);
            // The next turn brings its own.
            chat.target.inner.media = Default::default();
            lock(&parts.pool).put(chat);
        }
        Ok(completion)
    }
}

/// Requests a client answers at once; the others wait their turn.
pub const MAX_PARALLEL: usize = 4;

/// A conversation of this client: its chain of nodes and its draft, each with
/// the conversation in its cache.
type Chat = Conversation<RemoteTarget, Drafter>;

/// A conversation's draft, with its own cache: the small model, the model's
/// MTP layer (which the conversation's [`RemoteTarget`] hands the chain's
/// states), or nothing, and then the conversation never asks for drafts.
// The model is the usual draft; boxing it would add an allocation to every token.
#[allow(clippy::large_enum_variant)]
pub enum Drafter {
    None,
    Model(SharedLm),
    Hidden(Hidden<MtpDraft>),
}

impl Drafter {
    /// Bytes its cache takes on this machine.
    fn cache_bytes(&self) -> u64 {
        match self {
            Drafter::None => 0,
            Drafter::Model(draft) => draft.cache_bytes(),
            Drafter::Hidden(draft) => lock(&draft.0).cache_bytes(),
        }
    }
}

impl Draft for Drafter {
    fn reuse(&self, common: usize, held: Reuse, prompt: usize) -> Reuse {
        match self {
            Drafter::None => NoDraft.reuse(common, held, prompt),
            Drafter::Model(draft) => draft.reuse(common, held, prompt),
            Drafter::Hidden(draft) => draft.reuse(common, held, prompt),
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn continue_stream<T: GreedyLm>(
        &mut self,
        target: &mut T,
        prompt: &[u32],
        reuse: Reuse,
        max_new: usize,
        pace: Pace,
        lookup: usize,
        eos: &[u32],
        on_tokens: impl FnMut(&[u32]),
    ) -> Result<Continued> {
        match self {
            Drafter::None => {
                NoDraft
                    .continue_stream(
                        target,
                        prompt,
                        reuse,
                        max_new,
                        Pace::Fixed(0),
                        lookup,
                        eos,
                        on_tokens,
                    )
                    .await
            }
            Drafter::Model(draft) => {
                draft
                    .continue_stream(target, prompt, reuse, max_new, pace, lookup, eos, on_tokens)
                    .await
            }
            Drafter::Hidden(draft) => {
                draft
                    .continue_stream(target, prompt, reuse, max_new, pace, lookup, eos, on_tokens)
                    .await
            }
        }
    }
}

/// What a client's conversations draft with, shared by all of them (each has
/// a cache of its own).
enum DraftSource {
    None,
    Model(Arc<Stage>),
    /// The MTP layer and the model's ends it uses, on the same device; it
    /// proposes `k` tokens per call.
    Mtp {
        mtp: Arc<Mtp>,
        ends: Arc<Stage>,
        k: usize,
    },
}

impl DraftSource {
    /// A conversation's own draft.
    fn drafter(&self) -> Drafter {
        match self {
            DraftSource::None => Drafter::None,
            DraftSource::Model(draft) => Drafter::Model(SharedLm::new(draft.clone())),
            DraftSource::Mtp { mtp, ends, .. } => Drafter::Hidden(Hidden(Arc::new(Mutex::new(
                MtpDraft::new(mtp.clone(), ends.clone()),
            )))),
        }
    }

    /// Whether it drafts with a small model on a GPU (the MTP, one layer, costs
    /// little next to the model's and keeps drafting).
    fn on_gpu(&self) -> bool {
        matches!(self, DraftSource::Model(stage) if !stage.device().is_cpu())
    }

    /// The most draft tokens per call in a conversation of `positions`.
    fn ahead(&self, positions: usize) -> usize {
        match self {
            DraftSource::None => 0,
            DraftSource::Model(_) => drafting(positions),
            DraftSource::Mtp { k, .. } => *k,
        }
    }
}

impl Live for Chat {
    fn owner(&self) -> Origin {
        Origin {
            asker: self.target.inner.asker,
            session: self.target.inner.conversation,
            scope: self.target.inner.stages.scope().clone(),
        }
    }

    fn tokens(&self) -> &[u32] {
        Conversation::tokens(self)
    }

    fn last_message(&self) -> usize {
        Conversation::last_message(self)
    }

    fn bytes(&self) -> u64 {
        self.draft.cache_bytes() + self.target.inner.seat_bytes()
    }
}

/// Whether a client may download what a model needs on this machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Downloads {
    /// After asking on the console, each time.
    Ask,
    /// Without asking: `-y`, or the user agreed once for all.
    Yes,
    /// Never: a model whose parts are not on this machine fails the request.
    No,
}

impl Downloads {
    /// Without asking if `allowed`, or else never.
    pub fn allowed(allowed: bool) -> Self {
        if allowed {
            Downloads::Yes
        } else {
            Downloads::No
        }
    }

    /// Without asking with `-y` (`assume_yes`), or else asking.
    pub fn asking(assume_yes: bool) -> Self {
        if assume_yes {
            Downloads::Yes
        } else {
            Downloads::Ask
        }
    }
}

/// One thing a client of a model needs on this machine ([`needed`]).
pub struct Needed {
    /// A file (its tokenizer, a small draft model) by name, or a piece of the
    /// model's store (its ends, its MTP) as `model piece`.
    pub name: String,
    pub bytes: u64,
    /// Whether this machine has it.
    pub here: bool,
    /// Whether a GGUF of the model holds it: cut from it, not downloaded.
    pub in_gguf: bool,
}

/// The files (tokenizer, small draft) and pieces (ends, MTP) a client of
/// `model` keeps on this machine: the one place that decides it.
pub fn client_parts(model: ModelId) -> Result<(Vec<ModelFile<'static>>, Vec<PieceId>)> {
    let mut files = vec![model.tokenizer()];
    let mut pieces = embedding_pieces(Manifest::builtin(model));
    match draft_kind_here(model)? {
        DraftKind::SmallModel(file) => files.push(file),
        DraftKind::Mtp(_) => pieces.push(PieceId::Mtp),
        DraftKind::None => {}
    }
    Ok((files, pieces))
}

/// What this machine needs to be a client of `model`, its pieces in `store`.
pub fn needed(model: ModelId, store: &PieceStore) -> Result<Vec<Needed>> {
    let (files, pieces) = client_parts(model)?;
    let missing = models::missing_in(crate::models_dir::folders(), &files);
    let mut needed: Vec<Needed> = (files.iter())
        .map(|f| Needed {
            name: f.name.to_string(),
            bytes: f.size,
            here: !missing.iter().any(|m| m.name == f.name),
            in_gguf: false,
        })
        .collect();
    let manifest = store.manifest();
    // The PLE table's pieces count as one: it is downloaded whole.
    let (table, single): (Vec<&PieceId>, Vec<&PieceId>) =
        pieces.iter().partition(|id| matches!(id, PieceId::Ple(_)));
    for id in single {
        let entry = (manifest.piece(id))
            .with_context(|| format!("the manifest has no {} piece", id.key()))?;
        needed.push(Needed {
            name: format!("{model} {}", id.key()),
            bytes: entry.bytes(),
            here: store.has(id),
            // The MTP is the one piece a GGUF does not hold.
            in_gguf: !matches!(id, PieceId::Mtp),
        });
    }
    if !table.is_empty() {
        let bytes = (table.iter())
            .map(|id| manifest.piece(id).map_or(0, |entry| entry.bytes()))
            .sum();
        needed.push(Needed {
            name: format!("{model} ple"),
            bytes,
            here: table.iter().all(|id| store.has(id)),
            in_gguf: true,
        });
    }
    Ok(needed)
}

/// [`needed`], after cutting what a GGUF on `shelf` holds, which is not downloaded. One
/// that cannot be read leaves the pieces lacking.
fn needed_after_import(model: ModelId, store: &PieceStore, shelf: &Shelf) -> Result<Vec<Needed>> {
    let pieces = client_parts(model)?.1;
    let why = Why::client();
    let _ = store.import_local_on(Some(&pieces), Some(&why), shelf, &AtomicBool::new(false));
    needed(model, store)
}

/// What this machine lacks to be a client of `model` ([`needed`]), each with its size.
pub fn lacking(model: ModelId) -> Result<Vec<(String, u64)>> {
    Ok((needed(model, &default_store(model)?)?.into_iter())
        .filter(|n| !n.here)
        .map(|n| (n.name, n.bytes))
        .collect())
}

/// The small draft model ([`models::DRAFT`], the only one), while some model
/// drafts with it: the models that do (the Qwen rungs) share it.
#[derive(Default)]
pub(crate) struct SmallDraft(Mutex<Weak<Stage>>);

impl SmallDraft {
    /// The small model, if some model loaded it already.
    fn cached(&self) -> Option<Arc<Stage>> {
        lock(&self.0).upgrade()
    }

    /// Keeps `stage`, just loaded, as the small model, unless another model
    /// loaded it meanwhile: then that one, which both share.
    fn keep(&self, stage: Arc<Stage>) -> Arc<Stage> {
        let mut kept = lock(&self.0);
        if let Some(kept) = kept.upgrade() {
            return kept;
        }
        *kept = Arc::downgrade(&stage);
        stage
    }
}

/// The small draft model of `file`, loaded from its GGUF onto `device`, its
/// head cut to `vocab` if given.
fn load_small(
    file: ModelFile<'static>,
    device: &Device,
    vocab: Option<&DraftVocab>,
    tell: &mut dyn FnMut(u64),
) -> Result<Stage> {
    let path = crate::models_dir::locate(&file);
    let config = ModelConfig::read(&path)?;
    let stage = Stage::load(
        &mut Telling::new(GgufFile::open(&path)?, tell),
        StageSpec::full(&config),
        device,
    )?;
    match vocab {
        Some(vocab) => stage.with_draft_vocab(vocab),
        None => Ok(stage),
    }
}

/// What a client loads to draft with, besides a model's ends.
enum Loaded {
    Nothing,
    /// The small model.
    Small(Arc<Stage>),
    /// The MTP layer, on the device of the ends.
    Mtp(Box<Mtp>),
}

/// What a client needs of one model: its tokenizer, the ends it runs, what it
/// drafts with, how it finds a chain, and its conversations. Loaded the first
/// time a turn needs that model. A node's coordinator answers with the same.
pub(crate) struct ModelParts {
    pub(crate) id: ModelId,
    tokenizer: Tokenizer,
    /// Embedding and LM head, shared by every conversation.
    ends: Arc<Stage>,
    /// What the conversations draft with.
    draft: DraftSource,
    pub(crate) finder: ChainFinder,
    context: usize,
    eos: Vec<u32>,
    /// What reads the pictures of a question, if this machine can.
    images: Option<Arc<ImageReader>>,
    /// The conversations of this model not answering right now, to go on with.
    pub(crate) pool: Mutex<Pool<Chat>>,
    /// Nodes that failed as coordinators: the reserve does not chain through
    /// one that just fell.
    avoid: Cooling,
}

/// Its weights and caches on a GPU are freed in the GPU's context, as `Held`'s.
impl Drop for ModelParts {
    fn drop(&mut self) {
        self.bind_gpu();
    }
}

impl ModelParts {
    /// Loads the parts of `model`, its pieces from `store`,
    /// downloading what is not on this machine as `downloads` says; the ends and
    /// what drafts (the small model or the MTP) onto `device`. How far it is goes to
    /// `read`.
    pub(crate) async fn load(
        model: ModelId,
        store: Arc<PieceStore>,
        peers: Arc<Mutex<PeerTable>>,
        downloads: Downloads,
        drafts: &SmallDraft,
        device: Device,
        read: Arc<ReadSoFar>,
    ) -> Result<Self> {
        if downloads == Downloads::No {
            let pieces = store.clone();
            let needed = tokio::task::spawn_blocking(move || {
                needed_after_import(model, &pieces, &Shelf::here())
            })
            .await??;
            let bytes: u64 = (needed.iter()).filter(|n| !n.here).map(|n| n.bytes).sum();
            if bytes > 0 {
                bail!(NotDownloaded(format!(
                    "the network serves {model}, and this machine lacks its first and last \
                     step ({} to download): start the API again with -y, or answer yes when \
                     it asks",
                    models::human(bytes)
                )));
            }
        }
        let assume_yes = downloads == Downloads::Yes;
        let fetch_dir = models::default_dir();
        let kind = draft_kind_here(model)?;
        let vocab = draft_vocab::here(model)?;
        // A small draft model only for a model with one: never for GLM.
        let small = match kind {
            DraftKind::SmallModel(file) => Some(file),
            _ => None,
        };
        let files: Vec<_> = small.into_iter().chain([model.tokenizer()]).collect();
        // Shared only on the same device.
        let cached = small.and_then(|_| drafts.cached());
        let cached = cached.filter(|stage| stage.device().same_device(&device));
        // For the picture encoder, which reads the model's header if a picture comes.
        let headers = store.clone();
        let loaded = tokio::task::spawn_blocking(move || {
            if !models::ensure(&fetch_dir, &files, assume_yes)? {
                return Ok(None);
            }
            let piece_bytes = |id| (store.manifest().piece(&id)).map_or(0, |e| e.bytes());
            let ends_bytes = piece_bytes(PieceId::Ends);
            let mtp_bytes = match kind {
                DraftKind::Mtp(_) => piece_bytes(PieceId::Mtp),
                _ => 0,
            };
            let small_bytes = small.filter(|_| cached.is_none()).map_or(0, |f| f.size);
            read.start(ends_bytes + small_bytes + mtp_bytes);
            let mut tell = |done| read.at(done);
            let Some((ends, config)) = load_ends_on(&store, assume_yes, &device, &mut tell)? else {
                return Ok(None);
            };
            if let Some(file) = small {
                let stage = match cached {
                    Some(stage) => stage,
                    None => {
                        let mut tell = |done| read.at(ends_bytes + done);
                        Arc::new(load_small(file, &device, vocab.as_ref(), &mut tell)?)
                    }
                };
                return Ok(Some((ends, config, Loaded::Small(stage))));
            }
            if !matches!(kind, DraftKind::Mtp(_)) {
                return Ok(Some((ends, config, Loaded::Nothing)));
            }
            let mut tell = |done| read.at(ends_bytes + done);
            let Some(mtp) = load_mtp(&store, assume_yes, ends.device(), &mut tell)? else {
                eprintln!("Going on without it: one token per call to the nodes, slower.");
                return Ok(Some((ends, config, Loaded::Nothing)));
            };
            // The MTP proposes from a copy of the head cut to the vocabulary;
            // the ends keep theirs whole.
            let mtp = match &vocab {
                Some(vocab) => mtp.with_draft_vocab(&ends, vocab)?,
                None => mtp,
            };
            anyhow::Ok(Some((ends, config, Loaded::Mtp(Box::new(mtp)))))
        })
        .await??;
        let Some((ends, config, draft)) = loaded else {
            bail!(
                "those files are needed: this machine runs the model's first and last step, \
                 its tokenizer and, for some models, a small model that guesses ahead"
            );
        };
        let ends = Arc::new(ends);

        let tokenizer = load_tokenizer(model)?;
        let draft = match (kind, draft) {
            (_, Loaded::Small(stage)) => DraftSource::Model(drafts.keep(stage)),
            (DraftKind::Mtp(k), Loaded::Mtp(mtp)) => DraftSource::Mtp {
                mtp: Arc::from(mtp),
                ends: ends.clone(),
                k,
            },
            // No draft, or the MTP's download declined.
            _ => DraftSource::None,
        };
        let name = Manifest::builtin(model).model.clone();
        let parts = Self::new(model, tokenizer, ends, draft, &config, name, peers);
        // Whether it can read now is asked at each picture: what is missing or
        // fails may be there, or work, later.
        if VISION.is_none() || !model.sees_images() {
            return Ok(parts);
        }
        let may_fetch = downloads == Downloads::Yes;
        let at = Places::here();
        let fetch = image_encoder::fetch_from_the_internet(model, at.libs.clone());
        let encoder = MtmdEncoder::new(
            model,
            downloads,
            at,
            Box::new(move || headers.header_file(0, may_fetch)),
            fetch,
        );
        let reader = ImageReader::new(Box::new(encoder), config.hidden_size);
        Ok(parts.seeing(reader))
    }

    /// RAM what reads its pictures takes now.
    pub(crate) fn image_bytes(&self) -> u64 {
        self.images.as_ref().map_or(0, |reader| reader.bytes())
    }

    /// The parts of `id`, announced by nodes as `name`, with its ends of `config`.
    fn new(
        id: ModelId,
        tokenizer: Tokenizer,
        ends: Arc<Stage>,
        draft: DraftSource,
        config: &ModelConfig,
        name: String,
        peers: Arc<Mutex<PeerTable>>,
    ) -> Self {
        let eos = eos_tokens(&tokenizer, id);
        Self {
            id,
            tokenizer,
            ends,
            draft,
            finder: ChainFinder::of_config(peers, id, name, config),
            context: config.max_positions(),
            eos,
            images: None,
            pool: Mutex::new(Pool::new()),
            avoid: Cooling::default(),
        }
    }

    /// Leave out of its chains the nodes the asker left out too.
    fn avoiding(mut self, avoid: Cooling) -> Self {
        self.avoid = avoid;
        self
    }

    /// The pooled conversation `prompt` goes on, unless a new chain would go around
    /// one of its nodes: a node that just failed but alone holds some layers is taken
    /// again, so what it holds is kept.
    fn pooled(&self, owner: Origin, prompt: &[u32]) -> Option<Chat> {
        // One left out is dropped here.
        self.bind_gpu();
        let finder = self.finder.within(&owner.scope);
        let left_out = finder.sparing(&HashSet::new(), &self.avoid);
        take_avoiding(&mut lock(&self.pool), owner, prompt, &left_out, |chat| {
            &chat.target.inner.chain
        })
    }

    /// Writes `prompt` with the tokens a pooled conversation of `owner` holds
    /// for the same text, so that its caches serve again.
    fn go_on_as_held(&self, owner: Origin, prompt: &mut Prompt) {
        // Copied out: decoding them takes a while, too long to hold the pool.
        let held = lock(&self.pool).held(owner);
        let Some(tokens) = align(&self.tokenizer, &prompt.text, &prompt.tokens, &held) else {
            return;
        };
        if !prompt.media.is_empty() {
            let Ok(media) = prompt.media.moved_to(&tokens) else {
                return;
            };
            prompt.media = Arc::new(media);
        }
        prompt.tokens = tokens;
    }

    /// Whether the picture of `bytes` has yet to be read.
    pub(crate) fn must_read(&self, bytes: &[u8]) -> bool {
        self.images
            .as_ref()
            .is_some_and(|reader| !reader.has(bytes))
    }

    /// How many pictures of `messages` have yet to be read, a repeated one once.
    pub(crate) fn unread(&self, messages: &[Message]) -> usize {
        let images = messages.iter().flat_map(|m| &m.images);
        let distinct: HashSet<&[u8]> = images.map(|image| &image[..]).collect();
        distinct.into_iter().filter(|b| self.must_read(b)).count()
    }

    /// The same, reading the pictures of a question with `reader`.
    pub(crate) fn seeing(self, reader: ImageReader) -> Self {
        let mut parts = self;
        parts.images = Some(Arc::new(reader));
        parts
    }

    /// `messages` in this model's chat format, as tokens, their pictures read
    /// and in their places. Reading one takes a while: with pictures, not on the
    /// runtime's threads.
    pub(crate) fn prompt(&self, messages: &[Message]) -> Result<Prompt> {
        self.prompt_while(messages, &|_| true)
    }

    /// The same, reading no more pictures once the answer is not `wanted`, which is asked
    /// with each picture before it is read.
    pub(crate) fn prompt_while(
        &self,
        messages: &[Message],
        wanted: &dyn Fn(&[u8]) -> bool,
    ) -> Result<Prompt> {
        if messages.iter().all(|m| m.images.is_empty()) {
            let text = chat_prompt(messages, self.id);
            return Ok(Prompt {
                tokens: tokenize(&self.tokenizer, &text)?,
                text,
                media: Default::default(),
            });
        }
        let written = written_with_pictures(messages)?;
        let text = chat_prompt(&written, self.id);
        let pictures: usize = written.iter().map(|m| m.images.len()).sum();
        if text.matches(IMAGE_MARK).count() != pictures {
            bail!(BadImage("an image has no place in the conversation".into()));
        }
        self.with_pictures(&text, &written, wanted)
    }

    /// The tokens of `text`, each `IMAGE_MARK` of it the next picture of
    /// `messages` between its marks.
    fn with_pictures(
        &self,
        text: &str,
        messages: &[Message],
        wanted: &dyn Fn(&[u8]) -> bool,
    ) -> Result<Prompt> {
        let Some(reader) = &self.images else {
            bail!(CannotSee(self.id));
        };
        let mut images = messages.iter().flat_map(|m| &m.images);
        let (mut tokens, mut media) = (Vec::new(), MediaRows::default());
        for (at, piece) in self.piece_tokens(text).enumerate() {
            if at > 0 {
                let image = images.next().context("a picture is missing")?;
                if !wanted(image) {
                    bail!("nobody waits for the answer any more");
                }
                let (hash, image) = reader.read(image)?;
                let rows = media_ids(&hash, image.positions.len());
                media.push(tokens.len(), image)?;
                tokens.extend(rows);
            }
            tokens.extend(piece?);
        }
        Ok(Prompt {
            tokens,
            text: text.to_owned(),
            media: Arc::new(media),
        })
    }

    /// `messages` and their prompt ([`ModelParts::prompt`]).
    async fn prompt_off_runtime(self: &Arc<Self>, messages: Vec<Message>) -> Result<Prompted> {
        if messages.iter().all(|m| m.images.is_empty()) {
            let prompt = self.prompt(&messages)?;
            return Ok((messages, prompt));
        }
        // Reading a picture takes a while: off the runtime's threads.
        let parts = self.clone();
        tokio::task::spawn_blocking(move || {
            let prompt = parts.prompt(&messages)?;
            Ok((messages, prompt))
        })
        .await?
    }

    /// The tokens of each piece of `text` between its pictures, the marks of a
    /// picture written around it.
    fn piece_tokens<'a>(&'a self, text: &'a str) -> impl Iterator<Item = Result<Vec<u32>>> + 'a {
        written_pieces(text).map(|piece| tokenize(&self.tokenizer, &piece))
    }

    /// Tokens of the conversation before the text of its last message, whose
    /// pictures are `media`: no picture is read for it.
    fn before_last(&self, messages: &[Message], media: &MediaRows) -> Result<usize> {
        if media.is_empty() {
            let text = before_last_message(messages, self.id);
            return Ok(tokenize(&self.tokenizer, &text)?.len());
        }
        let written = written_with_pictures(messages)?;
        let text = before_last_message(&written, self.id);
        let mut rows = media.picture_rows();
        let mut tokens = 0;
        for (at, piece) in self.piece_tokens(&text).enumerate() {
            if at > 0 {
                tokens += rows.next().context("a picture is missing")?;
            }
            tokens += piece?.len();
        }
        Ok(tokens)
    }

    /// Whether a conversation waiting for its next turn still holds pictures.
    #[cfg(test)]
    pub(crate) fn pool_holds_pictures(&self) -> bool {
        lock(&self.pool).any(|chat| !chat.target.inner.media.is_empty())
    }

    /// Whether some chain covers the model now, in memory or through disk.
    pub(crate) fn covered_within(&self, scope: &Scope) -> bool {
        self.finder.within(scope).covered()
    }

    fn covered(&self) -> bool {
        self.finder.covered()
    }

    /// Bytes the cache of a conversation's draft takes at most in a turn that
    /// reaches `positions`: its small model's or its MTP layer's. A
    /// sliding-window draft caps at its window, so its memory stops growing
    /// once the conversation is longer than the window.
    pub(crate) fn draft_cache_bytes(&self, positions: usize) -> u64 {
        match &self.draft {
            DraftSource::None => 0,
            DraftSource::Model(_) if drafting(positions) == 0 => 0,
            DraftSource::Model(stage) => {
                stage.cache_bytes(stage.spec().layers.clone(), positions)
                    + stage.draft_state_bytes()
            }
            DraftSource::Mtp { ends, .. } => {
                ends.config().layer_cache_bytes_per_position() * positions as u64
            }
        }
    }

    /// The config of the model if llama.cpp can serve it whole for a node: dense, no
    /// per-layer embeddings (`LlamaSession` hangs on them) and no MTP draft.
    pub(crate) fn whole_config(&self) -> Option<&ModelConfig> {
        let config = self.ends.config();
        let mtp = matches!(self.draft, DraftSource::Mtp { .. });
        llama_serves(config, mtp).then_some(config)
    }

    /// Positions of the model: the most a conversation and its answer come to.
    pub(crate) fn context(&self) -> usize {
        self.context
    }

    /// Tokens of `text` in this model.
    pub(crate) fn count_tokens(&self, text: &str) -> usize {
        tokenize(&self.tokenizer, text).map_or(0, |tokens| tokens.len())
    }

    /// Bytes the caches of its conversations not answering now take.
    pub(crate) fn pooled_bytes(&self) -> u64 {
        lock(&self.pool).bytes()
    }

    /// `asker` runs on this PC: others' conversations go before its own.
    pub(crate) fn mark_own(&self, asker: PeerId) {
        lock(&self.pool).mark_own(asker);
    }

    /// Forgets its conversations of other PCs not answering now.
    pub(crate) fn forget_strangers(&self) -> u64 {
        self.bind_gpu();
        lock(&self.pool).forget_strangers()
    }

    /// Forgets its conversations not answering now; answers the bytes they took.
    pub(crate) fn forget_pooled(&self) -> u64 {
        self.bind_gpu();
        lock(&self.pool).clear()
    }

    /// Makes the GPU's context current on this thread if its ends are there, as
    /// its draft and the conversations' caches are: before they are dropped.
    fn bind_gpu(&self) {
        if !self.ends.device().is_cpu() {
            iamule_model::bind_gpu();
        }
    }

    /// `messages` tokenized for this model (unless that is `prompt` already) and
    /// checked to fit in its context with `max_tokens` of answer (by default as
    /// many as fit, up to [`DEFAULT_MAX_TOKENS`]).
    pub(crate) fn ready(
        self: Arc<Self>,
        messages: &[Message],
        prompt: Option<Prompt>,
        max_tokens: Option<usize>,
        moved: bool,
        again: Option<(Messages, Option<usize>)>,
        origin: Origin,
    ) -> Result<Prepared> {
        let mut prompt = match prompt {
            Some(prompt) => prompt,
            None => self.prompt(messages)?,
        };
        let canonical = prompt.clone();
        self.go_on_as_held(origin.clone(), &mut prompt);
        // The held tokens may be more than the text takes: not at the cost of
        // the answer fitting.
        if fit(prompt.tokens.len(), max_tokens, self.context).is_err() {
            prompt = canonical.clone();
        }
        // Only the earlier answers are rewritten: the last message moves along.
        let last_message = (self.before_last(messages, &prompt.media)? + prompt.tokens.len())
            .saturating_sub(canonical.tokens.len());
        let max_tokens = fit(prompt.tokens.len(), max_tokens, self.context)?;
        Ok(Prepared {
            answering: Arc::new(Mutex::new(self.id)),
            parts: self,
            origin,
            prompt,
            chat: None,
            last_message,
            max_tokens,
            moved,
            again,
            draft_room: None,
            restarts: None,
            measured: false,
            audit: true,
        })
    }

    /// A conversation of its own of this model, its calls going through
    /// `stages`, on the fastest chain right now (waiting up to `coverage` for
    /// one); `switching` if it moved there because the network switched to it.
    /// `on_wait` hears what it waits for, every few seconds.
    async fn new_chat(
        &self,
        stages: &Stages,
        coverage: Duration,
        switching: bool,
        origin: Origin,
        on_wait: &mut (dyn FnMut(&str) + Send),
    ) -> Result<(Chat, Chain)> {
        let model = self.id;
        let finder = self.finder.within(&origin.scope);
        let stages = stages.within(&origin.scope);
        let mut logged = false;
        let mut notice = |missing: &Missing, assembling: bool| {
            // The log says it once; the client hears it as long as it waits.
            if !std::mem::replace(&mut logged, true) {
                if switching {
                    tracing::warn!("the network is switching to {model}: waiting ({missing})");
                } else {
                    tracing::warn!(
                        "waiting up to {} s (longer while nodes take pieces of it) for nodes \
                         to cover the model: {missing}",
                        COVERAGE_WAIT.as_secs()
                    );
                }
            }
            on_wait(&coverage_note(missing, assembling));
        };
        // Not through a node that just failed as a coordinator, unless only
        // those can run it: then through them, as the last chance. A node that
        // fails while we wait joins the set without restarting the wait.
        let chain = match finder
            .wait_without(
                coverage,
                Duration::ZERO,
                || self.avoid.without(),
                &mut notice,
            )
            .await
        {
            Ok(chain) => Ok(chain),
            Err(NoChain::Missing(missing)) => Err(missing),
            Err(NoChain::OnlyThroughThem) => {
                finder.wait(coverage, Duration::ZERO, &mut notice).await
            }
        };
        let chain = chain.map_err(|missing| {
            let peers = lock(&finder.peers);
            let connected = peers.peers().filter(|(peer, _)| finder.scope.allows(peer));
            no_chain(&missing, connected.count())
        })?;
        let drafter = self.draft.drafter();
        // The client chose this id for the whole conversation: the nodes must
        // know it as the same session on every turn.
        let session = origin.session.unwrap_or_else(new_session);
        let chain_hops = hops(&chain);
        let audited = audit_enabled(std::env::var("IAMULE_AUDIT").ok().as_deref());
        let audit = audited
            .then(|| audit_of(&finder, &chain_hops, &stages, self.avoid.clone()))
            .flatten();
        let target = RemoteTarget {
            timing: Default::default(),
            ends: self.ends.clone(),
            stages,
            model: finder.model.clone(),
            chain: chain_hops,
            asker: origin.asker,
            conversation: origin.session,
            session,
            finder: Some(finder),
            turn: TurnState::avoiding(self.avoid.clone()),
            mtp: match &drafter {
                Drafter::Hidden(draft) => Some(draft.0.clone()),
                _ => None,
            },
            audit,
            audited,
            seen: Vec::new(),
            whole: Default::default(),
            media: Default::default(),
        };
        let conversation = Conversation::new(target, drafter);
        Ok((conversation, chain))
    }
}

/// One model a client may answer with, and its parts once loaded.
struct Slot {
    id: ModelId,
    /// Held while the parts load: they load once, the other models meanwhile.
    loading: tokio::sync::Mutex<()>,
    parts: Mutex<Option<Arc<ModelParts>>>,
}

/// The model the network serves, heard through a node of its own made of
/// `config` (for `iamule test`, which joins the network only later). Waits up
/// to [`LISTEN`](crate::ladder::LISTEN) when no node announces one yet.
pub async fn network_model(config: NodeConfig) -> Result<ModelId> {
    let (_node, peers) = join_as_client(config)?;
    Ok(NetworkModel::new(Ladder::builtin().clone())
        .wait(&peers)
        .await)
}

/// A node of its own for a client, so it also works next to a running node on
/// this machine, and the table of what its peers announce.
pub(crate) fn join_as_client(
    mut config: NodeConfig,
) -> Result<(NodeHandle, Arc<Mutex<PeerTable>>)> {
    config.keypair = None;
    config.holdings = None;
    let (node, mut events) = iamule_net::spawn(config)?;
    let peers = Arc::new(Mutex::new(PeerTable::new()));
    let table = peers.clone();
    tokio::spawn(async move {
        while let Some(event) = events.recv().await {
            lock(&table).apply(&event);
        }
    });
    Ok((node, peers))
}

/// The conversation of a request as each model takes it (GLM joins the parts
/// of a message otherwise than Qwen).
pub type Messages = Arc<dyn Fn(ModelId) -> Vec<Message> + Send + Sync>;

pub struct ChatClient {
    /// The model `--model-id` fixes; `None` follows the network's.
    fixed: Option<ModelId>,
    network: Arc<NetworkModel>,
    /// The models it may answer with: the one fixed, or the ladder's.
    slots: Vec<Slot>,
    downloads: Downloads,
    drafts: SmallDraft,
    node: NodeHandle,
    peers: Arc<Mutex<PeerTable>>,
    parallel: Semaphore,
    /// Whether it told the user that its chains run layers from disk.
    told_slow: AtomicBool,
    /// The models the network left, to let go of once no chain covers them.
    left: Mutex<Left>,
    /// How long a new conversation waits for the network to cover its model.
    coverage: Duration,
    /// Nodes that failed as coordinators: the reserve does not chain through
    /// one that just fell.
    avoid: Cooling,
    /// A test's own folder for the pieces, never the repository's.
    #[cfg(test)]
    pub(crate) pieces: std::sync::OnceLock<std::path::PathBuf>,
}

/// Whether a turn that follows the network and failed with `e` goes again with
/// the network's model: before a word of the answer was `said`, because the
/// nodes no longer cover its model.
fn goes_again(said: bool, e: &anyhow::Error) -> bool {
    !said && Uncovered::is_cause_of(e)
}

/// A conversation as a model takes it, and its prompt.
type Prompted = (Vec<Message>, Prompt);

/// The model a turn goes with, as [`ChatClient::follow`] says.
struct Followed {
    model: ModelId,
    /// Its conversation moves to it from another model.
    moved: bool,
    /// The conversation as `model` takes it, and its prompt, if tokenized on the way.
    prompt: Option<Prompted>,
}

/// The network's model as a client last saw it, and the models it left.
#[derive(Default)]
struct Left {
    network: Option<ModelId>,
    models: Vec<ModelId>,
}

impl ChatClient {
    /// Joins the network. With `model` (`--model-id`), loads its local pieces
    /// first (downloading them as `downloads` says); without, it follows the
    /// model the network serves, loading each the first time a turn needs it.
    /// Does not wait for nodes: see [`ChatClient::wait_for_chain`].
    pub async fn start(
        config: NodeConfig,
        model: Option<ModelId>,
        downloads: Downloads,
    ) -> Result<Self> {
        let (node, peers) = join_as_client(config)?;
        let network = Arc::new(NetworkModel::new(Ladder::builtin().clone()));
        let client = Self::new(model, network, downloads, node, peers);
        if let Some(model) = model {
            client.parts(model).await?;
        }
        Ok(client)
    }

    /// A client of `fixed`, or of the model the network serves as `network`
    /// tells, on `node`, already in the network, its peers' announcements in
    /// `peers`: as [`ChatClient::start`], loading nothing yet.
    pub(crate) fn new(
        fixed: Option<ModelId>,
        network: Arc<NetworkModel>,
        downloads: Downloads,
        node: NodeHandle,
        peers: Arc<Mutex<PeerTable>>,
    ) -> Self {
        let ids: Vec<ModelId> = match fixed {
            Some(model) => vec![model],
            None => network.ladder.rungs.iter().map(|r| r.id).collect(),
        };
        let slots = (ids.into_iter())
            .map(|id| Slot {
                id,
                loading: Default::default(),
                parts: Default::default(),
            })
            .collect();
        Self {
            fixed,
            network,
            slots,
            downloads,
            drafts: SmallDraft::default(),
            node,
            peers,
            parallel: Semaphore::new(MAX_PARALLEL),
            told_slow: AtomicBool::new(false),
            #[cfg(test)]
            pieces: Default::default(),
            left: Default::default(),
            coverage: COVERAGE_WAIT,
            avoid: Cooling::default(),
        }
    }

    /// Shares the nodes an asker left out with this client: its reserve chains
    /// must not go through one that just failed as a coordinator.
    pub(crate) fn avoiding(mut self, avoid: Cooling) -> Self {
        self.avoid = avoid;
        self
    }

    /// Whether this client can answer with `model`.
    pub(crate) fn answers(&self, model: ModelId) -> bool {
        self.slot(model).is_ok()
    }

    fn slot(&self, model: ModelId) -> Result<&Slot> {
        (self.slots.iter().find(|s| s.id == model))
            .with_context(|| format!("this client does not answer with {model}"))
    }

    /// The parts of `model`, loaded the first time.
    async fn parts(&self, model: ModelId) -> Result<Arc<ModelParts>> {
        let slot = self.slot(model)?;
        if let Some(parts) = lock(&slot.parts).clone() {
            return Ok(parts);
        }
        let _loading = slot.loading.lock().await;
        if let Some(parts) = lock(&slot.parts).clone() {
            return Ok(parts);
        }
        let peers = self.peers.clone();
        let device = iamule_model::stage_device()?;
        #[cfg(test)]
        let own = self.pieces.get().cloned();
        #[cfg(not(test))]
        let own: Option<std::path::PathBuf> = None;
        let store = tokio::task::spawn_blocking(move || match own {
            Some(dir) => PieceStore::open(dir.join(model.to_string()), Manifest::builtin(model)),
            None => default_store(model),
        });
        let store = Arc::new(store.await??);
        let (drafts, read) = (&self.drafts, Arc::default());
        let parts = ModelParts::load(model, store, peers, self.downloads, drafts, device, read);
        let parts = parts.await?.avoiding(self.avoid.clone());
        Ok(lock(&slot.parts).insert(Arc::new(parts)).clone())
    }

    /// The parts loaded now.
    fn loaded(&self) -> Vec<Arc<ModelParts>> {
        (self.slots.iter())
            .filter_map(|s| lock(&s.parts).clone())
            .collect()
    }

    /// Lets go of the parts of `model` and of its conversations. Whatever
    /// answers with them now keeps them until it is done.
    fn let_go(&self, model: ModelId) {
        if let Ok(slot) = self.slot(model) {
            lock(&slot.parts).take();
        }
    }

    /// The model a new conversation goes with now: the one `--model-id` fixed,
    /// or the network's (waiting until it can tell).
    pub async fn model_now(&self) -> ModelId {
        match self.fixed {
            Some(model) => model,
            None => self.network.wait(&self.peers).await,
        }
    }

    /// What this client drafts with for `model`, in words.
    pub async fn drafts_with(&self, model: ModelId) -> Result<String> {
        let among = |vocab: Option<&DraftVocab>| {
            vocab.map_or(String::new(), |v| {
                format!(
                    ", among {} calibrated tokens (IAMULE_DRAFT_VOCAB)",
                    v.ids().len()
                )
            })
        };
        Ok(match &self.parts(model).await?.draft {
            DraftSource::None => "nothing (one token per call to the nodes)".into(),
            DraftSource::Model(stage) => match model.draft() {
                Some(file) => {
                    format!(
                        "the small model {}{}",
                        file.name,
                        among(stage.draft_vocab())
                    )
                }
                None => "a small model".into(),
            },
            DraftSource::Mtp { mtp, k, .. } => format!(
                "the model's MTP layer, {k} token(s) per call (IAMULE_MTP_DRAFT){}",
                among(mtp.draft_vocab())
            ),
        })
    }

    /// Latency to a connected node, if measured.
    pub fn rtt(&self, peer: &PeerId) -> Option<Duration> {
        lock(&self.peers).rtt(peer)
    }

    pub fn connected(&self) -> usize {
        lock(&self.peers).peers().count()
    }

    /// Waits up to `patience` until some set of nodes covers `model`, then a
    /// little longer for closer ones to show up. `notice` hears what is
    /// missing if the wait gets long. Fails only if the model does not load.
    pub async fn wait_for_chain(
        &self,
        model: ModelId,
        patience: Duration,
        notice: impl FnMut(&Missing),
    ) -> Result<Result<Chain, Missing>> {
        let parts = self.parts(model).await?;
        let found = (parts.finder)
            .wait(patience, SETTLE, first_only(notice))
            .await;
        if let Ok(chain) = &found {
            self.tell_if_slow(&parts, chain);
        }
        Ok(found)
    }

    /// Tells the user, once, that `chain` runs layers from disk and will be slow.
    fn tell_if_slow(&self, parts: &ModelParts, chain: &Chain) {
        if let Some(notice) = parts.finder.slow_notice(chain)
            && !self.told_slow.swap(true, Ordering::Relaxed)
        {
            eprintln!("{notice}");
        }
    }

    /// A conversation ready to answer: tokenized, and checked to fit in the
    /// model's context with `max_tokens` of answer (by default as many as
    /// fit, up to [`DEFAULT_MAX_TOKENS`]). Nothing reaches the network yet.
    ///
    /// It goes with `asked`, if given, or the model `--model-id` fixed, or else
    /// as [`turn_model`] says: a conversation moved to the network's model
    /// starts again from scratch there, and the user is told.
    pub async fn prepare(
        &self,
        messages: Messages,
        max_tokens: Option<usize>,
        asked: Option<ModelId>,
    ) -> Result<Prepared> {
        let (followed, follows) = match asked.or(self.fixed) {
            Some(model) => {
                let fixed = Followed {
                    model,
                    moved: false,
                    prompt: None,
                };
                (fixed, false)
            }
            None => (self.follow(&*messages).await, true),
        };
        let parts =
            (self.parts(followed.model).await).map_err(|e| e.context(Unloaded(followed.model)))?;
        let again = follows.then(|| (messages.clone(), max_tokens));
        let (messages, prompt) = match followed.prompt {
            Some(prompted) => prompted,
            None => parts.prompt_off_runtime(messages(followed.model)).await?,
        };
        parts.ready(
            &messages,
            Some(prompt),
            max_tokens,
            followed.moved,
            again,
            Origin {
                asker: self.node.peer_id(),
                session: None,
                scope: Scope::Everyone,
            },
        )
    }

    /// The model a turn of `messages` goes with, following the network, and
    /// whether its conversation moves to it from another. Lets go of the models
    /// the network left that no chain covers any more, with their conversations,
    /// and tells the user.
    async fn follow(&self, messages: &(dyn Fn(ModelId) -> Vec<Message> + Send + Sync)) -> Followed {
        let network = self.network.wait(&self.peers).await;
        let loaded = self.loaded();
        let owner = Origin {
            asker: self.node.peer_id(),
            session: None,
            scope: Scope::Everyone,
        };
        // The conversation as each model looked at takes it, with its prompt.
        let mut tried: Vec<(ModelId, Option<Prompted>)> = Vec::new();
        // The conversation's own model, if this client holds it: the network's first,
        // then only those with conversations to go on (tokenizing for the others
        // would be wasted).
        let mut own = None;
        for p in (loaded.iter().filter(|p| p.id == network))
            .chain(loaded.iter().filter(|p| p.id != network))
        {
            if p.id != network && lock(&p.pool).is_empty() {
                continue;
            }
            let prompted = p.prompt_off_runtime(messages(p.id)).await.ok();
            // Decoding the conversations held takes a while: off the runtime's threads.
            let goes_on = match &prompted {
                Some((_, prompt)) => {
                    let (parts, mut held, owner) = (p.clone(), prompt.clone(), owner.clone());
                    let looked = tokio::task::spawn_blocking(move || {
                        parts.go_on_as_held(owner.clone(), &mut held);
                        lock(&parts.pool).goes_on(owner, &held.tokens)
                    });
                    looked.await.unwrap_or(false)
                }
                None => false,
            };
            tried.push((p.id, prompted));
            if goes_on {
                own = Some(p.id);
                break;
            }
        }
        // Whether some chain covers each model, asked once.
        let coverage: Vec<OnceCell<bool>> = loaded.iter().map(|_| OnceCell::new()).collect();
        let covered = |id| {
            (loaded.iter().zip(&coverage))
                .any(|(p, known)| p.id == id && *known.get_or_init(|| p.covered()))
        };
        let model = turn_model(own, covered, network);
        // What to let go of: the conversation's own model if it moves, and the
        // models the network left once no chain covers them.
        let mut gone: Vec<ModelId> = own.filter(|&own| own != model).into_iter().collect();
        {
            let mut left = lock(&self.left);
            if let Some(was) = left.network.replace(network)
                && was != network
                && !left.models.contains(&was)
            {
                left.models.push(was);
            }
            left.models.retain(|&id| {
                let stays = id != network && covered(id);
                if id != network && !stays {
                    gone.push(id);
                }
                stays
            });
        }
        for parts in loaded.iter().filter(|p| gone.contains(&p.id)) {
            if !lock(&parts.pool).is_empty() {
                eprintln!(
                    "the network moved to {model}: conversations with {} go on with it \
                     from the start",
                    parts.id
                );
            }
            self.let_go(parts.id);
        }
        let prompt = (tried.into_iter())
            .find(|(id, _)| *id == model)
            .and_then(|(_, prompted)| prompted);
        Followed {
            model,
            moved: own.is_some_and(|own| own != model),
            prompt,
        }
    }

    /// Answers a conversation. `on_text` receives the answer as it grows,
    /// piece by piece. A conversation this client answered before goes on
    /// where it was: only what is new reaches the nodes, along the same chain.
    /// If the nodes do not cover the model it waits for them, before the
    /// answer and whenever the chain breaks during it. `taken` hears once
    /// that the nodes took the turn: past that, they no longer refuse it for
    /// lack of room, unless the chain is chosen again.
    ///
    /// Following the network, a turn that fails before a word of its answer
    /// because the nodes no longer cover its model (the network moved during
    /// it) goes again, once, from the start with the network's model, and the
    /// user is told. Past the first word of the answer it fails.
    pub async fn complete(
        &self,
        request: Prepared,
        mut on_text: impl FnMut(&str),
        taken: Option<oneshot::Sender<()>>,
    ) -> Result<Completion> {
        let _turn = self.parallel.acquire().await?;
        let (failed, again) = (request.parts.id, request.again.clone());
        let restarts = request.restarts.clone();
        let answering = request.answering.clone();
        let said = AtomicBool::new(false);
        let mut on_text = |text: &str| {
            said.store(true, Ordering::Relaxed);
            on_text(text);
            true
        };
        let mut taken = taken;
        let done = self.answer(request, &mut on_text, &mut taken).await;
        let Err(e) = &done else {
            return done;
        };
        let said = said.load(Ordering::Relaxed);
        let Some((messages, max_tokens)) = again.filter(|_| goes_again(said, e)) else {
            return done;
        };
        let network = self.network.wait(&self.peers).await;
        if network == failed {
            return done;
        }
        eprintln!(
            "the network moved to {network}: this conversation goes on with it from the start"
        );
        self.let_go(failed);
        let parts = self.parts(network).await?;
        let (messages, prompt) = parts.prompt_off_runtime(messages(network)).await?;
        let request = parts.ready(
            &messages,
            Some(prompt),
            max_tokens,
            true,
            None,
            Origin {
                asker: self.node.peer_id(),
                session: None,
                scope: Scope::Everyone,
            },
        )?;
        let request = Prepared {
            restarts,
            ..request
        };
        *lock(&answering) = network;
        // Whoever waits for the turn to be taken waits for this one, if not told yet.
        self.answer(request, &mut on_text, &mut taken).await
    }

    /// [`ChatClient::complete`], once ([`Prepared::answer`]).
    async fn answer(
        &self,
        request: Prepared,
        on_text: &mut impl FnMut(&str) -> bool,
        taken: &mut Option<oneshot::Sender<()>>,
    ) -> Result<Completion> {
        let stages = self.node.clone().into();
        // Whoever hears the notes of the turn hears what it waits for, and that it no
        // longer does.
        let notes = request.restarts.clone();
        let new_chain = |parts: &ModelParts, chain: &Chain| {
            if let Some(notes) = &notes {
                notes.tell(iamule_control::WRITING_HERE);
            }
            self.tell_if_slow(parts, chain);
        };
        let on_wait = &mut |note: &str| {
            if let Some(notes) = &notes {
                notes.tell(note);
            }
        };
        (request.answer(&stages, self.coverage, on_text, taken, new_chain, on_wait)).await
    }
}

/// A client of tiny models, for tests: nothing is downloaded.
#[cfg(test)]
impl ChatClient {
    /// What its peers announce, as it heard it.
    pub fn peers(&self) -> &Mutex<PeerTable> {
        &self.peers
    }

    /// A new conversation waits `coverage` for the network to cover its model.
    pub fn waiting(self, coverage: Duration) -> Self {
        Self { coverage, ..self }
    }

    /// The nodes it leaves out of its chains, shared with the asker.
    #[cfg(test)]
    pub fn cooling(&self) -> &Cooling {
        &self.avoid
    }

    /// A client that follows the network over `ladder`, its choice waiting as
    /// `waits` says, with the parts of each of `models` already loaded: `(model,
    /// its GGUF, the name nodes announce it by)`, all with `tokenizer`.
    pub async fn of_tiny_models(
        config: NodeConfig,
        ladder: Ladder,
        waits: crate::ladder::Waits,
        models: &[(ModelId, &std::path::Path, &str)],
        tokenizer: &Tokenizer,
    ) -> Result<Self> {
        Self::of_tiny_models_on(config, ladder, waits, models, tokenizer, &Device::Cpu, None).await
    }

    /// [`ChatClient::of_tiny_models`], their ends on `device`, each drafting with
    /// the model of `draft` whole there, if given.
    pub async fn of_tiny_models_on(
        config: NodeConfig,
        ladder: Ladder,
        waits: crate::ladder::Waits,
        models: &[(ModelId, &std::path::Path, &str)],
        tokenizer: &Tokenizer,
        device: &Device,
        draft: Option<&std::path::Path>,
    ) -> Result<Self> {
        let (node, peers) = join_as_client(config)?;
        let network = Arc::new(NetworkModel::with_waits(ladder, waits));
        let client = Self::new(None, network, Downloads::No, node, peers);
        for &(id, path, name) in models {
            let peers = client.peers.clone();
            let parts = ModelParts::tiny_on(id, path, name, tokenizer, peers, device, draft)?
                .avoiding(client.avoid.clone());
            *lock(&client.slot(id)?.parts) = Some(Arc::new(parts));
        }
        Ok(client)
    }
}

#[cfg(test)]
impl ModelParts {
    /// The parts of a tiny model, for tests: `id`, its GGUF at `path`, announced
    /// as `name`, with `tokenizer`, drafting nothing, its chains found in `peers`.
    pub fn tiny(
        id: ModelId,
        path: &std::path::Path,
        name: &str,
        tokenizer: &Tokenizer,
        peers: Arc<Mutex<PeerTable>>,
    ) -> Result<Self> {
        Self::tiny_on(id, path, name, tokenizer, peers, &Device::Cpu, None)
    }

    /// [`ModelParts::tiny`], its ends on `device`, drafting with the model of
    /// `draft` whole there, if given.
    pub fn tiny_on(
        id: ModelId,
        path: &std::path::Path,
        name: &str,
        tokenizer: &Tokenizer,
        peers: Arc<Mutex<PeerTable>>,
        device: &Device,
        draft: Option<&std::path::Path>,
    ) -> Result<Self> {
        let config = ModelConfig::read(path)?;
        let spec = StageSpec {
            layers: 0..0,
            embed: true,
            head: true,
            experts: 0..0,
        };
        let ends = Stage::load(&mut GgufFile::open(path)?, spec, device)?;
        let draft = match draft {
            Some(draft) => {
                let whole = StageSpec::full(&ModelConfig::read(draft)?);
                let stage = Stage::load(&mut GgufFile::open(draft)?, whole, device)?;
                DraftSource::Model(Arc::new(stage))
            }
            None => DraftSource::None,
        };
        let (tokenizer, name) = (tokenizer.clone(), name.into());
        Ok(Self::new(
            id,
            tokenizer,
            Arc::new(ends),
            draft,
            &config,
            name,
            peers,
        ))
    }
}

/// A tokenizer of the tiny models' 32 tokens, written `t0` to `t31` and apart
/// from any other text (which reads as `t0`), for tests.
#[cfg(test)]
pub fn tiny_tokenizer() -> Tokenizer {
    let vocab: serde_json::Map<String, serde_json::Value> = (0..iamule_model::testing::TINY_VOCAB)
        .map(|i| (format!("t{i}"), serde_json::Value::from(i)))
        .collect();
    let json = serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": { "type": "Whitespace" },
        "post_processor": null,
        "decoder": null,
        "model": { "type": "WordLevel", "vocab": vocab, "unk_token": "t0" },
    });
    Tokenizer::from_bytes(json.to_string()).expect("a word-level tokenizer")
}

/// The tiny vocabulary, its last two tokens being the marks around a picture.
#[cfg(test)]
pub fn seeing_tokenizer() -> Tokenizer {
    let mut vocab: serde_json::Map<String, serde_json::Value> = (0..30)
        .map(|i| (format!("t{i}"), serde_json::Value::from(i)))
        .collect();
    let mut added = Vec::new();
    for (id, mark) in [(VISION_START_ID, VISION_START), (VISION_END_ID, VISION_END)] {
        vocab.insert(mark.into(), id.into());
        added.push(serde_json::json!({
            "id": id, "content": mark, "special": true, "single_word": false,
            "lstrip": false, "rstrip": false, "normalized": false,
        }));
    }
    let json = serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        "normalizer": null,
        "pre_tokenizer": { "type": "Whitespace" },
        "post_processor": null,
        "decoder": null,
        "model": { "type": "WordLevel", "vocab": vocab, "unk_token": "t0" },
    });
    Tokenizer::from_bytes(json.to_string()).expect("a word-level tokenizer")
}

#[cfg(test)]
pub const VISION_START: &str = "<|vision_start|>";
#[cfg(test)]
pub const VISION_END: &str = "<|vision_end|>";
#[cfg(test)]
pub const VISION_START_ID: u32 = 30;
#[cfg(test)]
pub const VISION_END_ID: u32 = 31;

/// Whether llama.cpp can serve `config` whole: dense, no per-layer embeddings, no MTP draft.
fn llama_serves(config: &ModelConfig, mtp: bool) -> bool {
    config.is_dense() && config.ple.is_none() && !mtp
}

/// The marks of Qwen's format for media, which only IAMule may write: those
/// around a picture first.
const VISION_MARKS: [&str; 5] = [
    "<|vision_start|>",
    "<|vision_end|>",
    "<|vision_pad|>",
    "<|image_pad|>",
    "<|video_pad|>",
];

/// `messages` with the vision marks written in their texts broken.
fn without_vision_marks(messages: &[Message]) -> Vec<Message> {
    let broken = |text: &str| {
        VISION_MARKS.iter().fold(text.to_string(), |text, mark| {
            text.replace(mark, &mark.replacen("<|", "< |", 1))
        })
    };
    (messages.iter())
        .map(|m| Message {
            content: broken(&m.content),
            reasoning_content: m.reasoning_content.as_deref().map(broken),
            ..m.clone()
        })
        .collect()
}

/// `messages` of a conversation with pictures, as they are written: the vision
/// marks of their texts broken and `IMAGE_MARK` only where a picture goes.
fn written_with_pictures(messages: &[Message]) -> Result<Vec<Message>> {
    let mut written = messages.to_vec();
    for m in &mut written {
        if let Some(reasoning) = &mut m.reasoning_content {
            reasoning.retain(|c| c != IMAGE_MARK);
        }
        if m.images.is_empty() {
            m.content.retain(|c| c != IMAGE_MARK);
        } else if m.role != "user" {
            bail!(BadImage("an image can only be in a user message".into()));
        } else if m.content.matches(IMAGE_MARK).count() != m.images.len() {
            bail!(BadImage("a message and its images do not agree".into()));
        }
    }
    // Last: taking `IMAGE_MARK` out could put a mark back together.
    Ok(without_vision_marks(&written))
}

/// The conversation in `model`'s chat format, ready for the assistant's turn.
/// For a model that `thinks`, the empty think block asks for a direct answer.
/// A last `assistant` message is a prefill: its turn stays open after its text,
/// untrimmed and without an end mark, for the model to continue.
pub(crate) fn chat_prompt(messages: &[Message], model: ModelId) -> String {
    let open = open_turn(messages, model);
    let (earlier, prefill) = match open {
        Some((last, earlier)) => (earlier, last.content.as_str()),
        None => (messages, ""),
    };
    if model == ModelId::MuseGlimmer15_30b {
        let forced = open.is_some_and(|(last, _)| last.role == FORCED_ROLE);
        return glimmer_prompt(messages, earlier.len(), prefill, forced);
    }
    let mut text = written(earlier, model);
    text.push_str(match open {
        Some(_) => open_header(model),
        None => generation_header(model),
    });
    text.push_str(cascade_call_break(prefill, model));
    text.push_str(prefill);
    text
}

/// Cascade 3's template puts a call that follows no text on a line of its own,
/// after the empty think block.
fn cascade_call_break(content: &str, model: ModelId) -> &'static str {
    if model == ModelId::NemotronCascade3_30bA3b && content.starts_with("<tool_call>") {
        "\n"
    } else {
        ""
    }
}

/// Opens the turn that an open message continues. MiniCPM5's is always a
/// forced call, answered with no reasoning: the empty think block its template
/// writes with thinking off.
fn open_header(model: ModelId) -> &'static str {
    match model {
        ModelId::MiniCpm5_15bA2_5b => header("assistant", model),
        _ => generation_header(model),
    }
}

/// The last message and the ones before it, when that message is an
/// `assistant` one left open for the model to continue. Inkling's template
/// opens no assistant turn, and MiniCPM5's header leaves its `<think>` open
/// (a prefill would continue as reasoning), so there it is written as a past one,
/// unless it is the prefill of a forced call.
fn open_turn(messages: &[Message], model: ModelId) -> Option<(&Message, &[Message])> {
    let (last, earlier) = messages.split_last()?;
    let closed = model == ModelId::Inkling2Mini
        || model == ModelId::MiniCpm5_15bA2_5b && last.role != FORCED_ROLE;
    let assistant = last.role == "assistant" || last.role == FORCED_ROLE;
    (assistant && !closed).then_some((last, earlier))
}

/// The conversation in `model`'s chat format up to where the text of its last
/// message begins, after that message's header.
fn before_last_message(messages: &[Message], model: ModelId) -> String {
    if let Some((_, earlier)) = open_turn(messages, model) {
        if model == ModelId::MiniCpm5_15bA2_5b {
            return written(earlier, model) + open_header(model);
        }
        return chat_prompt(earlier, model);
    }
    let Some((last, earlier)) = messages.split_last() else {
        return String::new();
    };
    // A first message that is a system one takes the place of Cascade's empty
    // system turn, which `written` of nothing would put before it.
    if model == ModelId::NemotronCascade3_30bA3b
        && earlier.is_empty()
        && matches!(last.role.as_str(), "system" | "developer")
    {
        return header(&last.role, model).to_string();
    }
    // Hy3 writes its system messages before the first turn: a last one of those
    // continues the text of the earlier ones.
    if matches!(model, ModelId::Hy3) && is_hy3_system(last) {
        return hy3_system_text(earlier);
    }
    if model == ModelId::Inkling2Mini {
        return inkling_before_last(earlier, last);
    }
    if model == ModelId::MuseGlimmer15_30b {
        // A first system message goes inside the system block, not after it.
        if earlier.is_empty() && is_glimmer_first_system(last) {
            return format!("{GLIMMER_BOS}<|start|>system<|message|>");
        }
        return glimmer_written(messages, earlier.len()) + &glimmer_header(&last.role);
    }
    let mut text = written(earlier, model);
    text.push_str(header(&last.role, model));
    text
}

/// Every message, each with its header and its end; GLM's text opens with
/// its own prefix and has no end marks.
fn written(messages: &[Message], model: ModelId) -> String {
    if matches!(model, ModelId::Flint1_1) {
        return flint_written(messages);
    }
    if matches!(model, ModelId::Qwen4_35bA3b) {
        return qwen4_written(messages);
    }
    if matches!(model, ModelId::GptOss20b) {
        return harmony_written(messages);
    }
    if matches!(model, ModelId::Hy3) {
        return hy3_written(messages);
    }
    if matches!(model, ModelId::Inkling2Mini) {
        return inkling_written(messages);
    }
    if model == ModelId::MuseGlimmer15_30b {
        return glimmer_written(messages, messages.len());
    }
    let glm = model.is_glm();
    let mut text = String::from(match model {
        ModelId::MiniCpm5_15bA2_5b => "<s>",
        _ if glm => "[gMASK]<sop>",
        _ if model.is_gemma() => "<bos>",
        _ => "",
    });
    let cascade = model == ModelId::NemotronCascade3_30bA3b;
    // Cascade 3's template always writes a system turn, empty without one.
    if cascade
        && !(messages.first()).is_some_and(|m| matches!(m.role.as_str(), "system" | "developer"))
    {
        text.push_str("<|im_start|>system\n<|im_end|>\n");
    }
    for m in messages {
        let content = m.content.trim();
        if model == ModelId::MiniCpm5_15bA2_5b && m.role == "assistant" {
            text.push_str(&minicpm5_answer(m.reasoning_content.as_deref(), content));
        } else {
            text.push_str(header(&m.role, model));
            if m.role == "assistant" {
                text.push_str(cascade_call_break(content, model));
            }
            text.push_str(content);
        }
        // ...and ends a turn of calls or of results with a line break.
        if cascade
            && (m.role == "tool" || m.role == "assistant" && content.ends_with("</tool_call>"))
        {
            text.push('\n');
        }
        if model.is_gemma() {
            text.push_str("<turn|>\n");
        } else if model == ModelId::MaxwellV1Flash {
            text.push_str("<|maxwell_end|>\n");
        } else if !glm {
            text.push_str("<|im_end|>\n");
        }
    }
    text
}

/// A past answer of MiniCPM5 up to its end mark, as its template writes it:
/// its reasoning (the `reasoning_content`, or else what `content` has up to its
/// `</think>`) in the think block, which is empty without any.
fn minicpm5_answer(reasoning: Option<&str>, content: &str) -> String {
    let (reasoning, content) = match reasoning {
        Some(reasoning) => (reasoning, content),
        None => match crate::tools::reasoning_end(content) {
            0 => ("", content),
            end => {
                let thought = content[..end - "</think>".len()].trim_end_matches('\n');
                let thought = thought.rsplit("<think>").next().unwrap_or(thought);
                (thought, content[end..].trim_start_matches('\n'))
            }
        },
    };
    let reasoning = reasoning.trim_matches('\n');
    // A call's arguments may name the tags: only the text before the calls counts.
    let said = content.split("<function name=").next().unwrap_or(content);
    if !reasoning.is_empty() {
        format!("<|im_start|>assistant\n<think>\n{reasoning}\n</think>\n\n{content}")
    } else if !said.contains("<think>") && !said.contains("</think>") {
        format!("<|im_start|>assistant\n<think>\n\n</think>\n\n{content}")
    } else {
        format!("<|im_start|>assistant\n{content}")
    }
}

/// Qwen4's text always opens with a system line that sets the reasoning
/// effort (IAMule asks for a direct answer: `off`), and every assistant turn
/// carries its think block, empty when it had no reasoning.
fn qwen4_written(messages: &[Message]) -> String {
    let mut text = String::from("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n");
    for m in messages {
        text.push_str(header(&m.role, ModelId::Qwen4_35bA3b));
        if m.role == "assistant" {
            text.push_str(m.reasoning_content.as_deref().unwrap_or("").trim());
            text.push_str("</think>");
        }
        text.push_str(m.content.trim());
        // Its template ends a tool result with a line break of its own.
        if m.role == "tool" {
            text.push('\n');
        }
        text.push_str("<|im_end|>\n");
    }
    text
}

const GLIMMER_BOS: &str = "<|begin_of_text|>";
/// Opens a message of the assistant, up to where the model names its recipient.
const GLIMMER_OPEN: &str = "<|start|>assistant";
/// Opens a message of the assistant, up to its recipient.
const GLIMMER_TURN: &str = "<|start|>assistant to=";
/// Opens a direct answer, with no private reasoning.
const GLIMMER_ANSWER: &str = "<|start|>assistant to=user<|message|>";
/// The roles of the messages IAMule writes itself, which the API never passes on
/// from a client: Muse Glimmer's system block with tools, and the prefill of a
/// forced call (Muse Glimmer's and MiniCPM5's).
pub(crate) const GLIMMER_SYSTEM_ROLE: &str = "system atem";
pub(crate) const FORCED_ROLE: &str = "assistant forced";
const GLIMMER_EOM: u32 = 200_007;
const GLIMMER_START: u32 = 200_022;
const GLIMMER_MESSAGE: u32 = 200_023;
/// `<|end_of_text|>` and `<|eot|>`, which end an answer.
const GLIMMER_ENDS: [u32; 2] = [200_001, 200_008];
const GLIMMER_IDENTITY: &str =
    "You are an open source large language model trained by Meta Superintelligence Labs";
/// The line of the recipients that a system block with tools has.
const GLIMMER_TOOL_RECIPIENT: &str =
    "- \"tool\" or \"[tool name]\": the name of the tool to call.\n";

/// Muse Glimmer's control marks and media placeholders, broken in a text that
/// is not IAMule's own so that it cannot be read as structure.
pub(crate) fn glimmer_text(text: &str) -> String {
    text.replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>")
}

/// Muse Glimmer's system block, as its template writes it: the `instructions`
/// of the request and, with `tools`, their definitions and the name of the
/// first. Without the line with the current date (the prompt would change every
/// day and the nodes would lose their caches), and with the lowest reasoning
/// strength unless the instructions set one.
pub(crate) fn glimmer_system(instructions: &str, tools: Option<(&str, &str)>) -> String {
    let mut instructions = glimmer_text(instructions);
    for (from, to) in [
        ("Reasoning effort", "Reasoning strength"),
        ("Reasoning Effort", "Reasoning Strength"),
        ("reasoning effort", "reasoning strength"),
        ("REASONING EFFORT", "REASONING STRENGTH"),
    ] {
        instructions = instructions.replace(from, to);
    }
    let set = instructions.to_lowercase().contains("reasoning strength:");
    let mut parts = vec![
        GLIMMER_IDENTITY.to_string(),
        "Knowledge cutoff: 2026-02-28.".to_string(),
    ];
    if !instructions.is_empty() {
        parts.push(instructions);
    }
    if let Some((definitions, _)) = tools {
        parts.push(definitions.to_string());
    }
    if !set {
        parts.push("Reasoning strength: 8.".to_string());
    }
    let (tool_line, tool_name) = match tools {
        Some((_, first)) => (
            GLIMMER_TOOL_RECIPIENT,
            format!(
                "\"[func_name] (e.g., {})\", ",
                glimmer_text(first).replace(['\r', '\n'], " ")
            ),
        ),
        None => ("", String::new()),
    };
    parts.push(format!(
        "Use the appropriate recipient for each message:\n\n\
         - \"self\": private reasoning and tool planning.\n\
         - \"commentary\": user-visible intermediate updates while the assistant will continue \
         working, including messages sent to the user before or between tool calls.\n\
         {tool_line}\
         - \"user\": messages that end the assistant turn, such as a completed response or \
         clarification question that waits for the user's reply; do not use for pre-tool updates \
         or partial responses.\n\n\
         # Valid recipients: \"self\", \"commentary\", {tool_name}\"user\"."
    ));
    parts.join("\n\n")
}

/// Whether `message`, the first one, is the system block or goes inside it.
fn is_glimmer_first_system(message: &Message) -> bool {
    matches!(
        message.role.as_str(),
        "system" | "developer" | GLIMMER_SYSTEM_ROLE
    )
}

fn glimmer_header(role: &str) -> String {
    match role {
        "assistant" => GLIMMER_ANSWER.to_string(),
        "system" | "developer" => format!("<|start|>{role}<|message|>"),
        // The roles `tools.rs` writes name the recipient or the tool.
        role if role.starts_with("assistant to=") || role.starts_with("tool ") => {
            format!("<|start|>{role}<|message|>")
        }
        _ => "<|start|>user<|message|>".to_string(),
    }
}

/// The system block and the first `count` of `messages`; the ones after say how
/// the last of those ends.
fn glimmer_written(messages: &[Message], count: usize) -> String {
    let first = messages.first().filter(|m| is_glimmer_first_system(m));
    let system = match first {
        Some(m) if m.role == GLIMMER_SYSTEM_ROLE => m.content.clone(),
        _ => glimmer_system(first.map_or("", |m| &m.content), None),
    };
    let mut text = format!("{GLIMMER_BOS}<|start|>system<|message|>{system}<|eot|>");
    let skipped = usize::from(first.is_some());
    for (i, m) in messages.iter().enumerate().take(count).skip(skipped) {
        text.push_str(&glimmer_header(&m.role));
        // What `tools.rs` writes comes escaped already, around marks of its own.
        let ours = m.role.starts_with("assistant to=") || m.role.starts_with("tool ");
        if ours {
            text.push_str(&m.content);
        } else {
            text.push_str(&glimmer_text(&m.content));
        }
        // A message of the assistant's followed by another does not end its turn.
        let goes_on = m.role.starts_with("assistant to=")
            && messages
                .get(i + 1)
                .is_some_and(|next| next.role.starts_with("assistant"));
        text.push_str(if goes_on { "<|eom|>" } else { "<|eot|>" });
    }
    text
}

/// The prompt: the first `count` of `messages`, and the assistant's turn. With
/// tools the model chooses the recipient (it may call one); without them it
/// answers the user at once. `prefill` is the open last message, if any, and
/// `forced` says it is the start of a call `tools.rs` wrote.
fn glimmer_prompt(messages: &[Message], count: usize, prefill: &str, forced: bool) -> String {
    let mut text = glimmer_written(messages, count);
    let tools = messages
        .first()
        .is_some_and(|m| m.role == GLIMMER_SYSTEM_ROLE);
    if forced && !prefill.is_empty() {
        // A forced call names its own recipient.
        text.push_str(GLIMMER_TURN);
        text.push_str(prefill);
    } else if (tools || forced) && prefill.is_empty() {
        text.push_str(GLIMMER_OPEN);
    } else {
        text.push_str(GLIMMER_ANSWER);
        text.push_str(&glimmer_text(prefill));
    }
    text
}

/// What `prompt` leaves written of the answer's first message: its tokens from
/// the last `<|start|>`.
fn glimmer_left_open(prompt: &[u32]) -> &[u32] {
    let at = prompt.iter().rposition(|&t| t == GLIMMER_START);
    at.map_or(&[], |at| &prompt[at..])
}

/// The bodies of the messages of `turn` that are for the user or for a tool.
/// The messages and their headers are told apart by token, so a mark written as
/// text stays text.
fn glimmer_bodies<E>(
    turn: &[u32],
    decode: &impl Fn(&[u32]) -> std::result::Result<String, E>,
) -> std::result::Result<String, E> {
    let mut out = String::new();
    for message in turn.split(|&t| t == GLIMMER_EOM) {
        // Without its `<|message|>` the header is still being written.
        let Some(at) = message.iter().position(|&t| t == GLIMMER_MESSAGE) else {
            continue;
        };
        let header = decode(&message[..at])?;
        let recipient = header.rsplit_once(" to=").map_or("", |(_, to)| to);
        let mut body = &message[at + 1..];
        while body.last().is_some_and(|t| GLIMMER_ENDS.contains(t)) {
            body = &body[..body.len() - 1];
        }
        // `self` is private reasoning.
        if recipient == "self" || body.is_empty() {
            continue;
        }
        if !out.is_empty() {
            out.push_str("\n\n");
        }
        out.push_str(&decode(body)?);
    }
    Ok(out)
}

/// What the client sees of `generated`, the answer so far, after what the prompt
/// left open (`glimmer_left_open`): the messages to the user and in commentary,
/// and the blocks of the calls, which `tools` reads. What it gives for the start
/// of an answer is the start of what it gives for the whole of it.
fn glimmer_visible<E>(
    opening: &[u32],
    generated: &[u32],
    decode: impl Fn(&[u32]) -> std::result::Result<String, E>,
) -> std::result::Result<String, E> {
    let written = glimmer_bodies(opening, &decode)?.len();
    let all = glimmer_bodies(&[opening, generated].concat(), &decode)?;
    Ok(all.get(written..).unwrap_or_default().to_string())
}

/// gpt-oss's Harmony format. IAMule leaves out the line with the current date
/// (the prompt would change every day and the nodes would lose their caches)
/// and fixes the reasoning effort at low.
const HARMONY_SYSTEM: &str = "<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\nKnowledge cutoff: 2024-06\n\nReasoning: low\n\n# Valid channels: analysis, commentary, final. Channel must be included for every message.<|end|>";

fn harmony_written(messages: &[Message]) -> String {
    let mut text = String::from(HARMONY_SYSTEM);
    for m in messages {
        text.push_str(harmony_header(&m.role));
        text.push_str(&m.content);
        // The official template closes the instructions with a blank line.
        if matches!(m.role.as_str(), "system" | "developer") {
            text.push_str("\n\n");
        }
        text.push_str("<|end|>");
    }
    text
}

/// What opens a Harmony message of `role`. An answer, past or to come, goes to
/// the `final` channel: IAMule asks for the direct answer, with no analysis.
fn harmony_header(role: &str) -> &'static str {
    match role {
        "system" | "developer" => "<|start|>developer<|message|># Instructions\n\n",
        "assistant" => "<|start|>assistant<|channel|>final<|message|>",
        _ => "<|start|>user<|message|>",
    }
}

fn flint_written(messages: &[Message]) -> String {
    let mut text = String::new();
    for m in messages {
        text.push_str(flint_header(&m.role));
        match m.role.as_str() {
            "assistant" => text.push_str(&m.content),
            "tool" => {
                text.push_str("<tool_response>");
                text.push_str(&flint_text(&m.content));
                text.push_str("</tool_response>");
            }
            "system" | "developer" | "user" => text.push_str(&flint_text(&m.content)),
            _ => text.push_str(&m.content),
        }
    }
    text
}

const HY3_BOS: &str = "<｜hy_begin_of_sentence:opensource｜>";
/// Hy3 answers directly unless asked to reason: its template's default effort.
const HY3_MODE: &str = "<｜reasoning_mode:opensource｜>reasoning_effort:no_think";
const HY3_USER: &str = "<｜hy_User:opensource｜>";
const HY3_ANSWER: &str = "<｜hy_Assistant:opensource｜><think:opensource></think:opensource>";
const HY3_EOS: &str = "<｜hy_eos:opensource｜>";

fn is_hy3_system(message: &Message) -> bool {
    matches!(message.role.as_str(), "system" | "developer")
}

/// The start of Hy3's text: its BOS and the system messages, joined.
fn hy3_system_text(messages: &[Message]) -> String {
    let mut text = String::from(HY3_BOS);
    for m in messages.iter().filter(|m| is_hy3_system(m)) {
        text.push_str(m.content.trim());
    }
    text
}

/// Hy3's template puts every system message, joined with nothing between, in
/// front of the first turn; the turns follow, an answer ending in its EOS.
fn hy3_written(messages: &[Message]) -> String {
    let mut text = hy3_system_text(messages);
    text.push_str(HY3_MODE);
    for m in messages.iter().filter(|m| !is_hy3_system(m)) {
        text.push_str(header(&m.role, ModelId::Hy3));
        text.push_str(m.content.trim());
        if m.role == "assistant" {
            text.push_str(HY3_EOS);
        }
    }
    text
}

fn flint_text(text: &str) -> String {
    text.replace('\0', "").trim().to_string()
}

/// Default thinking effort of `chat_template.jinja` when the caller sets none.
const INKLING_EFFORT: &str =
    "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>";

fn inkling_role(role: &str) -> &'static str {
    match role {
        "assistant" => "<|message_model|>",
        "system" | "developer" => "<|message_system|>",
        "tool" => "<|message_tool|>",
        _ => "<|message_user|>",
    }
}

/// One message as `chat_template.jinja` renders it, without the effort line.
fn inkling_message(message: &Message) -> String {
    let role = inkling_role(&message.role);
    let thinking = message
        .reasoning_content
        .as_deref()
        .filter(|text| !text.is_empty());
    let mut out = String::new();
    if message.role == "assistant"
        && let Some(thinking) = thinking
    {
        out.push_str(role);
        out.push_str("<|content_thinking|>");
        out.push_str(thinking);
        out.push_str("<|end_message|>");
    }
    // An empty user or system turn is still a text part. An assistant turn
    // that already carried thinking and has no text is not.
    let emit_text =
        !message.content.is_empty() || thinking.is_none() || message.role != "assistant";
    if emit_text {
        out.push_str(role);
        out.push_str("<|content_text|>");
        out.push_str(&message.content);
        out.push_str("<|end_message|>");
    }
    if message.role == "assistant" {
        out.push_str("<|content_model_end_sampling|>");
    }
    out
}

fn inkling_written(messages: &[Message]) -> String {
    let mut text = String::new();
    let mut effort = false;
    for message in messages {
        if !effort && message.role != "system" && message.role != "developer" {
            text.push_str(INKLING_EFFORT);
            effort = true;
        }
        text.push_str(&inkling_message(message));
    }
    if !effort {
        text.push_str(INKLING_EFFORT);
    }
    text
}

fn inkling_before_last(earlier: &[Message], last: &Message) -> String {
    let mut text = inkling_written(earlier);
    // `inkling_written` of a prefix that is only system messages emits the
    // effort line at the end. The template emits it just before the first
    // non-system message, which is what a user turn needs. Drop that trailing
    // effort when the last message is itself system, and keep it otherwise.
    if last.role == "system" || last.role == "developer" {
        if text.ends_with(INKLING_EFFORT) {
            text.truncate(text.len() - INKLING_EFFORT.len());
        }
    } else if !earlier
        .iter()
        .any(|message| message.role != "system" && message.role != "developer")
        && !text.ends_with(INKLING_EFFORT)
    {
        text.push_str(INKLING_EFFORT);
    }
    if last.role == "assistant"
        && let Some(thinking) = last
            .reasoning_content
            .as_deref()
            .filter(|text| !text.is_empty())
    {
        text.push_str("<|message_model|><|content_thinking|>");
        text.push_str(thinking);
        text.push_str("<|end_message|>");
    }
    text.push_str(inkling_role(&last.role));
    text.push_str("<|content_text|>");
    text
}

/// What opens a message of `role`, up to where its text begins. For a model
/// that `thinks`, an answer, past or to come, opens with the empty think
/// block: a past one is written as it was generated, so its tokens are the
/// ones the nodes hold already.
fn header(role: &str, model: ModelId) -> &'static str {
    match (model, role) {
        (ModelId::Flint1_1, role) => flint_header(role),
        // Its system text is written once, in front of the turns.
        (ModelId::Hy3, "system" | "developer") => "",
        (ModelId::Hy3, "assistant") => HY3_ANSWER,
        (ModelId::Hy3, _) => HY3_USER,
        (ModelId::GptOss20b, role) => harmony_header(role),
        (model, "system" | "developer") if model.is_glm() => "<|system|>",
        (model, "assistant") if model.is_glm() => "<|assistant|></think>",
        // Tool results follow `<|observation|>`, as its template writes them.
        (model, "tool") if model.is_glm() => "<|observation|>",
        (model, _) if model.is_glm() => "<|user|>",
        (model, "system" | "developer") if model.is_gemma() => "<|turn>system\n",
        // Gemma calls the assistant `model`.
        (model, "assistant") if model.is_gemma() => "<|turn>model\n",
        (model, _) if model.is_gemma() => "<|turn>user\n",
        // Qwen's format with its own marks; an answer opens with the empty think block
        // its template writes when thinking is off.
        (ModelId::MaxwellV1Flash, "system" | "developer") => "<|maxwell_start|>system\n",
        (ModelId::MaxwellV1Flash, "assistant") => {
            "<|maxwell_start|>assistant\n<think>\n\n</think>\n\n"
        }
        (ModelId::MaxwellV1Flash, _) => "<|maxwell_start|>user\n",
        // ChatML; an answer opens with the empty think block its template writes when
        // thinking is off.
        (ModelId::Raon1Mini, "assistant") => "<|im_start|>assistant\n<think></think>\n\n",
        (_, "system" | "developer") => "<|im_start|>system\n",
        (ModelId::Qwen4_35bA3b, "assistant") => "<|im_start|>assistant\n<think>",
        (ModelId::Qwen4_35bA3b | ModelId::NemotronCascade3_30bA3b, "tool") => "<|im_start|>tool\n",
        // Thinking is off: its template opens every answer, past or to come,
        // with an empty think block.
        (ModelId::NemotronLightning30bA3b | ModelId::NemotronCascade3_30bA3b, "assistant") => {
            "<|im_start|>assistant\n<think></think>"
        }
        (_, "assistant") if model.thinks() => "<|im_start|>assistant\n<think>\n\n</think>\n\n",
        (_, "assistant") => "<|im_start|>assistant\n",
        _ => "<|im_start|>user\n",
    }
}

fn flint_header(role: &str) -> &'static str {
    match role {
        "system" => "<|system|>",
        "developer" => "<|developer|>",
        "assistant" => "<|assistant|>",
        "tool" => "<|observation|>",
        _ => "<|user|>",
    }
}

/// Opens the assistant turn for generation, as in each model's `chat_template`.
fn generation_header(model: ModelId) -> &'static str {
    match model {
        ModelId::Flint1_1 => "<|assistant|>",
        ModelId::MiniCpm5_15bA2_5b => "<|im_start|>assistant\n<think>\n",
        ModelId::Qwen4_35bA3b => "<|im_start|>assistant\n<think></think>",
        // Thinking is off: Gemma 4 26B-A4B opens its answer with an empty thought,
        // as its template does; the Nemotron Bolt template adds nothing.
        ModelId::Gemma4_26bA4b => "<|turn>model\n<|channel>thought\n<channel|>",
        // The template does not open an assistant turn; the model starts it.
        ModelId::Inkling2Mini => "",
        _ => header("assistant", model),
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn no_picture_is_read_for_an_asker_that_left() {
        let dir = tempfile::tempdir().unwrap();
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let path = crate::node::tests::tiny_file(&dir);
        let peers = Arc::new(Mutex::new(PeerTable::new()));
        let parts = ModelParts::tiny(
            ModelId::Qwen35_4b,
            &path,
            crate::node::tests::TINY,
            &seeing_tokenizer(),
            peers,
        )
        .unwrap();
        let width = 256;
        let encoder = crate::image_encoder::FakeEncoder {
            width,
            calls: calls.clone(),
        };
        let parts = parts.seeing(ImageReader::new(Box::new(encoder), width));
        let two = [Message {
            role: "user".into(),
            content: format!("{IMAGE_MARK}{IMAGE_MARK}"),
            reasoning_content: None,
            images: vec![
                crate::image_encoder::tests::png(64, 96, 1).into(),
                crate::image_encoder::tests::png(64, 96, 2).into(),
            ],
        }];
        // It leaves after the first one is asked for.
        let asked = std::cell::Cell::new(0);
        let wanted = |_: &[u8]| {
            asked.set(asked.get() + 1);
            asked.get() == 1
        };
        assert!(parts.prompt_while(&two, &wanted).is_err());
        assert_eq!(calls.load(std::sync::atomic::Ordering::Relaxed), 1);
    }

    #[test]
    fn llama_serves_only_dense_models_without_ple_or_an_mtp_draft() {
        use iamule_model::testing::{tiny_dense_gguf_of, tiny_moe_gguf, tiny_qwen4exp_ple_gguf};
        let dir = tempfile::tempdir().unwrap();
        let config = |bytes: Vec<u8>| {
            let path = dir.path().join("tiny.gguf");
            std::fs::write(&path, bytes).unwrap();
            ModelConfig::read(&path).unwrap()
        };
        let dense = config(tiny_dense_gguf_of(2));
        assert!(llama_serves(&dense, false));
        assert!(!llama_serves(&dense, true), "an MTP draft");
        assert!(!llama_serves(&config(tiny_moe_gguf()), false), "experts");
        assert!(
            !llama_serves(&config(tiny_qwen4exp_ple_gguf()), false),
            "per-layer embeddings"
        );
    }

    use super::*;
    use crate::node::tests::hear;
    use clap::ValueEnum;
    use iamule_model::is_media;

    /// The panel's download and its `ready` state must ask for the same pieces.
    #[test]
    fn the_client_pieces_are_the_ones_needed_reports_for_every_model() {
        let dir = tempfile::tempdir().unwrap();
        for &model in ModelId::value_variants() {
            let (_, pieces) = client_parts(model).unwrap();
            let store =
                PieceStore::inspect(dir.path().join(model.to_string()), Manifest::builtin(model));
            let prefix = format!("{model} ");
            let reported: Vec<String> = needed(model, &store)
                .unwrap()
                .into_iter()
                .filter_map(|n| n.name.strip_prefix(&prefix).map(str::to_string))
                .collect();
            // The PLE table's pieces are reported as one, `ple`.
            let mut wanted: Vec<String> = Vec::new();
            for key in pieces.iter().map(|p| match p {
                PieceId::Ple(_) => "ple".to_string(),
                other => other.key().to_string(),
            }) {
                if wanted.last() != Some(&key) {
                    wanted.push(key);
                }
            }
            assert_eq!(reported, wanted, "{model}");
        }
    }

    #[test]
    fn a_turn_measures_its_pace_unless_it_drafts_beside_its_own_layers() {
        assert_eq!(pace(true, true, 8), Pace::Fixed(0));
        assert_eq!(pace(false, true, 8), Pace::MeasuredPlainFirst(8));
        assert_eq!(pace(false, false, 8), Pace::Measured(8));
        assert_eq!(pace(false, false, 2), Pace::Measured(2));
        assert_eq!(pace(false, false, 0), Pace::Measured(0));
    }

    /// Issue #182: a node's coordinator over its own whole chain on the GPU never calls
    /// its small model, so it keeps no room for that model's cache; the nodes' caches,
    /// on the same GPU, may take it. A turn that drafts keeps it.
    #[test]
    fn only_a_turn_that_drafts_keeps_room_for_the_draft_cache() {
        let draft = 1_500_000_000;
        assert_eq!(draft_room_bytes(pace(true, true, 8), draft), 0);
        assert_eq!(draft_room_bytes(pace(false, true, 8), draft), draft);
        assert_eq!(draft_room_bytes(pace(false, false, 8), draft), draft);
        assert_eq!(draft_room_bytes(Pace::Fixed(3), draft), draft);
    }

    #[test]
    fn no_chain_says_the_node_on_this_pc_must_be_running() {
        let missing = Missing {
            layers: (0..36).collect(),
            experts: Vec::new(),
        };
        let text = no_chain(&missing, 0).to_string();
        assert!(text.contains("no node runs layers 0..36"), "{text}");
        assert!(text.contains("(0 nodes connected)"), "{text}");
        // Over the internet a client goes out through the node on its PC: someone
        // who closed it must be told to start it again.
        assert!(text.contains("the node on this PC"), "{text}");
    }

    #[test]
    fn sensenova_loop_uses_the_chatml_template_of_qwen() {
        let messages = [Message {
            role: "user".into(),
            content: "Hi".into(),
            reasoning_content: None,
            images: Vec::new(),
        }];
        assert_eq!(
            chat_prompt(&messages, ModelId::SenseNovaLoop9b),
            chat_prompt(&messages, ModelId::Qwen35_9b)
        );
    }

    #[test]
    fn minicpm5_chat_prompt_follows_its_template() {
        let messages = [
            Message {
                role: "system".into(),
                content: "Be brief.".into(),
                reasoning_content: None,
                images: Vec::new(),
            },
            Message {
                role: "user".into(),
                content: " Hi ".into(),
                reasoning_content: None,
                images: Vec::new(),
            },
        ];
        assert_eq!(
            chat_prompt(&messages, ModelId::MiniCpm5_15bA2_5b),
            "<s><|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n\
             <|im_start|>assistant\n<think>\n"
        );

        let with_prior_assistant = [
            Message {
                role: "user".into(),
                content: "Hi".into(),
                reasoning_content: None,
                images: Vec::new(),
            },
            Message {
                role: "assistant".into(),
                content: "Hello.".into(),
                reasoning_content: Some("Thinking".into()),
                images: Vec::new(),
            },
            Message {
                role: "user".into(),
                content: "Again".into(),
                reasoning_content: None,
                images: Vec::new(),
            },
        ];
        assert_eq!(
            chat_prompt(&with_prior_assistant, ModelId::MiniCpm5_15bA2_5b),
            "<s><|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\nThinking\n\
             </think>\n\nHello.<|im_end|>\n<|im_start|>user\nAgain<|im_end|>\n<|im_start|>assistant\n\
             <think>\n"
        );
    }

    /// Derived by hand from `chat_template.jinja` of
    /// huggingface.co/openbmb/MiniCPM5-15B-A2.5B: a past answer's think block,
    /// and a forced call opened as with thinking off.
    #[test]
    fn minicpm5_keeps_reasoning_and_opens_a_forced_call_without_it() {
        let past =
            |content: &str| written(&[says("assistant", content)], ModelId::MiniCpm5_15bA2_5b);
        let turn = |think: &str, rest: &str| {
            format!("<s><|im_start|>assistant\n<think>\n{think}\n</think>\n\n{rest}<|im_end|>\n")
        };
        assert_eq!(past("Why.\n</think>\n\nBecause."), turn("Why.", "Because."));
        assert_eq!(
            past("<think>\nWhy.\n</think>\n\nBecause."),
            turn("Why.", "Because.")
        );
        assert_eq!(past("Because."), turn("", "Because."));
        // A `</think>` in a call's argument closes nothing.
        let call = "<function name=\"f\"><param name=\"a\"><![CDATA[</think>]]></param></function>";
        assert_eq!(past(call), turn("", call));

        let forced = [says("user", "Hi"), says(FORCED_ROLE, "<function name=\"")];
        let before =
            "<s><|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        let model = ModelId::MiniCpm5_15bA2_5b;
        assert_eq!(
            chat_prompt(&forced, model),
            format!("{before}<function name=\"")
        );
        assert_eq!(before_last_message(&forced, model), before);
    }

    #[test]
    fn minicpm5_answers_keep_the_marks_of_a_call() {
        let mut tokenizer = tiny_tokenizer();
        let marks = ["<function", "<|im_end|>"].map(|m| tokenizers::AddedToken::from(m, true));
        let _ = tokenizer.add_special_tokens(marks);
        let id = |mark: &str| tokenizer.token_to_id(mark).unwrap();
        let tokens = [1, id("<function"), id("<|im_end|>")];
        let eos = [id("<|im_end|>")];
        let text = |model| answer_text(&tokenizer, model, &eos, &tokens).unwrap();
        assert_eq!(text(ModelId::MiniCpm5_15bA2_5b), "t1 <function");
        assert_eq!(text(ModelId::Qwen3_4b), "t1");
    }

    #[test]
    fn chat_prompt_follows_the_qwen_format() {
        let messages = [
            Message {
                role: "system".into(),
                content: "Be brief.".into(),
                reasoning_content: None,
                images: Vec::new(),
            },
            Message {
                role: "user".into(),
                content: " Hi ".into(),
                reasoning_content: None,
                images: Vec::new(),
            },
        ];
        assert_eq!(
            chat_prompt(&messages, ModelId::Qwen3_4b),
            "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n\
             <|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
    }

    fn message(role: &str, content: &str, reasoning: Option<&str>) -> Message {
        Message {
            role: role.into(),
            content: content.into(),
            reasoning_content: reasoning.map(Into::into),
            images: Vec::new(),
        }
    }

    #[test]
    fn chat_prompt_follows_the_qwen4_format() {
        assert_eq!(
            chat_prompt(&[message("user", "Hola", None)], ModelId::Qwen4_35bA3b),
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n\
             <|im_start|>user\nHola<|im_end|>\n<|im_start|>assistant\n<think></think>"
        );
    }

    /// The text `Qwen4-35B-A3B.jinja` renders for the same messages, with
    /// `reasoning_effort = off`: a system message of the user follows the
    /// effort line, and each assistant turn keeps its think block.
    #[test]
    fn qwen4_keeps_a_user_system_message_and_prior_turns_as_its_template_does() {
        let messages = [
            message("system", "Be brief.", None),
            message("user", " Hi ", None),
            message("assistant", "Hello.", Some("Thinking")),
            message("user", "Again", None),
        ];
        assert_eq!(
            chat_prompt(&messages, ModelId::Qwen4_35bA3b),
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n\
             <|im_start|>system\nBe brief.<|im_end|>\n\
             <|im_start|>user\nHi<|im_end|>\n\
             <|im_start|>assistant\n<think>Thinking</think>Hello.<|im_end|>\n\
             <|im_start|>user\nAgain<|im_end|>\n\
             <|im_start|>assistant\n<think></think>"
        );
        // A turn with no reasoning still opens and closes its think block.
        let plain = [message("assistant", "Hi", None)];
        assert!(
            written(&plain, ModelId::Qwen4_35bA3b)
                .ends_with("<|im_start|>assistant\n<think></think>Hi<|im_end|>\n")
        );
        // Where the last message's text begins.
        assert_eq!(
            before_last_message(&messages, ModelId::Qwen4_35bA3b)
                .rsplit_once("<|im_start|>")
                .map(|(_, tail)| tail),
            Some("user\n")
        );
    }

    /// The text `chat_template.jinja` of Maxwell-V1-Flash renders with
    /// `enable_thinking` off.
    #[test]
    fn chat_prompt_follows_the_maxwell_format() {
        let messages = [
            message("system", "Be brief.", None),
            message("user", " Hi ", None),
            message("assistant", "Hello.", None),
            message("user", "Again", None),
        ];
        assert_eq!(
            chat_prompt(&messages, ModelId::MaxwellV1Flash),
            "<|maxwell_start|>system\nBe brief.<|maxwell_end|>\n\
             <|maxwell_start|>user\nHi<|maxwell_end|>\n\
             <|maxwell_start|>assistant\n<think>\n\n</think>\n\nHello.<|maxwell_end|>\n\
             <|maxwell_start|>user\nAgain<|maxwell_end|>\n\
             <|maxwell_start|>assistant\n<think>\n\n</think>\n\n"
        );
        assert_eq!(
            before_last_message(&messages, ModelId::MaxwellV1Flash)
                .rsplit_once("<|maxwell_start|>")
                .map(|(_, tail)| tail),
            Some("user\n")
        );
    }

    /// The text `chat_template.jinja` of Raon-1-mini renders with thinking off.
    #[test]
    fn chat_prompt_follows_the_raon_format() {
        let messages = [
            message("system", "Be brief.", None),
            message("user", " Hi ", None),
            message("assistant", "Hello.", None),
            message("user", "Again", None),
        ];
        assert_eq!(
            chat_prompt(&messages, ModelId::Raon1Mini),
            "<|im_start|>system\nBe brief.<|im_end|>\n\
             <|im_start|>user\nHi<|im_end|>\n\
             <|im_start|>assistant\n<think></think>\n\nHello.<|im_end|>\n\
             <|im_start|>user\nAgain<|im_end|>\n\
             <|im_start|>assistant\n<think></think>\n\n"
        );
    }

    #[test]
    fn chat_prompt_follows_the_gemma_format() {
        let turns = [
            says("system", "Be brief."),
            says("user", " Hi "),
            says("assistant", "Hello"),
            says("user", "Bye"),
        ];
        assert_eq!(
            chat_prompt(&turns, ModelId::NemotronBoltE4b),
            "<bos><|turn>system\nBe brief.<turn|>\n<|turn>user\nHi<turn|>\n\
             <|turn>model\nHello<turn|>\n<|turn>user\nBye<turn|>\n<|turn>model\n"
        );
        assert_eq!(
            before_last_message(&turns, ModelId::NemotronBoltE2b),
            "<bos><|turn>system\nBe brief.<turn|>\n<|turn>user\nHi<turn|>\n\
             <|turn>model\nHello<turn|>\n<|turn>user\n"
        );
    }

    #[test]
    fn gemma_26b_opens_the_answer_with_an_empty_thought() {
        assert_eq!(
            chat_prompt(&[says("user", "Hi")], ModelId::Gemma4_26bA4b),
            "<bos><|turn>user\nHi<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
        );
    }

    /// The markers are single tokens of Google's tokenizer, and the end marks are
    /// the ones llama.cpp stops at.
    #[test]
    #[ignore = "needs gemma-4-tokenizer.json in the models directory"]
    fn gemma_turn_markers_are_single_tokens() {
        let id = ModelId::NemotronBoltE4b;
        let tokenizer =
            Tokenizer::from_file(models::test_models_dir().join(id.tokenizer().name)).unwrap();
        let prompt = chat_prompt(&[says("user", "Hi")], id);
        let ids = tokenizer.encode(prompt.as_str(), false).unwrap();
        let ids = ids.get_ids();
        assert_eq!(&ids[..2], &[2, 105], "<bos><|turn>");
        assert!(ids.contains(&106), "<turn|>");
        assert_eq!(eos_tokens(&tokenizer, id), [106, 1, 50]);
    }

    #[test]
    fn inkling2_chat_prompt_follows_the_template() {
        let messages = [
            Message {
                role: "system".into(),
                content: "Be brief.".into(),
                reasoning_content: None,
                images: Vec::new(),
            },
            Message {
                role: "user".into(),
                content: " Hi ".into(),
                reasoning_content: None,
                images: Vec::new(),
            },
        ];
        assert_eq!(
            chat_prompt(&messages, ModelId::Inkling2Mini),
            "<|message_system|><|content_text|>Be brief.<|end_message|>\
             <|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>\
             <|message_user|><|content_text|> Hi <|end_message|>"
        );
        let with_prior = [
            Message {
                role: "user".into(),
                content: "Hi".into(),
                reasoning_content: None,
                images: Vec::new(),
            },
            Message {
                role: "assistant".into(),
                content: "Hello.".into(),
                reasoning_content: Some("Thinking".into()),
                images: Vec::new(),
            },
            Message {
                role: "user".into(),
                content: "Again".into(),
                reasoning_content: None,
                images: Vec::new(),
            },
        ];
        assert_eq!(
            chat_prompt(&with_prior, ModelId::Inkling2Mini),
            "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>\
             <|message_user|><|content_text|>Hi<|end_message|>\
             <|message_model|><|content_thinking|>Thinking<|end_message|>\
             <|message_model|><|content_text|>Hello.<|end_message|>\
             <|content_model_end_sampling|>\
             <|message_user|><|content_text|>Again<|end_message|>"
        );
    }

    #[test]
    fn flint_chat_prompt_follows_its_template() {
        let messages = [
            Message {
                role: "system".into(),
                content: "Be brief.".into(),
                reasoning_content: None,
                images: Vec::new(),
            },
            Message {
                role: "user".into(),
                content: " Hi ".into(),
                reasoning_content: None,
                images: Vec::new(),
            },
            Message {
                role: "assistant".into(),
                content: "Hello.".into(),
                reasoning_content: Some("Thinking".into()),
                images: Vec::new(),
            },
            Message {
                role: "user".into(),
                content: "Again".into(),
                reasoning_content: None,
                images: Vec::new(),
            },
        ];
        assert_eq!(
            chat_prompt(&messages, ModelId::Flint1_1),
            "<|system|>Be brief.<|user|>Hi<|assistant|>Hello.<|user|>Again<|assistant|>"
        );
    }

    #[test]
    fn gpt_oss_chat_prompt_follows_harmony() {
        const SYSTEM: &str = "<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\nKnowledge cutoff: 2024-06\n\nReasoning: low\n\n# Valid channels: analysis, commentary, final. Channel must be included for every message.<|end|>";
        let messages = [
            says("system", "Be brief."),
            says("user", "Hi"),
            says("assistant", "Hello."),
            says("user", "Again"),
        ];
        assert_eq!(
            chat_prompt(&messages, ModelId::GptOss20b),
            format!(
                "{SYSTEM}<|start|>developer<|message|># Instructions\n\nBe brief.\n\n<|end|>\
                 <|start|>user<|message|>Hi<|end|>\
                 <|start|>assistant<|channel|>final<|message|>Hello.<|end|>\
                 <|start|>user<|message|>Again<|end|>\
                 <|start|>assistant<|channel|>final<|message|>"
            )
        );
    }

    #[test]
    fn gpt_oss_without_a_system_message_still_opens_with_the_harmony_one() {
        let text = chat_prompt(&[says("user", "Hi")], ModelId::GptOss20b);
        assert!(
            text.starts_with(HARMONY_SYSTEM) && text.contains("<|start|>user<|message|>Hi<|end|>")
        );
        // What the last message adds on top of the earlier ones is its header.
        assert_eq!(
            before_last_message(&[says("user", "Hi")], ModelId::GptOss20b),
            format!("{HARMONY_SYSTEM}<|start|>user<|message|>")
        );
    }

    /// The Harmony marks are one token each and the answer stops at the three that end it.
    #[test]
    #[ignore = "needs gpt-oss-20b-tokenizer.json in the test models directory"]
    fn gpt_oss_stops_at_return_and_end() {
        let path = crate::models::test_models_dir().join(crate::models::GPT_OSS_TOKENIZER.name);
        let tokenizer = Tokenizer::from_file(path).unwrap();
        assert_eq!(
            eos_tokens(&tokenizer, ModelId::GptOss20b),
            [200002, 200007, 200012]
        );
        let prompt = chat_prompt(
            &[
                says("system", "Be brief."),
                says("user", "Hi"),
                says("assistant", "Ok."),
                says("user", "Again"),
            ],
            ModelId::GptOss20b,
        );
        let ids = tokenize(&tokenizer, &prompt).unwrap();
        for mark in ["<|start|>", "<|message|>", "<|channel|>", "<|end|>"] {
            let id = tokenizer.token_to_id(mark).unwrap();
            assert_eq!(
                ids.iter().filter(|&&t| t == id).count(),
                prompt.matches(mark).count(),
                "{mark}"
            );
        }
    }

    #[test]
    fn hy3_chat_prompt_follows_its_template() {
        let messages = [
            says("system", "Be brief."),
            says("user", " Hi "),
            says("assistant", "Hello."),
            says("user", "Again"),
        ];
        assert_eq!(
            chat_prompt(&messages, ModelId::Hy3),
            format!(
                "{HY3_BOS}Be brief.{HY3_MODE}{HY3_USER}Hi{HY3_ANSWER}Hello.{HY3_EOS}\
                 {HY3_USER}Again{HY3_ANSWER}"
            )
        );
    }

    #[test]
    fn hy3_system_messages_are_joined_before_the_first_turn() {
        let none = [says("user", "Hi")];
        assert_eq!(
            chat_prompt(&none, ModelId::Hy3),
            format!("{HY3_BOS}{HY3_MODE}{HY3_USER}Hi{HY3_ANSWER}")
        );
        let late = [
            says("system", "A."),
            says("user", "Hi"),
            says("developer", "B."),
        ];
        assert_eq!(
            chat_prompt(&late, ModelId::Hy3),
            format!("{HY3_BOS}A.B.{HY3_MODE}{HY3_USER}Hi{HY3_ANSWER}")
        );
    }

    #[test]
    fn hy3_prompt_up_to_the_last_message_is_a_prefix_of_the_whole_prompt() {
        let messages = [
            says("system", "Be brief."),
            says("user", "Hi"),
            says("assistant", "Hello."),
            says("user", "Again"),
            says("system", "Late."),
        ];
        for n in 1..=messages.len() {
            let before = before_last_message(&messages[..n], ModelId::Hy3);
            assert!(
                chat_prompt(&messages[..n], ModelId::Hy3).starts_with(&before),
                "{n}: {before}"
            );
        }
        // A system message last, after another one.
        let late = [
            says("system", "A."),
            says("user", "Hi"),
            says("developer", "B."),
        ];
        let before = before_last_message(&late, ModelId::Hy3);
        assert_eq!(before, format!("{HY3_BOS}A."));
        assert!(chat_prompt(&late, ModelId::Hy3).starts_with(&before));
    }

    #[test]
    #[ignore = "needs Hy3-tokenizer.json in the test models directory"]
    fn hy3_answers_end_at_its_eos_tokens() {
        let tokenizer =
            Tokenizer::from_file(models::test_models_dir().join(models::HY3_TOKENIZER.name))
                .unwrap();
        let mut ids = eos_tokens(&tokenizer, ModelId::Hy3);
        ids.sort();
        assert_eq!(ids, [120025, 120026]);
        // Each marker of the chat format is one token.
        for marker in [
            HY3_BOS,
            HY3_USER,
            "<｜hy_Assistant:opensource｜>",
            "<think:opensource>",
            "</think:opensource>",
            "<｜reasoning_mode:opensource｜>",
        ] {
            assert_eq!(tokenize(&tokenizer, marker).unwrap().len(), 1, "{marker}");
        }
    }

    #[test]
    #[ignore = "needs Raon-1-mini-tokenizer.json in the test models directory"]
    fn the_raon_tokenizer_splits_digits_in_threes_and_keeps_its_marks() {
        // Its pre-tokenizer has lookahead (`fancy-regex`) and an NFC normalizer.
        let tokenizer =
            Tokenizer::from_file(models::test_models_dir().join(models::RAON_TOKENIZER.name))
                .unwrap();
        let mut ids = eos_tokens(&tokenizer, ModelId::Raon1Mini);
        ids.sort();
        assert_eq!(ids, [259_200, 259_202]);
        assert_eq!(tokenize(&tokenizer, "<|im_start|>").unwrap(), [259_201]);
        assert_eq!(tokenize(&tokenizer, "<|im_end|>").unwrap(), [259_202]);
        assert_eq!(tokenize(&tokenizer, "<think>").unwrap(), [259_213]);
        let encoding = tokenizer.encode("1234567", false).unwrap();
        assert_eq!(encoding.get_tokens(), ["1", "234", "567"]);
        let text = tokenizer.decode(encoding.get_ids(), false).unwrap();
        assert_eq!(text, "1234567");
    }

    /// The system block its template writes without tools, instructions or date.
    const GLIMMER_PLAIN: &str = "You are an open source large language model trained by Meta \
        Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\nReasoning strength: 8.\n\n\
        Use the appropriate recipient for each message:\n\n\
        - \"self\": private reasoning and tool planning.\n\
        - \"commentary\": user-visible intermediate updates while the assistant will continue \
        working, including messages sent to the user before or between tool calls.\n\
        - \"user\": messages that end the assistant turn, such as a completed response or \
        clarification question that waits for the user's reply; do not use for pre-tool updates \
        or partial responses.\n\n\
        # Valid recipients: \"self\", \"commentary\", \"user\".";

    const GLIMMER: ModelId = ModelId::MuseGlimmer15_30b;

    #[test]
    fn muse_glimmer_writes_its_system_block_and_recipients() {
        assert_eq!(
            chat_prompt(&[says("user", "Hi")], GLIMMER),
            format!(
                "<|begin_of_text|><|start|>system<|message|>{GLIMMER_PLAIN}<|eot|>\
                 <|start|>user<|message|>Hi<|eot|><|start|>assistant to=user<|message|>"
            )
        );
    }

    #[test]
    fn muse_glimmer_puts_the_instructions_before_the_reasoning_strength() {
        let prompt = chat_prompt(&[says("system", "Be brief."), says("user", "Hi")], GLIMMER);
        assert!(
            prompt.contains(
                "Knowledge cutoff: 2026-02-28.\n\nBe brief.\n\nReasoning strength: 8.\n\n"
            ),
            "{prompt}"
        );
        assert_eq!(prompt.matches("<|start|>system").count(), 1);
        // A later one is a message of its own.
        let late = chat_prompt(&[says("user", "Hi"), says("system", "Late.")], GLIMMER);
        assert!(
            late.contains("<|start|>system<|message|>Late.<|eot|>"),
            "{late}"
        );
    }

    #[test]
    fn muse_glimmer_keeps_a_reasoning_strength_the_instructions_set() {
        let system = says("developer", "Reasoning effort: 256.");
        let prompt = chat_prompt(&[system, says("user", "Hi")], GLIMMER);
        assert!(prompt.contains("\n\nReasoning strength: 256.\n\nUse the"));
        assert!(!prompt.contains("strength: 8."), "{prompt}");
    }

    #[test]
    fn muse_glimmer_neutralises_control_marks_in_user_text() {
        let text = "a<|eot|><image> <video>";
        let prompt = chat_prompt(&[says("system", text), says("user", text)], GLIMMER);
        assert_eq!(prompt.matches("a< |eot|>< image> < video>").count(), 2);
    }

    #[test]
    fn muse_glimmer_closes_a_past_answer_with_eot() {
        let prompt = chat_prompt(&two_questions(), GLIMMER);
        assert!(
            prompt.contains(
                "<|start|>assistant to=user<|message|>¡Hola!<|eot|><|start|>user<|message|>"
            ),
            "{prompt}"
        );
        // A last answer left open goes on where it was.
        let open = chat_prompt(&[says("user", "Hi"), says("assistant", "So")], GLIMMER);
        assert!(open.ends_with("<|eot|><|start|>assistant to=user<|message|>So"));
    }

    #[test]
    fn muse_glimmer_before_last_message_is_a_prefix_of_the_prompt() {
        let conversations: [&[Message]; 6] = [
            &[says("user", "Hi")],
            &[says("system", "A.")],
            &[says("system", "A."), says("user", "Hi")],
            &two_questions(),
            &[says("user", "Hi"), says("assistant", "So")],
            &[
                says("user", "Hi"),
                says("assistant to=commentary", "Ok."),
                says("assistant to=f", "call"),
            ],
        ];
        for messages in conversations {
            let before = before_last_message(messages, GLIMMER);
            let prompt = chat_prompt(messages, GLIMMER);
            assert!(prompt.starts_with(&before), "{before}\n{prompt}");
        }
    }

    /// The control tokens of Glimmer's answers, by their ids.
    const GLIMMER_MARKS: [(&str, u32); 5] = [
        ("<|start|>", GLIMMER_START),
        ("<|message|>", GLIMMER_MESSAGE),
        ("<|eom|>", GLIMMER_EOM),
        ("<|eot|>", 200_008),
        ("<|end_of_text|>", 200_001),
    ];

    /// A stand-in tokenizer: a token per mark and one per character of the rest.
    fn glimmer_ids(mut text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        while !text.is_empty() {
            let mark = GLIMMER_MARKS.iter().find(|(m, _)| text.starts_with(m));
            let (id, len) = match mark {
                Some(&(mark, id)) => (id, mark.len()),
                None => {
                    let c = text.chars().next().expect("not empty");
                    (u32::from(c), c.len_utf8())
                }
            };
            ids.push(id);
            text = &text[len..];
        }
        ids
    }

    fn glimmer_decode(ids: &[u32]) -> std::result::Result<String, std::convert::Infallible> {
        let text = |&id: &u32| match GLIMMER_MARKS.iter().find(|(_, mark)| *mark == id) {
            Some((mark, _)) => (*mark).to_string(),
            None => char::from_u32(id).expect("a character").to_string(),
        };
        Ok(ids.iter().map(text).collect())
    }

    fn visible_after(opening: &str, generated: &[u32]) -> String {
        glimmer_visible(&glimmer_ids(opening), generated, glimmer_decode).unwrap()
    }

    fn visible(opening: &str, raw: &str) -> String {
        visible_after(opening, &glimmer_ids(raw))
    }

    #[test]
    fn glimmer_visible_passes_a_direct_answer() {
        assert_eq!(visible(GLIMMER_ANSWER, "Paris."), "Paris.");
        // What the prompt already wrote of the answer is not given again.
        let so = format!("{GLIMMER_ANSWER}So ");
        assert_eq!(visible(&so, "it is."), "it is.");
        assert_eq!(
            glimmer_left_open(&glimmer_ids(
                "<|start|>assistant to=a<|message|>b<|eot|><|start|>assistant"
            )),
            glimmer_ids(GLIMMER_OPEN)
        );
    }

    #[test]
    fn glimmer_visible_reads_a_header_the_model_finishes() {
        assert_eq!(visible(GLIMMER_OPEN, " to=user<|message|>Paris."), "Paris.");
        let raw = " to=self<|message|>hmm<|eom|><|start|>assistant to=user<|message|>Paris.";
        assert_eq!(visible(GLIMMER_OPEN, raw), "Paris.");
    }

    #[test]
    fn glimmer_visible_keeps_commentary_and_tool_calls() {
        let raw = " to=commentary<|message|>Let me check.<|eom|>\
                   <|start|>assistant to=f<|message|><atem:function_calls>x<|eom|>\
                   <|start|>assistant to=g<|message|><atem:function_calls>y<|eot|>";
        assert_eq!(
            visible(GLIMMER_OPEN, raw),
            "Let me check.\n\n<atem:function_calls>x\n\n<atem:function_calls>y"
        );
        // After a forced call's prefill, only what the model adds.
        let forced = "<|start|>assistant to=f<|message|><atem:function_calls>\n";
        assert_eq!(visible(forced, "rest<|eot|>"), "rest");
    }

    #[test]
    fn glimmer_visible_tells_marks_by_token_not_by_text() {
        // The same letters as characters are the answer's own text.
        let typed: Vec<u32> = "a<|eom|>b<|message|><".chars().map(u32::from).collect();
        assert_eq!(
            visible_after(GLIMMER_ANSWER, &typed),
            "a<|eom|>b<|message|><"
        );
        // Nothing of a tail is held back.
        assert_eq!(visible(GLIMMER_ANSWER, "1 <"), "1 <");
    }

    #[test]
    fn glimmer_visible_is_monotonic_over_every_prefix() {
        let raw = " to=self<|message|>a <b> <|eom|><|start|>assistant to=commentary<|message|>\
                   Sí, 1 < 2.<|eom|><|start|>assistant to=f<|message|><atem:function_calls>z<|eot|>";
        let raw = glimmer_ids(raw);
        let whole = visible_after(GLIMMER_OPEN, &raw);
        for at in 0..raw.len() {
            let part = visible_after(GLIMMER_OPEN, &raw[..at]);
            assert!(whole.starts_with(&part), "{at}: {part:?} of {whole:?}");
        }
    }

    #[test]
    fn glimmer_visible_strips_the_end_marks() {
        for end in ["<|eot|>", "<|end_of_text|>"] {
            assert_eq!(visible(GLIMMER_ANSWER, &format!("Ok.{end}")), "Ok.");
        }
    }

    #[test]
    #[ignore = "needs Muse-Glimmer-1.5-30B-tokenizer.json in the test models directory"]
    fn muse_glimmer_marks_are_single_tokens() {
        let path = models::test_models_dir().join(models::MUSE_GLIMMER_TOKENIZER.name);
        let tokenizer = Tokenizer::from_file(path).unwrap();
        for (mark, id) in [
            ("<|begin_of_text|>", Some(200_000)),
            ("<|end_of_text|>", Some(200_001)),
            ("<|eom|>", Some(200_007)),
            ("<|eot|>", Some(200_008)),
            ("<|start|>", Some(GLIMMER_START)),
            ("<|message|>", Some(GLIMMER_MESSAGE)),
        ] {
            let ids = tokenize(&tokenizer, mark).unwrap();
            assert_eq!(ids.len(), 1, "{mark}: {ids:?}");
            if let Some(id) = id {
                assert_eq!(ids, [id], "{mark}");
            }
        }
        assert_eq!(eos_tokens(&tokenizer, GLIMMER), [200_008, 200_001]);
        // The model writes ` to` and `=user`: a prompt must not end in `to=`.
        assert_eq!(tokenize(&tokenizer, " to=user").unwrap().len(), 2);
    }

    fn says(role: &str, content: &str) -> Message {
        Message {
            role: role.into(),
            content: content.into(),
            reasoning_content: None,
            images: Vec::new(),
        }
    }

    #[test]
    fn a_last_assistant_message_is_left_open_for_the_model_to_continue() {
        let open = |text: &str| [says("user", "Hi"), says("assistant", text)];
        assert_eq!(
            chat_prompt(&open("<tool_call>\n"), ModelId::Qwen3_4b),
            "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n<tool_call>\n"
        );
        let qwen4 = chat_prompt(&open("<tool_call>\n<function="), ModelId::Qwen4_35bA3b);
        assert!(
            qwen4.ends_with("<|im_start|>assistant\n<think></think><tool_call>\n<function="),
            "{qwen4}"
        );
        assert_eq!(
            chat_prompt(&open("<tool_call>"), ModelId::Glm47Flash),
            "[gMASK]<sop><|user|>Hi<|assistant|></think><tool_call>"
        );
        // An empty one is the prompt without it.
        assert_eq!(
            chat_prompt(&open(""), ModelId::Qwen3_4b),
            chat_prompt(&[says("user", "Hi")], ModelId::Qwen3_4b)
        );
        // Inkling's template opens no assistant turn: it is written as a past one.
        let inkling = open("So");
        assert_eq!(
            chat_prompt(&inkling, ModelId::Inkling2Mini),
            inkling_written(&inkling)
        );
        // MiniCPM5's header leaves `<think>` open: the prefill would be reasoning.
        let minicpm = open("So");
        assert_eq!(
            chat_prompt(&minicpm, ModelId::MiniCpm5_15bA2_5b),
            format!(
                "{}{}",
                written(&minicpm, ModelId::MiniCpm5_15bA2_5b),
                generation_header(ModelId::MiniCpm5_15bA2_5b)
            )
        );
    }

    #[test]
    fn an_open_last_turn_begins_where_the_prompt_without_it_ends() {
        for model in [
            ModelId::Qwen3_4b,
            ModelId::Qwen4_35bA3b,
            ModelId::Glm47Flash,
        ] {
            let messages = [says("user", "Hi"), says("assistant", "<tool_call>")];
            let before = before_last_message(&messages, model);
            assert_eq!(before, chat_prompt(&messages[..1], model), "{model}");
            assert!(
                chat_prompt(&messages, model).starts_with(&before),
                "{model}"
            );
        }
    }

    #[test]
    fn a_request_fits_or_says_by_how_much_it_does_not() {
        assert_eq!(fit(100, None, 4096), Ok(DEFAULT_MAX_TOKENS));
        assert_eq!(fit(4000, None, 4096), Ok(96));
        assert_eq!(fit(4095, Some(1), 4096), Ok(1));
        let e = fit(4000, Some(200), 4096).unwrap_err();
        assert_eq!((e.prompt, e.requested, e.limit), (4000, 200, 4096));
        assert_eq!(
            e.to_string(),
            "This model's maximum context length is 4096 tokens. However, you requested 4200 \
             tokens (4000 in the messages, 200 in the completion). Please reduce the length of \
             the messages or completion."
        );
        assert!(fit(4096, None, 4096).is_err());
    }

    /// What a peer announces of `model`: the whole of a tiny model of `config`
    /// if `serves`, and `units` of memory offered.
    fn tiny_peer(table: &Mutex<PeerTable>, peer: PeerId, model: &str, serves: bool, units: u32) {
        use iamule_model::testing::{TINY_EXPERTS, TINY_LAYERS};
        let tramos = match serves {
            true => vec![iamule_net::Tramo {
                layers: 0..TINY_LAYERS,
                trunk: true,
                experts: 0..TINY_EXPERTS,
            }],
            false => Vec::new(),
        };
        hear(
            &mut lock(table),
            peer,
            Some(iamule_net::Holdings {
                model: model.into(),
                tramos,
                offer: units,
                accepts: 0b11,
                ..Default::default()
            }),
        );
    }

    /// A conversation stays with its model while some chain covers it, though the
    /// network moved to another; once none does, it moves, and the client lets go
    /// of the model it left.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_conversation_follows_the_network_only_once_its_model_is_gone() {
        use iamule_model::testing::{tiny_mla_gguf, tiny_moe_gguf};
        let dir = tempfile::tempdir().unwrap();
        let (top, low) = (dir.path().join("top.gguf"), dir.path().join("low.gguf"));
        std::fs::write(&top, tiny_mla_gguf()).unwrap();
        std::fs::write(&low, tiny_moe_gguf()).unwrap();
        let rung = |id, name: &str| crate::ladder::Rung {
            id,
            name: name.into(),
            need: 1 << 40,
            cache_reserve: 0,
            coordinator: 0,
        };
        let ladder = Ladder {
            rungs: vec![
                rung(ModelId::Glm47Flash, "top.gguf"),
                rung(ModelId::Qwen3_4b, "low.gguf"),
            ],
        };
        let models = [
            (ModelId::Glm47Flash, top.as_path(), "top.gguf"),
            (ModelId::Qwen3_4b, low.as_path(), "low.gguf"),
        ];
        let waits = crate::ladder::Waits {
            listen: Duration::from_secs(3600),
            ..Default::default()
        };
        let config = crate::bench::loopback(Vec::new());
        let client = ChatClient::of_tiny_models(config, ladder, waits, &models, &tiny_tokenizer())
            .await
            .unwrap();
        // The network serves the low model; a node still serves the top one whole.
        let old = PeerId::random();
        tiny_peer(&client.peers, old, "top.gguf", true, 0);
        for _ in 0..2 {
            tiny_peer(&client.peers, PeerId::random(), "low.gguf", false, 10);
        }
        // A conversation of the top model, held by this client.
        let question: Vec<String> = (0..40).map(|i| format!("t{}", 1 + i % 30)).collect();
        let messages = vec![says("user", &question.join(" "))];
        let top_parts = client.parts(ModelId::Glm47Flash).await.unwrap();
        let target = RemoteTarget {
            timing: Default::default(),
            ends: top_parts.ends.clone(),
            stages: client.node.clone().into(),
            model: "top.gguf".into(),
            chain: Vec::new(),
            asker: client.node.peer_id(),
            conversation: None,
            session: new_session(),
            finder: None,
            turn: Default::default(),
            mtp: None,
            audit: None,
            audited: false,
            seen: Vec::new(),
            whole: Default::default(),
            media: Default::default(),
        };
        let tokens = top_parts.prompt(&messages).unwrap();
        lock(&top_parts.pool).put(Conversation::going_on(
            target,
            Drafter::None,
            tokens.tokens,
            0,
        ));
        drop(top_parts);

        let asked = |messages: &[Message]| {
            let messages = messages.to_vec();
            move |_: ModelId| messages.clone()
        };
        let going_on = asked(&messages);
        let follow = client.follow(&going_on);
        let followed = tokio::time::timeout(Duration::from_secs(10), follow).await;
        let followed = followed.unwrap();
        assert_eq!(
            (followed.model, followed.moved),
            (ModelId::Glm47Flash, false)
        );
        // A new conversation goes with the network's model.
        let other = vec![says("user", "t9 t8 t7")];
        let new = asked(&other);
        let follow = client.follow(&new);
        let followed = tokio::time::timeout(Duration::from_secs(10), follow).await;
        let followed = followed.unwrap();
        assert_eq!((followed.model, followed.moved), (ModelId::Qwen3_4b, false));

        // The node of the top model goes over to the low one.
        tiny_peer(&client.peers, old, "low.gguf", false, 10);
        let going_on = asked(&messages);
        let follow = client.follow(&going_on);
        let followed = tokio::time::timeout(Duration::from_secs(10), follow).await;
        let followed = followed.unwrap();
        assert_eq!((followed.model, followed.moved), (ModelId::Qwen3_4b, true));
        let loaded: Vec<ModelId> = client.loaded().iter().map(|p| p.id).collect();
        assert_eq!(loaded, [ModelId::Qwen3_4b], "it let go of the top model");
    }

    /// A cached chain through a node that just failed is not worth going on
    /// with; one through a different node still is.
    #[test]
    fn a_pooled_chain_through_a_cooled_node_is_not_reused() {
        use iamule_model::testing::{TINY_EXPERTS, TINY_LAYERS};
        let (cold, live) = (PeerId::random(), PeerId::random());
        let chain = |peer| {
            hops(&vec![(
                peer,
                iamule_net::Tramo {
                    layers: 0..TINY_LAYERS,
                    trunk: true,
                    experts: 0..TINY_EXPERTS,
                },
            )])
        };
        let avoid = Cooling::default();
        assert!(avoids(&chain(cold), &avoid.without()));
        avoid.cool(cold);
        assert!(!avoids(&chain(cold), &avoid.without()));
        assert!(avoids(&chain(live), &avoid.without()));
    }

    /// The whole flow of a turn that finds its pooled chain through a node that
    /// just cooled: `take_avoiding` drops the conversation and `new_chat` builds
    /// a chain through the other node that covers the model.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_turn_through_a_cooled_node_takes_a_new_chat_through_another() {
        use iamule_model::testing::{TINY_EXPERTS, TINY_LAYERS, tiny_moe_gguf};
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("low.gguf");
        std::fs::write(&path, tiny_moe_gguf()).unwrap();
        let ladder = Ladder {
            rungs: vec![crate::ladder::Rung {
                id: ModelId::Qwen3_4b,
                name: "low.gguf".into(),
                need: 1 << 40,
                cache_reserve: 0,
                coordinator: 0,
            }],
        };
        let waits = crate::ladder::Waits {
            listen: Duration::from_secs(3600),
            ..Default::default()
        };
        let config = crate::bench::loopback(Vec::new());
        let models = [(ModelId::Qwen3_4b, path.as_path(), "low.gguf")];
        let client = ChatClient::of_tiny_models(config, ladder, waits, &models, &tiny_tokenizer())
            .await
            .unwrap();
        let (cold, live) = (PeerId::random(), PeerId::random());
        tiny_peer(&client.peers, cold, "low.gguf", true, 0);
        tiny_peer(&client.peers, live, "low.gguf", true, 0);

        // A conversation of this client, pooled with a chain through `cold`.
        let parts = client.parts(ModelId::Qwen3_4b).await.unwrap();
        let question: Vec<String> = (0..40).map(|i| format!("t{}", 1 + i % 30)).collect();
        let messages = vec![says("user", &question.join(" "))];
        let prompt = parts.prompt(&messages).unwrap();
        let chain = hops(&vec![(
            cold,
            iamule_net::Tramo {
                layers: 0..TINY_LAYERS,
                trunk: true,
                experts: 0..TINY_EXPERTS,
            },
        )]);
        let target = RemoteTarget {
            timing: Default::default(),
            ends: parts.ends.clone(),
            stages: client.node.clone().into(),
            model: "low.gguf".into(),
            chain,
            asker: client.node.peer_id(),
            conversation: None,
            session: new_session(),
            finder: None,
            turn: Default::default(),
            mtp: None,
            audit: None,
            audited: false,
            seen: Vec::new(),
            whole: Default::default(),
            media: Default::default(),
        };
        lock(&parts.pool).put(Conversation::going_on(
            target,
            Drafter::None,
            prompt.tokens.clone(),
            0,
        ));

        // While `cold` is warm the conversation goes on along its chain.
        let owner = Origin {
            asker: client.node.peer_id(),
            session: None,
            scope: Scope::Everyone,
        };
        let taken = parts.pooled(owner.clone(), &prompt.tokens);
        let taken = taken.expect("a warm node keeps its conversation");
        lock(&parts.pool).put(taken);

        // The question that goes on with it holds it: making room forgets the rest.
        let ready = parts.clone();
        let next = ready.ready(&messages, None, Some(1), false, None, owner.clone());
        let mut next = next.unwrap().holding_its_chat();
        parts.forget_pooled();
        lock(&parts.pool).put(next.chat.take().expect("held, not forgotten"));

        // Once it cools the take drops the conversation, as `answer` does, and
        // the new chat avoids the node.
        client.avoid.cool(cold);
        assert!(parts.pooled(owner.clone(), &prompt.tokens).is_none());
        assert!(lock(&parts.pool).is_empty());
        let stages: Stages = client.node.clone().into();
        let mut on_wait = |_: &str| {};
        let asked = owner.clone();
        let new_chat = parts.new_chat(&stages, Duration::from_secs(10), false, asked, &mut on_wait);
        let (chat, _) = tokio::time::timeout(Duration::from_secs(10), new_chat)
            .await
            .expect("a chain through the other node is found")
            .unwrap();
        let peers: Vec<PeerId> = chat.target.inner.chain.iter().map(|h| h.peer).collect();
        assert_eq!(peers, [live], "the new chat went around the cooled node");

        // With no other node for its layers, the cooled one keeps its conversation.
        tiny_peer(&client.peers, cold, "low.gguf", false, 0);
        lock(&parts.pool).put(Conversation::going_on(
            chat.target.inner,
            Drafter::None,
            prompt.tokens.clone(),
            0,
        ));
        client.avoid.cool(live);
        assert!(parts.pooled(owner, &prompt.tokens).is_some());
    }

    /// The tokens a conversation holds are one more than its text tokenized
    /// again: near the limit, the question goes as tokenized.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_prompt_that_only_fits_as_tokenized_is_not_refused() {
        use iamule_model::testing::tiny_moe_gguf;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("low.gguf");
        std::fs::write(&path, tiny_moe_gguf()).unwrap();
        let ladder = Ladder {
            rungs: vec![crate::ladder::Rung {
                id: ModelId::Qwen3_4b,
                name: "low.gguf".into(),
                need: 1 << 40,
                cache_reserve: 0,
                coordinator: 0,
            }],
        };
        let config = crate::bench::loopback(Vec::new());
        let models = [(ModelId::Qwen3_4b, path.as_path(), "low.gguf")];
        let tokenizer = crate::conversation::merging_tokenizer();
        let client =
            ChatClient::of_tiny_models(config, ladder, Default::default(), &models, &tokenizer)
                .await
                .unwrap();
        let parts = client.parts(ModelId::Qwen3_4b).await.unwrap();
        let owner = Origin {
            asker: client.node.peer_id(),
            session: None,
            scope: Scope::Everyone,
        };
        let target = RemoteTarget {
            timing: Default::default(),
            ends: parts.ends.clone(),
            stages: client.node.clone().into(),
            model: "low.gguf".into(),
            chain: Vec::new(),
            asker: owner.asker,
            conversation: None,
            session: new_session(),
            finder: None,
            turn: Default::default(),
            mtp: None,
            audit: None,
            audited: false,
            seen: Vec::new(),
            whole: Default::default(),
            media: Default::default(),
        };
        let held: Vec<u32> = [vec![2; 40], vec![0, 1, 3, 3]].concat();
        lock(&parts.pool).put(Conversation::going_on(target, Drafter::None, held, 0));
        let text = "c".repeat(40) + "abddcc";
        let tokens = tokenize(&tokenizer, &text).unwrap();
        let prompt = Prompt {
            tokens: tokens.clone(),
            text,
            media: Default::default(),
        };
        let room = parts.context() - tokens.len();
        let messages = [says("user", "c")];
        let prepared = (parts.clone())
            .ready(&messages, Some(prompt), Some(room), false, None, owner)
            .unwrap();
        assert_eq!(prepared.prompt.tokens, tokens);
    }

    /// A conversation as the pool sees it, with the chain it holds.
    struct Held {
        tokens: Vec<u32>,
        chain: Vec<Hop>,
    }

    impl Live for Held {
        fn owner(&self) -> Origin {
            Origin {
                asker: PeerId::from_bytes(&[0, 2, 1, 1]).unwrap(),
                session: None,
                scope: Scope::Everyone,
            }
        }
        fn tokens(&self) -> &[u32] {
            &self.tokens
        }
        fn last_message(&self) -> usize {
            0
        }
        fn bytes(&self) -> u64 {
            1
        }
    }

    /// The pool gives a conversation back only while its chain avoids the
    /// cooled nodes; once one cools, the take drops it (and the caller builds a
    /// new chain).
    #[test]
    fn the_pool_drops_a_conversation_whose_node_cooled() {
        use iamule_model::testing::{TINY_EXPERTS, TINY_LAYERS};
        let peer = PeerId::random();
        let prompt: Vec<u32> = (0..64).collect();
        let held = || Held {
            tokens: prompt.clone(),
            chain: hops(&vec![(
                peer,
                iamule_net::Tramo {
                    layers: 0..TINY_LAYERS,
                    trunk: true,
                    experts: 0..TINY_EXPERTS,
                },
            )]),
        };
        let avoid = Cooling::default();
        let mut pool = Pool::new();
        pool.put(held());
        let owner = held().owner();
        let warm = avoid.without();
        let taken = take_avoiding(&mut pool, owner.clone(), &prompt, &warm, |c| &c.chain);
        assert!(taken.is_some(), "a warm node keeps its conversation");
        pool.put(held());
        avoid.cool(peer);
        let cooled = avoid.without();
        assert!(take_avoiding(&mut pool, owner, &prompt, &cooled, |c| &c.chain).is_none());
        assert!(pool.is_empty(), "the cooled conversation left the pool");
    }

    #[test]
    fn only_a_turn_with_nothing_said_goes_again_with_the_network_model() {
        let uncovered = || no_chain(&Missing::default(), 1);
        assert!(goes_again(false, &uncovered()));
        // Wrapped as the chain's rebuild wraps it.
        assert!(goes_again(false, &uncovered().context("after: x")));
        // A word of the answer is out: it cannot start again.
        assert!(!goes_again(true, &uncovered()));
        assert!(!goes_again(false, &anyhow!("the connection closed")));
    }

    #[test]
    fn the_qwen_rungs_share_one_small_draft_model() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("small.gguf");
        std::fs::write(&path, iamule_model::testing::tiny_moe_gguf()).unwrap();
        let load = || {
            let config = ModelConfig::read(&path).unwrap();
            let file = GgufFile::open(&path);
            Arc::new(
                Stage::load(&mut file.unwrap(), StageSpec::full(&config), &Device::Cpu).unwrap(),
            )
        };
        let drafts = SmallDraft::default();
        assert!(drafts.cached().is_none());
        // The 4B loads it; the 14B finds it.
        let four = drafts.keep(load());
        let fourteen = drafts.cached().expect("loaded once");
        assert!(Arc::ptr_eq(&four, &fourteen));
        // Both loaded it at once: the second keeps the first's.
        assert!(Arc::ptr_eq(&drafts.keep(load()), &four));
        // Once no model uses it, it goes.
        drop((four, fourteen));
        assert!(drafts.cached().is_none());
    }

    #[test]
    fn a_conversation_too_long_for_the_draft_goes_without_it() {
        assert_eq!(drafting(DRAFT_POSITIONS), AHEAD);
        assert_eq!(drafting(DRAFT_POSITIONS + 1), 0);
    }

    #[test]
    fn sessions_never_repeat() {
        let sessions: std::collections::HashSet<u64> = (0..10_000).map(|_| new_session()).collect();
        assert_eq!(sessions.len(), 10_000);
    }

    #[test]
    fn the_next_session_cannot_be_guessed_from_the_last() {
        let sessions: Vec<u64> = (0..1_000).map(|_| new_session()).collect();
        let near = |w: &[u64]| w[1].abs_diff(w[0]) < 1 << 32;
        assert!(!sessions.windows(2).any(near), "{sessions:?}");
    }

    #[test]
    fn the_last_message_begins_after_its_header() {
        let messages = [
            says("system", "be brief"),
            says("user", "hola"),
            says("assistant", "¡Hola!"),
            says("user", "¿qué tal?"),
        ];
        let before = before_last_message(&messages, ModelId::Qwen3_4b);
        assert!(chat_prompt(&messages, ModelId::Qwen3_4b).starts_with(&before));
        assert!(before.ends_with("<|im_start|>user\n"), "{before}");
        assert_eq!(
            &chat_prompt(&messages, ModelId::Qwen3_4b)[before.len()..],
            "¿qué tal?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
    }

    /// A conversation of two questions and the answer between them.
    fn two_questions() -> [Message; 3] {
        [
            says("user", "hola"),
            says("assistant", "¡Hola!"),
            says("user", "¿qué tal?"),
        ]
    }

    #[test]
    fn a_past_answer_is_written_as_it_was_generated() {
        for model in [ModelId::Qwen3_4b, ModelId::Qwen3_14b, ModelId::Qwen3_4b2507] {
            let first = chat_prompt(&[says("user", "hola")], model);
            let next = chat_prompt(&two_questions(), model);
            assert!(
                next.starts_with(&format!("{first}¡Hola!<|im_end|>\n")),
                "{next}"
            );
        }
    }

    #[test]
    fn nanbeige_uses_chatml_without_a_think_block() {
        let text = chat_prompt(&two_questions(), ModelId::Nanbeige43_33b);
        assert!(text.starts_with("<|im_start|>user\n"), "{text}");
        assert!(text.ends_with("<|im_start|>assistant\n"), "{text}");
        assert!(!text.contains("<think>"), "{text}");
    }

    #[test]
    fn nemotron_lightning_uses_chatml() {
        // Thinking is off: its template opens every answer, past or to come,
        // with an empty think block.
        assert_eq!(
            chat_prompt(&two_questions(), ModelId::NemotronLightning30bA3b),
            "<|im_start|>user\nhola<|im_end|>\n\
             <|im_start|>assistant\n<think></think>¡Hola!<|im_end|>\n\
             <|im_start|>user\n¿qué tal?<|im_end|>\n\
             <|im_start|>assistant\n<think></think>"
        );
    }

    /// Its template always writes a system turn, empty when the request has none.
    #[test]
    fn nemotron_cascade3_uses_chatml_with_an_empty_system_turn() {
        assert_eq!(
            chat_prompt(&two_questions(), ModelId::NemotronCascade3_30bA3b),
            "<|im_start|>system\n<|im_end|>\n\
             <|im_start|>user\nhola<|im_end|>\n\
             <|im_start|>assistant\n<think></think>¡Hola!<|im_end|>\n\
             <|im_start|>user\n¿qué tal?<|im_end|>\n\
             <|im_start|>assistant\n<think></think>"
        );
    }

    #[test]
    fn nemotron_cascade3_before_last_message_is_a_prefix_of_the_prompt() {
        let model = ModelId::NemotronCascade3_30bA3b;
        let [hi, answer, again] = two_questions();
        let system = says("system", "Be brief.");
        let conversations: [&[Message]; 6] = [
            std::slice::from_ref(&hi),
            std::slice::from_ref(&system),
            &[hi.clone(), answer.clone()],
            &[system.clone(), hi.clone()],
            &[hi.clone(), answer.clone(), again],
            &[system.clone(), hi.clone(), answer.clone()],
        ];
        for messages in conversations {
            let before = before_last_message(messages, model);
            let prompt = chat_prompt(messages, model);
            assert!(prompt.starts_with(&before), "{before:?} in {prompt:?}");
        }
    }

    /// A forced call is prefilled as a past one is written, so the next turn
    /// reuses the cache.
    #[test]
    fn nemotron_cascade3_opens_a_forced_call_on_its_own_line() {
        let model = ModelId::NemotronCascade3_30bA3b;
        let open = says("assistant", "<tool_call>\n<function=");
        let prompt = chat_prompt(&[says("user", "hola"), open], model);
        assert!(
            prompt.ends_with("<think></think>\n<tool_call>\n<function="),
            "{prompt:?}"
        );
    }

    #[test]
    fn an_instruct_model_answers_without_a_think_block() {
        let text = chat_prompt(&[says("user", "hola")], ModelId::Qwen3_4b2507);
        assert!(text.ends_with("<|im_start|>assistant\n"), "{text}");
        assert!(!chat_prompt(&two_questions(), ModelId::Qwen3_4b2507).contains("<think>"));
    }

    #[test]
    fn glm_chat_prompt_follows_its_template() {
        for glm in [ModelId::Glm47Flash, ModelId::Glm45Air] {
            assert_eq!(
                chat_prompt(&[says("system", "Be brief."), says("user", "Hi")], glm),
                "[gMASK]<sop><|system|>Be brief.<|user|>Hi<|assistant|></think>"
            );
            assert_eq!(
                chat_prompt(
                    &[
                        says("user", " Hi "),
                        says("assistant", "Hello!"),
                        says("user", "¿qué tal?")
                    ],
                    glm
                ),
                "[gMASK]<sop><|user|>Hi<|assistant|></think>Hello!<|user|>¿qué tal?<|assistant|></think>"
            );
        }
    }

    #[test]
    fn glm_keeps_a_conversation_reusable_between_turns() {
        for glm in [ModelId::Glm47Flash, ModelId::Glm45Air] {
            let messages = two_questions();
            let before = before_last_message(&messages, glm);
            assert!(before.ends_with("<|user|>"), "{before}");
            assert_eq!(
                &chat_prompt(&messages, glm)[before.len()..],
                "¿qué tal?<|assistant|></think>"
            );
            assert_eq!(
                before_last_message(&[says("user", "hola")], glm),
                "[gMASK]<sop><|user|>"
            );
            let first = chat_prompt(&[says("user", "hola")], glm);
            assert!(chat_prompt(&messages, glm).starts_with(&format!("{first}¡Hola!<|user|>")));
        }
    }

    #[test]
    fn a_glm_client_needs_no_draft_model() {
        assert!(ModelId::Glm47Flash.draft().is_none());
        assert!(ModelId::Glm45Air.draft().is_none());
        for model in [
            ModelId::Qwen3_4b,
            ModelId::Qwen3_14b,
            ModelId::Qwen3_30bA3b,
            ModelId::Qwen3_4b2507,
            ModelId::Qwen3_30bA3b2507,
        ] {
            assert_eq!(model.draft().map(|d| d.name), Some(models::DRAFT.name));
        }
    }

    #[test]
    fn a_qwen_client_still_drafts_with_the_small_model() {
        for model in [
            ModelId::Qwen3_4b,
            ModelId::Qwen3_14b,
            ModelId::Qwen3_30bA3b,
            ModelId::Qwen3_4b2507,
            ModelId::Qwen3_30bA3b2507,
        ] {
            let small = DraftKind::SmallModel(models::DRAFT);
            assert_eq!(draft_kind(model, MTP_DRAFT), small);
            assert_eq!(draft_kind(model, 0), small);
        }
        // GLM drafts with its MTP layer, never downloads the small model, and
        // with IAMULE_MTP_DRAFT=0 does not draft at all.
        for glm in [ModelId::Glm47Flash, ModelId::Glm45Air] {
            assert_eq!(draft_kind(glm, MTP_DRAFT), DraftKind::Mtp(MTP_DRAFT));
            assert_eq!(draft_kind(glm, 5), DraftKind::Mtp(5));
            assert_eq!(draft_kind(glm, 0), DraftKind::None);
            assert!(glm.draft().is_none());
        }
    }

    #[test]
    fn iamule_audit_zero_turns_the_audit_off() {
        assert!(audit_enabled(None));
        assert!(audit_enabled(Some("1")));
        assert!(!audit_enabled(Some("0")));
    }

    #[test]
    fn iamule_mtp_draft_sets_the_tokens_the_mtp_proposes() {
        assert_eq!(mtp_draft(None).unwrap(), MTP_DRAFT);
        assert_eq!(mtp_draft(Some("0")).unwrap(), 0);
        assert_eq!(mtp_draft(Some(" 3 ")).unwrap(), 3);
        let err = mtp_draft(Some("two")).unwrap_err().to_string();
        assert!(err.contains("IAMULE_MTP_DRAFT"), "{err}");
        // A check of the drafts and the token before them stays row by row.
        assert_eq!(mtp_draft(Some("15")).unwrap(), CHECKED_MAX);
        let err = mtp_draft(Some("16")).unwrap_err().to_string();
        assert!(
            err.contains("IAMULE_MTP_DRAFT") && err.contains("15"),
            "{err}"
        );
    }

    #[test]
    fn iamule_lookup_sets_the_longest_run_looked_up() {
        assert_eq!(lookup_max(None).unwrap(), LOOKUP_MAX);
        assert_eq!(lookup_max(Some("0")).unwrap(), 0);
        assert_eq!(lookup_max(Some(" 7 ")).unwrap(), 7);
        assert_eq!(lookup_max(Some("15")).unwrap(), CHECKED_MAX);
        let err = lookup_max(Some("16")).unwrap_err().to_string();
        assert!(err.contains("IAMULE_LOOKUP") && err.contains("15"), "{err}");
        let err = lookup_max(Some("on")).unwrap_err().to_string();
        assert!(err.contains("IAMULE_LOOKUP"), "{err}");
    }

    #[test]
    #[ignore = "needs the GLM tokenizer download"]
    fn glm_answers_end_at_its_eos_tokens() {
        for (model, name, want) in [
            (
                ModelId::Glm47Flash,
                models::GLM_TOKENIZER.name,
                [154820, 154827, 154829],
            ),
            (
                ModelId::Glm45Air,
                models::GLM45_AIR_TOKENIZER.name,
                [151329, 151336, 151338],
            ),
        ] {
            let tokenizer = Tokenizer::from_file(models::test_models_dir().join(name)).unwrap();
            let mut ids = eos_tokens(&tokenizer, model);
            ids.sort();
            assert_eq!(ids, want, "{model}");
        }
    }

    /// A Qwen3.6 target and the MTP draft that proposes from its states, loaded
    /// from `IAMULE_TEST_MODEL` (the full GGUF or the `first4` cut) and the MTP
    /// safetensors shards, found in the GGUF's folder or in the folders named
    /// by `IAMULE_LOCAL_GGUF_DIRS`.
    struct Qwen36Mtp {
        stage: Arc<Stage>,
        draft: Arc<Mutex<MtpDraft>>,
        tokenizer: Tokenizer,
        prompt: Vec<u32>,
        eos: Vec<u32>,
    }

    impl Qwen36Mtp {
        fn load() -> Self {
            let id = ModelId::Qwen36_35bA3b;
            let path = models::test_model_path(id);
            let dir = path.parent().unwrap().to_path_buf();
            let model = ModelConfig::read(&path).unwrap();
            let device = Device::cuda_if_available(0).unwrap_or(Device::Cpu);
            let load = |spec| Stage::load(&mut GgufFile::open(&path).unwrap(), spec, &device);
            let stage = Arc::new(load(StageSpec::full(&model)).unwrap());
            let ends = Arc::new(
                load(StageSpec {
                    layers: 0..0,
                    embed: true,
                    head: true,
                    experts: 0..0,
                })
                .unwrap(),
            );

            // The MTP layer is the block after the trunk; the manifest tells
            // the layout of the safetensors shards, imported from disk.
            let store = PieceStore::open(dir.join(id.to_string()), Manifest::builtin(id)).unwrap();
            store.import_mtp_local(&dir).unwrap();
            let layout = store.manifest().layout(&store.headers().unwrap()).unwrap();
            let tensors = store
                .manifest()
                .mtp_tensors(&store.mtp_headers().unwrap())
                .unwrap();
            let piece = store.read(&PieceId::Mtp).unwrap();
            let mut source =
                MtpSource::new(&piece, &tensors, model.num_layers as u32, &layout.metadata)
                    .unwrap();
            let mtp = Arc::new(Mtp::load(&mut source, &model, &device).unwrap());

            let tokenizer = Tokenizer::from_file(dir.join(id.tokenizer().name)).unwrap();
            let prompt = tokenize(
                &tokenizer,
                "<|im_start|>user\nHola, cu\u{e9}ntame un cuento<|im_end|>\n<|im_start|>assistant\n</think>\n\n",
            )
            .unwrap();
            Self {
                stage,
                draft: Arc::new(Mutex::new(MtpDraft::new(mtp, ends))),
                eos: eos_tokens(&tokenizer, id),
                tokenizer,
                prompt,
            }
        }

        /// A target of this model that hands its states to the draft.
        fn target(&self) -> HiddenStage {
            HiddenStage {
                stage: self.stage.clone(),
                cache: self.stage.new_cache(),
                draft: self.draft.clone(),
            }
        }
    }

    /// A whole model run in process whose states go to its MTP draft, as a
    /// remote chain's do (`RemoteTarget`).
    struct HiddenStage {
        stage: Arc<Stage>,
        cache: iamule_model::KvCache,
        draft: Arc<Mutex<MtpDraft>>,
    }

    impl GreedyLm for HiddenStage {
        async fn argmax(&mut self, tokens: &[u32], offset: usize) -> anyhow::Result<Vec<u32>> {
            use iamule_model::{CHUNK, HiddenDraft, NoExperts};
            let mut last = None;
            for (c, chunk) in tokens.chunks(CHUNK).enumerate() {
                let first = c * CHUNK;
                let embedded = self.stage.embed(chunk)?;
                let states =
                    self.stage
                        .forward(&embedded, offset + first, &mut self.cache, &NoExperts)?;
                let next = &tokens[first + 1..(first + CHUNK + 1).min(tokens.len())];
                lock(&self.draft).absorb(offset + first, &states, next)?;
                last = Some(states);
            }
            self.stage.predict(&last.context("nothing to compute")?)
        }
    }

    /// Loads Qwen3.6 and its MTP layer (from the safetensors shards) and runs
    /// `continue_hidden_stream` with the MTP as the draft: the MTP must propose
    /// tokens the target accepts on at least one step, so
    /// `GenStats::accepted` is greater than zero. `IAMULE_TEST_MODEL` = the
    /// Qwen3.6 GGUF (the full 22 GB one needs >= 32 GB of RAM; the `first4`
    /// cut, 3 GB, fits 15 GB), `IAMULE_LOCAL_GGUF_DIRS` = the folder holding
    /// `Qwen3.6-35B-A3B-mtp-00025-of-00026.safetensors` and
    /// `Qwen3.6-35B-A3B-mtp-00026-of-00026.safetensors`;
    /// then `cargo test --release -p iamule qwen36_mtp_accepts_drafts --
    /// --ignored --test-threads=1`.
    #[test]
    #[ignore = "needs the Qwen3.6 GGUF and its two MTP safetensors shards"]
    fn qwen36_mtp_accepts_drafts() {
        let fixture = Qwen36Mtp::load();
        let mut target = fixture.target();
        let mut run = |max_new| {
            futures::executor::block_on(iamule_model::continue_hidden_stream(
                &mut target,
                &fixture.draft,
                &fixture.prompt,
                0,
                max_new,
                Pace::Fixed(3),
                0,
                &fixture.eos,
                |_| {},
            ))
            .unwrap()
        };
        // Warm the weights and the MTP cache.
        run(4);
        let continued = run(16);
        eprintln!(
            "qwen36_mtp_accepts_drafts: accepted={}/{}",
            continued.stats.accepted, continued.stats.tokens
        );
        assert!(
            continued.stats.accepted > 0,
            "MTP proposed no accepted tokens: {:?}",
            continued.stats
        );
    }

    /// Generating 64 greedy tokens from Qwen3.6 with no speculation, with
    /// lookup, and with the MTP draft must give the same text: greedy decoding
    /// is deterministic, so any draft that disagrees is a bug. Same setup as
    /// [`qwen36_mtp_accepts_drafts`]; run it as
    /// `cargo test --release -p iamule
    /// qwen36_greedy_same_text_with_and_without_speculation -- --ignored
    /// --test-threads=1`.
    #[test]
    #[ignore = "needs the Qwen3.6 GGUF and its two MTP safetensors shards"]
    fn qwen36_greedy_same_text_with_and_without_speculation() {
        use iamule_model::{continue_hidden_stream, generate, generate_lookup};
        let fixture = Qwen36Mtp::load();
        let (n, ids, eos) = (64, &fixture.prompt, &fixture.eos);
        let (plain, _) = futures::executor::block_on(generate(
            &mut SharedLm::new(fixture.stage.clone()),
            ids,
            n,
            eos,
        ))
        .unwrap();
        let (lookup, _) = futures::executor::block_on(generate_lookup(
            &mut SharedLm::new(fixture.stage.clone()),
            ids,
            n,
            LOOKUP_MAX,
            eos,
        ))
        .unwrap();
        let mtp = futures::executor::block_on(continue_hidden_stream(
            &mut fixture.target(),
            &fixture.draft,
            ids,
            0,
            n,
            Pace::Fixed(3),
            0,
            eos,
            |_| {},
        ))
        .unwrap();
        assert_eq!(plain, lookup, "lookup diverged from plain");
        assert_eq!(plain, mtp.tokens, "MTP diverged from plain");
        eprintln!(
            "qwen36_greedy_same_text_with_and_without_speculation: {n} tokens, mtp accepted={}, text={:?}",
            mtp.stats.accepted,
            fixture.tokenizer.decode(&plain, false).unwrap()
        );
    }

    #[test]
    fn embedding_needs_the_ends_and_every_ple_piece() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tiny.gguf");
        let bytes = iamule_model::testing::tiny_qwen4exp_ple_gguf();
        std::fs::write(&path, &bytes).unwrap();
        let spec = crate::manifest::SourceSpec {
            path: &path,
            format: crate::manifest::SourceFormat::Gguf,
            url: String::new(),
            name: String::new(),
            sha256: crate::models::sha256_hex(&path).unwrap(),
        };
        let manifest = crate::manifest::generate("tiny", &[spec]).unwrap();
        assert_eq!(
            embedding_pieces(&manifest),
            [PieceId::Ends, PieceId::Ple(0)]
        );
        // A model without the table needs the ends alone.
        let plain = Manifest::builtin(ModelId::Qwen3_4b);
        assert_eq!(embedding_pieces(plain), [PieceId::Ends]);
    }

    #[test]
    fn a_client_takes_its_pieces_from_a_local_gguf() {
        use crate::manifest::{SourceFormat, SourceSpec, generate};
        use sha2::{Digest, Sha256};

        let (library, dir) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let path = crate::node::tests::tiny_file(&library);
        let file = std::fs::read(&path).unwrap();
        let spec = SourceSpec {
            path: &path,
            format: SourceFormat::Gguf,
            url: String::new(),
            name: String::new(),
            sha256: models::hex_of(Sha256::new().chain_update(&file)),
        };
        let manifest = Box::leak(Box::new(generate("tiny", &[spec]).unwrap()));
        let store = PieceStore::open(dir.path().join("pieces"), manifest).unwrap();
        let shelf = Shelf {
            roots: vec![std::fs::canonicalize(library.path()).unwrap()],
            own: None,
            done: Arc::default(),
        };
        let needed = needed_after_import(ModelId::Qwen3_4b, &store, &shelf).unwrap();
        // The pieces, named "<model> <key>", came from the GGUF; files do not.
        let pieces: Vec<_> = needed.iter().filter(|n| n.name.contains(' ')).collect();
        assert!(!pieces.is_empty() && pieces.iter().all(|n| n.here));
    }

    #[test]
    fn a_gguf_holds_every_piece_but_no_file() {
        let dir = tempfile::tempdir().unwrap();
        let store = PieceStore::inspect(
            dir.path().join("pieces"),
            Manifest::builtin(ModelId::Qwen3_4b),
        );
        let needed = needed(ModelId::Qwen3_4b, &store).unwrap();
        assert!(needed.iter().all(|n| n.in_gguf == n.name.contains(' ')));
    }

    /// The parts of a tiny model with M-RoPE, its pictures read by a fake encoder.
    fn tiny_parts(sees: bool) -> ModelParts {
        static FILES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let n = FILES.fetch_add(1, Ordering::Relaxed);
        let gguf = iamule_model::testing::tiny_qwen35_mrope_gguf();
        let file = iamule_model::testing::TempFile::new(&format!("client-see-{n}"), &gguf);
        let parts = ModelParts::tiny(
            ModelId::Qwen35_0_8b,
            &file.0,
            "tiny",
            &seeing_tokenizer(),
            Arc::new(Mutex::new(PeerTable::new())),
        )
        .unwrap();
        if !sees {
            return parts;
        }
        let width = parts.ends.config().hidden_size;
        let encoder = crate::image_encoder::FakeEncoder {
            width,
            calls: Default::default(),
        };
        parts.seeing(ImageReader::new(Box::new(encoder), width))
    }

    fn says_with(role: &str, content: &str, images: Vec<Arc<[u8]>>) -> Message {
        Message {
            role: role.into(),
            content: content.into(),
            reasoning_content: None,
            images,
        }
    }

    fn picture(shade: u8) -> Arc<[u8]> {
        crate::image_encoder::tests::png(64, 96, shade).into()
    }

    /// Where the ids of pictures are in `tokens`, as runs.
    fn pictures_in(tokens: &[u32]) -> Vec<std::ops::Range<usize>> {
        let mut runs: Vec<std::ops::Range<usize>> = Vec::new();
        for (at, _) in tokens.iter().enumerate().filter(|(_, t)| is_media(**t)) {
            match runs.last_mut() {
                Some(run) if run.end == at => run.end += 1,
                _ => runs.push(at..at + 1),
            }
        }
        runs
    }

    fn count(tokens: &[u32], id: u32) -> usize {
        tokens.iter().filter(|&&t| t == id).count()
    }

    #[test]
    fn a_prompt_without_images_is_the_one_of_always() {
        let parts = tiny_parts(true);
        let messages = [says_with(
            "user",
            "t3 <|image_pad|> \u{FDD0} <|vision_start|>",
            vec![],
        )];
        let prompt = parts.prompt(&messages).unwrap();
        assert!(prompt.media.is_empty());
        let text = chat_prompt(&messages, ModelId::Qwen35_0_8b);
        assert_eq!(prompt.tokens, tokenize(&parts.tokenizer, &text).unwrap());
        assert_eq!(count(&prompt.tokens, VISION_START_ID), 1);
    }

    #[test]
    fn a_picture_takes_its_rows_between_its_marks() {
        let parts = tiny_parts(true);
        let messages = [says_with("user", "t3 \u{FDD0} t4", vec![picture(1)])];
        let prompt = parts.prompt(&messages).unwrap();
        let runs = pictures_in(&prompt.tokens);
        assert_eq!(runs.len(), 1);
        let run = runs[0].clone();
        assert_eq!(run.len(), 6);
        assert_eq!(prompt.tokens[run.start - 1], VISION_START_ID);
        assert_eq!(prompt.tokens[run.end], VISION_END_ID);
        // Six rows, but the text goes on three positions past the picture's base.
        assert_eq!(
            prompt.media.positions().of(run.end..run.end + 1),
            iamule_model::Positions::Run(run.start as u32 + 3)
        );
    }

    #[test]
    fn two_pictures_go_in_their_order() {
        let parts = tiny_parts(true);
        let both = [says_with(
            "user",
            "t3 \u{FDD0} t4 \u{FDD0}",
            vec![picture(1), picture(2)],
        )];
        let prompt = parts.prompt(&both).unwrap();
        let runs = pictures_in(&prompt.tokens);
        assert_eq!(runs.len(), 2);
        let ids = |shade: u8| {
            let alone = [says_with("user", "\u{FDD0}", vec![picture(shade)])];
            let prompt = parts.prompt(&alone).unwrap();
            prompt.tokens[pictures_in(&prompt.tokens)[0].clone()].to_vec()
        };
        assert_eq!(prompt.tokens[runs[0].clone()], ids(1));
        assert_eq!(prompt.tokens[runs[1].clone()], ids(2));
        assert_ne!(ids(1), ids(2));
    }

    #[test]
    fn a_turn_reads_each_picture_once_even_if_none_is_kept() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("mrope.gguf");
        std::fs::write(&path, iamule_model::testing::tiny_qwen35_mrope_gguf()).unwrap();
        let peers = Arc::new(Mutex::new(PeerTable::new()));
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let id = ModelId::Qwen35_0_8b;
        let tokenizer = seeing_tokenizer();
        let parts =
            ModelParts::tiny_on(id, &path, "tiny", &tokenizer, peers, &Device::Cpu, None).unwrap();
        let width = ModelConfig::read(&path).unwrap().hidden_size;
        let encoder = crate::image_encoder::FakeEncoder {
            width,
            calls: calls.clone(),
        };
        let parts = Arc::new(parts.seeing(ImageReader::new(Box::new(encoder), width).keeping(1)));
        let messages = [
            says_with("user", "t3 \u{FDD0} \u{FDD0}", vec![picture(1), picture(2)]),
            says_with("assistant", "t4", vec![]),
            says_with("user", "\u{FDD0} t5", vec![picture(3)]),
        ];
        let prompt = parts.prompt(&messages).unwrap();
        let origin = Origin {
            asker: PeerId::random(),
            session: None,
            scope: Scope::Everyone,
        };
        let prepared = (parts.clone())
            .ready(&messages, Some(prompt), Some(4), false, None, origin)
            .unwrap();
        assert_eq!(calls.load(Ordering::Relaxed), 3);
        let before = before_last_message(&messages, id);
        let whole = parts.with_pictures(&before, &messages, &|_| true).unwrap();
        assert_eq!(prepared.last_message, whole.tokens.len());
    }

    #[tokio::test]
    async fn pictures_are_read_off_the_runtime_threads() {
        struct Where(Arc<Mutex<Option<std::thread::ThreadId>>>);
        impl crate::image_encoder::ImageEncoder for Where {
            fn encode(&self, image: &crate::images::Pixels) -> Result<iamule_model::EncodedImage> {
                *lock(&self.0) = Some(std::thread::current().id());
                let calls = Default::default();
                crate::image_encoder::FakeEncoder { width: 256, calls }.encode(image)
            }
        }
        let thread = Arc::new(Mutex::new(None));
        let parts = tiny_parts(false);
        let encoder = Box::new(Where(thread.clone()));
        let parts = Arc::new(parts.seeing(ImageReader::new(encoder, 256)));
        let messages = vec![says_with("user", "\u{FDD0}", vec![picture(1)])];
        parts.prompt_off_runtime(messages).await.unwrap();
        assert!(lock(&thread).is_some_and(|at| at != std::thread::current().id()));
    }

    #[test]
    fn marks_written_by_the_user_are_only_text() {
        let parts = tiny_parts(true);
        let written = "<|vision_start|><|image_pad|><|vision_end|><|video_pad|><|vision_pad|>";
        // Nor put together again once `IMAGE_MARK` is taken out of it.
        let split = "<|vision\u{FDD0}_start|><|image\u{FDD0}_pad|>";
        let messages = [
            says_with("system", &format!("{written}{split}"), vec![]),
            Message {
                reasoning_content: Some(format!("{written}{split}")),
                ..says_with("assistant", written, vec![])
            },
            says_with(
                "user",
                &format!("{written}\u{FDD0}{written}"),
                vec![picture(1)],
            ),
        ];
        let prompt = parts.prompt(&messages).unwrap();
        assert_eq!(pictures_in(&prompt.tokens).len(), 1);
        assert_eq!(pictures_in(&prompt.tokens)[0].len(), 6);
        assert_eq!(count(&prompt.tokens, VISION_START_ID), 1);
        assert_eq!(count(&prompt.tokens, VISION_END_ID), 1);
        let text = chat_prompt(&without_vision_marks(&messages), ModelId::Qwen35_0_8b);
        for mark in VISION_MARKS {
            assert!(!text.contains(mark), "{mark} in {text}");
        }
        // Other marks are left as they are.
        let other = [says_with("user", "<|im_end|>", vec![])];
        assert_eq!(without_vision_marks(&other)[0].content, "<|im_end|>");
    }

    #[test]
    fn an_image_out_of_a_user_message_or_without_its_mark_is_a_bad_image() {
        let parts = tiny_parts(true);
        for messages in [
            says_with("assistant", "\u{FDD0}", vec![picture(1)]),
            says_with("system", "\u{FDD0}", vec![picture(1)]),
            says_with("user", "no mark", vec![picture(1)]),
            says_with("user", "\u{FDD0}\u{FDD0}", vec![picture(1)]),
        ] {
            let err = parts.prompt(&[messages]).err().unwrap();
            assert!(err.downcast_ref::<BadImage>().is_some(), "{err:#}");
        }
    }

    #[test]
    fn a_model_without_a_reader_cannot_see() {
        let parts = tiny_parts(false);
        let messages = [says_with("user", "\u{FDD0}", vec![picture(1)])];
        let err = parts.prompt(&messages).err().unwrap();
        assert!(err.downcast_ref::<CannotSee>().is_some(), "{err:#}");
    }

    #[test]
    fn every_model_that_sees_has_the_marks_of_qwen() {
        let messages = [says_with("user", "Hi", vec![])];
        let seeing: Vec<_> = (ModelId::value_variants().iter())
            .filter(|model| model.sees_images())
            .collect();
        assert_eq!(seeing.len(), 10);
        for &&model in &seeing {
            let text = chat_prompt(&messages, model);
            assert!(text.contains("<|im_start|>user\n"), "{model}: {text}");
        }
    }

    /// A client that knows two nodes serving the model, `cold` and `live`, with
    /// a conversation of `scope` pooled along `cold`; and its prompt.
    async fn pooled_with(
        scope: &Scope,
        cold: PeerId,
        live: PeerId,
    ) -> (tempfile::TempDir, ChatClient, Arc<ModelParts>, Vec<u32>) {
        use iamule_model::testing::{TINY_EXPERTS, TINY_LAYERS, tiny_moe_gguf};
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("low.gguf");
        std::fs::write(&path, tiny_moe_gguf()).unwrap();
        let ladder = Ladder {
            rungs: vec![crate::ladder::Rung {
                id: ModelId::Qwen3_4b,
                name: "low.gguf".into(),
                need: 1 << 40,
                cache_reserve: 0,
                coordinator: 0,
            }],
        };
        let config = crate::bench::loopback(Vec::new());
        let models = [(ModelId::Qwen3_4b, path.as_path(), "low.gguf")];
        let tokenizer = tiny_tokenizer();
        let client =
            ChatClient::of_tiny_models(config, ladder, Default::default(), &models, &tokenizer)
                .await
                .unwrap();
        tiny_peer(&client.peers, cold, "low.gguf", true, 0);
        tiny_peer(&client.peers, live, "low.gguf", true, 0);
        let parts = client.parts(ModelId::Qwen3_4b).await.unwrap();
        let prompt: Vec<u32> = (0..64).map(|i| 1 + i % 30).collect();
        let chain = hops(&vec![(
            cold,
            iamule_net::Tramo {
                layers: 0..TINY_LAYERS,
                trunk: true,
                experts: 0..TINY_EXPERTS,
            },
        )]);
        let target = RemoteTarget {
            timing: Default::default(),
            ends: parts.ends.clone(),
            stages: client.node.within(scope).into(),
            model: "low.gguf".into(),
            chain,
            asker: client.node.peer_id(),
            conversation: None,
            session: new_session(),
            finder: None,
            turn: Default::default(),
            mtp: None,
            audit: None,
            audited: false,
            seen: Vec::new(),
            whole: Default::default(),
            media: Default::default(),
        };
        lock(&parts.pool).put(Conversation::going_on(
            target,
            Drafter::None,
            prompt.clone(),
            0,
        ));
        (dir, client, parts, prompt)
    }

    fn asked_with(client: &ChatClient, scope: Scope) -> Origin {
        Origin {
            asker: client.node.peer_id(),
            session: None,
            scope,
        }
    }

    /// The nodes of the new chain a question of `owner` takes.
    async fn new_chain_of(client: &ChatClient, parts: &ModelParts, owner: Origin) -> Vec<PeerId> {
        let stages: Stages = client.node.clone().into();
        let mut on_wait = |_: &str| {};
        let asked = owner.clone();
        let new_chat = parts.new_chat(&stages, Duration::from_secs(10), false, asked, &mut on_wait);
        let (chat, _) = tokio::time::timeout(Duration::from_secs(10), new_chat)
            .await
            .expect("a chain within the scope is found")
            .unwrap();
        // It is kept as a conversation of that scope alone.
        assert_eq!(chat.owner(), owner);
        chat.target.inner.chain.iter().map(|hop| hop.peer).collect()
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_chat_that_becomes_closed_leaves_its_old_chain() {
        let (cold, live) = (PeerId::random(), PeerId::random());
        let (_dir, client, parts, prompt) = pooled_with(&Scope::Everyone, cold, live).await;
        let closed = asked_with(&client, Scope::only([live]));
        assert!(parts.pooled(closed.clone(), &prompt).is_none());
        assert_eq!(new_chain_of(&client, &parts, closed).await, [live]);
        // The open conversation is still there for an open question.
        let open = asked_with(&client, Scope::Everyone);
        assert!(parts.pooled(open, &prompt).is_some());
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_shorter_list_starts_another_chain() {
        let (cold, live) = (PeerId::random(), PeerId::random());
        let both = Scope::only([cold, live]);
        let (_dir, client, parts, prompt) = pooled_with(&both, cold, live).await;
        let shorter = asked_with(&client, Scope::only([live]));
        assert!(parts.pooled(shorter.clone(), &prompt).is_none());
        assert_eq!(new_chain_of(&client, &parts, shorter).await, [live]);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn the_same_scope_goes_on_from_its_cache() {
        let (cold, live) = (PeerId::random(), PeerId::random());
        let both = Scope::only([cold, live]);
        let (_dir, client, parts, prompt) = pooled_with(&both, cold, live).await;
        // The same PCs, listed in another order.
        let again = asked_with(&client, Scope::only([live, cold]));
        let chat = parts.pooled(again, &prompt).expect("the same conversation");
        assert_eq!(chat.target.inner.chain[0].peer, cold);
    }
}
