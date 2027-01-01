//! What a client remembers of its conversations, so each turn sends the
//! network only what is new: the tokens already sent, the session and chain
//! they live in (inside `Replaying<RemoteTarget>`), and the draft's cache.
//! The [`Pool`] chooses which conversation a request goes on.

use std::borrow::Cow;
use std::collections::HashSet;
use std::sync::{Arc, Mutex};

use anyhow::Result;
use iamule_model::{
    BEYOND_LAST_CALL, Continued, GenStats, GreedyLm, HiddenDraft, Pace, Reuse, align_to_media,
    continue_hidden_stream, continue_pipelined_stream, is_media,
};
use iamule_net::{PeerId, Scope};
use tokenizers::Tokenizer;

use crate::client::written_pieces;
use crate::remote::{Rebuild, Recomputed, Replaying};

/// Tokens a request must share with a conversation for it to go on there.
pub const MIN_REUSE: usize = 32;
/// Conversations a client remembers.
pub const MAX_CONVERSATIONS: usize = 8;
/// Conversations of this PC's a coordinator keeps whatever others do.
const OWN_KEPT: usize = 4;
/// Bytes of draft cache a client keeps across its conversations.
pub const DRAFT_CACHE_BUDGET: u64 = 2 << 30;

/// The length of the longest common prefix of `a` and `b`.
pub fn common_prefix(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// `tokens`, the tokenizing of `text`, rewritten to begin with as much of
/// `held` (what a conversation's caches were built from) as spells exactly the
/// start of `text`. Tokenizing an answer again need not give the tokens it was
/// generated with. The ids of pictures must be the same ones: only the text
/// between them is rewritten. `None` if that reuses nothing more than `tokens`
/// does.
fn go_on_from(tokenizer: &Tokenizer, text: &str, tokens: &[u32], held: &[u32]) -> Option<Vec<u32>> {
    let text_run = |ids: &[u32]| ids.iter().position(|&id| is_media(id)).unwrap_or(ids.len());
    // Without pictures a picture's mark in the text is only a character.
    let pieces: Vec<Cow<str>> = if text_run(tokens) == tokens.len() {
        vec![text.into()]
    } else {
        written_pieces(text).map(Cow::Owned).collect()
    };
    let mut new = Vec::with_capacity(tokens.len().max(held.len()));
    let mut rest = tokens;
    for piece in pieces {
        let (canonical, after) = rest.split_at(text_run(rest));
        // Past the first difference with `held` nothing more of it serves.
        let kept = if held.starts_with(&new) {
            &held[new.len()..]
        } else {
            &[]
        };
        let kept = &kept[..text_run(kept)];
        match held_spelling(tokenizer, &piece, canonical, kept) {
            Some(spelling) => new.extend(spelling),
            None => new.extend_from_slice(canonical),
        }
        let ids = after.iter().take_while(|&&id| is_media(id)).count();
        new.extend_from_slice(&after[..ids]);
        rest = &after[ids..];
    }
    let common = common_prefix(&new, held);
    (rest.is_empty() && common >= MIN_REUSE && common > common_prefix(tokens, held)).then_some(new)
}

/// The tokens of the text `piece`, `canonical` when tokenized, going on from the
/// most of `held` that spells exactly its start, if that keeps more of `held`.
fn held_spelling(
    tokenizer: &Tokenizer,
    piece: &str,
    canonical: &[u32],
    held: &[u32],
) -> Option<Vec<u32>> {
    let common = common_prefix(canonical, held);
    if common == canonical.len() || common == held.len() {
        return None;
    }
    let spelled = |ids: &[u32]| tokenizer.decode(ids, false).ok();
    let all = spelled(held)?;
    let shared = (all.bytes().zip(piece.bytes()))
        .take_while(|(a, b)| a == b)
        .count();
    // The most of `held` that spells no more than the two share.
    let (mut low, mut high) = (common, held.len());
    while low < high {
        let mid = (low + high).div_ceil(2);
        if spelled(&held[..mid])?.len() <= shared {
            low = mid;
        } else {
            high = mid - 1;
        }
    }
    // Back over a character cut in half: its bytes span a few tokens at most.
    // Only the end tells: the text itself may hold the replacement character.
    let (kept, start) = (common + 1..=low).rev().take(4).find_map(|n| {
        spelled(&held[..n])
            .filter(|s| !s.ends_with('\u{fffd}') && piece.starts_with(s.as_str()))
            .map(|s| (n, s.len()))
    })?;
    let rest = crate::client::tokenize(tokenizer, &piece[start..]).ok()?;
    let new = [&held[..kept], &rest].concat();
    (spelled(&new)? == piece).then_some(new)
}

/// What proposes the tokens a conversation's target checks, and where the
/// two go on from in a conversation that goes on.
pub trait Draft {
    /// The positions of a prompt not sent again: the prompt shares `common`
    /// tokens with the conversation, of whose positions the caches hold
    /// `held` right. The prompt's last token is always sent.
    fn reuse(&self, common: usize, held: Reuse, prompt: usize) -> Reuse;

    /// Answers `prompt`, the caches holding `reuse` of it, with the draft
    /// tokens per call to the target that `pace` says (`Pace::Fixed(0)`: none,
    /// as plain generation) and runs of up to `lookup` tokens looked up in the
    /// conversation (0: none).
    #[allow(clippy::too_many_arguments)]
    fn continue_stream<T: GreedyLm>(
        &mut self,
        target: &mut T,
        prompt: &[u32],
        reuse: Reuse,
        max_new: usize,
        pace: Pace,
        lookup: usize,
        eos: &[u32],
        on_tokens: impl FnMut(&[u32]),
    ) -> impl Future<Output = Result<Continued>>;
}

/// A draft model: it proposes from the tokens alone, ahead of the target
/// while the target computes ([`continue_pipelined_stream`]).
impl<D: GreedyLm> Draft for D {
    fn reuse(&self, common: usize, held: Reuse, prompt: usize) -> Reuse {
        Reuse {
            target: common.min(held.target).min(prompt.saturating_sub(1)),
            draft: common.min(held.draft),
        }
    }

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
        continue_pipelined_stream(
            target, self, prompt, reuse, max_new, pace, lookup, eos, on_tokens,
        )
        .await
    }
}

/// A draft that proposes from the target's hidden states (GLM's MTP layer),
/// which the target hands it as it computes them; it proposes after each
/// call ([`continue_hidden_stream`]).
pub struct Hidden<H>(pub Arc<Mutex<H>>);

impl<H: HiddenDraft> Draft for Hidden<H> {
    /// The target and the draft go on from the same position. A position's
    /// state in the draft depends on the token after it too, so a prompt
    /// that departs from the conversation keeps one position less.
    fn reuse(&self, common: usize, held: Reuse, prompt: usize) -> Reuse {
        let both = common
            .saturating_sub(1)
            .min(held.target)
            .min(held.draft)
            .min(prompt.saturating_sub(1));
        Reuse {
            target: both,
            draft: both,
        }
    }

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
        let reuse = reuse.target.min(reuse.draft);
        continue_hidden_stream(
            target, &self.0, prompt, reuse, max_new, pace, lookup, eos, on_tokens,
        )
        .await
    }
}

/// One conversation: the target (a chain of nodes) and the draft, each with
/// the conversation in its cache.
pub struct Conversation<T, D> {
    pub target: Replaying<T>,
    pub draft: D,
    /// Everything sent and generated: the last turn's prompt and answer.
    tokens: Vec<u32>,
    /// Positions of `tokens` the target's and the draft's caches hold right.
    held: Reuse,
    /// Where the text of the last request's last message begins, after its
    /// header: a request that departs from `tokens` beyond it is the same
    /// conversation with that message edited or its answer regenerated.
    last_message: usize,
}

/// What one turn did.
#[derive(Debug, Clone, PartialEq)]
pub struct Turn {
    /// The tokens generated.
    pub tokens: Vec<u32>,
    pub stats: GenStats,
    /// Positions of the prompt not sent again: the nodes held them already.
    /// 0 if the chain broke, since the turn was then computed in full.
    pub reused: usize,
    /// Times the chain was chosen again during the turn; above 0, the turn
    /// was computed again from the start.
    pub rebuilds: usize,
    /// Why the prompt was computed in full; `None` if the nodes held part of it.
    pub recomputed: Option<Recomputed>,
    /// The answer was stopped because it was repeating itself.
    pub looped: bool,
}

impl<T: Rebuild, D: Draft> Conversation<T, D> {
    pub fn new(target: T, draft: D) -> Self {
        Self {
            target: Replaying::new(target),
            draft,
            tokens: Vec::new(),
            held: Reuse::default(),
            last_message: 0,
        }
    }

    /// A conversation whose caches hold `tokens` already, its last message
    /// beginning at `last_message`. For tests.
    #[cfg(test)]
    pub fn going_on(target: T, draft: D, tokens: Vec<u32>, last_message: usize) -> Self {
        Self {
            held: Reuse {
                target: tokens.len(),
                draft: 0,
            },
            tokens,
            last_message,
            ..Self::new(target, draft)
        }
    }

    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    pub fn last_message(&self) -> usize {
        self.last_message
    }

    /// Keeps only the visible prefix of the turn: when a stop text ends the
    /// answer early, the rest was never sent to the client and must not be
    /// used as if it had been. The nodes are told to hold that prefix, so the
    /// next turn goes on from what the client actually saw.
    pub fn keep_prefix(&mut self, len: usize) {
        self.tokens.truncate(len);
        self.held = Reuse {
            target: len,
            draft: self.held.draft.min(len),
        };
        self.target
            .assume(&self.tokens[..self.held.target.min(self.tokens.len())]);
    }

    /// Answers `prompt`, sending only what the caches lack. `last_message` is
    /// where the text of its last message begins. If it fails, the
    /// conversation is no longer to be trusted: drop it.
    ///
    /// A model whose linear-attention blocks keep marks of only their last
    /// call (Qwen3.5/3.6) cannot roll back beyond that window: a prompt that
    /// departs from `tokens` outside it makes the target's `truncate` fail with
    /// "beyond the last call". When that happens the conversation drops its
    /// held positions and answers from the start, as a fresh conversation
    /// would: the same text, no error.
    #[allow(clippy::too_many_arguments)]
    pub async fn turn(
        &mut self,
        prompt: &[u32],
        last_message: usize,
        max_new: usize,
        pace: Pace,
        lookup: usize,
        eos: &[u32],
        mut on_tokens: impl FnMut(&[u32]),
    ) -> Result<Turn> {
        self.target.new_question();
        let outcome = self
            .turn_with_reuse(
                prompt,
                last_message,
                max_new,
                pace,
                lookup,
                eos,
                &mut on_tokens,
            )
            .await;
        if let Err(e) = &outcome
            && e.to_string().contains(BEYOND_LAST_CALL)
        {
            // Replay from zero: forget every position held, as `keep_prefix`
            // does when the visible prefix is shorter than the answer it
            // cut, and reset the target's state as a fresh conversation
            // (a rebuild picks the chain again, with a new session).
            self.held = Reuse::default();
            self.target.assume(&[]);
            self.target.inner.rebuild(0, Recomputed::NotHeld).await?;
            return self
                .turn_with_reuse(
                    prompt,
                    last_message,
                    max_new,
                    pace,
                    lookup,
                    eos,
                    &mut on_tokens,
                )
                .await;
        }
        outcome
    }

    /// `turn` without the rollback-from-zero retry: tries the prompt at
    /// `reuse.target` and reports the result or the error the target gave.
    #[allow(clippy::too_many_arguments)]
    async fn turn_with_reuse(
        &mut self,
        prompt: &[u32],
        last_message: usize,
        max_new: usize,
        pace: Pace,
        lookup: usize,
        eos: &[u32],
        on_tokens: &mut impl FnMut(&[u32]),
    ) -> Result<Turn> {
        self.target.inner.announce(prompt.len() + max_new);
        let common = common_prefix(prompt, &self.tokens);
        let mut reuse = self.draft.reuse(common, self.held, prompt.len());
        // Further back than the target's state goes: start over, without asking
        // it for what it would refuse.
        let cannot_rewind = reuse.target > 0 && reuse.target < self.target.floor();
        if cannot_rewind {
            reuse.target = 0;
        }
        // Never up to the middle of a picture: ids alike by chance would take
        // the rows of another.
        reuse.target = align_to_media(prompt, reuse.target);
        reuse.draft = align_to_media(prompt, reuse.draft);
        self.target.assume(&prompt[..reuse.target]);
        let rebuilds = self.target.rebuilds;
        let done = self
            .draft
            .continue_stream(
                &mut self.target,
                prompt,
                reuse,
                max_new,
                pace,
                lookup,
                eos,
                on_tokens,
            )
            .await?;
        self.tokens = prompt.iter().chain(&done.tokens).copied().collect();
        self.held = Reuse {
            target: done.target_valid,
            draft: done.draft_valid,
        };
        self.last_message = last_message;
        let rebuilds = self.target.rebuilds - rebuilds;
        let recomputed = if rebuilds > 0 {
            self.target.cause
        } else if cannot_rewind {
            Some(Recomputed::CannotRewind)
        } else if reuse.target == 0 {
            Some(Recomputed::NotHeld)
        } else {
            None
        };
        Ok(Turn {
            tokens: done.tokens,
            stats: done.stats,
            reused: if rebuilds == 0 { reuse.target } else { 0 },
            rebuilds,
            recomputed,
            looped: done.looped,
        })
    }
}

/// `tokens`, the tokenizing of `text`, as the tokens one of the conversations
/// `held` spell it ([`go_on_from`]), if that shares more with it.
pub fn align(
    tokenizer: &Tokenizer,
    text: &str,
    tokens: &[u32],
    held: &[Vec<u32>],
) -> Option<Vec<u32>> {
    let canonical = held.iter().map(|h| common_prefix(tokens, h)).max()?;
    held.iter()
        .filter_map(|h| {
            let new = go_on_from(tokenizer, text, tokens, h)?;
            Some((common_prefix(&new, h), new))
        })
        .max_by_key(|(common, _)| *common)
        .filter(|(common, _)| *common > canonical)
        .map(|(_, new)| new)
}

/// Whose question a conversation is, and the session it keeps on the nodes.
/// A coordinator passes the asking PC and the id the client chose; a client
/// answering here is its own asker and starts a session of its own. Its caches
/// serve no one else, and no question of another scope: its chain was chosen
/// within its own.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Origin {
    pub asker: PeerId,
    pub session: Option<u64>,
    /// The PCs the question may reach.
    pub scope: Scope,
}

/// What the [`Pool`] needs to know of a conversation.
pub trait Live {
    fn owner(&self) -> Origin;
    fn tokens(&self) -> &[u32];
    /// Where the text of its last request's last message begins.
    fn last_message(&self) -> usize;
    /// Memory it holds on this machine.
    fn bytes(&self) -> u64;
}

/// The conversations of a client not in use right now, the most recent last.
pub struct Pool<C> {
    live: Vec<C>,
    /// The askers on this PC, on a node that coordinates: others' conversations
    /// go before theirs.
    own: HashSet<PeerId>,
}

impl<C: Live> Pool<C> {
    pub fn new() -> Self {
        Self {
            live: Vec::new(),
            own: HashSet::new(),
        }
    }

    /// The conversation `prompt` goes on, taken out of the pool: the one
    /// sharing the longest prefix with it (at least [`MIN_REUSE`]), and of
    /// those the most recent. A conversation is taken only if `prompt`
    /// continues it or departs from it inside the text of its last message
    /// (an answer regenerated, the last message edited). Departing earlier
    /// means another conversation with the same beginning, such as a second
    /// window of the same agent: taking it would throw that one's cache away.
    pub fn take(&mut self, owner: Origin, prompt: &[u32]) -> Option<C> {
        let best = self.best(owner, prompt)?;
        Some(self.live.remove(best))
    }

    /// The tokens of each conversation of `owner`, for [`align`].
    pub fn held(&self, owner: Origin) -> Vec<Vec<u32>> {
        (self.live.iter())
            .filter(|c| c.owner() == owner)
            .map(|c| c.tokens().to_vec())
            .collect()
    }

    /// Whether `prompt` goes on a conversation of the pool, as [`Pool::take`] sees it.
    pub fn goes_on(&self, owner: Origin, prompt: &[u32]) -> bool {
        self.best(owner, prompt).is_some()
    }

    /// The index of the conversation [`Pool::take`] takes for `prompt`.
    fn best(&self, owner: Origin, prompt: &[u32]) -> Option<usize> {
        let best = self
            .live
            .iter()
            .enumerate()
            .filter(|(_, c)| c.owner() == owner)
            .filter_map(|(i, c)| {
                let common = common_prefix(prompt, c.tokens());
                let goes_on = common + 1 >= c.tokens().len() || common > c.last_message();
                (common >= MIN_REUSE && goes_on).then_some((common, i))
            })
            .max()?;
        Some(best.1)
    }

    /// Keeps `conversation` as the most recent, then forgets the least recent
    /// beyond [`MAX_CONVERSATIONS`] or [`DRAFT_CACHE_BUDGET`], never the one
    /// just kept. The last [`OWN_KEPT`] of this PC's ([`Pool::mark_own`]) stay
    /// whatever others keep, even if that is the one just kept.
    pub fn put(&mut self, conversation: C) {
        self.live.push(conversation);
        while self.live.len() > 1
            && (self.live.len() > MAX_CONVERSATIONS || self.bytes() > DRAFT_CACHE_BUDGET)
        {
            let own = self.live.iter().filter(|c| self.is_own(c)).count();
            let oldest = (self.live.iter()).position(|c| !self.is_own(c) || own > OWN_KEPT);
            self.live.remove(oldest.unwrap_or(0));
        }
    }

    #[cfg(test)]
    pub fn any(&self, of: impl Fn(&C) -> bool) -> bool {
        self.live.iter().any(of)
    }

    pub fn is_empty(&self) -> bool {
        self.live.is_empty()
    }

    /// Memory its conversations hold on this machine.
    pub fn bytes(&self) -> u64 {
        self.live.iter().map(Live::bytes).sum()
    }

    /// `asker` runs on this PC.
    pub(crate) fn mark_own(&mut self, asker: PeerId) {
        self.own.insert(asker);
    }

    fn is_own(&self, conversation: &C) -> bool {
        self.own.contains(&conversation.owner().asker)
    }

    /// Forgets the conversations not of this PC's; answers the memory they held.
    pub(crate) fn forget_strangers(&mut self) -> u64 {
        let before = self.bytes();
        let own = &self.own;
        self.live.retain(|c| own.contains(&c.owner().asker));
        before - self.bytes()
    }

    /// Forgets every conversation; answers the memory they held.
    pub fn clear(&mut self) -> u64 {
        let bytes = self.bytes();
        self.live.clear();
        bytes
    }

    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.live.len()
    }
}

#[cfg(test)]
/// A tokenizer where "ab" is one token, though an answer may spell it as two.
pub fn merging_tokenizer() -> Tokenizer {
    let mark = |id: u32, content: &str| {
        serde_json::json!({
            "id": id, "content": content, "special": true, "single_word": false,
            "lstrip": false, "rstrip": false, "normalized": false,
        })
    };
    let json = serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [mark(8, "<|vision_start|>"), mark(9, "<|vision_end|>")],
        "normalizer": null,
        // Bytes as characters, as the decoder reads them.
        "pre_tokenizer": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": false,
            "use_regex": false,
        },
        "post_processor": null,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": false,
            "use_regex": false,
        },
        "model": {
            "type": "BPE",
            // The last three are the bytes of the replacement character.
            "vocab": {
                "a": 0, "b": 1, "c": 2, "d": 3, "ab": 4, "ï": 5, "¿": 6, "½": 7,
                "<|vision_start|>": 8, "<|vision_end|>": 9,
            },
            "merges": ["a b"],
        },
    });
    Tokenizer::from_bytes(json.to_string()).expect("a BPE tokenizer")
}

#[cfg(test)]
mod tests {
    use super::*;
    use iamule_model::GreedyLm;
    use iamule_model::LOOKUP_MAX;
    use iamule_model::testing::{HiddenSumLm, SumDraft, SumLm};

    impl Rebuild for SumLm {
        async fn rebuild(&mut self, _attempt: usize, _why: Recomputed) -> Result<()> {
            Ok(())
        }
    }

    fn block_on<F: Future>(f: F) -> F::Output {
        tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap()
            .block_on(f)
    }

    fn conversation() -> Conversation<SumLm, SumLm> {
        Conversation::new(SumLm::new(false, 6), SumLm::new(true, 0))
    }

    /// The last message is taken to be the last 3 tokens of the prompt.
    fn turn(c: &mut Conversation<SumLm, SumLm>, prompt: &[u32]) -> Turn {
        turn_of(c, prompt, 10)
    }

    fn turn_of(c: &mut Conversation<SumLm, SumLm>, prompt: &[u32], max_new: usize) -> Turn {
        let last = prompt.len().saturating_sub(3);
        block_on(c.turn(prompt, last, max_new, Pace::Fixed(4), 0, &[], |_| {})).unwrap()
    }

    fn fresh(prompt: &[u32]) -> Vec<u32> {
        turn(&mut conversation(), prompt).tokens
    }

    /// `before` ++ `answer` ++ `new`.
    fn next(before: &[u32], answer: &[u32], new: &[u32]) -> Vec<u32> {
        before.iter().chain(answer).chain(new).copied().collect()
    }

    #[test]
    fn the_second_turn_sends_only_what_is_new() {
        let mut c = conversation();
        let prompt1: Vec<u32> = (1..=40).collect();
        let first = turn(&mut c, &prompt1);
        assert_eq!(first.reused, 0);
        let prompt2 = next(&prompt1, &first.tokens, &[50, 51, 52, 53, 54]);
        let calls_turn1 = c.target.inner.sent.len();
        let second = turn(&mut c, &prompt2);
        assert!(second.reused >= prompt1.len(), "{}", second.reused);
        assert_eq!(
            c.target.inner.sent[calls_turn1],
            (second.reused, prompt2.len() - second.reused)
        );
        assert_eq!(second.rebuilds, 0);
        assert_eq!(c.tokens(), next(&prompt2, &second.tokens, &[]));
        assert_eq!(c.last_message(), prompt2.len() - 3);
    }

    /// 40 tokens of text, the 6 ids of a picture and 3 more of text.
    fn asking_about(picture: &[u32; 6]) -> Vec<u32> {
        (1..=40).chain(*picture).chain([50, 51, 52]).collect()
    }

    fn ids(low: [u32; 6]) -> [u32; 6] {
        low.map(|id| id | 1 << 31)
    }

    #[test]
    fn another_picture_of_the_same_size_is_computed_again() {
        let mut c = conversation();
        turn(&mut c, &asking_about(&ids([1, 2, 3, 4, 5, 6])));
        let other = asking_about(&ids([11, 12, 13, 14, 15, 16]));
        let second = turn(&mut c, &other);
        assert_eq!(second.reused, 40);
        assert_eq!(second.tokens, fresh(&other));
    }

    #[test]
    fn ids_that_match_by_chance_do_not_reuse_part_of_a_picture() {
        let mut c = conversation();
        turn(&mut c, &asking_about(&ids([1, 2, 3, 4, 5, 6])));
        let other = asking_about(&ids([1, 2, 13, 14, 15, 16]));
        let second = turn(&mut c, &other);
        assert_eq!(second.reused, 40);
        assert_eq!(second.tokens, fresh(&other));
    }

    #[test]
    fn the_same_picture_goes_on_where_it_was() {
        let mut c = conversation();
        let prompt1 = asking_about(&ids([1, 2, 3, 4, 5, 6]));
        let first = turn(&mut c, &prompt1);
        let prompt2 = next(&prompt1, &first.tokens, &[60, 61, 62]);
        assert!(turn(&mut c, &prompt2).reused >= prompt1.len());
    }

    #[test]
    fn every_turn_answers_like_a_fresh_conversation() {
        let mut c = conversation();
        let mut prompt: Vec<u32> = (1..=20).collect();
        for new in [[60, 61, 62], [70, 71, 72], [80, 81, 82]] {
            let got = turn(&mut c, &prompt);
            assert_eq!(got.tokens, fresh(&prompt), "prompt {prompt:?}");
            prompt = next(&prompt, &got.tokens, &new);
        }
    }

    #[test]
    fn regenerating_the_last_answer_reuses_up_to_it() {
        let mut c = conversation();
        let prompt1: Vec<u32> = (1..=20).collect();
        let first = turn(&mut c, &prompt1);
        let prompt2 = next(&prompt1, &first.tokens, &[30, 31, 32]);
        let second = turn(&mut c, &prompt2);
        // The same prompt again: the answer is the same, and almost nothing is sent.
        let regenerated = turn(&mut c, &prompt2);
        assert_eq!(regenerated.tokens, second.tokens);
        assert_eq!(regenerated.reused, prompt2.len() - 1);
        // The last message edited: reused up to where it changed.
        let edited = next(&prompt1, &first.tokens, &[30, 99, 98]);
        let got = turn(&mut c, &edited);
        assert_eq!(got.tokens, fresh(&edited));
        assert_eq!(got.reused, prompt1.len() + first.tokens.len() + 1);
    }

    #[test]
    fn keep_prefix_beyond_window_replays() {
        // `keep_prefix` drops the tokens past `len`: the conversation is then
        // as if only that prefix was ever sent, so a turn on a prompt that
        // continues it answers like a fresh conversation on the prefix,
        // whatever the target's window of marks (the caches are told to hold
        // `len`; a target that cannot roll back that far replays from zero).
        let mut c = conversation();
        let prompt1: Vec<u32> = (1..=40).collect();
        let _first = turn(&mut c, &prompt1);
        // Keep only the first 10 of the 40 + answer: the rest is forgotten.
        c.keep_prefix(10);
        assert_eq!(c.tokens(), &prompt1[..10]);
        // A turn that continues the kept prefix answers as a fresh one would.
        let cont = next(&prompt1[..10], &[], &[50, 51, 52]);
        let got = turn(&mut c, &cont);
        assert_eq!(got.tokens, fresh(&cont));
    }

    /// A target whose cache, like the linear-attention blocks of Qwen3.5/3.6,
    /// keeps marks of only its last call: a `truncate` to a position before
    /// that call fails with "beyond the last call", as `Recurrent::truncate`
    /// does. The trunk itself is `SumLm`, so the answer is the same however
    /// the conversation reaches it.
    struct MarksLm {
        inner: SumLm,
        /// Where the last call started: marks cover `last_call_start..=cache.len()`.
        last_call_start: usize,
    }

    impl MarksLm {
        fn new() -> Self {
            Self {
                inner: SumLm::new(false, 0),
                last_call_start: 0,
            }
        }
    }

    impl GreedyLm for MarksLm {
        async fn argmax(&mut self, tokens: &[u32], offset: usize) -> Result<Vec<u32>> {
            // `Recurrent::truncate` rejects an offset before the last call's
            // marks window; mirror its error so the conversation retries from 0.
            if offset < self.last_call_start {
                anyhow::bail!(
                    "offset {offset} is {BEYOND_LAST_CALL} ({}..={})",
                    self.last_call_start,
                    self.inner.cache.len()
                );
            }
            let out = self.inner.argmax(tokens, offset).await?;
            // Each call resets the marks window: the next call must start at
            // `offset`, and may roll back inside [offset, offset + tokens.len()].
            self.last_call_start = offset;
            Ok(out)
        }
    }

    impl Rebuild for MarksLm {
        async fn rebuild(&mut self, _attempt: usize, _why: Recomputed) -> Result<()> {
            // A rebuild drops the cache, so the marks window starts at 0 again.
            self.last_call_start = 0;
            Ok(())
        }
    }

    fn marks_conversation() -> Conversation<MarksLm, SumLm> {
        Conversation::new(MarksLm::new(), SumLm::new(true, 0))
    }

    /// A prompt that departs from the conversation before its last call's
    /// marks window would, on a real `qwen35moe` target, fail `truncate` with
    /// "beyond the last call". The conversation catches that, drops what it
    /// holds and answers from zero, so it returns the same text as a fresh
    /// conversation without error.
    #[test]
    fn a_prompt_beyond_the_marks_window_replays_from_zero() {
        let mut c = marks_conversation();
        let prompt1: Vec<u32> = (1..=40).collect();
        let first_last = prompt1.len().saturating_sub(3);
        let _first =
            block_on(c.turn(&prompt1, first_last, 10, Pace::Fixed(4), 0, &[], |_| {})).unwrap();
        // The last call of the first turn covers the last few tokens plus the
        // answer; a prompt that starts at 1 (way before the marks window)
        // would normally make `truncate` fail.
        let prompt2: Vec<u32> = (1..=20).collect();
        let last = prompt2.len().saturating_sub(3);
        let got = block_on(c.turn(&prompt2, last, 10, Pace::Fixed(4), 0, &[], |_| {})).unwrap();
        assert_eq!(got.tokens, fresh(&prompt2));
        // The turn rebuilt from 0: nothing was reused.
        assert_eq!(got.reused, 0);
        assert_eq!(got.rebuilds, 0);
        // After the replay the conversation holds the new prompt + answer.
        assert_eq!(c.tokens(), next(&prompt2, &got.tokens, &[]));
    }

    #[test]
    fn asking_for_no_tokens_changes_nothing() {
        let mut c = conversation();
        let prompt1: Vec<u32> = (1..=40).collect();
        let first = turn(&mut c, &prompt1);
        // The answer edited, and nothing asked for: the nodes are not called.
        let edited = next(&prompt1, &first.tokens[..3], &[90, 91]);
        let nothing = turn_of(&mut c, &edited, 0);
        assert!(nothing.tokens.is_empty());
        // The next turn on the edited text answers as a fresh conversation would.
        let then = next(&edited, &[], &[92, 93]);
        assert_eq!(turn(&mut c, &then).tokens, fresh(&then));
    }

    impl<D: HiddenDraft> Rebuild for HiddenSumLm<D> {
        async fn rebuild(&mut self, _attempt: usize, _why: Recomputed) -> Result<()> {
            Ok(())
        }
    }

    type HiddenChat = Conversation<HiddenSumLm<SumDraft>, Hidden<SumDraft>>;

    /// A conversation whose draft proposes from the target's states, as
    /// GLM's MTP layer does; it guesses wrong now and then.
    fn hidden_conversation() -> HiddenChat {
        let draft = Arc::new(Mutex::new(SumDraft::new(|t| {
            if t.is_multiple_of(5) { 0 } else { t }
        })));
        let target = HiddenSumLm {
            inner: SumLm::new(false, 0),
            draft: draft.clone(),
        };
        Conversation::new(target, Hidden(draft))
    }

    fn hidden_turn(c: &mut HiddenChat, prompt: &[u32]) -> Turn {
        let last = prompt.len().saturating_sub(3);
        block_on(c.turn(prompt, last, 10, Pace::Fixed(3), 0, &[], |_| {})).unwrap()
    }

    /// The draft of `c` holds right every position of its conversation it
    /// says it does: the target's state there and the token after it.
    fn assert_draft_holds(c: &HiddenChat) {
        let all = c.tokens();
        let draft = c.draft.0.lock().unwrap();
        for p in 0..c.held.draft {
            let state = (all[..=p].iter().sum(), p as u32 + 1);
            assert_eq!(draft.computed[p], (state, all[p + 1]), "position {p}");
        }
    }

    #[test]
    fn a_glm_conversation_reuses_its_cache_on_the_next_turn() {
        let mut c = hidden_conversation();
        let prompt1: Vec<u32> = (1..=40).collect();
        let first = hidden_turn(&mut c, &prompt1);
        assert_eq!(first.reused, 0);
        assert_eq!(first.tokens, fresh(&prompt1));
        assert_draft_holds(&c);

        // The conversation goes on: only what is new is sent.
        let prompt2 = next(&prompt1, &first.tokens, &[50, 51, 52, 53, 54]);
        let calls_turn1 = c.target.inner.inner.sent.len();
        let second = hidden_turn(&mut c, &prompt2);
        assert!(second.reused >= prompt1.len(), "{}", second.reused);
        assert_eq!(second.tokens, fresh(&prompt2));
        assert_eq!(
            c.target.inner.inner.sent[calls_turn1],
            (second.reused, prompt2.len() - second.reused)
        );
        assert!(second.stats.accepted > 0, "{:?}", second.stats);
        assert_draft_holds(&c);

        // The answer edited from its fifth token: the draft's state of the
        // position before looked at the old token, so it goes too.
        let changed = (first.tokens[4] + 1) % 101;
        let edited = next(&prompt1, &first.tokens[..4], &[changed, 98]);
        let got = hidden_turn(&mut c, &edited);
        assert_eq!(got.tokens, fresh(&edited));
        assert_eq!(got.reused, prompt1.len() + 4 - 1);
        assert_draft_holds(&c);
    }

    /// A [`SumLm`] with a fixed state, which cannot drop a position (Mamba2).
    struct NoRewind(SumLm);

    impl GreedyLm for NoRewind {
        async fn argmax(&mut self, tokens: &[u32], offset: usize) -> Result<Vec<u32>> {
            anyhow::ensure!(
                offset == 0 || offset == self.0.cache.len(),
                "offset {offset} is {BEYOND_LAST_CALL}"
            );
            self.0.argmax(tokens, offset).await
        }
    }

    impl Rebuild for NoRewind {
        async fn rebuild(&mut self, _attempt: usize, _why: Recomputed) -> Result<()> {
            panic!("nothing to rebuild: the target was never asked to go back");
        }

        fn rewind_window(&self) -> Option<usize> {
            Some(0)
        }
    }

    #[test]
    fn a_target_that_cannot_go_back_starts_over_without_being_asked_to() {
        let mut c = Conversation::new(NoRewind(SumLm::new(false, 0)), SumLm::new(true, 0));
        let prompt1: Vec<u32> = (1..=40).collect();
        let first = block_on(c.turn(&prompt1, 37, 10, Pace::Fixed(0), 0, &[], |_| {})).unwrap();
        let prompt2 = next(&prompt1, &first.tokens[..3], &[50, 51]);
        let second = block_on(c.turn(&prompt2, 43, 10, Pace::Fixed(0), 0, &[], |_| {})).unwrap();
        assert_eq!(second.tokens, fresh(&prompt2));
        assert_eq!((second.reused, second.rebuilds), (0, 0));
        assert_eq!(second.recomputed, Some(Recomputed::CannotRewind));
    }

    #[test]
    fn the_same_text_goes_on_from_the_tokens_it_was_generated_with() {
        let tokenizer = merging_tokenizer();
        let owner = me();
        // Generated as "a", "b": tokenizing the text again merges them.
        let held: Vec<u32> = [vec![2; 40], vec![0, 1, 3, 3]].concat();
        let text = "c".repeat(40) + "abddcc";
        let prompt = crate::client::tokenize(&tokenizer, &text).unwrap();
        assert_eq!(common_prefix(&prompt, &held), 40);
        let mut pool = Pool::new();
        pool.put(Fake {
            tokens: held.clone(),
            last_message: 0,
            bytes: 0,
            asker: None,
        });
        let aligned = align(&tokenizer, &text, &prompt, &pool.held(owner.clone())).unwrap();
        assert_eq!(aligned, [held, vec![2, 2]].concat());
        // Another text is read again.
        let other = "c".repeat(40) + "addd";
        let prompt = crate::client::tokenize(&tokenizer, &other).unwrap();
        let aligned = align(&tokenizer, &other, &prompt, &pool.held(owner));
        assert_eq!(aligned, None);
    }

    #[test]
    fn a_replacement_character_in_the_text_does_not_lose_the_held_tokens() {
        // "\u{fffd}" as a badly encoded file pasted in the conversation gives it.
        let held: Vec<u32> = [vec![5, 6, 7], vec![2; 40], vec![0, 1, 3, 3]].concat();
        let text = "\u{fffd}".to_owned() + &"c".repeat(40) + "abddcc";
        let prompt = crate::client::tokenize(&merging_tokenizer(), &text).unwrap();
        let aligned = go_on_from(&merging_tokenizer(), &text, &prompt, &held);
        assert_eq!(aligned, Some([held, vec![2, 2]].concat()));
    }

    /// The ids of a picture of 3 rows.
    fn seen(picture: u32) -> Vec<u32> {
        (0..3).map(|row| (1 << 31) | (picture * 10 + row)).collect()
    }

    /// A question about picture 1 answered "ab" as two tokens, which the text
    /// tokenized again merges.
    fn after_a_picture() -> Vec<u32> {
        let question = [vec![2; 40], vec![8], seen(1), vec![9, 3]].concat();
        [question, vec![0, 1, 3]].concat()
    }

    fn going_on_after_a_picture(text: &str, tokens: &[u32]) -> Option<Vec<u32>> {
        go_on_from(&merging_tokenizer(), text, tokens, &after_a_picture())
    }

    /// The text of [`after_a_picture`] and `more`, and its tokens with `pictures`.
    fn asking_again(more: &str, pictures: &[u32]) -> (String, Vec<u32>) {
        let text = "c".repeat(40) + "\u{fdd0}dabd" + more;
        let mut pictures = pictures.iter();
        let tokens = written_pieces(&text)
            .enumerate()
            .flat_map(|(i, piece)| {
                let before = (i > 0).then(|| seen(*pictures.next().unwrap()));
                let text = crate::client::tokenize(&merging_tokenizer(), &piece).unwrap();
                before.into_iter().flatten().chain(text).collect::<Vec<_>>()
            })
            .collect();
        (text, tokens)
    }

    #[test]
    fn an_answer_after_a_picture_goes_on_from_the_tokens_it_was_generated_with() {
        let (text, tokens) = asking_again("cc", &[1]);
        let new = going_on_after_a_picture(&text, &tokens).unwrap();
        assert_eq!(new, [after_a_picture(), vec![2, 2]].concat());
    }

    #[test]
    fn another_picture_in_the_same_place_reuses_nothing_after_it() {
        let (text, tokens) = asking_again("cc", &[2]);
        assert_eq!(going_on_after_a_picture(&text, &tokens), None);
    }

    #[test]
    fn a_new_picture_at_the_end_keeps_the_earlier_answer() {
        let (text, tokens) = asking_again("cc\u{fdd0}d", &[1, 3]);
        let new = going_on_after_a_picture(&text, &tokens).unwrap();
        let more = [after_a_picture(), vec![2, 2, 8], seen(3), vec![9, 3]].concat();
        assert_eq!(new, more);
    }

    /// [`SumLm`] answers it first with 14: the conversation then ends in
    /// [1, 2, 14], which it began with, so a lookup proposes at once.
    const LOOPING: [u32; 6] = [1, 2, 14, 10, 1, 2];

    #[test]
    fn a_turn_looking_up_the_conversation_answers_as_one_without() {
        let mut c = conversation();
        let prompt1 = LOOPING.to_vec();
        let first =
            block_on(c.turn(&prompt1, 3, 10, Pace::Fixed(4), LOOKUP_MAX, &[], |_| {})).unwrap();
        assert_eq!(first.tokens, fresh(&prompt1));
        assert!(first.stats.looked_up > 0, "{:?}", first.stats);
        let prompt2 = next(&prompt1, &first.tokens, &[1, 2, 14]);
        let second = block_on(c.turn(
            &prompt2,
            prompt1.len(),
            10,
            Pace::Fixed(4),
            LOOKUP_MAX,
            &[],
            |_| {},
        ))
        .unwrap();
        assert_eq!(second.tokens, fresh(&prompt2));
        assert!(second.reused >= prompt1.len(), "{}", second.reused);
    }

    #[test]
    fn a_glm_turn_looking_up_the_conversation_answers_as_one_without() {
        let mut c = hidden_conversation();
        let prompt1 = LOOPING.to_vec();
        let first =
            block_on(c.turn(&prompt1, 3, 10, Pace::Fixed(3), LOOKUP_MAX, &[], |_| {})).unwrap();
        assert_eq!(first.tokens, fresh(&prompt1));
        assert!(first.stats.looked_up > 0, "{:?}", first.stats);
        assert_draft_holds(&c);
        let prompt2 = next(&prompt1, &first.tokens, &[1, 2, 14]);
        let second = block_on(c.turn(
            &prompt2,
            prompt1.len(),
            10,
            Pace::Fixed(3),
            LOOKUP_MAX,
            &[],
            |_| {},
        ))
        .unwrap();
        assert_eq!(second.tokens, fresh(&prompt2));
        assert_draft_holds(&c);
    }

    /// What the pool sees of a conversation.
    #[derive(Debug, PartialEq)]
    struct Fake {
        tokens: Vec<u32>,
        last_message: usize,
        bytes: u64,
        /// `None`: [`me`].
        asker: Option<PeerId>,
    }

    /// Whose every [`Fake`] conversation is, unless it says otherwise.
    fn me() -> Origin {
        Origin {
            asker: PeerId::from_bytes(&[0, 2, 1, 1]).unwrap(),
            session: None,
            scope: Scope::Everyone,
        }
    }

    impl Live for Fake {
        fn owner(&self) -> Origin {
            Origin {
                asker: self.asker.unwrap_or(me().asker),
                session: None,
                scope: Scope::Everyone,
            }
        }
        fn tokens(&self) -> &[u32] {
            &self.tokens
        }
        fn last_message(&self) -> usize {
            self.last_message
        }
        fn bytes(&self) -> u64 {
            self.bytes
        }
    }

    fn fake(tokens: Vec<u32>, last_message: usize) -> Fake {
        Fake {
            tokens,
            last_message,
            bytes: 1,
            asker: None,
        }
    }

    /// One of a PC that is not this one.
    fn of_stranger(tokens: Vec<u32>, bytes: u64) -> Fake {
        Fake {
            bytes,
            asker: Some(PeerId::random()),
            ..fake(tokens, 0)
        }
    }

    #[test]
    fn strangers_do_not_make_the_pool_forget_this_pc() {
        let mine = run(1, 100);
        let mut pool = Pool::new();
        pool.mark_own(me().asker);
        pool.put(fake(mine.clone(), 0));
        for i in 0..MAX_CONVERSATIONS as u32 {
            pool.put(of_stranger(run(1000 * (i + 1), 100), 1));
        }
        assert_eq!(pool.len(), MAX_CONVERSATIONS);
        assert!(pool.goes_on(me(), &mine), "the count");
        pool.put(of_stranger(run(5, 100), DRAFT_CACHE_BUDGET + 1));
        assert!(pool.goes_on(me(), &mine), "the bytes");
        assert_eq!(pool.len(), 1, "the big one went");
        pool.put(of_stranger(run(9000, 100), 7));
        assert_eq!(pool.forget_strangers(), 7);
        assert!(pool.goes_on(me(), &mine), "no room");
    }

    fn run(from: u32, len: usize) -> Vec<u32> {
        (from..from + len as u32).collect()
    }

    #[test]
    fn take_picks_the_longest_common_prefix() {
        let mut pool = Pool::new();
        let base = run(1, 100);
        pool.put(fake(next(&base[..50], &run(500, 20), &[]), 0));
        pool.put(fake(next(&base[..80], &run(600, 20), &[]), 0));
        let got = pool.take(me(), &base).unwrap();
        assert_eq!(common_prefix(&got.tokens, &base), 80);
        // On a tie, the one used last.
        let mut pool = Pool::new();
        pool.put(fake(next(&base[..60], &[1], &[]), 0));
        pool.put(fake(next(&base[..60], &[2], &[]), 0));
        assert_eq!(pool.take(me(), &base).unwrap().tokens[60], 2);
    }

    #[test]
    fn a_short_common_prefix_is_not_reused() {
        let mut pool = Pool::new();
        let base = run(1, 100);
        pool.put(fake(next(&base[..MIN_REUSE - 1], &[7, 7], &[]), 0));
        assert!(pool.take(me(), &base).is_none());
        assert_eq!(pool.len(), 1);
    }

    #[test]
    fn two_windows_with_the_same_system_prompt_keep_their_own_conversations() {
        let system = run(1, 100);
        // Window A after its second turn: its last turn started past the system prompt.
        let a = next(&system, &run(200, 30), &run(300, 30));
        let mut pool = Pool::new();
        pool.put(fake(a.clone(), 130));
        // Window B starts: same system prompt, its own first message.
        let b = next(&system, &run(400, 10), &[]);
        assert!(pool.take(me(), &b).is_none());
        // A goes on with its own conversation.
        let next_a = next(&a, &run(500, 5), &[]);
        assert_eq!(pool.take(me(), &next_a).unwrap().tokens, a);
    }

    #[test]
    fn a_new_window_does_not_take_a_conversation_after_its_first_turn() {
        // A = system ++ header of its first message ++ its text ++ the answer.
        let system = run(1, 100);
        let header = [900, 901];
        let a = next(&next(&system, &header, &run(200, 20)), &run(300, 20), &[]);
        let mut pool = Pool::new();
        pool.put(fake(a.clone(), system.len() + header.len()));
        // Window B: the same system prompt and header, its own first message.
        let b = next(&system, &header, &run(400, 10));
        assert!(pool.take(me(), &b).is_none());
        assert_eq!(pool.len(), 1);
    }

    #[test]
    fn editing_the_last_message_again_reuses_up_to_the_edit() {
        // Regenerated before: the last message still begins at 102.
        let prompt = run(1, 110);
        let mut pool = Pool::new();
        pool.put(fake(next(&prompt, &run(500, 10), &[]), 102));
        // Edited from its fourth token on.
        let edited = next(&prompt[..105], &[7, 7, 7], &[]);
        assert!(pool.take(me(), &edited).is_some());
    }

    #[test]
    fn a_conversation_in_use_is_not_handed_out_twice() {
        let mut pool = Pool::new();
        let tokens = run(1, 64);
        pool.put(fake(tokens.clone(), 0));
        let prompt = next(&tokens, &[9], &[]);
        assert!(pool.take(me(), &prompt).is_some());
        assert!(pool.take(me(), &prompt).is_none());
    }

    #[test]
    fn put_forgets_the_least_recent_beyond_the_limits() {
        let mut pool = Pool::new();
        for i in 0..=MAX_CONVERSATIONS as u32 {
            pool.put(fake(run(1000 * (i + 1), 64), 0));
        }
        assert_eq!(pool.len(), MAX_CONVERSATIONS);
        assert!(
            pool.take(me(), &run(1000, 64)).is_none(),
            "the first one went"
        );
        assert!(pool.take(me(), &run(2000, 64)).is_some());
        // One alone above the budget stays: it is the one just put.
        let mut pool = Pool::new();
        pool.put(fake(run(1, 64), 0));
        pool.put(Fake {
            tokens: run(5000, 64),
            last_message: 0,
            bytes: DRAFT_CACHE_BUDGET + 1,
            asker: None,
        });
        assert_eq!(pool.len(), 1);
        assert!(pool.take(me(), &run(5000, 64)).is_some());
    }
}
