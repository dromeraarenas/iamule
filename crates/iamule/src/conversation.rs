//! What a client remembers of its conversations, so each turn sends the
//! network only what is new: the tokens already sent, the session and chain
//! they live in (inside `Replaying<RemoteTarget>`), and the draft's cache.
//! The [`Pool`] chooses which conversation a request goes on.

use std::sync::{Arc, Mutex};

use anyhow::Result;
use iamule_model::{
    BEYOND_LAST_CALL, Continued, GenStats, GreedyLm, HiddenDraft, Pace, Reuse,
    continue_hidden_stream, continue_pipelined_stream,
};

use crate::remote::{Rebuild, Recomputed, Replaying};

/// Tokens a request must share with a conversation for it to go on there.
pub const MIN_REUSE: usize = 32;
/// Conversations a client remembers.
pub const MAX_CONVERSATIONS: usize = 8;
/// Bytes of draft cache a client keeps across its conversations.
pub const DRAFT_CACHE_BUDGET: u64 = 2 << 30;

/// The length of the longest common prefix of `a` and `b`.
pub fn common_prefix(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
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
        let reuse = self.draft.reuse(common, self.held, prompt.len());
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
        })
    }
}

/// What the [`Pool`] needs to know of a conversation.
pub trait Live {
    fn tokens(&self) -> &[u32];
    /// Where the text of its last request's last message begins.
    fn last_message(&self) -> usize;
    /// Memory it holds on this machine.
    fn bytes(&self) -> u64;
}

/// The conversations of a client not in use right now, the most recent last.
pub struct Pool<C> {
    live: Vec<C>,
}

impl<C: Live> Pool<C> {
    pub fn new() -> Self {
        Self { live: Vec::new() }
    }

    /// The conversation `prompt` goes on, taken out of the pool: the one
    /// sharing the longest prefix with it (at least [`MIN_REUSE`]), and of
    /// those the most recent. A conversation is taken only if `prompt`
    /// continues it or departs from it inside the text of its last message
    /// (an answer regenerated, the last message edited). Departing earlier
    /// means another conversation with the same beginning, such as a second
    /// window of the same agent: taking it would throw that one's cache away.
    pub fn take(&mut self, prompt: &[u32]) -> Option<C> {
        let best = self.best(prompt)?;
        Some(self.live.remove(best))
    }

    /// Whether `prompt` goes on a conversation of the pool, as [`Pool::take`] sees it.
    pub fn goes_on(&self, prompt: &[u32]) -> bool {
        self.best(prompt).is_some()
    }

    /// The index of the conversation [`Pool::take`] takes for `prompt`.
    fn best(&self, prompt: &[u32]) -> Option<usize> {
        let best = self
            .live
            .iter()
            .enumerate()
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
    /// just kept.
    pub fn put(&mut self, conversation: C) {
        self.live.push(conversation);
        while self.live.len() > 1
            && (self.live.len() > MAX_CONVERSATIONS || self.bytes() > DRAFT_CACHE_BUDGET)
        {
            self.live.remove(0);
        }
    }

    pub fn is_empty(&self) -> bool {
        self.live.is_empty()
    }

    /// Memory its conversations hold on this machine.
    pub fn bytes(&self) -> u64 {
        self.live.iter().map(Live::bytes).sum()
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
    }

    impl Live for Fake {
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
        }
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
        let got = pool.take(&base).unwrap();
        assert_eq!(common_prefix(&got.tokens, &base), 80);
        // On a tie, the one used last.
        let mut pool = Pool::new();
        pool.put(fake(next(&base[..60], &[1], &[]), 0));
        pool.put(fake(next(&base[..60], &[2], &[]), 0));
        assert_eq!(pool.take(&base).unwrap().tokens[60], 2);
    }

    #[test]
    fn a_short_common_prefix_is_not_reused() {
        let mut pool = Pool::new();
        let base = run(1, 100);
        pool.put(fake(next(&base[..MIN_REUSE - 1], &[7, 7], &[]), 0));
        assert!(pool.take(&base).is_none());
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
        assert!(pool.take(&b).is_none());
        // A goes on with its own conversation.
        let next_a = next(&a, &run(500, 5), &[]);
        assert_eq!(pool.take(&next_a).unwrap().tokens, a);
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
        assert!(pool.take(&b).is_none());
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
        assert!(pool.take(&edited).is_some());
    }

    #[test]
    fn a_conversation_in_use_is_not_handed_out_twice() {
        let mut pool = Pool::new();
        let tokens = run(1, 64);
        pool.put(fake(tokens.clone(), 0));
        let prompt = next(&tokens, &[9], &[]);
        assert!(pool.take(&prompt).is_some());
        assert!(pool.take(&prompt).is_none());
    }

    #[test]
    fn put_forgets_the_least_recent_beyond_the_limits() {
        let mut pool = Pool::new();
        for i in 0..=MAX_CONVERSATIONS as u32 {
            pool.put(fake(run(1000 * (i + 1), 64), 0));
        }
        assert_eq!(pool.len(), MAX_CONVERSATIONS);
        assert!(pool.take(&run(1000, 64)).is_none(), "the first one went");
        assert!(pool.take(&run(2000, 64)).is_some());
        // One alone above the budget stays: it is the one just put.
        let mut pool = Pool::new();
        pool.put(fake(run(1, 64), 0));
        pool.put(Fake {
            tokens: run(5000, 64),
            last_message: 0,
            bytes: DRAFT_CACHE_BUDGET + 1,
        });
        assert_eq!(pool.len(), 1);
        assert!(pool.take(&run(5000, 64)).is_some());
    }
}
