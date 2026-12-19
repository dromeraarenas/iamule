//! Greedy generation: plain, speculative and pipelined speculative.
//!
//! Speculative decoding: a cheap local draft model proposes `k` tokens, and the
//! expensive target (spread over the network) checks all of them in a single
//! call. With greedy decoding the output is identical to plain generation, but
//! the target is called once per accepted run instead of once per token, so
//! the per-call network latency is amortised.

use std::sync::Mutex;
use std::task::Poll;
use std::time::{Duration, Instant};

use anyhow::{Result, ensure};
use candle_core::Tensor;

use crate::lookup::Lookup;
use crate::pace::{Pace, Pacer};
use crate::stage::ROWWISE_MAX;

/// Positions a call computes at once: a longer one (a prefill) goes in chunks
/// of this many, so neither the attention nor a message between nodes grows
/// with the conversation.
pub const CHUNK: usize = 512;

/// The most draft tokens one call checks: with the token they follow, the call
/// stays within [`ROWWISE_MAX`] rows, each computed alone, so the text is plain
/// generation's whatever was drafted.
pub const CHECKED_MAX: usize = ROWWISE_MAX - 1;

/// A causal LM with a KV cache, decoded greedily.
pub trait GreedyLm {
    /// Drops every cached position at or beyond `offset`, appends `tokens` at
    /// positions `offset..`, and returns the argmax prediction after each of
    /// the last `min(tokens.len(), CHUNK)` tokens: a longer call is a prefill,
    /// which needs only the last, and the output layer of a large vocabulary
    /// costs much over many positions.
    fn argmax(&mut self, tokens: &[u32], offset: usize) -> impl Future<Output = Result<Vec<u32>>>;
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct GenStats {
    /// Tokens generated (not counting the prompt).
    pub tokens: usize,
    /// Calls to the target model, i.e. network round trips through the chain.
    pub target_calls: usize,
    /// Draft tokens proposed and how many of them the target accepted.
    pub drafted: usize,
    pub accepted: usize,
    pub elapsed: Duration,
    /// Of `drafted` and `accepted`, those looked up in the conversation ([`Lookup`]).
    pub looked_up: usize,
    pub looked_up_accepted: usize,
}

impl GenStats {
    pub fn tokens_per_sec(&self) -> f64 {
        self.tokens as f64 / self.elapsed.as_secs_f64()
    }

    pub fn acceptance(&self) -> f64 {
        if self.drafted == 0 {
            0.0
        } else {
            self.accepted as f64 / self.drafted as f64
        }
    }

    /// The target accepted `accepted` of a call's drafts, of which the first
    /// `looked_up` came from `context` (none: the draft's own).
    fn note_lookup(&mut self, context: &mut Lookup, looked_up: usize, accepted: usize) {
        if looked_up > 0 {
            self.looked_up += looked_up;
            self.looked_up_accepted += accepted;
            context.checked(looked_up, accepted);
        }
    }

    /// Target calls per token generated, with none generated counted as if one
    /// had been (the accuracy of that figure does not matter; a NaN does).
    pub fn calls_per_token(&self) -> f64 {
        self.target_calls as f64 / self.tokens.max(1) as f64
    }
}

/// One target call per generated token.
pub async fn generate<T: GreedyLm>(
    target: &mut T,
    prompt: &[u32],
    max_new: usize,
    eos: &[u32],
) -> Result<(Vec<u32>, GenStats)> {
    generate_stream(target, prompt, max_new, eos, |_| {}).await
}

/// Like [`generate`], calling `on_token` with the tokens so far after each one.
pub async fn generate_stream<T: GreedyLm>(
    target: &mut T,
    prompt: &[u32],
    max_new: usize,
    eos: &[u32],
    mut on_token: impl FnMut(&[u32]),
) -> Result<(Vec<u32>, GenStats)> {
    ensure!(!prompt.is_empty(), "empty prompt");
    let start = Instant::now();
    let mut out = Vec::with_capacity(max_new);
    let mut next = *target.argmax(prompt, 0).await?.last().unwrap();
    let mut calls = 1;
    while out.len() < max_new {
        out.push(next);
        on_token(&out);
        if out.len() == max_new || eos.contains(&next) {
            break;
        }
        next = target.argmax(&[next], prompt.len() + out.len() - 1).await?[0];
        calls += 1;
    }
    let stats = GenStats {
        tokens: out.len(),
        target_calls: calls,
        elapsed: start.elapsed(),
        ..GenStats::default()
    };
    Ok((out, stats))
}

/// Draft `k` tokens locally, verify them with one target call, keep the
/// longest agreeing prefix plus the target's own next token.
pub async fn generate_speculative<T: GreedyLm, D: GreedyLm>(
    target: &mut T,
    draft: &mut D,
    prompt: &[u32],
    max_new: usize,
    k: usize,
    eos: &[u32],
) -> Result<(Vec<u32>, GenStats)> {
    ensure!(!prompt.is_empty(), "empty prompt");
    ensure!(k > 0, "k must be at least 1");
    let start = Instant::now();
    let mut stats = GenStats::default();
    if max_new == 0 {
        return Ok((Vec::new(), stats));
    }

    // `tokens` = prompt + generated. The target has cached all but the last one.
    let mut tokens = prompt.to_vec();
    tokens.push(*target.argmax(prompt, 0).await?.last().unwrap());
    stats.target_calls = 1;
    let mut draft_cached = 0;

    while tokens.len() - prompt.len() < max_new && !eos.contains(tokens.last().unwrap()) {
        let committed = tokens.len() - 1;
        let k = k.min(max_new - (tokens.len() - prompt.len()));

        // Draft: catch up on what it hasn't seen, then propose k tokens.
        draft_cached = draft_cached.min(committed);
        let mut feed = tokens[draft_cached..].to_vec();
        let mut proposal = Vec::with_capacity(k);
        for _ in 0..k {
            let next = *draft.argmax(&feed, draft_cached).await?.last().unwrap();
            draft_cached += feed.len();
            proposal.push(next);
            feed = vec![next];
        }

        // Verify: the target sees [last, d1..dk] and predicts after each.
        let mut input = Vec::with_capacity(k + 1);
        input.push(*tokens.last().unwrap());
        input.extend_from_slice(&proposal);
        let predicted = target.argmax(&input, committed).await?;
        stats.target_calls += 1;

        let accepted = proposal
            .iter()
            .zip(&predicted)
            .take_while(|(d, t)| d == t)
            .count();
        stats.drafted += k;
        stats.accepted += accepted;
        for &t in proposal[..accepted].iter().chain([&predicted[accepted]]) {
            tokens.push(t);
            if eos.contains(&t) {
                break;
            }
        }
    }

    let mut out = tokens.split_off(prompt.len());
    out.truncate(max_new);
    stats.tokens = out.len();
    stats.elapsed = start.elapsed();
    Ok((out, stats))
}

/// Speculative decoding where the draft model never waits: while the target
/// verifies one batch, the draft keeps proposing the tokens that follow it.
///
/// Each target call carries the last confirmed token plus every draft token
/// proposed so far, so a call always yields at least one token (as plain
/// generation does) and as many more as the draft got right. Draft tokens
/// proposed during a call survive it only if everything before them was
/// confirmed; otherwise they are thrown away and the draft starts over from
/// the target's correction. The output is identical to plain generation.
///
/// `max_ahead` bounds how many tokens the draft may propose during one call.
pub async fn generate_pipelined<T: GreedyLm, D: GreedyLm>(
    target: &mut T,
    draft: &mut D,
    prompt: &[u32],
    max_new: usize,
    max_ahead: usize,
    eos: &[u32],
) -> Result<(Vec<u32>, GenStats)> {
    generate_pipelined_stream(target, draft, prompt, max_new, max_ahead, eos, |_| {}).await
}

/// Like [`generate_pipelined`], calling `on_tokens` with the confirmed tokens
/// so far each time the target confirms some more.
pub async fn generate_pipelined_stream<T: GreedyLm, D: GreedyLm>(
    target: &mut T,
    draft: &mut D,
    prompt: &[u32],
    max_new: usize,
    max_ahead: usize,
    eos: &[u32],
    on_tokens: impl FnMut(&[u32]),
) -> Result<(Vec<u32>, GenStats)> {
    let done = continue_pipelined_stream(
        target,
        draft,
        prompt,
        Reuse::default(),
        max_new,
        Pace::Fixed(max_ahead),
        0,
        eos,
        on_tokens,
    )
    .await?;
    Ok((done.tokens, done.stats))
}

/// The draft of a conversation without one: never called, since no draft
/// tokens are asked for (`max_ahead` 0).
pub struct NoDraft;

impl GreedyLm for NoDraft {
    async fn argmax(&mut self, _tokens: &[u32], _offset: usize) -> Result<Vec<u32>> {
        anyhow::bail!("this model has no draft model")
    }
}

/// Greedy generation drafting only from the conversation itself: runs of at
/// most `lookup` tokens looked up in `prompt` and what follows it
/// ([`Lookup`]), checked one call at a time. The output is plain generation's.
pub async fn generate_lookup<T: GreedyLm>(
    target: &mut T,
    prompt: &[u32],
    max_new: usize,
    lookup: usize,
    eos: &[u32],
) -> Result<(Vec<u32>, GenStats)> {
    let done = continue_pipelined_stream(
        target,
        &mut NoDraft,
        prompt,
        Reuse::default(),
        max_new,
        Pace::Fixed(0),
        lookup,
        eos,
        |_| {},
    )
    .await?;
    Ok((done.tokens, done.stats))
}

/// The positions of a prompt the target and the draft already hold in their
/// caches, as they would have computed them: a conversation going on.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Reuse {
    pub target: usize,
    pub draft: usize,
}

/// What [`continue_pipelined_stream`] or [`continue_hidden_stream`] generated.
#[derive(Debug, Clone, PartialEq)]
pub struct Continued {
    /// The tokens generated, not counting the prompt.
    pub tokens: Vec<u32>,
    pub stats: GenStats,
    /// The positions of `prompt ++ tokens` the target's cache holds right: all
    /// but the last token, which was generated and never sent.
    pub target_valid: usize,
    /// The positions of `prompt ++ tokens` the draft's cache holds right
    /// (draft tokens it proposed and the target rejected are not counted).
    pub draft_valid: usize,
}

/// [`generate_pipelined_stream`] for a conversation that goes on: the first
/// `reuse.target` positions of `prompt` are not sent to the target again, nor
/// the first `reuse.draft` to the draft. At least the last token of the prompt
/// is always sent, since its prediction is the first token of the answer.
/// At `Pace::Fixed(0)` the draft is never called: one token per call, as
/// plain generation, for a conversation longer than the draft should hold.
/// At a measured `Pace` the draft tokens per call change during the turn to
/// whichever confirms tokens fastest; the tokens are the same either way.
/// Runs of at most `lookup` tokens looked up in the conversation ([`Lookup`])
/// go instead of the draft's when longer than what it has ahead (0: none); a
/// call never checks more than [`CHECKED_MAX`] drafts.
#[allow(clippy::too_many_arguments)]
pub async fn continue_pipelined_stream<T: GreedyLm, D: GreedyLm>(
    target: &mut T,
    draft: &mut D,
    prompt: &[u32],
    reuse: Reuse,
    max_new: usize,
    pace: Pace,
    lookup: usize,
    eos: &[u32],
    mut on_tokens: impl FnMut(&[u32]),
) -> Result<Continued> {
    ensure!(!prompt.is_empty(), "empty prompt");
    let start = Instant::now();
    let mut stats = GenStats::default();
    if max_new == 0 {
        return Ok(Continued {
            tokens: Vec::new(),
            stats,
            target_valid: reuse.target.min(prompt.len()),
            draft_valid: reuse.draft.min(prompt.len()),
        });
    }

    // `tokens` = prompt + confirmed. The target has cached all but the last one.
    let mut tokens = prompt.to_vec();
    let cached = reuse.target.min(prompt.len() - 1);
    tokens.push(
        *target
            .argmax(&prompt[cached..], cached)
            .await?
            .last()
            .unwrap(),
    );
    stats.target_calls = 1;
    on_tokens(&tokens[prompt.len()..]);
    // Draft tokens that continue `tokens`, waiting to be verified.
    let mut ahead: Vec<u32> = Vec::new();
    // How much of `tokens ++ ahead` the draft model has cached.
    let mut draft_cached = reuse.draft.min(prompt.len());
    let mut context = Lookup::new(lookup);
    let mut pacer = Pacer::new(pace, max_new);

    while tokens.len() - prompt.len() < max_new && !eos.contains(tokens.last().unwrap()) {
        let call = Instant::now();
        let max_ahead = pacer.ahead();
        let committed = tokens.len() - 1;
        let wanted = max_new - (tokens.len() - prompt.len());
        // A run found in the conversation longer than what the draft has ahead
        // goes instead; the draft's cache keeps what the two share.
        let found = context.propose(&tokens, wanted - 1);
        let looked_up = if found.len() > ahead.len() {
            let shared = found.iter().zip(&ahead).take_while(|(a, b)| a == b).count();
            draft_cached = draft_cached.min(tokens.len() + shared);
            ahead = found.to_vec();
            ahead.len()
        } else {
            0
        };
        // A call yields one token more than the drafts it confirms.
        let sent = ahead.len().min(wanted - 1).min(CHECKED_MAX);
        let mut input = Vec::with_capacity(sent + 1);
        input.push(tokens[committed]);
        input.extend_from_slice(&ahead[..sent]);

        let predicted = {
            let mut verify = std::pin::pin!(target.argmax(&input, committed));
            loop {
                // Polled between draft tokens: the first poll sends the
                // request, the later ones notice the answer.
                let polled = std::future::poll_fn(|cx| Poll::Ready(verify.as_mut().poll(cx))).await;
                if let Poll::Ready(result) = polled {
                    break result?;
                }
                let enough = ahead.len() - sent >= max_ahead
                    || ahead.len() >= wanted
                    || ahead.last().is_some_and(|t| eos.contains(t));
                if enough {
                    break verify.await?;
                }
                let feed: Vec<u32> = tokens
                    .iter()
                    .chain(&ahead)
                    .skip(draft_cached)
                    .copied()
                    .collect();
                let next = *draft.argmax(&feed, draft_cached).await?.last().unwrap();
                draft_cached += feed.len();
                ahead.push(next);
            }
        };
        stats.target_calls += 1;

        let accepted = ahead[..sent]
            .iter()
            .zip(&predicted)
            .take_while(|(d, t)| d == t)
            .count();
        stats.drafted += sent;
        stats.accepted += accepted;
        stats.note_lookup(&mut context, looked_up, accepted);
        let correct = predicted[accepted];
        let agreed = tokens.len() + accepted;
        let mut stopped = false;
        for &t in ahead[..accepted].iter().chain([&correct]) {
            tokens.push(t);
            if eos.contains(&t) {
                stopped = true;
                break;
            }
        }
        if !stopped && ahead.get(accepted) == Some(&correct) {
            // The draft had already guessed the target's next token: what it
            // proposed after it still stands.
            ahead.drain(..=accepted);
        } else {
            ahead.clear();
            draft_cached = draft_cached.min(agreed);
        }
        let confirmed = (tokens.len() - prompt.len()).min(max_new);
        pacer.record(tokens.len() - 1 - committed, call.elapsed(), looked_up > 0);
        on_tokens(&tokens[prompt.len()..prompt.len() + confirmed]);
    }

    let mut out = tokens.split_off(prompt.len());
    out.truncate(max_new);
    stats.tokens = out.len();
    stats.elapsed = start.elapsed();
    Ok(Continued {
        target_valid: prompt.len() + out.len() - 1,
        draft_valid: draft_cached.min(prompt.len() + out.len()),
        tokens: out,
        stats,
    })
}

/// A draft that proposes from the target's own hidden states.
pub trait HiddenDraft {
    /// The target computed positions `offset..offset+n` (`hidden` (1,n,H), final, before the norm);
    /// `next[i]` is the token at `offset+i+1` where known (`next.len()` is n−1 or n).
    fn absorb(&mut self, offset: usize, hidden: &Tensor, next: &[u32]) -> Result<()>;
    /// Positions `..valid` are confirmed; the token at `valid+1` is `next`. Proposes `k` tokens after it.
    fn propose(&mut self, valid: usize, next: u32, k: usize) -> Result<Vec<u32>>;
}

/// Speculative decoding with a draft that proposes from the target's hidden
/// states (the MTP layer), for a conversation that goes on: the first
/// `reuse` positions of `prompt` are held by both the target and the draft,
/// and are sent to neither again.
///
/// The target hands the draft each chunk it computes
/// ([`HiddenDraft::absorb`]); this loop never sees the states. After each
/// target call the draft takes in the target's correction and proposes the
/// tokens `pace` says, which the next call checks along with it. No pipelining:
/// the draft needs the states of the call before. At `Pace::Fixed(0)` the draft
/// proposes nothing but still follows the conversation. The output is plain
/// generation's.
///
/// In [`Continued`], `draft_valid` counts the positions whose MTP state the
/// draft holds right; each of them also depends on the token after it, so
/// a prompt that shares only `c` tokens with this conversation goes on from
/// at most `c - 1` of them. Runs of at most `lookup` tokens looked up in the
/// conversation go instead of the draft's `k` when longer; the draft still
/// takes in the target's choice then (proposing nothing), so it keeps following
/// the conversation.
#[allow(clippy::too_many_arguments)]
pub async fn continue_hidden_stream<T: GreedyLm, D: HiddenDraft>(
    target: &mut T,
    draft: &Mutex<D>,
    prompt: &[u32],
    reuse: usize,
    max_new: usize,
    pace: Pace,
    lookup: usize,
    eos: &[u32],
    mut on_tokens: impl FnMut(&[u32]),
) -> Result<Continued> {
    ensure!(!prompt.is_empty(), "empty prompt");
    let start = Instant::now();
    let mut stats = GenStats::default();
    if max_new == 0 {
        let held = reuse.min(prompt.len());
        return Ok(Continued {
            tokens: Vec::new(),
            stats,
            target_valid: held,
            draft_valid: held,
        });
    }

    // `tokens` = prompt + confirmed. The target has cached all but the last one.
    let mut tokens = prompt.to_vec();
    let cached = reuse.min(prompt.len() - 1);
    tokens.push(
        *target
            .argmax(&prompt[cached..], cached)
            .await?
            .last()
            .unwrap(),
    );
    stats.target_calls = 1;
    on_tokens(&tokens[prompt.len()..]);
    // Positions the draft holds right: those whose following token it got
    // from the target and the target confirmed.
    let mut draft_held = prompt.len() - 1;
    let mut context = Lookup::new(lookup);
    let mut pacer = Pacer::new(pace, max_new);

    while tokens.len() - prompt.len() < max_new && !eos.contains(tokens.last().unwrap()) {
        let call = Instant::now();
        let committed = tokens.len() - 1;
        // A call yields one token more than the drafts it confirms.
        let room = max_new - (tokens.len() - prompt.len()) - 1;
        let k = pacer.ahead().min(room);
        // A run found in the conversation longer than the draft's goes instead.
        let found = context.propose(&tokens, room);
        let use_found = found.len() > k;
        // The state of the position before the last token came with the last
        // call; the draft goes on from it with the token the target chose
        // (proposing nothing when the lookup's run goes instead).
        let mut proposal = draft
            .lock()
            .map_err(|_| anyhow::anyhow!("the draft panicked"))?
            .propose(
                committed - 1,
                tokens[committed],
                if use_found { 0 } else { k },
            )?;
        let looked_up = if use_found {
            proposal = found.to_vec();
            found.len()
        } else {
            proposal.truncate(k);
            0
        };
        let mut input = Vec::with_capacity(proposal.len() + 1);
        input.push(tokens[committed]);
        input.extend_from_slice(&proposal);
        let predicted = target.argmax(&input, committed).await?;
        stats.target_calls += 1;

        let accepted = proposal
            .iter()
            .zip(&predicted)
            .take_while(|(d, t)| d == t)
            .count();
        stats.drafted += proposal.len();
        stats.accepted += accepted;
        stats.note_lookup(&mut context, looked_up, accepted);
        draft_held = committed + accepted;
        for &t in proposal[..accepted].iter().chain([&predicted[accepted]]) {
            tokens.push(t);
            if eos.contains(&t) {
                break;
            }
        }
        pacer.record(tokens.len() - 1 - committed, call.elapsed(), looked_up > 0);
        on_tokens(&tokens[prompt.len()..]);
    }

    let out = tokens.split_off(prompt.len());
    stats.tokens = out.len();
    stats.elapsed = start.elapsed();
    let target_valid = prompt.len() + out.len() - 1;
    Ok(Continued {
        target_valid,
        draft_valid: draft_held.min(target_valid),
        tokens: out,
        stats,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A deterministic toy LM: the next token is a function of the previous one.
    /// It keeps a real "KV cache" (the token history) so offset bugs show up.
    struct ToyLm {
        rule: fn(u32) -> u32,
        cache: Vec<u32>,
        calls: usize,
        rows: Vec<usize>,
    }

    impl ToyLm {
        fn new(rule: fn(u32) -> u32) -> Self {
            Self {
                rule,
                cache: Vec::new(),
                calls: 0,
                rows: Vec::new(),
            }
        }
    }

    impl GreedyLm for ToyLm {
        async fn argmax(&mut self, tokens: &[u32], offset: usize) -> Result<Vec<u32>> {
            ensure!(
                offset <= self.cache.len(),
                "offset {offset} beyond cache {}",
                self.cache.len()
            );
            self.calls += 1;
            self.rows.push(tokens.len());
            self.cache.truncate(offset);
            self.cache.extend_from_slice(tokens);
            Ok(tokens.iter().map(|&t| (self.rule)(t)).collect())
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

    fn plain(max_new: usize, eos: &[u32]) -> Vec<u32> {
        plain_from(&[1, 2, 3], max_new, eos)
    }

    fn speculative(
        draft: fn(u32) -> u32,
        max_new: usize,
        k: usize,
        eos: &[u32],
    ) -> (Vec<u32>, GenStats) {
        let mut target = ToyLm::new(target_rule);
        let mut draft = ToyLm::new(draft);
        let (out, stats) = block_on(generate_speculative(
            &mut target,
            &mut draft,
            &[1, 2, 3],
            max_new,
            k,
            eos,
        ))
        .unwrap();
        // The target has cached prompt + every generated token but the last
        // (possibly followed by rejected draft tokens it will drop next call).
        if let Some((_, consumed)) = out.split_last() {
            let expected: Vec<u32> = [1, 2, 3].iter().chain(consumed).copied().collect();
            assert!(
                target.cache.starts_with(&expected),
                "cache {:?}",
                target.cache
            );
        }
        assert_eq!(target.calls, stats.target_calls);
        (out, stats)
    }

    #[test]
    fn calls_per_token_of_nothing_generated_is_not_a_nan() {
        let stats = GenStats {
            target_calls: 3,
            tokens: 0,
            ..GenStats::default()
        };
        assert_eq!(stats.calls_per_token(), 3.0);
    }

    #[test]
    fn plain_generation_follows_the_model() {
        assert_eq!(plain(4, &[]), vec![24, 70, 89, 20]);
    }

    #[test]
    fn speculative_matches_plain_for_every_k_and_length() {
        for draft in [target_rule as fn(u32) -> u32, sloppy_rule, |_| 0] {
            for k in 1..=6 {
                for max_new in 0..=20 {
                    let (out, _) = speculative(draft, max_new, k, &[]);
                    assert_eq!(out, plain(max_new, &[]), "k={k} max_new={max_new}");
                }
            }
        }
    }

    #[test]
    fn perfect_draft_needs_one_call_per_k_plus_one_tokens() {
        let (out, stats) = speculative(target_rule, 20, 4, &[]);
        assert_eq!(out.len(), 20);
        assert_eq!(stats.acceptance(), 1.0);
        // 1 prefill call yields 1 token, then each call yields k+1 = 5 tokens.
        assert_eq!(stats.target_calls, 1 + 19_usize.div_ceil(5));
    }

    #[test]
    fn useless_draft_still_makes_progress() {
        let (out, stats) = speculative(|_| 0, 10, 3, &[]);
        assert_eq!(out, plain(10, &[]));
        assert_eq!(stats.accepted, 0);
        assert_eq!(stats.target_calls, 10);
    }

    #[test]
    fn stops_at_eos_inside_an_accepted_run() {
        let full = plain(30, &[]);
        let eos = full[7];
        let expected = plain(30, &[eos]);
        assert_eq!(expected.last(), Some(&eos));
        assert_eq!(speculative(target_rule, 30, 4, &[eos]).0, expected);
        assert_eq!(speculative(sloppy_rule, 30, 4, &[eos]).0, expected);
    }
    /// A target that takes `delay` polls to answer, as a network call would,
    /// so the draft gets time to run ahead.
    struct SlowLm {
        inner: ToyLm,
        delay: usize,
    }

    impl GreedyLm for SlowLm {
        async fn argmax(&mut self, tokens: &[u32], offset: usize) -> Result<Vec<u32>> {
            for _ in 0..self.delay {
                tokio::task::yield_now().await;
            }
            self.inner.argmax(tokens, offset).await
        }
    }

    fn pipelined(
        draft: fn(u32) -> u32,
        delay: usize,
        max_new: usize,
        max_ahead: usize,
        eos: &[u32],
    ) -> (Vec<u32>, GenStats) {
        let mut target = SlowLm {
            inner: ToyLm::new(target_rule),
            delay,
        };
        let mut draft = ToyLm::new(draft);
        let (out, stats) = block_on(generate_pipelined(
            &mut target,
            &mut draft,
            &[1, 2, 3],
            max_new,
            max_ahead,
            eos,
        ))
        .unwrap();
        if let Some((_, consumed)) = out.split_last() {
            let expected: Vec<u32> = [1, 2, 3].iter().chain(consumed).copied().collect();
            assert!(
                target.inner.cache.starts_with(&expected),
                "cache {:?}",
                target.inner.cache
            );
        }
        assert_eq!(target.inner.calls, stats.target_calls);
        (out, stats)
    }

    #[test]
    fn pipelined_matches_plain_whatever_the_timing() {
        for draft in [target_rule as fn(u32) -> u32, sloppy_rule, |_| 0] {
            for delay in 0..=6 {
                for max_ahead in 1..=5 {
                    for max_new in 0..=20 {
                        let (out, _) = pipelined(draft, delay, max_new, max_ahead, &[]);
                        assert_eq!(
                            out,
                            plain(max_new, &[]),
                            "delay={delay} max_ahead={max_ahead} max_new={max_new}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn pipelined_with_an_instant_target_is_plain_generation() {
        // The target answers before the draft proposes anything.
        let (out, stats) = pipelined(target_rule, 0, 10, 4, &[]);
        assert_eq!(out, plain(10, &[]));
        assert_eq!(stats.drafted, 0);
        assert_eq!(stats.target_calls, 10);
    }

    #[test]
    fn pipelined_draft_runs_ahead_while_the_target_is_busy() {
        // The target takes long enough for four draft tokens per call.
        let (out, stats) = pipelined(target_rule, 8, 21, 4, &[]);
        assert_eq!(out, plain(21, &[]));
        assert_eq!(stats.acceptance(), 1.0);
        assert!(stats.target_calls < 21 / 2, "{stats:?}");
    }

    #[test]
    fn pipelined_never_does_worse_than_one_token_per_call() {
        let (out, stats) = pipelined(|_| 0, 5, 12, 4, &[]);
        assert_eq!(out, plain(12, &[]));
        assert_eq!(stats.accepted, 0);
        assert_eq!(stats.target_calls, 12);
    }

    use crate::testing::SumLm;

    fn turn(target: &mut SumLm, draft: &mut SumLm, prompt: &[u32], reuse: Reuse) -> Continued {
        block_on(continue_pipelined_stream(
            target,
            draft,
            prompt,
            reuse,
            12,
            Pace::Fixed(4),
            0,
            &[],
            |_| {},
        ))
        .unwrap()
    }

    fn fresh(prompt: &[u32]) -> Vec<u32> {
        turn(
            &mut SumLm::new(false, 6),
            &mut SumLm::new(true, 0),
            prompt,
            Reuse::default(),
        )
        .tokens
    }

    /// Turn 1 on `[1, 2, 3]`, then turn 2 on all of it plus `[42, 43]`.
    struct TwoTurns {
        target: SumLm,
        draft: SumLm,
        prompt2: Vec<u32>,
        reuse: Reuse,
        /// Calls the target got in turn 1.
        calls_turn1: usize,
        second: Continued,
    }

    fn two_turns() -> TwoTurns {
        let (mut target, mut draft) = (SumLm::new(false, 6), SumLm::new(true, 0));
        let prompt1 = [1, 2, 3];
        let first = turn(&mut target, &mut draft, &prompt1, Reuse::default());
        let mut prompt2: Vec<u32> = prompt1.iter().chain(&first.tokens).copied().collect();
        let reuse = Reuse {
            target: first.target_valid,
            draft: first.draft_valid,
        };
        prompt2.extend([42, 43]);
        let calls_turn1 = target.sent.len();
        let second = turn(&mut target, &mut draft, &prompt2, reuse);
        TwoTurns {
            target,
            draft,
            prompt2,
            reuse,
            calls_turn1,
            second,
        }
    }

    #[test]
    fn continuing_a_conversation_gives_the_tokens_of_a_fresh_start() {
        let t = two_turns();
        assert_eq!(t.second.tokens, fresh(&t.prompt2));
        // The caches hold the conversation as far as they say.
        let all: Vec<u32> = t.prompt2.iter().chain(&t.second.tokens).copied().collect();
        assert_eq!(t.second.target_valid, all.len() - 1);
        let (target, draft) = (t.second.target_valid, t.second.draft_valid);
        assert_eq!(&t.target.cache[..target], &all[..target]);
        assert!(draft > t.prompt2.len(), "{draft}");
        assert_eq!(&t.draft.cache[..draft], &all[..draft]);
    }

    #[test]
    fn continuing_sends_the_target_only_what_is_new() {
        let t = two_turns();
        assert_eq!(
            t.target.sent[t.calls_turn1],
            (t.reuse.target, t.prompt2.len() - t.reuse.target)
        );
    }

    #[test]
    fn without_drafting_the_draft_is_never_called() {
        let prompt = [9, 8, 7, 6];
        let (mut target, mut draft) = (SumLm::new(false, 6), SumLm::new(true, 0));
        let got = block_on(continue_pipelined_stream(
            &mut target,
            &mut draft,
            &prompt,
            Reuse::default(),
            12,
            Pace::Fixed(0),
            0,
            &[],
            |_| {},
        ))
        .unwrap();
        assert!(draft.sent.is_empty());
        assert_eq!(got.tokens, fresh(&prompt));
        // One token per call, as plain generation.
        assert_eq!(got.stats.target_calls, 12);
    }

    #[test]
    fn a_whole_prompt_already_cached_still_sends_its_last_token() {
        let (mut target, mut draft) = (SumLm::new(false, 6), SumLm::new(true, 0));
        let prompt = [5, 6, 7, 8];
        let first = turn(&mut target, &mut draft, &prompt, Reuse::default());
        let calls_turn1 = target.sent.len();
        let again = turn(
            &mut target,
            &mut draft,
            &prompt,
            Reuse {
                target: prompt.len(),
                draft: prompt.len() + 5,
            },
        );
        assert_eq!(target.sent[calls_turn1], (prompt.len() - 1, 1));
        assert_eq!(again.tokens, first.tokens);
    }

    use std::sync::Arc;

    use crate::testing::{HiddenSumLm, SumDraft, SumState};

    /// Drafts for [`HiddenSumLm`]: always right, never, now and then.
    const GUESSES: [fn(u32) -> u32; 3] = [
        |t| t,
        |t| (t + 1) % 101,
        |t| {
            if t.is_multiple_of(5) { 0 } else { t }
        },
    ];

    fn hidden_target(guess: fn(u32) -> u32) -> HiddenSumLm<SumDraft> {
        HiddenSumLm {
            inner: SumLm::new(false, 0),
            draft: Arc::new(Mutex::new(SumDraft::new(guess))),
        }
    }

    /// [`hidden_turn`] at `pace`.
    fn hidden_turn_at(
        target: &mut HiddenSumLm<SumDraft>,
        prompt: &[u32],
        reuse: usize,
        max_new: usize,
        pace: Pace,
        lookup: usize,
        eos: &[u32],
    ) -> Continued {
        let draft = target.draft.clone();
        let mut streamed = Vec::new();
        let done = block_on(continue_hidden_stream(
            target,
            &draft,
            prompt,
            reuse,
            max_new,
            pace,
            lookup,
            eos,
            |t| streamed = t.to_vec(),
        ))
        .unwrap();
        assert_eq!(streamed, done.tokens);
        done
    }

    fn hidden_turn(
        target: &mut HiddenSumLm<SumDraft>,
        prompt: &[u32],
        reuse: usize,
        max_new: usize,
        k: usize,
        lookup: usize,
        eos: &[u32],
    ) -> Continued {
        hidden_turn_at(target, prompt, reuse, max_new, Pace::Fixed(k), lookup, eos)
    }

    /// What [`SumLm`] generates for `prompt` one token per call.
    fn sum_plain(prompt: &[u32], max_new: usize, eos: &[u32]) -> Vec<u32> {
        block_on(generate(&mut SumLm::new(false, 0), prompt, max_new, eos))
            .unwrap()
            .0
    }

    /// The draft holds `all` right below `valid`, and not at `valid`.
    fn assert_draft_holds(draft: &SumDraft, all: &[u32], valid: usize) {
        let right = |p: usize| -> Option<(SumState, u32)> {
            let sum = all[..=p].iter().sum();
            Some(((sum, p as u32 + 1), *all.get(p + 1)?))
        };
        for (p, &computed) in draft.computed[..valid].iter().enumerate() {
            assert_eq!(Some(computed), right(p), "position {p}");
        }
        let at_valid = draft.computed.get(valid).copied();
        assert!(at_valid.is_none() || at_valid != right(valid), "{valid}");
    }

    #[test]
    fn hidden_drafting_gives_what_plain_generation_gives() {
        let prompt = [1, 2, 3];
        let eos_inside = sum_plain(&prompt, 20, &[])[5];
        for guess in GUESSES {
            for k in 0..=3 {
                for eos in [&[][..], &[eos_inside]] {
                    for max_new in 0..=12 {
                        let mut target = hidden_target(guess);
                        let done = hidden_turn(&mut target, &prompt, 0, max_new, k, 0, eos);
                        let want = sum_plain(&prompt, max_new, eos);
                        let case = format!("k={k} eos={eos:?} max_new={max_new}");
                        assert_eq!(done.tokens, want, "{case}");
                        assert_eq!(done.stats.target_calls, target.inner.sent.len(), "{case}");
                        let all: Vec<u32> = prompt.iter().chain(&want).copied().collect();
                        if max_new > 0 {
                            assert_eq!(done.target_valid, all.len() - 1, "{case}");
                            let held = &target.inner.cache[..done.target_valid];
                            assert_eq!(held, &all[..done.target_valid], "{case}");
                        }
                        let draft = target.draft.lock().unwrap();
                        assert_draft_holds(&draft, &all, done.draft_valid);
                    }
                }
            }
        }
    }

    #[test]
    fn a_good_hidden_draft_saves_target_calls() {
        let prompt = [4, 5, 6];
        let [right, wrong, _] = GUESSES;
        let good = hidden_turn(&mut hidden_target(right), &prompt, 0, 20, 3, 0, &[]);
        assert_eq!(good.tokens, sum_plain(&prompt, 20, &[]));
        assert_eq!(good.stats.acceptance(), 1.0);
        // The prefill yields 1 token, then each call k + 1 = 4.
        assert_eq!(good.stats.target_calls, 1 + 19_usize.div_ceil(4));
        let bad = hidden_turn(&mut hidden_target(wrong), &prompt, 0, 20, 3, 0, &[]);
        assert_eq!(bad.tokens, good.tokens);
        assert_eq!(bad.stats.accepted, 0);
        assert_eq!(bad.stats.target_calls, 20);
    }

    #[test]
    fn a_long_prompt_reaches_the_draft_chunk_by_chunk() {
        let prompt: Vec<u32> = (0..3 * CHUNK as u32 + 5).map(|i| i * 13 % 101).collect();
        let mut target = hidden_target(GUESSES[0]);
        let done = hidden_turn(&mut target, &prompt, 0, 6, 2, 0, &[]);
        assert_eq!(done.tokens, sum_plain(&prompt, 6, &[]));
        let draft = target.draft.lock().unwrap();
        // Every chunk but the last knows the token after its last position.
        assert_eq!(
            draft.absorbed[..4],
            [
                (0, CHUNK, CHUNK),
                (CHUNK, CHUNK, CHUNK),
                (2 * CHUNK, CHUNK, CHUNK),
                (3 * CHUNK, 5, 4)
            ]
        );
        assert!(draft.absorbed.iter().all(|&(_, rows, _)| rows <= CHUNK));
        let all: Vec<u32> = prompt.iter().chain(&done.tokens).copied().collect();
        assert_draft_holds(&draft, &all, done.draft_valid);
    }

    #[test]
    fn hidden_drafting_goes_on_from_a_reused_prefix() {
        let mut target = hidden_target(GUESSES[2]);
        let prompt1 = [1, 2, 3];
        let first = hidden_turn(&mut target, &prompt1, 0, 12, 3, 0, &[]);
        let mut prompt2: Vec<u32> = prompt1.iter().chain(&first.tokens).copied().collect();
        prompt2.extend([42, 43]);
        // Both go on from where both hold the conversation.
        let reuse = first.target_valid.min(first.draft_valid);
        assert!(reuse >= prompt1.len(), "{reuse}");
        let calls_turn1 = target.inner.sent.len();
        let second = hidden_turn(&mut target, &prompt2, reuse, 12, 3, 0, &[]);
        assert_eq!(second.tokens, sum_plain(&prompt2, 12, &[]));
        assert_eq!(
            target.inner.sent[calls_turn1],
            (reuse, prompt2.len() - reuse)
        );
        let all: Vec<u32> = prompt2.iter().chain(&second.tokens).copied().collect();
        assert_eq!(second.target_valid, all.len() - 1);
        assert!(second.draft_valid > prompt2.len(), "{}", second.draft_valid);
        assert_draft_holds(&target.draft.lock().unwrap(), &all, second.draft_valid);
    }

    /// A prompt [`SumLm`] answers first with 14, so that the conversation then
    /// ends in [1, 2, 14], which appeared at its start: a lookup proposes
    /// [10, 1, 2, 14] on the first call after the prompt.
    const LOOPING: [u32; 6] = [1, 2, 14, 10, 1, 2];

    #[test]
    fn hidden_drafting_with_lookup_gives_what_plain_generation_gives() {
        let eos_inside = sum_plain(&LOOPING, 20, &[])[5];
        for guess in GUESSES {
            for k in 0..=3 {
                for lookup in [1, 4, LOOKUP_MAX] {
                    for eos in [&[][..], &[eos_inside]] {
                        for max_new in 0..=12 {
                            let mut target = hidden_target(guess);
                            let done =
                                hidden_turn(&mut target, &LOOPING, 0, max_new, k, lookup, eos);
                            let want = sum_plain(&LOOPING, max_new, eos);
                            let case =
                                format!("k={k} lookup={lookup} eos={eos:?} max_new={max_new}");
                            assert_eq!(done.tokens, want, "{case}");
                            assert_eq!(done.stats.target_calls, target.inner.sent.len(), "{case}");
                            let rows = target.inner.sent.iter().skip(1);
                            assert!(rows.clone().all(|&(_, r)| r <= ROWWISE_MAX), "{case}");
                            let all: Vec<u32> = LOOPING.iter().chain(&want).copied().collect();
                            if max_new > 0 {
                                assert_eq!(done.target_valid, all.len() - 1, "{case}");
                            }
                            let draft = target.draft.lock().unwrap();
                            assert_draft_holds(&draft, &all, done.draft_valid);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn hidden_drafting_looks_up_the_conversation() {
        let mut target = hidden_target(GUESSES[1]);
        let done = hidden_turn(&mut target, &LOOPING, 0, 12, 3, LOOKUP_MAX, &[]);
        assert_eq!(done.tokens, sum_plain(&LOOPING, 12, &[]));
        // The lookup's 4 tokens go instead of the MTP's 3, after the 14 at 6.
        assert_eq!(target.inner.sent[1], (6, 5));
        assert!(done.stats.looked_up >= 4, "{:?}", done.stats);
        let all: Vec<u32> = LOOPING.iter().chain(&done.tokens).copied().collect();
        assert_draft_holds(&target.draft.lock().unwrap(), &all, done.draft_valid);
    }

    #[test]
    fn pipelined_stops_at_eos() {
        let full = plain(30, &[]);
        let eos = full[7];
        let expected = plain(30, &[eos]);
        for delay in [0, 3, 8] {
            assert_eq!(pipelined(target_rule, delay, 30, 4, &[eos]).0, expected);
            assert_eq!(pipelined(sloppy_rule, delay, 30, 4, &[eos]).0, expected);
        }
    }

    use crate::lookup::LOOKUP_MAX;
    use crate::stage::ROWWISE_MAX;

    /// s0 = 5, s(i+1) = target_rule(s(i)): 100 distinct tokens before it repeats
    /// (7 has order 100 mod 101, and 5 is not the fixed point, 50).
    fn orbit(n: usize) -> Vec<u32> {
        std::iter::successors(Some(5), |&t| Some(target_rule(t)))
            .take(n)
            .collect()
    }

    /// A prompt that holds its answer: s0..s59, then s0 s1 s2 again, so the
    /// target goes on with s3 s4 … as the prompt did.
    fn copying_prompt() -> Vec<u32> {
        let s = orbit(60);
        s.iter().chain(&s[..3]).copied().collect()
    }

    /// A prompt whose copy goes wrong: s0..s5, 100 100 100, s0 s1 s2. Looked
    /// up, s3 is followed by s4 s5 (right) and then 100 (wrong: s6 is 63).
    fn misleading_prompt() -> Vec<u32> {
        let s = orbit(6);
        s.iter()
            .chain(&[100, 100, 100])
            .chain(&s[..3])
            .copied()
            .collect()
    }

    fn plain_from(prompt: &[u32], max_new: usize, eos: &[u32]) -> Vec<u32> {
        block_on(generate(&mut ToyLm::new(target_rule), prompt, max_new, eos))
            .unwrap()
            .0
    }

    /// `continue_pipelined_stream` from scratch, with a draft that follows
    /// `draft`, a target that takes `delay` polls, and lookups of `lookup`:
    /// the tokens, the stats, and the rows of each call to the target.
    fn looking_up(
        prompt: &[u32],
        draft: fn(u32) -> u32,
        delay: usize,
        max_new: usize,
        max_ahead: usize,
        lookup: usize,
        eos: &[u32],
    ) -> (Vec<u32>, GenStats, Vec<usize>) {
        let mut target = SlowLm {
            inner: ToyLm::new(target_rule),
            delay,
        };
        let mut draft = ToyLm::new(draft);
        let done = block_on(continue_pipelined_stream(
            &mut target,
            &mut draft,
            prompt,
            Reuse::default(),
            max_new,
            Pace::Fixed(max_ahead),
            lookup,
            eos,
            |_| {},
        ))
        .unwrap();
        assert_eq!(target.inner.calls, done.stats.target_calls);
        (done.tokens, done.stats, target.inner.rows)
    }

    #[test]
    fn lookup_copies_what_the_prompt_already_holds() {
        let prompt = copying_prompt();
        let (out, stats, rows) = looking_up(&prompt, |_| 0, 0, 30, 0, LOOKUP_MAX, &[]);
        assert_eq!(out, orbit(33)[3..]);
        assert_eq!(out, plain_from(&prompt, 30, &[]));
        // The prompt, then runs of 4, 8 and 14 (the room left), all right.
        assert_eq!(rows, [63, 5, 9, 15]);
        assert_eq!(stats.target_calls, 4);
        assert_eq!((stats.looked_up, stats.looked_up_accepted), (26, 26));
        assert_eq!((stats.drafted, stats.accepted), (26, 26));
    }

    #[test]
    fn a_periodic_run_proposes_the_suffix_not_just_its_last_token() {
        let s = orbit(60);
        let mut prompt = s.clone();
        prompt.extend_from_slice(&s[..12]);
        prompt.extend_from_slice(&s[..12]);
        let (out, stats, rows) = looking_up(&prompt, |_| 0, 0, 30, 0, LOOKUP_MAX, &[]);
        assert_eq!(out, plain_from(&prompt, 30, &[]));
        // The match is a real earlier block, not the suffix overlapping itself:
        // the proposed run doubles from four to eight to fourteen instead of
        // starting over at one token every call.
        assert_eq!(rows, [prompt.len(), 5, 9, 15]);
        assert!(stats.looked_up >= 12);
    }

    #[test]
    fn a_wrong_run_costs_one_call_and_changes_nothing() {
        let prompt = misleading_prompt();
        let (out, stats, rows) = looking_up(&prompt, |_| 0, 0, 12, 0, LOOKUP_MAX, &[]);
        assert_eq!(out, plain_from(&prompt, 12, &[]));
        // s4 s5 right, 100 wrong; then nothing to look up: one token per call.
        assert_eq!(rows, [12, 5, 1, 1, 1, 1, 1, 1, 1, 1]);
        assert_eq!((stats.looked_up, stats.looked_up_accepted), (4, 2));
    }

    #[test]
    fn lookup_gives_what_plain_generation_gives() {
        for prompt in [copying_prompt(), misleading_prompt(), vec![1, 2, 3]] {
            for draft in [target_rule as fn(u32) -> u32, sloppy_rule, |_| 0] {
                for delay in [0, 3, 8] {
                    for max_ahead in 0..=4 {
                        for lookup in [0, 1, 4, LOOKUP_MAX] {
                            for max_new in 0..=20 {
                                let (out, _, rows) = looking_up(
                                    &prompt,
                                    draft,
                                    delay,
                                    max_new,
                                    max_ahead,
                                    lookup,
                                    &[],
                                );
                                let case = format!(
                                    "prompt {} delay={delay} max_ahead={max_ahead} lookup={lookup} max_new={max_new}",
                                    prompt.len()
                                );
                                assert_eq!(out, plain_from(&prompt, max_new, &[]), "{case}");
                                assert!(
                                    rows.iter().skip(1).all(|&r| r <= ROWWISE_MAX),
                                    "{case}: {rows:?}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn lookup_stops_at_eos() {
        let prompt = copying_prompt();
        let eos = plain_from(&prompt, 30, &[])[7];
        let expected = plain_from(&prompt, 30, &[eos]);
        assert_eq!(expected.last(), Some(&eos));
        for draft in [target_rule as fn(u32) -> u32, |_| 0] {
            for (delay, max_ahead) in [(0, 0), (8, 4)] {
                let (out, _, _) =
                    looking_up(&prompt, draft, delay, 30, max_ahead, LOOKUP_MAX, &[eos]);
                assert_eq!(out, expected, "delay={delay} max_ahead={max_ahead}");
            }
        }
    }

    #[test]
    fn generate_lookup_never_calls_a_draft() {
        let prompt = copying_prompt();
        let mut target = ToyLm::new(target_rule);
        let (out, stats) =
            block_on(generate_lookup(&mut target, &prompt, 30, LOOKUP_MAX, &[])).unwrap();
        assert_eq!(out, plain_from(&prompt, 30, &[]));
        assert_eq!(stats.target_calls, 4);
        // Without lookup it is plain generation.
        let (out, stats) = block_on(generate_lookup(&mut target, &prompt, 30, 0, &[])).unwrap();
        assert_eq!(out, plain_from(&prompt, 30, &[]));
        assert_eq!(stats.target_calls, 30);
    }

    /// A model that takes `polls` polls to answer and sleeps `each` before each
    /// poll and before it answers: time spent as a GPU or the network spends it.
    struct TimedLm {
        inner: ToyLm,
        polls: usize,
        each: Duration,
    }

    impl GreedyLm for TimedLm {
        async fn argmax(&mut self, tokens: &[u32], offset: usize) -> Result<Vec<u32>> {
            for _ in 0..self.polls {
                std::thread::sleep(self.each);
                tokio::task::yield_now().await;
            }
            std::thread::sleep(self.each);
            self.inner.argmax(tokens, offset).await
        }
    }

    /// [`continue_pipelined_stream`] from scratch on `[1, 2, 3]` at `pace`.
    fn paced<T: GreedyLm, D: GreedyLm>(
        target: &mut T,
        draft: &mut D,
        max_new: usize,
        pace: Pace,
    ) -> Continued {
        block_on(continue_pipelined_stream(
            target,
            draft,
            &[1, 2, 3],
            Reuse::default(),
            max_new,
            pace,
            0,
            &[],
            |_| {},
        ))
        .unwrap()
    }

    #[test]
    fn lookup_under_a_measured_pace_gives_the_pattern() {
        let pattern: Vec<u32> = (0..12).collect();
        let prompt = pattern.repeat(3);
        let rule = |t: u32| (t + 1) % 12;
        let mut target = SlowLm {
            inner: ToyLm::new(rule),
            delay: 4,
        };
        let mut draft = ToyLm::new(rule);
        let done = block_on(continue_pipelined_stream(
            &mut target,
            &mut draft,
            &prompt,
            Reuse::default(),
            48,
            Pace::Measured(8),
            LOOKUP_MAX,
            &[],
            |_| {},
        ))
        .unwrap();
        let plain = block_on(generate(&mut ToyLm::new(rule), &prompt, 48, &[]))
            .unwrap()
            .0;
        assert_eq!(done.tokens, plain);
        assert!(done.stats.looked_up > 0, "{:?}", done.stats);
    }

    #[test]
    fn a_measured_pace_gives_what_plain_generation_gives() {
        for draft in [target_rule as fn(u32) -> u32, sloppy_rule, |_| 0] {
            for delay in [0, 3, 8] {
                for k in [0, 1, 4] {
                    for max_new in [0, 1, 2, 17, 40, 300] {
                        let mut target = SlowLm {
                            inner: ToyLm::new(target_rule),
                            delay,
                        };
                        let done = paced(
                            &mut target,
                            &mut ToyLm::new(draft),
                            max_new,
                            Pace::Measured(k),
                        );
                        let case = format!("delay={delay} k={k} max_new={max_new}");
                        assert_eq!(done.tokens, plain(max_new, &[]), "{case}");
                        assert_eq!(done.stats.target_calls, target.inner.calls, "{case}");
                    }
                }
            }
        }
    }

    #[test]
    fn a_measured_pace_leaves_off_a_draft_slower_than_the_target() {
        // The target answers at once; each draft token takes 200 ms. Drafting
        // only looks worth it when a target call takes longer than that, which
        // even a loaded machine's scheduling noise should not cause. A short
        // answer keeps the probes to a handful of drafted tokens.
        let mut target = TimedLm {
            inner: ToyLm::new(target_rule),
            polls: 8,
            each: Duration::ZERO,
        };
        let mut draft = TimedLm {
            inner: ToyLm::new(target_rule),
            polls: 0,
            each: Duration::from_millis(200),
        };
        let done = paced(&mut target, &mut draft, 250, Pace::Measured(4));
        assert_eq!(done.tokens, plain(250, &[]));
        // Drafting all along would propose ~4 tokens a call, ~200 in all.
        assert!(done.stats.drafted < 60, "{:?}", done.stats);
    }

    #[test]
    fn a_measured_pace_keeps_a_draft_that_saves_calls() {
        // Each call takes ~2.25 ms whatever it carries; the draft is free and right.
        let mut target = TimedLm {
            inner: ToyLm::new(target_rule),
            polls: 8,
            each: Duration::from_micros(250),
        };
        let done = paced(
            &mut target,
            &mut ToyLm::new(target_rule),
            700,
            Pace::Measured(8),
        );
        assert_eq!(done.tokens, plain(700, &[]));
        // Plain generation would take 700 calls.
        assert!(done.stats.target_calls < 700 / 2, "{:?}", done.stats);
    }

    #[test]
    fn a_measured_hidden_pace_gives_what_plain_generation_gives() {
        let prompt = [1, 2, 3];
        for guess in GUESSES {
            for k in [0, 2, 3] {
                for max_new in [0, 1, 12, 150] {
                    let mut target = hidden_target(guess);
                    let done =
                        hidden_turn_at(&mut target, &prompt, 0, max_new, Pace::Measured(k), 0, &[]);
                    let want = sum_plain(&prompt, max_new, &[]);
                    let case = format!("k={k} max_new={max_new}");
                    assert_eq!(done.tokens, want, "{case}");
                    assert_eq!(done.stats.target_calls, target.inner.sent.len(), "{case}");
                    let all: Vec<u32> = prompt.iter().chain(&want).copied().collect();
                    let draft = target.draft.lock().unwrap();
                    assert_draft_holds(&draft, &all, done.draft_valid);
                }
            }
        }
    }
}
