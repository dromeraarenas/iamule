//! How many draft tokens a turn proposes per call to the target: a fixed number,
//! or, measured during the turn, whichever of a few confirms tokens fastest. A
//! draft that costs about as much as the call it waits on (a small model on a GPU
//! the layers use too, or a slow CPU) makes drafting slower than one token per
//! call, and that depends on the machines and the chain: so it is measured.

use std::time::Duration;

/// Tokens an option generates before it is judged in a long answer.
const PROBE_TOKENS: usize = 32;
/// Tokens an option generates before it is judged in a short answer: three
/// probes must fit in the answer without most of it running at draft speed.
const SHORT_PROBE_TOKENS: usize = 8;
/// Tokens generated with the fastest option before another is measured again.
const REPROBE_TOKENS: usize = 512;

/// How many draft tokens a turn proposes per call to the target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pace {
    /// Always this many; 0 never calls the draft.
    Fixed(usize),
    /// This many, half as many or none, whichever confirms tokens fastest as
    /// measured during the turn, starting with this many.
    Measured(usize),
    /// Like [`Pace::Measured`], but tries none first: a draft on a GPU the
    /// layers share is likely to be slower than one token per call there.
    MeasuredPlainFirst(usize),
}

/// One option of a [`Pacer`].
#[derive(Debug)]
struct Choice {
    /// Draft tokens per call.
    ahead: usize,
    /// Seconds per confirmed token, when last measured.
    cost: Option<f64>,
    /// When it was last measured, counted in measures.
    measured: usize,
}

/// Chooses, call by call, the draft tokens of a turn that goes at a [`Pace`].
#[derive(Debug)]
pub(crate) struct Pacer {
    /// The options; the first is tried first.
    options: Vec<Choice>,
    measures: usize,
    /// The option in use, and whether it is being probed (else it is the fastest).
    using: usize,
    probing: bool,
    /// The next call is not measured: the draft first catches up on what it missed.
    skip: bool,
    /// Tokens confirmed and time taken with the option in use since it was chosen.
    tokens: usize,
    time: Duration,
    /// Tokens an option generates before it is judged in this answer.
    probe: usize,
}

impl Pacer {
    pub(crate) fn new(pace: Pace, max_new: usize) -> Self {
        let mut options = match pace {
            Pace::Fixed(k) => vec![k],
            Pace::Measured(k) => Self::options(k, false),
            Pace::MeasuredPlainFirst(k) => Self::options(k, true),
        };
        options.dedup();
        let options = options.into_iter().map(|ahead| Choice {
            ahead,
            cost: None,
            measured: 0,
        });
        Self {
            options: options.collect(),
            measures: 0,
            using: 0,
            probing: true,
            skip: true,
            tokens: 0,
            time: Duration::ZERO,
            probe: if max_new <= 256 {
                SHORT_PROBE_TOKENS
            } else {
                PROBE_TOKENS
            },
        }
    }

    /// `k`, half of it (unless `k` is too small for that to matter) and none,
    /// with none first when the draft shares the layers' GPU.
    fn options(k: usize, plain_first: bool) -> Vec<usize> {
        let mut drafting = vec![k];
        if k > 2 {
            drafting.push(k / 2);
        }
        if plain_first {
            // Try less drafting before more: the draft may well lose to none.
            drafting.reverse();
            let mut options = vec![0];
            options.extend(drafting);
            options
        } else {
            drafting.push(0);
            drafting
        }
    }

    /// Draft tokens to propose in the next call.
    pub(crate) fn ahead(&self) -> usize {
        self.options[self.using].ahead
    }

    /// A call confirmed `tokens` in `took`. A run served by the conversation's
    /// lookup is not a measurement of the draft: it ran no draft and its cost
    /// says nothing about how much the draft helps.
    pub(crate) fn record(&mut self, tokens: usize, took: Duration, from_lookup: bool) {
        if from_lookup || self.options.len() == 1 || std::mem::take(&mut self.skip) {
            return;
        }
        self.tokens += tokens;
        self.time += took;
        let stint = if self.probing {
            self.probe
        } else {
            REPROBE_TOKENS
        };
        if self.tokens < stint {
            return;
        }
        self.measures += 1;
        let using = &mut self.options[self.using];
        using.cost = Some(self.time.as_secs_f64() / self.tokens as f64);
        using.measured = self.measures;
        let (next, probing) = match self.options.iter().position(|o| o.cost.is_none()) {
            Some(unmeasured) => (unmeasured, true),
            None if !self.probing => (self.stalest(), true),
            None => (self.fastest(), false),
        };
        self.choose(next, probing);
    }

    /// The option of the lowest cost measured; the first of those that tie.
    fn fastest(&self) -> usize {
        let cost = |o: &Choice| o.cost.unwrap_or(f64::INFINITY);
        (self.options.iter().enumerate())
            .min_by(|(_, a), (_, b)| cost(a).total_cmp(&cost(b)))
            .map_or(self.using, |(i, _)| i)
    }

    /// The option other than the one in use measured longest ago.
    fn stalest(&self) -> usize {
        (self.options.iter().enumerate())
            .filter(|&(i, _)| i != self.using)
            .min_by_key(|(_, o)| o.measured)
            .map_or(self.using, |(i, _)| i)
    }

    /// Goes on with option `next`, probing it or as the fastest; its first call
    /// is not measured if it is another than the one in use.
    fn choose(&mut self, next: usize, probing: bool) {
        self.skip = next != self.using;
        self.using = next;
        self.probing = probing;
        self.tokens = 0;
        self.time = Duration::ZERO;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ms(ms: f64) -> Duration {
        Duration::from_secs_f64(ms / 1e3)
    }

    /// Runs `pacer` for at least `tokens` tokens, each call confirming `ahead + 1`
    /// and taking `cost(ahead, first)` per token, `first` for the first call of
    /// the turn and the first after `ahead` changed. Answers the draft tokens per
    /// call each token was generated with.
    fn run(pacer: &mut Pacer, tokens: usize, cost: impl Fn(usize, bool) -> Duration) -> Vec<usize> {
        let mut used = Vec::new();
        let mut last = None;
        while used.len() < tokens {
            let ahead = pacer.ahead();
            let confirmed = ahead + 1;
            let first = last != Some(ahead);
            last = Some(ahead);
            pacer.record(confirmed, cost(ahead, first) * confirmed as u32, false);
            used.extend(std::iter::repeat_n(ahead, confirmed));
        }
        used
    }

    /// The share of `used` generated with `ahead` draft tokens per call.
    fn share(used: &[usize], ahead: usize) -> f64 {
        used.iter().filter(|&&a| a == ahead).count() as f64 / used.len() as f64
    }

    /// Per token: the draft slows the answer (one token per call is fastest).
    fn slow_draft(ahead: usize, _first: bool) -> Duration {
        if ahead == 0 { ms(1.0) } else { ms(2.0) }
    }

    /// Per token: the draft speeds the answer, the more it proposes the more.
    fn fast_draft(ahead: usize, _first: bool) -> Duration {
        match ahead {
            0 => ms(2.0),
            1..=4 => ms(0.8),
            _ => ms(0.5),
        }
    }

    #[test]
    fn a_fixed_pace_never_changes() {
        for k in [0, 4] {
            let used = run(&mut Pacer::new(Pace::Fixed(k), 10_000), 2000, slow_draft);
            assert!(used.iter().all(|&a| a == k), "k={k}");
        }
        let used = run(&mut Pacer::new(Pace::Measured(0), 10_000), 2000, slow_draft);
        assert!(used.iter().all(|&a| a == 0));
    }

    #[test]
    fn a_measured_pace_tries_the_most_then_half_then_none() {
        for (k, want) in [(8, vec![8, 4, 0]), (2, vec![2, 0]), (1, vec![1, 0])] {
            let used = run(&mut Pacer::new(Pace::Measured(k), 10_000), 300, slow_draft);
            let mut tried: Vec<usize> = Vec::new();
            for a in used {
                if !tried.contains(&a) {
                    tried.push(a);
                }
            }
            assert_eq!(tried, want, "k={k}");
        }
    }

    #[test]
    fn a_draft_on_the_layers_gpu_tries_none_first() {
        for (k, want) in [(8, vec![0, 4, 8]), (2, vec![0, 2]), (1, vec![0, 1])] {
            let pace = Pace::MeasuredPlainFirst(k);
            let used = run(&mut Pacer::new(pace, 10_000), 300, slow_draft);
            let mut tried: Vec<usize> = Vec::new();
            for a in used {
                if !tried.contains(&a) {
                    tried.push(a);
                }
            }
            assert_eq!(tried, want, "k={k}");
        }
    }

    #[test]
    fn a_short_answer_probes_for_fewer_tokens() {
        let short = run(&mut Pacer::new(Pace::Measured(8), 200), 100, slow_draft);
        let long = run(&mut Pacer::new(Pace::Measured(8), 400), 100, slow_draft);
        let first_none = |used: &[usize]| used.iter().position(|&a| a == 0).unwrap();
        assert!(first_none(&short) < 60, "{}", first_none(&short));
        assert!(first_none(&long) > 60, "{}", first_none(&long));
    }

    #[test]
    fn a_draft_that_slows_the_answer_is_left_off() {
        let used = run(&mut Pacer::new(Pace::Measured(8), 10_000), 2000, slow_draft);
        assert!(share(&used, 0) >= 0.8, "{}", share(&used, 0));
    }

    #[test]
    fn a_draft_that_speeds_the_answer_is_kept() {
        let used = run(&mut Pacer::new(Pace::Measured(8), 10_000), 2000, fast_draft);
        assert!(share(&used, 8) >= 0.8, "{}", share(&used, 8));
    }

    #[test]
    fn the_options_left_off_are_measured_again() {
        let mut pacer = Pacer::new(Pace::Measured(8), 10_000);
        let early = run(&mut pacer, 1000, slow_draft);
        assert!(share(&early, 0) >= 0.7, "{}", share(&early, 0));
        // The draft turns fast: within a few re-measures the pacer follows.
        let late = run(&mut pacer, 3000, fast_draft);
        let last = &late[late.len() - 1000..];
        assert!(share(last, 8) >= 0.7, "{}", share(last, 8));
    }

    #[test]
    fn the_first_call_after_a_change_is_not_measured() {
        // Catching up costs a second a token, once per change: ignored, the
        // draft still wins.
        let catching_up = |ahead, first| {
            if first {
                ms(1000.0)
            } else {
                fast_draft(ahead, first)
            }
        };
        let used = run(
            &mut Pacer::new(Pace::Measured(8), 10_000),
            2000,
            catching_up,
        );
        assert!(share(&used, 8) >= 0.8, "{}", share(&used, 8));
    }

    #[test]
    fn lookup_runs_are_not_measured_as_plain_calls() {
        let mut pacer = Pacer::new(Pace::Measured(8), 10_000);
        let mut used = Vec::new();
        for _ in 0..40 {
            let ahead = pacer.ahead();
            used.push(ahead);
            // A lookup proposes 16 tokens without calling the draft. Under
            // `ahead = 0` the call is much cheaper only because no draft ran.
            let took = if ahead == 0 { ms(16.0) } else { ms(128.0) };
            pacer.record(16, took, true);
        }
        assert!(used.iter().all(|&a| a == 8), "{used:?}");
    }
}
