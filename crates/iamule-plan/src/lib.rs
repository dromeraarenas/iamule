//! The IAMule planner: given what every peer can do, find the fastest way to
//! generate a token.
//!
//! A plan is a chain of distinct peers, each running a contiguous range of the
//! model's layers. Its speed follows from a cost model:
//!
//! ```text
//! time per round   = draft time + compute of every peer + latency of every hop
//! tokens per round = 1 (plain decoding), or the expected accepted run + 1
//! ```
//!
//! Layers are treated as identical in size and cost, which makes the search
//! tractable: for a given set of peers the best split of layers does not depend
//! on their order (fill the fastest first), and the best order does not depend
//! on the split (shortest tour through them). The planner therefore tries every
//! subset of candidate peers, exactly, for up to [`MAX_CANDIDATES`] of them.
//!
//! The client is a peer like any other, so "run it all locally" is one of the
//! plans considered: the result is never slower than the client alone.

use std::ops::Range;

/// Subsets are enumerated exhaustively, so the candidate set is capped. Larger
/// networks are first reduced to the most promising peers (a heuristic).
pub const MAX_CANDIDATES: usize = 16;

#[derive(Debug, Clone)]
pub struct Model {
    pub layers: usize,
    /// Memory one layer needs on the peer that runs it.
    pub layer_bytes: u64,
}

#[derive(Debug, Clone)]
pub struct Peer {
    pub name: String,
    /// Memory available for layers.
    pub memory_bytes: u64,
    /// Seconds to run one layer for one token.
    pub secs_per_layer: f64,
    /// Cost of each extra token verified in the same call, relative to the
    /// first: about 0 on a GPU (the batch is nearly free), about 1 on a CPU.
    pub batch_cost: f64,
}

#[derive(Debug, Clone)]
pub struct Network {
    pub peers: Vec<Peer>,
    /// Round-trip time in seconds between every pair of peers (symmetric,
    /// zero on the diagonal). A one-way hop costs half of it.
    pub rtt: Vec<Vec<f64>>,
    /// Index of the peer that wants the tokens.
    pub client: usize,
}

/// Speculative decoding: the client drafts `k` tokens with a small local model
/// and the chain verifies them in one call.
#[derive(Debug, Clone)]
pub struct Speculation {
    /// The planner picks the best `k` in `0..=max_k` (0 is plain decoding).
    pub max_k: usize,
    /// Probability that the target accepts each drafted token.
    pub acceptance: f64,
    pub draft_secs_per_token: f64,
}

#[derive(Debug, Clone, Default)]
pub struct Options {
    pub speculation: Option<Speculation>,
    /// Also consider chains that generate without the client in the loop: the
    /// peers hold the embedding and the LM head and pass each token on among
    /// themselves. Faster, but the peers see the prompt and the output.
    pub allow_autonomous: bool,
}

/// Who feeds each new token back into the chain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Driver {
    /// The client: it keeps the embedding and the LM head, so every round goes
    /// client → chain → client.
    Client,
    /// The peers: the last one hands the token to the first.
    Peers,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Segment {
    /// Index into [`Network::peers`].
    pub peer: usize,
    pub layers: Range<usize>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    /// In chain order; together they cover every layer exactly once.
    pub segments: Vec<Segment>,
    pub driver: Driver,
    /// Draft tokens per round; 0 means plain decoding.
    pub k: usize,
    pub tokens_per_sec: f64,
    /// Per round:
    pub tokens_per_round: f64,
    pub draft_secs: f64,
    pub compute_secs: f64,
    pub network_secs: f64,
    /// False when the chain needs more than [`MAX_CANDIDATES`] peers and was
    /// built by the greedy fallback: a valid plan, not necessarily the best.
    pub exact: bool,
}

impl Plan {
    pub fn secs_per_round(&self) -> f64 {
        self.draft_secs + self.compute_secs + self.network_secs
    }
}

/// The fastest plan, or `None` if the peers together lack the memory for the
/// whole model. Exact for chains of up to [`MAX_CANDIDATES`] peers; longer
/// chains come from a greedy fallback (see [`Plan::exact`]).
pub fn plan(model: &Model, net: &Network, opts: &Options) -> Option<Plan> {
    exact_plan(model, net, opts).or_else(|| long_chain_plan(model, net, opts))
}

/// Fallback for models that need more peers than the exact search handles:
/// take the cheapest peers until the layers are covered, then chain them by
/// always hopping to the nearest one left.
fn long_chain_plan(model: &Model, net: &Network, opts: &Options) -> Option<Plan> {
    let lat = |a: usize, b: usize| net.rtt[a][b] / 2.0;
    let (max_k, acceptance, draft) = match &opts.speculation {
        Some(s) => (
            s.max_k,
            s.acceptance.clamp(0.0, 1.0),
            s.draft_secs_per_token,
        ),
        None => (0, 0.0, 0.0),
    };
    let mut best: Option<Plan> = None;
    for k in 0..=max_k {
        let cost = |i: usize| {
            let p = &net.peers[i];
            p.secs_per_layer * (1.0 + k as f64 * p.batch_cost)
        };
        let mut order: Vec<usize> = (0..net.peers.len()).collect();
        order.sort_by(|&a, &b| cost(a).total_cmp(&cost(b)));
        let mut remaining = model.layers;
        let mut compute = 0.0;
        let mut members = Vec::new();
        for i in order {
            let c = layer_capacity(model, &net.peers[i]).min(remaining);
            if c > 0 {
                members.push((i, c));
                remaining -= c;
                compute += c as f64 * cost(i);
            }
        }
        if remaining > 0 {
            return None;
        }

        let drivers = [Driver::Client, Driver::Peers];
        let allowed = if k == 0 && opts.allow_autonomous {
            2
        } else {
            1
        };
        for &driver in &drivers[..allowed] {
            let mut left = members.clone();
            let mut chain = Vec::with_capacity(left.len());
            let mut network = 0.0;
            let mut at = match driver {
                Driver::Client => net.client,
                Driver::Peers => {
                    chain.push(left.remove(0));
                    chain[0].0
                }
            };
            while !left.is_empty() {
                let nearest = (0..left.len())
                    .min_by(|&a, &b| lat(at, left[a].0).total_cmp(&lat(at, left[b].0)))
                    .expect("left is not empty");
                let next = left.remove(nearest);
                network += lat(at, next.0);
                at = next.0;
                chain.push(next);
            }
            network += match driver {
                Driver::Client => lat(at, net.client),
                Driver::Peers => lat(at, chain[0].0),
            };

            let draft_secs = k as f64 * draft;
            let tokens = expected_tokens(acceptance, k);
            let rate = tokens / (draft_secs + compute + network);
            if best.as_ref().is_none_or(|b| rate > b.tokens_per_sec) {
                let mut next_layer = 0;
                let segments = chain
                    .iter()
                    .map(|&(peer, count)| {
                        let layers = next_layer..next_layer + count;
                        next_layer = layers.end;
                        Segment { peer, layers }
                    })
                    .collect();
                best = Some(Plan {
                    segments,
                    driver,
                    k,
                    tokens_per_sec: rate,
                    tokens_per_round: tokens,
                    draft_secs,
                    compute_secs: compute,
                    network_secs: network,
                    exact: false,
                });
            }
        }
    }
    best
}

fn exact_plan(model: &Model, net: &Network, opts: &Options) -> Option<Plan> {
    let capacity = |i: usize| layer_capacity(model, &net.peers[i]);
    let lat = |a: usize, b: usize| net.rtt[a][b] / 2.0;

    let mut cand: Vec<usize> = (0..net.peers.len()).filter(|&i| capacity(i) > 0).collect();
    if cand.len() > MAX_CANDIDATES {
        // Keep the peers that are cheapest per layer when used at full capacity
        // straight from the client.
        let score =
            |i: usize| net.peers[i].secs_per_layer + net.rtt[net.client][i] / capacity(i) as f64;
        cand.sort_by(|&a, &b| score(a).total_cmp(&score(b)));
        cand.truncate(MAX_CANDIDATES);
        cand.sort_unstable();
    }
    let n = cand.len();
    if n == 0 {
        return None;
    }

    let client_tours = Tours::new(
        n,
        |i| lat(net.client, cand[i]),
        |a, b| lat(cand[a], cand[b]),
        |last, _| lat(cand[last], net.client),
        false,
    );
    let peer_tours = opts.allow_autonomous.then(|| {
        Tours::new(
            n,
            |_| 0.0,
            |a, b| lat(cand[a], cand[b]),
            |last, start| lat(cand[last], cand[start]),
            true,
        )
    });

    let (max_k, acceptance, draft) = match &opts.speculation {
        Some(s) => (
            s.max_k,
            s.acceptance.clamp(0.0, 1.0),
            s.draft_secs_per_token,
        ),
        None => (0, 0.0, 0.0),
    };
    // Cost of one layer on candidate `i` when a call carries k + 1 tokens.
    let layer_cost = |i: usize, k: usize| {
        let p = &net.peers[cand[i]];
        p.secs_per_layer * (1.0 + k as f64 * p.batch_cost)
    };
    // Candidates from cheapest to dearest layer, for every k.
    let by_cost: Vec<Vec<usize>> = (0..=max_k)
        .map(|k| {
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|&a, &b| layer_cost(a, k).total_cmp(&layer_cost(b, k)));
            order
        })
        .collect();

    let mut best: Option<(Choice, f64)> = None;
    let mut counts = vec![0usize; n];
    for mask in 1usize..1 << n {
        for (k, order) in by_cost.iter().enumerate() {
            // Fill the cheapest members first; a member left without layers
            // makes this subset pointless (the smaller subset covers it).
            let mut remaining = model.layers;
            let mut compute = 0.0;
            let mut all_used = true;
            for &i in order.iter().filter(|&&i| mask & (1 << i) != 0) {
                let c = capacity(cand[i]).min(remaining);
                all_used &= c > 0;
                counts[i] = c;
                remaining -= c;
                compute += c as f64 * layer_cost(i, k);
            }
            if remaining > 0 {
                break; // not enough memory in this subset, whatever k
            }
            if !all_used {
                continue;
            }

            let draft_secs = k as f64 * draft;
            let tokens = expected_tokens(acceptance, k);
            let mut consider = |driver, network: f64| {
                let rate = tokens / (draft_secs + compute + network);
                let members = mask.count_ones();
                let better = match &best {
                    None => true,
                    Some((b, r)) => rate > *r || (rate == *r && members < b.mask.count_ones()),
                };
                if better {
                    let choice = Choice {
                        mask,
                        k,
                        driver,
                        counts: counts.clone(),
                        tokens,
                        draft_secs,
                        compute,
                        network,
                    };
                    best = Some((choice, rate));
                }
            };
            consider(Driver::Client, client_tours.cost[mask]);
            // Without the client in the loop nobody drafts: plain decoding only.
            if k == 0
                && let Some(tours) = &peer_tours
            {
                consider(Driver::Peers, tours.cost[mask]);
            }
        }
    }

    let (choice, rate) = best?;
    let tours = match choice.driver {
        Driver::Client => &client_tours,
        Driver::Peers => peer_tours.as_ref().expect("only chosen when computed"),
    };
    let mut next_layer = 0;
    let segments = tours
        .order(choice.mask)
        .into_iter()
        .map(|i| {
            let layers = next_layer..next_layer + choice.counts[i];
            next_layer = layers.end;
            Segment {
                peer: cand[i],
                layers,
            }
        })
        .collect();
    Some(Plan {
        segments,
        driver: choice.driver,
        k: choice.k,
        tokens_per_sec: rate,
        tokens_per_round: choice.tokens,
        draft_secs: choice.draft_secs,
        compute_secs: choice.compute,
        network_secs: choice.network,
        exact: true,
    })
}

/// How many of the model's layers fit on the peer.
pub fn layer_capacity(model: &Model, peer: &Peer) -> usize {
    let fit = peer.memory_bytes / model.layer_bytes.max(1);
    usize::try_from(fit).unwrap_or(usize::MAX).min(model.layers)
}

/// Tokens gained per round when drafting `k` tokens, each accepted with
/// probability `a`: the accepted run plus the target's own next token.
pub fn expected_tokens(a: f64, k: usize) -> f64 {
    (0..=k).map(|i| a.powi(i as i32)).sum()
}

struct Choice {
    mask: usize,
    k: usize,
    driver: Driver,
    counts: Vec<usize>,
    tokens: f64,
    draft_secs: f64,
    compute: f64,
    network: f64,
}

/// Cheapest way to visit every subset of `n` nodes (Held–Karp).
struct Tours {
    n: usize,
    /// Cheapest tour through exactly the nodes in the mask.
    cost: Vec<f64>,
    /// Node the cheapest tour ends at.
    last: Vec<u8>,
    /// `parent[mask * n + last]`: node visited before `last` on the cheapest
    /// path through `mask` ending at `last`.
    parent: Vec<u8>,
}

impl Tours {
    /// `enter(i)`: cost of starting at `i`. `step(a, b)`: cost of going from
    /// `a` to `b`. `close(last, start)`: cost of finishing at `last`.
    /// With `cycle`, a tour starts at its lowest-numbered node (any rotation of
    /// a cycle costs the same), which `close` receives as `start`.
    fn new(
        n: usize,
        enter: impl Fn(usize) -> f64,
        step: impl Fn(usize, usize) -> f64,
        close: impl Fn(usize, usize) -> f64,
        cycle: bool,
    ) -> Self {
        let size = 1usize << n;
        let mut dp = vec![f64::INFINITY; size * n];
        let mut parent = vec![u8::MAX; size * n];
        for i in 0..n {
            dp[(1 << i) * n + i] = enter(i);
        }
        let mut cost = vec![f64::INFINITY; size];
        let mut last = vec![u8::MAX; size];
        for mask in 1..size {
            let start = mask.trailing_zeros() as usize;
            for end in (0..n).filter(|&e| mask & (1 << e) != 0) {
                let here = dp[mask * n + end];
                if !here.is_finite() {
                    continue;
                }
                let total = here + close(end, start);
                if total < cost[mask] {
                    cost[mask] = total;
                    last[mask] = end as u8;
                }
                let first_next = if cycle { start + 1 } else { 0 };
                for next in (first_next..n).filter(|&j| mask & (1 << j) == 0) {
                    let slot = (mask | 1 << next) * n + next;
                    let candidate = here + step(end, next);
                    if candidate < dp[slot] {
                        dp[slot] = candidate;
                        parent[slot] = end as u8;
                    }
                }
            }
        }
        Self {
            n,
            cost,
            last,
            parent,
        }
    }

    /// The nodes of `mask` in the order the cheapest tour visits them.
    fn order(&self, mut mask: usize) -> Vec<usize> {
        let mut order = Vec::with_capacity(mask.count_ones() as usize);
        let mut node = self.last[mask] as usize;
        loop {
            order.push(node);
            let before = self.parent[mask * self.n + node];
            mask &= !(1 << node);
            if mask == 0 {
                break;
            }
            node = before as usize;
        }
        order.reverse();
        order
    }
}
