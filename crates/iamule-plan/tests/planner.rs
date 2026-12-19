use iamule_plan::{
    Driver, Model, Network, Options, Peer, Plan, Speculation, expected_tokens, layer_capacity, plan,
};

const GB: u64 = 1 << 30;

fn peer(name: &str, memory_gb: u64, ms_per_layer: f64, batch_cost: f64) -> Peer {
    Peer {
        name: name.into(),
        memory_bytes: memory_gb * GB,
        secs_per_layer: ms_per_layer / 1e3,
        batch_cost,
    }
}

/// Every pair of distinct peers `rtt_ms` apart; peer 0 is the client.
fn uniform(peers: Vec<Peer>, rtt_ms: f64) -> Network {
    let n = peers.len();
    let rtt = (0..n)
        .map(|a| {
            (0..n)
                .map(|b| if a == b { 0.0 } else { rtt_ms / 1e3 })
                .collect()
        })
        .collect();
    Network {
        peers,
        rtt,
        client: 0,
    }
}

/// A 70B-class model: 80 layers of 0.5 GB.
fn model_70b() -> Model {
    Model {
        layers: 80,
        layer_bytes: GB / 2,
    }
}

fn laptop() -> Peer {
    peer("laptop", 16, 18.0, 1.0)
}

fn names(plan: &Plan, net: &Network) -> Vec<String> {
    plan.segments
        .iter()
        .map(|s| {
            format!(
                "{}:{}..{}",
                net.peers[s.peer].name, s.layers.start, s.layers.end
            )
        })
        .collect()
}

fn assert_close(a: f64, b: f64) {
    assert!((a - b).abs() <= 1e-9 * a.abs().max(b.abs()), "{a} vs {b}");
}

#[test]
fn no_plan_when_the_model_fits_nowhere() {
    let net = uniform(vec![laptop(), peer("small-gpu", 12, 0.6, 0.05)], 30.0);
    assert_eq!(plan(&model_70b(), &net, &Options::default()), None);
}

#[test]
fn a_gpu_that_holds_the_whole_model_serves_it_alone() {
    let net = uniform(vec![laptop(), peer("gpu48", 48, 0.6, 0.05)], 30.0);
    let p = plan(&model_70b(), &net, &Options::default()).unwrap();
    assert_eq!(names(&p, &net), ["gpu48:0..80"]);
    assert_eq!((p.driver, p.k), (Driver::Client, 0));
    // 80 layers × 0.6 ms + one round trip of 30 ms.
    assert_close(p.compute_secs, 0.048);
    assert_close(p.network_secs, 0.030);
    assert_close(p.tokens_per_sec, 1.0 / 0.078);
}

#[test]
fn autonomous_generation_drops_the_per_token_round_trip() {
    let net = uniform(vec![laptop(), peer("gpu48", 48, 0.6, 0.05)], 30.0);
    let opts = Options {
        allow_autonomous: true,
        ..Options::default()
    };
    let p = plan(&model_70b(), &net, &opts).unwrap();
    assert_eq!(p.driver, Driver::Peers);
    assert_close(p.network_secs, 0.0);
    assert_close(p.tokens_per_sec, 1.0 / 0.048);
}

#[test]
fn splits_across_the_closest_peers_and_fills_the_fastest_first() {
    // Client, a fast GPU, and two slower ones: one near the fast GPU, one far.
    let peers = vec![
        laptop(),
        peer("fast", 24, 0.5, 0.05),
        peer("near", 24, 1.0, 0.05),
        peer("far", 24, 1.0, 0.05),
    ];
    let ms = |x: f64| x / 1e3;
    let rtt = vec![
        vec![0.0, ms(20.0), ms(20.0), ms(20.0)],
        vec![ms(20.0), 0.0, ms(5.0), ms(80.0)],
        vec![ms(20.0), ms(5.0), 0.0, ms(80.0)],
        vec![ms(20.0), ms(80.0), ms(80.0), 0.0],
    ];
    let net = Network {
        peers,
        rtt,
        client: 0,
    };
    let p = plan(&model_70b(), &net, &Options::default()).unwrap();
    // 24 GB hold 48 layers: the fast GPU takes all it can, "near" the rest.
    // The chain may run in either direction, so compare layer counts per peer.
    let mut got: Vec<(&str, usize)> = p
        .segments
        .iter()
        .map(|s| (net.peers[s.peer].name.as_str(), s.layers.len()))
        .collect();
    got.sort();
    assert_eq!(got, [("fast", 48), ("near", 32)]);
    // client → a → b → client: 10 + 2.5 + 10 ms.
    assert_close(p.network_secs, 0.0225);
}

#[test]
fn local_execution_wins_when_the_network_is_slow() {
    let small = Model {
        layers: 20,
        layer_bytes: GB / 2,
    };
    let net = uniform(vec![laptop(), peer("gpu", 24, 0.6, 0.05)], 2_000.0);
    let p = plan(&small, &net, &Options::default()).unwrap();
    assert_eq!(names(&p, &net), ["laptop:0..20"]);
    assert_close(p.network_secs, 0.0);
}

#[test]
fn speculation_is_used_when_latency_dominates_and_skipped_when_it_does_not() {
    let spec = |draft_ms: f64| Options {
        speculation: Some(Speculation {
            max_k: 8,
            acceptance: 0.7,
            draft_secs_per_token: draft_ms / 1e3,
        }),
        ..Options::default()
    };
    // Far GPU: a round trip costs far more than drafting.
    let far = uniform(vec![laptop(), peer("gpu48", 48, 0.6, 0.05)], 200.0);
    let p = plan(&model_70b(), &far, &spec(20.0)).unwrap();
    assert!(p.k >= 2, "k = {}", p.k);
    let plain = plan(&model_70b(), &far, &Options::default()).unwrap();
    assert!(p.tokens_per_sec > 1.5 * plain.tokens_per_sec);
    assert_close(p.tokens_per_round, expected_tokens(0.7, p.k));

    // Local CPU with a slow draft: every drafted token costs more than it saves.
    let local = uniform(vec![peer("cpu", 64, 5.0, 1.0)], 0.0);
    let p = plan(&model_70b(), &local, &spec(400.0)).unwrap();
    assert_eq!(p.k, 0);
}

#[test]
fn large_networks_are_reduced_to_the_most_useful_peers() {
    let mut peers = vec![laptop()];
    peers.extend((0..30).map(|i| peer(&format!("laptop{i}"), 16, 18.0, 1.0)));
    peers.push(peer("gpu-a", 24, 0.6, 0.05));
    peers.push(peer("gpu-b", 24, 0.6, 0.05));
    let net = uniform(peers, 30.0);
    let p = plan(&model_70b(), &net, &Options::default()).unwrap();
    let mut used: Vec<&str> = p
        .segments
        .iter()
        .map(|s| net.peers[s.peer].name.as_str())
        .collect();
    used.sort();
    assert_eq!(used, ["gpu-a", "gpu-b"]);
}

// --- exactness: compare with brute force on small random networks ---

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Peers at random points of a plane, so latencies obey the triangle inequality.
fn random_network(rng: &mut Lcg, n: usize) -> Network {
    let points: Vec<(f64, f64)> = (0..n).map(|_| (rng.next(), rng.next())).collect();
    let peers = (0..n)
        .map(|i| Peer {
            name: format!("p{i}"),
            memory_bytes: (1 + (rng.next() * 6.0) as u64) * GB,
            secs_per_layer: 0.001 + rng.next() * 0.02,
            batch_cost: rng.next(),
        })
        .collect();
    let rtt = (0..n)
        .map(|a| {
            (0..n)
                .map(|b| 0.1 * ((points[a].0 - points[b].0).hypot(points[a].1 - points[b].1)))
                .collect()
        })
        .collect();
    Network {
        peers,
        rtt,
        client: 0,
    }
}

/// Best rate over every chain of distinct peers and every split of the layers.
fn brute_force(model: &Model, net: &Network, opts: &Options) -> Option<f64> {
    fn extend(
        model: &Model,
        net: &Network,
        opts: &Options,
        chain: &mut Vec<(usize, usize)>,
        remaining: usize,
        best: &mut Option<f64>,
    ) {
        if remaining == 0 {
            let lat = |a: usize, b: usize| net.rtt[a][b] / 2.0;
            let hops: f64 = chain.windows(2).map(|w| lat(w[0].0, w[1].0)).sum();
            let (first, last) = (chain[0].0, chain[chain.len() - 1].0);
            let (max_k, a, draft) = opts.speculation.as_ref().map_or((0, 0.0, 0.0), |s| {
                (s.max_k, s.acceptance, s.draft_secs_per_token)
            });
            let mut rates = Vec::new();
            for k in 0..=max_k {
                let compute: f64 = chain
                    .iter()
                    .map(|&(p, c)| {
                        c as f64
                            * net.peers[p].secs_per_layer
                            * (1.0 + k as f64 * net.peers[p].batch_cost)
                    })
                    .sum();
                let network = lat(net.client, first) + hops + lat(last, net.client);
                rates.push(expected_tokens(a, k) / (k as f64 * draft + compute + network));
                if k == 0 && opts.allow_autonomous {
                    rates.push(1.0 / (compute + hops + lat(last, first)));
                }
            }
            for r in rates {
                if best.is_none_or(|b| r > b) {
                    *best = Some(r);
                }
            }
            return;
        }
        for p in 0..net.peers.len() {
            if chain.iter().any(|&(q, _)| q == p) {
                continue;
            }
            for c in 1..=layer_capacity(model, &net.peers[p]).min(remaining) {
                chain.push((p, c));
                extend(model, net, opts, chain, remaining - c, best);
                chain.pop();
            }
        }
    }
    let mut best = None;
    extend(model, net, opts, &mut Vec::new(), model.layers, &mut best);
    best
}

#[test]
fn planner_matches_brute_force_and_plans_are_well_formed() {
    let mut rng = Lcg(42);
    let model = Model {
        layers: 7,
        layer_bytes: GB,
    };
    let mut planned = 0;
    for case in 0..300 {
        let net = random_network(&mut rng, 2 + case % 4);
        let opts = Options {
            speculation: (case % 2 == 0).then(|| Speculation {
                max_k: 3,
                acceptance: rng.next(),
                draft_secs_per_token: rng.next() * 0.02,
            }),
            allow_autonomous: case % 3 == 0,
        };
        let got = plan(&model, &net, &opts);
        let expected = brute_force(&model, &net, &opts);
        assert_eq!(got.is_some(), expected.is_some(), "case {case}");
        let Some(p) = got else { continue };
        planned += 1;
        assert_close(p.tokens_per_sec, expected.unwrap());
        assert_close(p.tokens_per_sec, p.tokens_per_round / p.secs_per_round());

        // Segments cover the layers in order, on distinct peers, within memory.
        let mut next = 0;
        let mut seen = Vec::new();
        for s in &p.segments {
            assert_eq!(s.layers.start, next, "case {case}");
            assert!(!s.layers.is_empty());
            assert!(s.layers.len() <= layer_capacity(&model, &net.peers[s.peer]));
            assert!(!seen.contains(&s.peer));
            seen.push(s.peer);
            next = s.layers.end;
        }
        assert_eq!(next, model.layers);

        // Never slower than the client running everything itself.
        if layer_capacity(&model, &net.peers[0]) == model.layers {
            let local = 1.0 / (model.layers as f64 * net.peers[0].secs_per_layer);
            assert!(p.tokens_per_sec >= local * (1.0 - 1e-12), "case {case}");
        }
    }
    assert!(planned > 100, "only {planned} cases had a plan");
}

#[test]
fn chains_too_long_for_the_exact_search_still_get_a_valid_plan() {
    // A 378 GB model: each 24 GB GPU holds 3 of its 61 layers.
    let giant = Model {
        layers: 61,
        layer_bytes: 62 * GB / 10,
    };
    let mut peers = vec![laptop()];
    peers.extend((0..25).map(|i| peer(&format!("gpu{i}"), 24, 8.0, 0.05)));
    let net = uniform(peers, 30.0);
    let p = plan(&giant, &net, &Options::default()).unwrap();
    assert!(!p.exact);
    assert_eq!(p.segments.len(), 21); // 20 GPUs hold 60 layers, one more for the last
    let mut next = 0;
    for s in &p.segments {
        assert_eq!(s.layers.start, next);
        assert!(s.layers.len() <= layer_capacity(&giant, &net.peers[s.peer]));
        next = s.layers.end;
    }
    assert_eq!(next, 61);
    // 61 layers × 8 ms, and 22 one-way hops of 15 ms.
    assert_close(p.compute_secs, 0.488);
    assert_close(p.network_secs, 0.330);

    // Too little memory in the whole network: still no plan.
    let net = uniform(vec![laptop(), peer("gpu", 24, 8.0, 0.05)], 30.0);
    assert_eq!(plan(&giant, &net, &Options::default()), None);
}
