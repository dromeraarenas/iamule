//! `iamule plan`: describe a network and see which chain the planner picks
//! and how fast it predicts it to be. Nothing is run or contacted.

use anyhow::{Context, Result, bail, ensure};
use clap::Args;
use iamule_plan::{Driver, Model, Network, Options, Peer, Speculation, layer_capacity, plan};

const GB: f64 = (1u64 << 30) as f64;

#[derive(Args)]
pub struct PlanArgs {
    /// Transformer layers in the model.
    #[arg(long, default_value_t = 80)]
    layers: usize,
    /// Memory per layer, in GB. The defaults describe a 70B model at Q4 (~40 GB).
    #[arg(long, default_value_t = 0.5)]
    layer_gb: f64,
    /// This machine, as MEMORY_GB:MS_PER_LAYER[:BATCH_COST].
    #[arg(long, default_value = "16:18:1", value_parser = parse_peer)]
    client: PeerSpec,
    /// A peer, as [COUNT*]NAME:MEMORY_GB:MS_PER_LAYER[:BATCH_COST] (repeatable).
    /// MS_PER_LAYER is the time to run one layer for one token; BATCH_COST is
    /// the relative cost of each extra token in a call (about 0.05 on a GPU,
    /// 1 on a CPU; default 0.05). Example: --node 2*gpu:24:0.6
    #[arg(long = "node", value_name = "NODE", value_parser = parse_named_peers)]
    nodes: Vec<PeerGroup>,
    /// Round-trip time between any two machines, in ms.
    #[arg(long, default_value_t = 30.0)]
    rtt_ms: f64,
    /// Also consider peers generating on their own, without this machine in
    /// the loop. Faster, but they see the prompt and the output.
    #[arg(long)]
    autonomous: bool,
    /// Plain decoding only.
    #[arg(long)]
    no_speculation: bool,
    /// Probability that the target accepts each drafted token.
    #[arg(long, default_value_t = 0.7)]
    acceptance: f64,
    /// Time this machine needs to draft one token, in ms.
    #[arg(long, default_value_t = 50.0)]
    draft_ms: f64,
    /// Largest number of draft tokens per round to consider.
    #[arg(long, default_value_t = 8)]
    max_k: usize,
}

#[derive(Clone)]
pub struct PeerSpec {
    memory_gb: f64,
    ms_per_layer: f64,
    batch_cost: f64,
}

#[derive(Clone)]
pub struct PeerGroup {
    count: usize,
    name: String,
    spec: PeerSpec,
}

fn parse_peer(s: &str) -> Result<PeerSpec> {
    let parts: Vec<&str> = s.split(':').collect();
    ensure!(
        (2..=3).contains(&parts.len()),
        "expected MEMORY_GB:MS_PER_LAYER[:BATCH_COST]"
    );
    let number = |what: &str, v: &str| -> Result<f64> {
        let x: f64 = v
            .trim()
            .parse()
            .with_context(|| format!("{what} {v:?} is not a number"))?;
        ensure!(x.is_finite() && x >= 0.0, "{what} must not be negative");
        Ok(x)
    };
    let spec = PeerSpec {
        memory_gb: number("memory", parts[0])?,
        ms_per_layer: number("ms per layer", parts[1])?,
        batch_cost: parts.get(2).map_or(Ok(0.05), |v| number("batch cost", v))?,
    };
    ensure!(spec.ms_per_layer > 0.0, "ms per layer must be positive");
    Ok(spec)
}

fn parse_named_peers(s: &str) -> Result<PeerGroup> {
    let (count, rest) = match s.split_once('*') {
        Some((count, rest)) => (count.trim().parse().context("COUNT is not a number")?, rest),
        None => (1, s),
    };
    ensure!(count >= 1, "COUNT must be at least 1");
    let (name, spec) = rest
        .split_once(':')
        .context("expected [COUNT*]NAME:MEMORY_GB:MS_PER_LAYER[:BATCH_COST]")?;
    ensure!(!name.is_empty(), "the peer needs a name");
    Ok(PeerGroup {
        count,
        name: name.to_string(),
        spec: parse_peer(spec)?,
    })
}

fn to_peer(name: String, spec: &PeerSpec) -> Peer {
    Peer {
        name,
        memory_bytes: (spec.memory_gb * GB) as u64,
        secs_per_layer: spec.ms_per_layer / 1e3,
        batch_cost: spec.batch_cost,
    }
}

pub fn run(args: PlanArgs) -> Result<()> {
    ensure!(args.layers >= 1, "--layers must be at least 1");
    ensure!(args.layer_gb > 0.0, "--layer-gb must be positive");
    let model = Model {
        layers: args.layers,
        layer_bytes: (args.layer_gb * GB) as u64,
    };

    let mut peers = vec![to_peer("this machine".into(), &args.client)];
    for group in &args.nodes {
        for i in 1..=group.count {
            let name = if group.count == 1 {
                group.name.clone()
            } else {
                format!("{}-{i}", group.name)
            };
            peers.push(to_peer(name, &group.spec));
        }
    }
    let n = peers.len();
    let rtt = (0..n)
        .map(|a| {
            (0..n)
                .map(|b| if a == b { 0.0 } else { args.rtt_ms / 1e3 })
                .collect()
        })
        .collect();
    let net = Network {
        peers,
        rtt,
        client: 0,
    };
    let opts = Options {
        speculation: (!args.no_speculation).then_some(Speculation {
            max_k: args.max_k,
            acceptance: args.acceptance,
            draft_secs_per_token: args.draft_ms / 1e3,
        }),
        allow_autonomous: args.autonomous,
    };

    println!(
        "model: {} layers × {} GB = {:.0} GB · {} peers + this machine · RTT {} ms",
        args.layers,
        args.layer_gb,
        args.layers as f64 * args.layer_gb,
        n - 1,
        args.rtt_ms
    );
    let client = &net.peers[0];
    if layer_capacity(&model, client) == model.layers {
        let local = 1.0 / (model.layers as f64 * client.secs_per_layer);
        println!("this machine alone: {local:.2} tok/s");
    } else {
        println!(
            "this machine alone: the model does not fit ({} of {} layers)",
            layer_capacity(&model, client),
            model.layers
        );
    }

    let Some(p) = plan(&model, &net, &opts) else {
        bail!("the peers together do not have enough memory for this model");
    };
    if p.exact {
        println!("\nfastest plan: {:.2} tok/s", p.tokens_per_sec);
    } else {
        println!(
            "\nplan: {:.2} tok/s (approximate: the chain is too long for the exact search)",
            p.tokens_per_sec
        );
    }
    for s in &p.segments {
        let peer = &net.peers[s.peer];
        println!(
            "  {:<14} layers {:>3}..{:<3} ({} of {} it can hold)",
            peer.name,
            s.layers.start,
            s.layers.end,
            s.layers.len(),
            layer_capacity(&model, peer)
        );
    }
    match p.driver {
        Driver::Client => println!("  loop: this machine → chain → this machine, every round"),
        Driver::Peers => {
            println!("  loop: the peers generate on their own and stream the tokens back")
        }
    }
    if p.k > 0 {
        println!(
            "  speculative decoding: k = {}, {:.2} tokens per round",
            p.k, p.tokens_per_round
        );
    } else {
        println!("  plain decoding (one token per round)");
    }
    let total = p.secs_per_round();
    let share = |x: f64| format!("{:.0} ms ({:.0}%)", x * 1e3, 100.0 * x / total);
    println!(
        "  per round: {:.0} ms = draft {} + compute {} + network {}",
        total * 1e3,
        share(p.draft_secs),
        share(p.compute_secs),
        share(p.network_secs)
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_peer_groups() {
        let g = parse_named_peers("3*gpu:24:0.6").unwrap();
        assert_eq!((g.count, g.name.as_str()), (3, "gpu"));
        assert_eq!(
            (g.spec.memory_gb, g.spec.ms_per_layer, g.spec.batch_cost),
            (24.0, 0.6, 0.05)
        );
        let g = parse_named_peers("mac:64:1.5:0.3").unwrap();
        assert_eq!((g.count, g.spec.batch_cost), (1, 0.3));
    }

    #[test]
    fn rejects_malformed_peers() {
        for bad in [
            "gpu",
            "gpu:24",
            ":24:0.6",
            "0*gpu:24:0.6",
            "gpu:24:0",
            "gpu:x:1",
            "gpu:24:-1",
        ] {
            assert!(parse_named_peers(bad).is_err(), "{bad}");
        }
    }
}
