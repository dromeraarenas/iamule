//! What the network holds of each model, read from what every node announces:
//! which layers are covered, who serves them and how fast the whole could go.
//! Computed here, in the server, so the web panel and the desktop app show the
//! same thing.

use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::OnceLock;

use iamule_model::PieceId;
use iamule_net::{Holdings, NO_DISK_MICROS};
use serde::{Deserialize, Serialize};

use crate::catalogue;
use crate::ladder::offer_bytes;
use crate::manifest::Manifest;
use crate::ui_status::Memory;

/// One model the network holds layers of, with who serves which.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NetworkModel {
    /// As the nodes announce it, e.g. `Qwen3-4B-Q4_K_M.gguf`.
    pub name: String,
    /// The library id, e.g. `qwen3-4b`, if the model is one of the library.
    pub id: Option<String>,
    /// Total layers, when the model is known.
    pub layers: Option<u32>,
    /// Distinct layers some node serves (trunk in RAM or on the GPU, or from disk).
    pub covered: u32,
    pub state: NetworkState,
    /// An estimate, see [`speed`].
    pub tokens_per_second: Option<f64>,
    pub nodes: Vec<NodeShare>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum NetworkState {
    /// Every layer is served.
    Ready,
    /// Not all served, but what is missing is being taken.
    Loading,
    /// Layers nobody serves or takes.
    Missing,
    #[default]
    #[serde(other)]
    Unknown,
}

/// What one node holds of a model; ranges are `(start, end)` with the end excluded.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NodeShare {
    pub peer: String,
    pub local: bool,
    pub serving: Vec<(u32, u32)>,
    pub disk: Vec<(u32, u32)>,
    pub loading: Vec<(u32, u32)>,
    pub layer_micros: u32,
}

/// What a node offers and votes for.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Vote {
    pub peer: String,
    pub local: bool,
    /// Empty: the node does not vote for a model yet.
    pub model: String,
    pub offer: Memory,
    pub ram: Memory,
    /// Ids of the ladder models it accepts.
    pub accepts: Vec<String>,
}

/// A node and what it announced.
pub(crate) struct Holder<'a> {
    pub peer: String,
    pub local: bool,
    pub holdings: &'a Holdings,
}

/// A library model the layer count of which is known.
pub(crate) struct Known {
    pub id: String,
    /// As nodes announce it.
    pub name: String,
    pub layers: u32,
}

/// The network models of the library, with their layer counts from their manifests.
pub(crate) fn known_models() -> &'static [Known] {
    static KNOWN: OnceLock<Vec<Known>> = OnceLock::new();
    KNOWN.get_or_init(library_models)
}

fn library_models() -> Vec<Known> {
    catalogue::entries()
        .iter()
        .filter_map(|entry| {
            let manifest = Manifest::builtin(entry.model?);
            let layers = manifest
                .node_pieces()
                .filter(|(piece, _)| matches!(piece, PieceId::Trunk(_)))
                .count();
            Some(Known {
                id: entry.id.clone(),
                name: manifest.model.clone(),
                layers: layers as u32,
            })
        })
        .collect()
}

fn pair(range: &Range<u32>) -> (u32, u32) {
    (range.start, range.end)
}

fn share(holder: &Holder) -> NodeShare {
    let h = holder.holdings;
    NodeShare {
        peer: holder.peer.clone(),
        local: holder.local,
        // A tramo with only experts does not cover the layer: the trunk is missing.
        serving: h
            .tramos
            .iter()
            .filter(|t| t.trunk)
            .map(|t| pair(&t.layers))
            .collect(),
        disk: h.disk.iter().map(pair).collect(),
        loading: (h.taking.iter().filter(|t| t.trunk).map(|t| pair(&t.layers)))
            .chain(h.disk_taking.iter().map(pair))
            .collect(),
        layer_micros: h.layer_micros,
    }
}

/// The ranges a node covers: those it serves and those on its disk.
fn serving(n: &NodeShare) -> impl Iterator<Item = (u32, u32)> + '_ {
    n.serving.iter().chain(&n.disk).copied()
}

/// How many distinct layers the ranges cover, counting only layers below `cap`.
///
/// Merges the ranges instead of expanding them: a peer can announce any range, and
/// a huge one must not cost time or memory.
pub(crate) fn union_len(ranges: impl Iterator<Item = (u32, u32)>, cap: u32) -> u32 {
    let mut sorted: Vec<(u32, u32)> = ranges
        .map(|(start, end)| (start, end.min(cap)))
        .filter(|(start, end)| start < end)
        .collect();
    sorted.sort_unstable();
    let mut count = 0;
    let mut reached = 0;
    for (start, end) in sorted {
        let start = start.max(reached);
        if end > start {
            count += end - start;
            reached = end;
        }
    }
    count
}

/// The models the nodes hold layers of, by name.
///
/// This counts the layers that have a trunk; it does not check that a MoE model
/// has all its experts, so such a model can read as ready while missing some.
pub(crate) fn network_models(holders: &[Holder], known: &[Known]) -> Vec<NetworkModel> {
    let mut by_name: BTreeMap<&str, Vec<&Holder>> = BTreeMap::new();
    for holder in holders {
        let h = holder.holdings;
        let holds = !(h.tramos.is_empty()
            && h.disk.is_empty()
            && h.taking.is_empty()
            && h.disk_taking.is_empty());
        if !h.model.is_empty() && holds {
            by_name.entry(&h.model).or_default().push(holder);
        }
    }
    by_name
        .into_iter()
        .map(|(name, holders)| {
            let found = known.iter().find(|k| k.name == name);
            let layers = found.map(|k| k.layers);
            let nodes: Vec<NodeShare> = holders.iter().map(|h| share(h)).collect();
            let cap = layers.unwrap_or(u32::MAX);
            let covered = union_len(nodes.iter().flat_map(serving), cap);
            let taken = union_len(
                nodes
                    .iter()
                    .flat_map(|n| serving(n).chain(n.loading.iter().copied())),
                cap,
            );
            let state = match layers {
                None => NetworkState::Unknown,
                Some(total) if covered == total => NetworkState::Ready,
                Some(total) if taken == total => NetworkState::Loading,
                Some(_) => NetworkState::Missing,
            };
            let tokens_per_second = match (state, layers) {
                (NetworkState::Ready, Some(total)) => speed(&holders, total),
                _ => None,
            };
            NetworkModel {
                name: name.to_string(),
                id: found.map(|k| k.id.clone()),
                layers,
                covered,
                state,
                tokens_per_second,
                nodes,
            }
        })
        .collect()
}

/// Tokens per second the layers could run at, one node per layer: the fastest of
/// those that serve it. Only if every layer has a measure. An estimate: it adds
/// no network hops and no MoE experts.
fn speed(holders: &[&Holder], total: u32) -> Option<f64> {
    let mut micros = 0u64;
    for layer in 0..total {
        let fastest = holders
            .iter()
            .filter_map(|holder| layer_time(holder.holdings, layer))
            .min()?;
        micros += u64::from(fastest);
    }
    (micros > 0).then(|| 1e6 / micros as f64)
}

/// How long `h` takes for `layer`, if it serves it and has measured how long.
fn layer_time(h: &Holdings, layer: u32) -> Option<u32> {
    let measured = |micros: u32| (micros != 0 && micros != NO_DISK_MICROS).then_some(micros);
    let on_trunk = h
        .tramos
        .iter()
        .any(|t| t.trunk && t.layers.contains(&layer));
    if on_trunk {
        return measured(h.layer_micros);
    }
    h.disk
        .iter()
        .any(|r| r.contains(&layer))
        .then(|| measured(h.disk_micros))
        .flatten()
}

/// What each node offers and votes for. `rung_ids` are the ladder's ids, in the
/// order of the bits of `accepts`.
pub(crate) fn votes(holders: &[Holder], rung_ids: &[String]) -> Vec<Vote> {
    holders
        .iter()
        .filter(|holder| holder.holdings.offer > 0 || holder.holdings.ram > 0)
        .map(|holder| {
            let h = holder.holdings;
            Vote {
                peer: holder.peer.clone(),
                local: holder.local,
                model: h.model.clone(),
                offer: Memory::of(offer_bytes(h.offer)),
                ram: Memory::of(offer_bytes(h.ram)),
                accepts: (rung_ids.iter().enumerate())
                    .filter(|(bit, _)| h.accepts & (1 << bit) != 0)
                    .map(|(_, id)| id.clone())
                    .collect(),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use iamule_net::Tramo;

    const NAME: &str = "Qwen3-4B-Q4_K_M";

    fn known() -> Vec<Known> {
        vec![Known {
            id: "qwen3-4b".into(),
            name: NAME.into(),
            layers: 36,
        }]
    }

    fn trunk(layers: Range<u32>) -> Tramo {
        Tramo {
            layers,
            trunk: true,
            experts: 0..0,
        }
    }

    fn holder<'a>(peer: &str, local: bool, holdings: &'a Holdings) -> Holder<'a> {
        Holder {
            peer: peer.into(),
            local,
            holdings,
        }
    }

    fn holds(model: &str, tramos: Vec<Tramo>, layer_micros: u32) -> Holdings {
        Holdings {
            model: model.into(),
            tramos,
            layer_micros,
            ..Holdings::default()
        }
    }

    fn two_nodes() -> (Holdings, Holdings) {
        (
            holds(NAME, vec![trunk(0..18)], 1000),
            holds(NAME, vec![trunk(18..36)], 3000),
        )
    }

    #[test]
    fn two_nodes_covering_every_layer_make_the_model_ready() {
        let (a, b) = two_nodes();
        let models = network_models(&[holder("a", true, &a), holder("b", false, &b)], &known());
        assert_eq!(models.len(), 1);
        let m = &models[0];
        assert_eq!(
            (m.state, m.covered, m.layers),
            (NetworkState::Ready, 36, Some(36))
        );
        assert_eq!(m.id.as_deref(), Some("qwen3-4b"));
        assert_eq!(m.nodes.len(), 2);
        assert!((m.tokens_per_second.unwrap() - 13.889).abs() < 0.001);
    }

    #[test]
    fn layers_still_being_taken_make_it_loading() {
        let (a, mut b) = two_nodes();
        b.taking = std::mem::take(&mut b.tramos);
        let models = network_models(&[holder("a", true, &a), holder("b", false, &b)], &known());
        let m = &models[0];
        assert_eq!((m.state, m.covered), (NetworkState::Loading, 18));
        assert_eq!(m.tokens_per_second, None);
        assert_eq!(m.nodes[1].loading, vec![(18, 36)]);
    }

    #[test]
    fn uncovered_layers_make_it_missing() {
        let (a, _) = two_nodes();
        let models = network_models(&[holder("a", true, &a)], &known());
        assert_eq!(
            (models[0].state, models[0].covered),
            (NetworkState::Missing, 18)
        );
    }

    #[test]
    fn a_model_outside_the_library_is_unknown() {
        let other = holds("Other-Model", vec![trunk(0..4)], 1000);
        let models = network_models(&[holder("a", false, &other)], &known());
        let m = &models[0];
        assert_eq!(
            (m.id.clone(), m.layers, m.state, m.covered),
            (None, None, NetworkState::Unknown, 4)
        );
    }

    #[test]
    fn expert_only_tramos_cover_nothing() {
        let only_experts = holds(
            NAME,
            vec![Tramo {
                layers: 0..36,
                trunk: false,
                experts: 0..8,
            }],
            1000,
        );
        let models = network_models(&[holder("a", false, &only_experts)], &known());
        assert_eq!(
            (models[0].covered, models[0].state),
            (0, NetworkState::Missing)
        );
    }

    #[test]
    fn overlapping_tramos_count_each_layer_once() {
        let a = holds(NAME, vec![trunk(0..20)], 1000);
        let b = holds(NAME, vec![trunk(10..36)], 5000);
        let models = network_models(&[holder("a", false, &a), holder("b", false, &b)], &known());
        let m = &models[0];
        assert_eq!((m.covered, m.state), (36, NetworkState::Ready));
        // The faster node runs layers 0..20; the other one, 20..36.
        let expected = 1e6 / (20.0 * 1000.0 + 16.0 * 5000.0);
        assert!((m.tokens_per_second.unwrap() - expected).abs() < 1e-9);
    }

    #[test]
    fn a_huge_announced_range_does_not_expand_layer_by_layer() {
        let huge = holds(NAME, vec![trunk(0..u32::MAX)], 1000);
        let other = holds("Other-Model", vec![trunk(0..u32::MAX)], 1000);
        let models = network_models(
            &[holder("a", false, &huge), holder("b", false, &other)],
            &known(),
        );
        let covered: Vec<(String, u32)> =
            models.iter().map(|m| (m.name.clone(), m.covered)).collect();
        assert!(covered.contains(&(NAME.to_string(), 36)));
        assert!(covered.contains(&("Other-Model".to_string(), u32::MAX)));
    }

    #[test]
    fn disk_layers_cover_and_use_the_disk_time() {
        let mut a = holds(NAME, vec![trunk(0..35)], 1000);
        a.disk = vec![35..36];
        a.disk_micros = 500_000;
        let models = network_models(&[holder("a", true, &a)], &known());
        let m = &models[0];
        assert_eq!((m.state, m.covered), (NetworkState::Ready, 36));
        let expected = 1e6 / (35.0 * 1000.0 + 500_000.0);
        assert!((m.tokens_per_second.unwrap() - expected).abs() < 1e-9);
    }

    #[test]
    fn an_unmeasured_disk_gives_no_speed_and_not_zero() {
        for disk_micros in [0, NO_DISK_MICROS] {
            let mut a = holds(NAME, vec![trunk(0..35)], 1000);
            a.disk = vec![35..36];
            a.disk_micros = disk_micros;
            let models = network_models(&[holder("a", true, &a)], &known());
            let m = &models[0];
            assert_eq!((m.state, m.covered), (NetworkState::Ready, 36));
            assert_eq!(m.tokens_per_second, None, "disk_micros = {disk_micros}");
        }
    }

    #[test]
    fn an_unmeasured_node_gives_no_speed() {
        let a = holds(NAME, vec![trunk(0..36)], 0);
        let models = network_models(&[holder("a", true, &a)], &known());
        assert_eq!(
            (models[0].state, models[0].tokens_per_second),
            (NetworkState::Ready, None)
        );
    }

    #[test]
    fn a_node_that_only_offers_votes_without_a_model() {
        let offer = Holdings {
            offer: 85,
            ram: 37,
            accepts: 0b101,
            ..Holdings::default()
        };
        let holders = [holder("a", false, &offer)];
        assert!(network_models(&holders, &known()).is_empty());
        let rungs = [
            "glm-4.7-flash".to_string(),
            "qwen3-14b".to_string(),
            "qwen3-4b".to_string(),
        ];
        assert_eq!(
            votes(&holders, &rungs),
            vec![Vote {
                peer: "a".into(),
                local: false,
                model: String::new(),
                offer: Memory::of(offer_bytes(85)),
                ram: Memory::of(offer_bytes(37)),
                accepts: vec!["glm-4.7-flash".into(), "qwen3-4b".into()],
            }]
        );
    }

    #[test]
    fn the_library_models_know_their_layer_count() {
        let known = known_models();
        let layers = |id: &str| known.iter().find(|k| k.id == id).map(|k| k.layers);
        assert_eq!(layers("qwen3-4b"), Some(36));
        assert_eq!(layers("qwen3-14b"), Some(40));
        assert!(known.iter().all(|k| !k.name.is_empty()));
    }
}
