//! The GPU of an automatic node (design 5.2 and 5.3): where the first layers of its
//! trunk run, and the memory there it follows apart from the RAM's.

use std::ops::Range;
use std::sync::Arc;

use candle_core::Device;
use iamule_model::{Layout, ModelConfig};
use iamule_net::{Holdings, Tramo};

use super::{Change, Situation, apart, with_disk};
use crate::choose;
use crate::memory::{self, Adjust, Footprint, Hysteresis, Meter, Unreadable};

/// The GPU an automatic node may put its first layers on (design 5.3): where they run,
/// and its memory (`memory::Gpu`; a test's numbers in tests, where `device` is the CPU).
#[derive(Clone)]
pub struct GpuSide {
    /// candle's device for those layers: the GPU's with CUDA, the CPU for ggml's device,
    /// where the stage runs a dense trunk whatever its candle device is.
    pub device: Device,
    pub meter: Arc<dyn Meter>,
    /// Only a dense trunk runs on it (ggml's device): a model of another kind keeps
    /// every layer in RAM.
    pub dense_only: bool,
}

/// Where the layers of a node's trunk run (design 5.3): the first ones on its GPU,
/// with or without their experts, the rest on the CPU, in three contiguous runs;
/// any of them may be empty.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Placement {
    /// Layers on the GPU with their experts (the first ones).
    pub gpu: Range<u32>,
    /// Layers on the GPU whose experts stay in RAM (`Held::extra`).
    pub gpu_trunk: Range<u32>,
    /// Layers on the CPU.
    pub cpu: Range<u32>,
}

impl Placement {
    /// Where the trunk of `h` runs with `room` piece bytes on the GPU: first the
    /// longest prefix whose trunk pieces fit, then the experts the trunk holds of
    /// the first layers of that prefix. Without a trunk, nowhere.
    pub fn of(layout: &Layout, h: &Holdings, room: u64) -> Self {
        let Some(trunk) = h.tramos.iter().find(|t| t.trunk) else {
            return Self::default();
        };
        let (start, end) = (trunk.layers.start, trunk.layers.end);
        if layout.is_loop() {
            // An indivisible trunk runs whole on one device; its experts stay in the
            // host's memory, so it never counts as a GPU layer with experts. It goes
            // to the GPU if all its trunk pieces fit there, else to the CPU.
            let fits = trunk_bytes_of(layout, trunk, start..end) <= room;
            return if fits {
                Self {
                    gpu: start..start,
                    gpu_trunk: start..end,
                    cpu: end..end,
                }
            } else {
                Self {
                    gpu: start..start,
                    gpu_trunk: start..start,
                    cpu: start..end,
                }
            };
        }
        let mut trunk_end = start;
        let mut taken = 0;
        while trunk_end < end {
            let layer = trunk_bytes_of(layout, trunk, trunk_end..trunk_end + 1);
            if taken + layer > room {
                break;
            }
            taken += layer;
            trunk_end += 1;
        }
        let mut experts_end = start;
        while experts_end < trunk_end {
            let layer = experts_bytes_of(layout, trunk, experts_end..experts_end + 1);
            if taken + layer > room {
                break;
            }
            taken += layer;
            experts_end += 1;
        }
        Self {
            gpu: start..experts_end,
            gpu_trunk: experts_end..trunk_end,
            cpu: trunk_end..end,
        }
    }

    /// Whether some layer runs on another device here than in `before`.
    pub fn moves_layers_from(&self, before: &Placement) -> bool {
        let on_gpu = |p: &Placement| {
            (
                (!p.gpu.is_empty()).then(|| p.gpu.clone()),
                (!p.gpu_trunk.is_empty()).then(|| p.gpu_trunk.clone()),
            )
        };
        on_gpu(self) != on_gpu(before)
    }

    /// The piece bytes the layers on the GPU take of `h`: their trunk pieces and
    /// the experts of those that have them there.
    pub fn gpu_bytes(&self, layout: &Layout, h: &Holdings) -> u64 {
        (h.tramos.iter().find(|t| t.trunk)).map_or(0, |trunk| {
            layer_bytes_of(layout, trunk, self.gpu.clone())
                + trunk_bytes_of(layout, trunk, self.gpu_trunk.clone())
        })
    }
}

/// The piece bytes `tramo` holds of `layers`, trunk and experts.
fn layer_bytes_of(layout: &Layout, tramo: &Tramo, layers: Range<u32>) -> u64 {
    bytes_of(layout, tramo, layers, false, false)
}

/// The piece bytes of the trunk pieces of `layers` in `tramo`.
pub(super) fn trunk_bytes_of(layout: &Layout, tramo: &Tramo, layers: Range<u32>) -> u64 {
    bytes_of(layout, tramo, layers, false, true)
}

/// The piece bytes of the experts of `layers` in `tramo`.
fn experts_bytes_of(layout: &Layout, tramo: &Tramo, layers: Range<u32>) -> u64 {
    bytes_of(layout, tramo, layers, true, false)
}

/// The piece bytes of `layers` in `tramo`, leaving out the half given by `no_trunk`
/// or `no_experts`.
fn bytes_of(
    layout: &Layout,
    tramo: &Tramo,
    layers: Range<u32>,
    no_trunk: bool,
    no_experts: bool,
) -> u64 {
    let part = Holdings {
        tramos: vec![Tramo {
            layers,
            trunk: tramo.trunk && !no_trunk,
            experts: if no_experts {
                0..0
            } else {
                tramo.experts.clone()
            },
        }],
        ..Default::default()
    };
    choose::bytes(layout, &part)
}

/// What the hysteresis of the RAM and the GPU's call for together ([`combine`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Combined {
    /// The change to weigh.
    pub adjust: Adjust,
    /// The GPU called for it.
    pub by_gpu: bool,
    /// The GPU short of memory went before a grow the RAM called for, or one that was
    /// due: that grow is due once this sample is done, not after another wait.
    pub ram_grow_postponed: bool,
}

/// What the hysteresis of the RAM (`ram`) and the GPU's (`on_gpu`) call for together,
/// the RAM's target `target`, a grow `due` or not. The RAM goes first, but for the GPU
/// short of memory: its memory goes before the RAM takes more (its caches trimmed, a
/// grow too big for it stopped), and the RAM's grow is postponed. The GPU alone moving,
/// the node decides on the RAM's target.
pub(super) fn combine(ram: Adjust, on_gpu: Adjust, target: u64, due: bool) -> Combined {
    let (adjust, by_gpu) = match (ram, on_gpu) {
        (Adjust::Hold, Adjust::Hold) if due => (Adjust::Grow(target), false),
        (Adjust::Hold, Adjust::Grow(_)) => (Adjust::Grow(target), true),
        (Adjust::Hold | Adjust::Grow(_), Adjust::Shrink(_)) => (Adjust::Shrink(target), true),
        (ram, _) => (ram, false),
    };
    Combined {
        adjust,
        by_gpu,
        ram_grow_postponed: matches!(adjust, Adjust::Shrink(_))
            && by_gpu
            && (matches!(ram, Adjust::Grow(_)) || due),
    }
}

/// What to do when the GPU's room shrank (to `s.gpu`) while the RAM holds still, its
/// target now `target` (design 5.3): the layers that leave the GPU go to the RAM if
/// they fit there next to what it holds and its caches, and nothing changes but where
/// they run (`Placement`): `Hold`. What does not fit goes, as `choose::shed` picks
/// it, only copies too: `Shrink`. A disk tramo goes first if that saves RAM pieces
/// (`true`, as `decide_with_disk`).
pub fn decide_gpu_shrink(target: u64, s: &Situation) -> (Change, bool) {
    with_disk(s, |s| {
        apart(s, |s| {
            let target = target.saturating_sub(s.disk_work);
            let budget = s.footprint.piece_budget(target, s.caches) + s.gpu;
            if choose::bytes(s.layout, s.mine) <= budget {
                Change::Hold
            } else {
                Change::Shrink(choose::shed(s.layout, s.coverage, s.model, s.mine, budget))
            }
        })
    })
}

/// The memory of the GPU a node puts its first layers on (design 5.2): followed apart
/// from the RAM's, with its own hysteresis (the same waits, and a valve of 500 MB free
/// on the GPU), and turned into the piece bytes the GPU may take, its `room`. Its
/// caches have a memory of their own there: what the target leaves next to the rest.
pub(super) struct GpuMemory {
    pub device: Device,
    meter: Arc<dyn Meter>,
    dense_only: bool,
    pub hysteresis: Hysteresis,
    /// Its factor turns real bytes of the GPU into piece bytes (`Footprint::room`).
    pub footprint: Footprint,
    unreadable: Unreadable,
    /// The piece bytes the layers on the GPU may take, as the GPU's memory last settled
    /// them: when it grew or shrank, or when a grow was due. 0 until then.
    pub room: u64,
    /// The bytes the caches on the GPU took, as the work loop last said.
    pub caches: u64,
}

impl GpuMemory {
    pub fn new(side: GpuSide, hysteresis: &Hysteresis) -> Self {
        Self {
            device: side.device,
            meter: side.meter,
            dense_only: side.dense_only,
            hysteresis: hysteresis.for_gpu(),
            footprint: Footprint::on_gpu(0),
            unreadable: Unreadable::default(),
            room: 0,
            caches: 0,
        }
    }

    /// The room the layers of `layout`'s model have on the GPU: none if they cannot
    /// run there.
    pub fn room_for(&self, layout: &Layout) -> u64 {
        let runs_there = !self.dense_only
            || ModelConfig::from_metadata(&layout.metadata).is_ok_and(|c| c.fits_ggml_trunk());
        if runs_there { self.room } else { 0 }
    }

    /// Free memory of the GPU and what the node takes there, `held` piece bytes on it;
    /// or `None` (said once until they come back). What it takes is no less than what
    /// those and its caches take: the GPU may have more free than when the node started
    /// (a game closed since), and then the meter says less.
    pub fn readings(&mut self, held: u64) -> Option<(u64, u64)> {
        let readings = (self.meter.free_ram()).and_then(|free| Ok((free, self.meter.own_ram()?)));
        let (free, own) = (self.unreadable).check(readings, "the layers on the GPU hold still")?;
        Some((free, own.max(self.footprint.real(held) + self.caches)))
    }

    /// The real bytes the node may take on the GPU with `free` and `own` read there.
    pub fn target(&self, (free, own): (u64, u64)) -> u64 {
        self.hysteresis.target(free, own)
    }

    /// The piece bytes the GPU may take with `read` there (free and own memory), `held`
    /// of them on it now: what is held, and what of the target its weights may take,
    /// leaving `CACHE_RESERVE` of it to the caches. The caches do not count against
    /// the weights: what they take over their memory is trimmed, no layer goes for it.
    pub fn room_of(&self, read: (u64, u64), held: u64) -> u64 {
        let weights = (self.target(read) as f64 * (1.0 - memory::CACHE_RESERVE)) as u64;
        let own = read.1.saturating_sub(self.caches);
        self.footprint.room(weights, own, held)
    }
}
