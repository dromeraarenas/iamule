//! A node's whole model in llama.cpp, for the turns its coordinator answers alone.
//!
//! The node keeps its candle `Stage`s (it serves layers to others with them) and, when it
//! holds every layer on its GPU and the weights fit there a second time, loads the same
//! GGUF in `llama.dll`. [`WholeLocal`] is that second copy; each conversation gets its own
//! [`LlamaSession`] on it.

use std::ops::Range;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use iamule_model::ModelConfig;
use tracing::warn;

use crate::llama::{LlamaModel, LlamaSession, SERVED_UBATCH, context_for_turn};
use crate::memory::{Meter, VALVE_FREE, fits};
use crate::node::{Shared, current, lock};

/// GPU bytes of compute buffers a session takes besides its cache, at `SERVED_UBATCH` tokens a
/// step (Qwen3-4B measured: 154 MiB at 128, 616 MiB at 512; `docs/2026-12-18-issue-117-medidas.md`).
const SESSION_COMPUTE: u64 = 160 << 20;

/// How often a session that does not fit is said in the log.
const SAY_EVERY: Duration = Duration::from_secs(60);

/// Whether a node that holds `trunk` (its parts on a GPU or not, `gpu_parts`) and `disk`
/// tramos has all `layers` of its model on its GPU.
pub(crate) fn whole_on_gpu(
    trunk: Option<Range<usize>>,
    gpu_parts: &[bool],
    disk: usize,
    layers: usize,
) -> bool {
    trunk == Some(0..layers)
        && !gpu_parts.is_empty()
        && gpu_parts.iter().all(|gpu| *gpu)
        && disk == 0
}

/// `Ok` if the GPU has room now for `bytes` more; else what is free and what is needed.
pub(crate) fn room_for(meter: &dyn Meter, bytes: u64) -> Result<(), String> {
    if fits(meter, bytes) {
        return Ok(());
    }
    let free = meter.free_ram().unwrap_or(0);
    Err(format!(
        "{} MiB free, {} MiB needed",
        free >> 20,
        (bytes + VALVE_FREE) >> 20
    ))
}

/// A node's whole model in llama.cpp.
pub(crate) struct WholeLocal {
    model: Arc<LlamaModel>,
    shared: Shared,
    /// The model as peers announce it: what the node must still be serving.
    name: Arc<str>,
    layers: usize,
    kv_per_position: u64,
    max_positions: usize,
    meter: Arc<dyn Meter>,
    said: Mutex<Option<Instant>>,
}

impl WholeLocal {
    pub(crate) fn new(
        model: Arc<LlamaModel>,
        shared: Shared,
        config: &ModelConfig,
        meter: Arc<dyn Meter>,
    ) -> Self {
        let name = current(&shared).model.clone();
        Self {
            model,
            shared,
            name,
            layers: config.num_layers,
            // Keys and values in f16, like candle's cache.
            kv_per_position: config.layer_cache_bytes_per_position() * config.num_layers as u64,
            max_positions: config.max_positions(),
            meter,
            said: Mutex::new(None),
        }
    }

    /// Whether the node still holds every layer of the model on its GPU.
    pub(crate) fn holds(&self) -> bool {
        let held = current(&self.shared);
        held.model == self.name
            && whole_on_gpu(
                held.trunk_layers(),
                &held.gpu_parts(),
                held.disk.len(),
                self.layers,
            )
    }

    pub(crate) fn layers(&self) -> usize {
        self.layers
    }

    /// Bytes of GPU memory a session of `positions` takes: its keys and values, and the
    /// compute buffers llama.cpp makes for it.
    pub(crate) fn session_bytes(&self, positions: usize) -> u64 {
        self.kv_per_position * positions as u64 + SESSION_COMPUTE
    }

    /// Bytes of a session with room for a turn that reaches `until` positions (and the lookup
    /// rows past it).
    pub(crate) fn turn_bytes(&self, until: usize, lookup: usize) -> u64 {
        self.session_bytes(context_for_turn(until, lookup, self.max_positions) as usize)
    }

    /// Whether the GPU has room now for a session of a turn that reaches `until` positions.
    pub(crate) fn has_room(&self, until: usize, lookup: usize) -> bool {
        room_for(&*self.meter, self.turn_bytes(until, lookup)).is_ok()
    }

    /// Makes `seat` a session with room for a turn that reaches `until` positions (and the
    /// lookup rows past it): the first one, or a bigger context for the one it has. `false`
    /// if its cache does not fit the GPU now: the turn goes in candle, and `seat` is empty.
    pub(crate) fn fit(&self, seat: &mut Option<LlamaSession>, until: usize, lookup: usize) -> bool {
        let n_ctx = context_for_turn(until, lookup, self.max_positions);
        if seat.as_ref().is_some_and(|seat| seat.n_ctx() >= n_ctx) {
            return true;
        }
        match self.grown(seat, n_ctx) {
            Ok(()) => true,
            Err(why) => {
                *seat = None;
                self.say(&why, n_ctx);
                false
            }
        }
    }

    fn grown(&self, seat: &mut Option<LlamaSession>, n_ctx: u32) -> Result<(), String> {
        // A bigger context is made while the old one is still there.
        let old_bytes = seat
            .as_ref()
            .map_or(0, |seat| self.session_bytes(seat.n_ctx() as usize));
        room_for(&*self.meter, self.session_bytes(n_ctx as usize) + old_bytes)?;
        match seat {
            Some(seat) => seat.reserve(n_ctx as usize),
            None => self.model.session(n_ctx, SERVED_UBATCH).map(|session| {
                *seat = Some(session);
            }),
        }
        .map_err(|e| format!("{e:#}"))
    }

    /// Warns, at most once a minute, that a conversation goes on in candle.
    fn say(&self, why: &str, n_ctx: u32) {
        let mut said = lock(&self.said);
        if said.is_none_or(|at| at.elapsed() >= SAY_EVERY) {
            *said = Some(Instant::now());
            warn!(
                n_ctx,
                "no llama.cpp session for this turn ({why}); answering with candle"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    /// A GPU with `free` bytes free.
    struct Free(Option<u64>);

    impl Meter for Free {
        fn free_ram(&self) -> anyhow::Result<u64> {
            self.0.ok_or_else(|| anyhow::anyhow!("unreadable"))
        }
        fn own_ram(&self) -> anyhow::Result<u64> {
            Ok(0)
        }
        fn free_disk(&self, _: &Path) -> anyhow::Result<u64> {
            Ok(0)
        }
        fn total_ram(&self) -> anyhow::Result<u64> {
            Ok(0)
        }
    }

    #[test]
    fn a_session_that_does_not_fit_says_what_is_free_and_needed() {
        let need = 300 << 20;
        let err = room_for(&Free(Some(100 << 20)), need).unwrap_err();
        assert_eq!(
            err,
            format!("100 MiB free, {} MiB needed", (need + VALVE_FREE) >> 20)
        );
        assert!(room_for(&Free(Some(need + VALVE_FREE)), need).is_ok());
        // A meter that cannot read says yes: a refusal would be worse than a try.
        assert!(room_for(&Free(None), need).is_ok());
    }

    #[test]
    fn a_node_holds_the_whole_model_only_with_every_layer_on_its_gpu() {
        assert!(whole_on_gpu(Some(0..36), &[true], 0, 36));
        assert!(whole_on_gpu(Some(0..36), &[true, true], 0, 36));
        assert!(!whole_on_gpu(Some(0..36), &[true, false], 0, 36)); // the last layers on the CPU
        assert!(!whole_on_gpu(Some(0..30), &[true], 0, 36));
        assert!(!whole_on_gpu(Some(4..36), &[true], 0, 36));
        assert!(!whole_on_gpu(Some(0..30), &[true], 1, 36)); // the rest through disk
        assert!(!whole_on_gpu(None, &[], 0, 36));
        assert!(!whole_on_gpu(Some(0..36), &[], 0, 36));
    }
}
