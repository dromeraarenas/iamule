//! How far a load of weights has got, for the startup screen: the bytes of the tensors
//! read, of those the load has to read.

use std::collections::{BTreeSet, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use anyhow::Result;
use candle_core::quantized::{QTensor, gguf_file};
use iamule_control::LoadProgress;
use iamule_model::{Layout, PieceId, RowReader, RowTable, TensorSource};

/// The least between two reports of one load (none in tests, whose models are tiny).
const EVERY: Duration = Duration::from_millis(if cfg!(test) { 0 } else { 500 });

/// Before this long, and a twentieth of the bytes, the rate says nothing of what is left.
const ESTIMATE_AFTER: Duration = Duration::from_secs(2);

/// A source that tells how much of a load it has read. Each tensor counts once, however
/// often it is read, so what it tells never goes back nor past the total.
pub(crate) struct Counted<'a> {
    inner: Box<dyn TensorSource + 'a>,
    /// Bytes of each tensor (or expert's slice of one) not read yet.
    unread: HashMap<(String, Option<u32>), u64>,
    done: u64,
    total: u64,
    started: Instant,
    told: Instant,
    tell: &'a mut dyn FnMut(LoadProgress),
}

impl<'a> Counted<'a> {
    /// `inner`, from which a load reads the pieces `reading` of `layout`. Says at once
    /// that nothing of them is read yet; says nothing at all with no bytes to read.
    pub(crate) fn new(
        inner: Box<dyn TensorSource + 'a>,
        layout: &Layout,
        reading: &BTreeSet<PieceId>,
        tell: &'a mut dyn FnMut(LoadProgress),
    ) -> Self {
        let mut unread = HashMap::new();
        let mut total = 0;
        for id in reading {
            let expert = match id {
                PieceId::Expert { expert, .. } => Some(*expert),
                _ => None,
            };
            for slice in layout.pieces.get(id).into_iter().flatten() {
                *unread.entry((slice.name.clone(), expert)).or_default() += slice.range.len;
                total += slice.range.len;
            }
        }
        if total > 0 {
            tell(LoadProgress {
                done: 0,
                total,
                eta_secs: None,
            });
        }
        let now = Instant::now();
        Self {
            inner,
            unread,
            done: 0,
            total,
            started: now,
            told: now,
            tell,
        }
    }

    fn read(&mut self, name: &str, expert: Option<u32>) {
        let Some(bytes) = self.unread.remove(&(name.to_owned(), expert)) else {
            return;
        };
        self.done += bytes;
        if self.done == self.total || self.told.elapsed() >= EVERY {
            self.told = Instant::now();
            (self.tell)(LoadProgress {
                done: self.done,
                total: self.total,
                eta_secs: eta(self.done, self.total, self.started.elapsed()),
            });
        }
    }
}

/// The seconds left at the rate so far; `None` while that says nothing.
fn eta(done: u64, total: u64, elapsed: Duration) -> Option<u64> {
    if elapsed < ESTIMATE_AFTER || done < total / 20 || done == 0 || done >= total {
        return None;
    }
    Some((elapsed.as_secs_f64() * (total - done) as f64 / done as f64).ceil() as u64)
}

impl TensorSource for Counted<'_> {
    fn tensor(&mut self, name: &str) -> Result<QTensor> {
        let tensor = self.inner.tensor(name)?;
        self.read(name, None);
        Ok(tensor)
    }

    fn expert(&mut self, name: &str, expert: u32) -> Result<QTensor> {
        let tensor = self.inner.expert(name, expert)?;
        self.read(name, Some(expert));
        Ok(tensor)
    }

    fn metadata(&self) -> &HashMap<String, gguf_file::Value> {
        self.inner.metadata()
    }

    fn has(&self, name: &str) -> bool {
        self.inner.has(name)
    }

    fn row_reader(&mut self, name: &str) -> Result<Option<Box<dyn RowReader>>> {
        self.inner.row_reader(name)
    }

    fn row_table(&mut self, name: &str) -> Result<std::sync::Arc<dyn RowTable>> {
        self.inner.row_table(name)
    }
}

/// How far a load in several parts has got, told by who loads and read by whoever waits
/// for it.
#[derive(Default)]
pub(crate) struct ReadSoFar {
    done: AtomicU64,
    total: AtomicU64,
}

impl ReadSoFar {
    /// A load of `total` bytes starts.
    pub(crate) fn start(&self, total: u64) {
        self.done.store(0, Ordering::Relaxed);
        self.total.store(total, Ordering::Relaxed);
    }

    /// `done` bytes are read. A part read twice does not take it back.
    pub(crate) fn at(&self, done: u64) {
        self.done.fetch_max(done, Ordering::Relaxed);
    }

    /// Of a hundred; never all of it, since what is read has yet to be made ready.
    /// `None` before the size of the load is known.
    pub(crate) fn percent(&self) -> Option<u64> {
        let total = self.total.load(Ordering::Relaxed);
        let done = self.done.load(Ordering::Relaxed);
        (total > 0).then(|| (done.saturating_mul(100) / total).min(99))
    }
}

/// A source that tells the bytes of the tensors read from it so far.
pub(crate) struct Telling<'a, S> {
    inner: S,
    done: u64,
    tell: &'a mut dyn FnMut(u64),
}

impl<'a, S: TensorSource> Telling<'a, S> {
    pub(crate) fn new(inner: S, tell: &'a mut dyn FnMut(u64)) -> Self {
        Self {
            inner,
            done: 0,
            tell,
        }
    }

    fn read(&mut self, tensor: QTensor) -> QTensor {
        self.done += tensor.storage_size_in_bytes() as u64;
        (self.tell)(self.done);
        tensor
    }
}

impl<S: TensorSource> TensorSource for Telling<'_, S> {
    fn tensor(&mut self, name: &str) -> Result<QTensor> {
        let tensor = self.inner.tensor(name)?;
        Ok(self.read(tensor))
    }

    fn expert(&mut self, name: &str, expert: u32) -> Result<QTensor> {
        let tensor = self.inner.expert(name, expert)?;
        Ok(self.read(tensor))
    }

    fn metadata(&self) -> &HashMap<String, gguf_file::Value> {
        self.inner.metadata()
    }

    fn has(&self, name: &str) -> bool {
        self.inner.has(name)
    }

    fn row_reader(&mut self, name: &str) -> Result<Option<Box<dyn RowReader>>> {
        self.inner.row_reader(name)
    }

    fn row_table(&mut self, name: &str) -> Result<std::sync::Arc<dyn RowTable>> {
        self.inner.row_table(name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_load_in_parts_tells_a_percentage_that_never_goes_back() {
        let read = ReadSoFar::default();
        assert_eq!(read.percent(), None, "its size is not known");
        read.start(200);
        assert_eq!(read.percent(), Some(0));
        read.at(90);
        read.at(40);
        assert_eq!(read.percent(), Some(45));
        read.at(200);
        assert_eq!(read.percent(), Some(99), "read is not ready");
        read.start(100);
        assert_eq!(read.percent(), Some(0), "another load");
    }

    #[test]
    fn a_time_left_is_told_only_from_enough_of_the_load() {
        let after = Duration::from_secs(4);
        assert_eq!(eta(250, 1000, after), Some(12));
        assert_eq!(
            eta(999, 1000, after),
            Some(1),
            "never zero while bytes remain"
        );
        assert_eq!(eta(250, 1000, Duration::from_secs(1)), None, "too soon");
        assert_eq!(eta(40, 1000, after), None, "too little");
        assert_eq!(eta(0, 1000, after), None);
        assert_eq!(eta(1000, 1000, after), None);
    }
}
