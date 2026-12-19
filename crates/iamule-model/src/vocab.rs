//! A draft vocabulary: the token ids a draft may propose, calibrated on what
//! the big model itself writes. A draft's LM head cut down to them costs a
//! fraction of the whole one; a token outside them is never proposed, and the
//! big model, which checks every draft token, writes it as always: the text
//! does not change.

use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use anyhow::{Result, ensure};

/// The first bytes of a draft vocabulary's file; the version is in them.
const MAGIC: &[u8; 8] = b"IAMDV001";

/// Token ids, ascending, each once; a multiple of 8 of them, so a head cut
/// to them takes the CPU's packed kernels as a whole head does (Qwen3's
/// 151,936 tokens and GLM-4.7-Flash's 154,880 are multiples of 8 too).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DraftVocab(Arc<[u32]>);

impl DraftVocab {
    /// `ids` in any order, repeats dropped.
    pub fn new(mut ids: Vec<u32>) -> Result<Self> {
        ids.sort_unstable();
        ids.dedup();
        ensure!(
            !ids.is_empty() && ids.len().is_multiple_of(8),
            "a draft vocabulary takes a multiple of 8 token ids, not {}",
            ids.len()
        );
        Ok(Self(ids.into()))
    }

    /// `size` ids: those of `always`, then the most frequent of `counts` (how
    /// often each token came in the big model's answers), then the lowest ids
    /// not yet in: a BPE vocabulary numbers its commonest pieces first.
    pub fn calibrated(counts: &HashMap<u32, u64>, always: &[u32], size: usize) -> Result<Self> {
        let mut ids: BTreeSet<u32> = always.iter().copied().collect();
        ensure!(
            ids.len() <= size,
            "{} ids must always be in, more than the {size} of the vocabulary",
            ids.len()
        );
        let mut seen: Vec<(u32, u64)> = counts.iter().map(|(&id, &n)| (id, n)).collect();
        seen.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        for (id, _) in seen {
            if ids.len() == size {
                break;
            }
            ids.insert(id);
        }
        let mut next = 0;
        while ids.len() < size {
            ids.insert(next);
            next += 1;
        }
        Self::new(ids.into_iter().collect())
    }

    /// A vocabulary as [`DraftVocab::to_bytes`] wrote it.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        ensure!(
            bytes.len() >= 12 && bytes[..8] == MAGIC[..],
            "not a draft vocabulary"
        );
        let count = u32::from_le_bytes(bytes[8..12].try_into()?) as usize;
        ensure!(
            bytes.len() == 12 + 4 * count,
            "a draft vocabulary of {count} ids takes {} bytes, not {}",
            12 + 4 * count,
            bytes.len()
        );
        let ids: Vec<u32> = bytes[12..]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b))
            .collect();
        ensure!(
            ids.windows(2).all(|w| w[0] < w[1]),
            "the ids of a draft vocabulary go up, each once"
        );
        Self::new(ids)
    }

    /// `IAMDV001`, the number of ids and the ids, each a little-endian u32.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut bytes = MAGIC.to_vec();
        bytes.extend((self.0.len() as u32).to_le_bytes());
        for id in self.0.iter() {
            bytes.extend(id.to_le_bytes());
        }
        bytes
    }

    pub fn ids(&self) -> &[u32] {
        &self.0
    }

    pub fn contains(&self, id: u32) -> bool {
        self.0.binary_search(&id).is_ok()
    }

    /// The share of `tokens` it holds; 1 for none.
    pub fn coverage(&self, tokens: &[u32]) -> f64 {
        if tokens.is_empty() {
            return 1.0;
        }
        let held = tokens.iter().filter(|&&t| self.contains(t)).count();
        held as f64 / tokens.len() as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_draft_vocabulary_round_trips_through_its_bytes() {
        let vocab = DraftVocab::new((0..16).map(|i| i * 3).collect()).unwrap();
        let bytes = vocab.to_bytes();
        assert_eq!(bytes.len(), 12 + 4 * 16);
        assert_eq!(&bytes[..8], b"IAMDV001");
        assert_eq!(DraftVocab::from_bytes(&bytes).unwrap(), vocab);
    }

    #[test]
    fn a_draft_vocabulary_is_sorted_once_and_by_eights() {
        let vocab = DraftVocab::new(vec![8, 1, 1, 5, 3, 7, 2, 4, 6]).unwrap();
        assert_eq!(vocab.ids(), [1, 2, 3, 4, 5, 6, 7, 8]);
        assert!(DraftVocab::new(vec![]).is_err());
        assert!(DraftVocab::new((0..7).collect()).is_err());
        assert!(DraftVocab::new((1..=9).collect()).is_err());
    }

    #[test]
    fn a_damaged_draft_vocabulary_is_refused() {
        let good = DraftVocab::new((0..8).collect()).unwrap();
        let mut bytes = good.to_bytes();
        bytes[0] = b'2';
        assert!(DraftVocab::from_bytes(&bytes).is_err());
        bytes = good.to_bytes();
        bytes.pop();
        assert!(DraftVocab::from_bytes(&bytes).is_err());
        let mut bytes = MAGIC.to_vec();
        bytes.extend(8u32.to_le_bytes());
        for id in [0u32, 1, 2, 3, 4, 5, 7, 6] {
            bytes.extend(id.to_le_bytes());
        }
        assert!(DraftVocab::from_bytes(&bytes).is_err());
    }

    #[test]
    fn calibration_takes_the_always_ones_then_the_frequent_then_the_lowest() {
        let counts = HashMap::from([(100, 5), (7, 9), (50, 9), (3, 1)]);
        let vocab = DraftVocab::calibrated(&counts, &[200], 8).unwrap();
        assert_eq!(vocab.ids(), [0, 1, 2, 3, 7, 50, 100, 200]);
    }

    #[test]
    fn calibration_keeps_the_most_frequent_when_too_many_are_seen() {
        let counts = (0..20).map(|i| (i, i as u64)).collect();
        let vocab = DraftVocab::calibrated(&counts, &[], 8).unwrap();
        assert_eq!(vocab.ids(), [12, 13, 14, 15, 16, 17, 18, 19]);
    }

    #[test]
    fn too_many_always_ids_are_refused() {
        assert!(DraftVocab::calibrated(&HashMap::new(), &(0..16).collect::<Vec<_>>(), 8).is_err());
    }

    #[test]
    fn coverage_counts_the_tokens_it_holds() {
        let vocab = DraftVocab::new((0..8).collect()).unwrap();
        assert_eq!(vocab.coverage(&[1, 2, 9, 10]), 0.5);
        assert_eq!(vocab.coverage(&[]), 1.0);
        assert!(vocab.contains(7));
        assert!(!vocab.contains(8));
    }
}
