//! Where a node of fixed layers (`serve --layers`, `--experts`, `--helper`) reads its
//! weights: a GGUF the person gave (`--model`), or the pieces of its share of the model
//! in the piece store, the way an automatic node holds them (from an exact local GGUF if
//! there is one, else from the network or the mirrors, range by range).

use std::collections::BTreeSet;
use std::path::PathBuf;

use anyhow::{Context, Result};
use iamule_model::{GgufFile, Layout, ModelConfig, PieceId, TensorSource};
use iamule_net::{Holdings, Tramo};

use crate::Share;
use crate::choose;
use crate::client::ensure_pieces;
use crate::store::{PieceStore, StoreSource};

pub enum Weights {
    /// The GGUF the person gave: all of it is on disk.
    File(PathBuf),
    /// The pieces of the model's store; only those of the share are ever fetched.
    Pieces { store: PieceStore, layout: Layout },
}

impl Weights {
    /// The pieces of `store`, whose headers (and so its layout) come from an exact
    /// local copy or the network.
    pub fn pieces(store: PieceStore) -> Result<Self> {
        let layout = store.manifest().layout(&store.headers()?)?;
        Ok(Self::Pieces { store, layout })
    }

    pub fn config(&self) -> Result<ModelConfig> {
        match self {
            Self::File(path) => ModelConfig::read(path),
            Self::Pieces { layout, .. } => ModelConfig::from_metadata(&layout.metadata),
        }
    }

    /// Makes sure `share` can be read: for pieces, the ones it needs are in the store,
    /// downloaded after a question unless `assume_yes`. `false` if the person declined.
    pub fn prepare(&self, share: &Share, assume_yes: bool) -> Result<bool> {
        match self {
            Self::File(_) => Ok(true),
            Self::Pieces { store, layout } => {
                let ids: Vec<PieceId> = pieces_of(layout, share).into_iter().collect();
                ensure_pieces(store, &ids, "the pieces of its layers", assume_yes)
            }
        }
    }

    /// The pieces a node holding `share` reads, and their layout; `None` for a GGUF
    /// file, which is not cut in pieces.
    pub fn reading(&self, share: &Share) -> Option<(&Layout, BTreeSet<PieceId>)> {
        match self {
            Self::File(_) => None,
            Self::Pieces { layout, .. } => Some((layout, pieces_of(layout, share))),
        }
    }

    pub fn source(&self) -> Result<Box<dyn TensorSource + '_>> {
        Ok(match self {
            Self::File(path) => Box::new(GgufFile::open(path).context("opening the model")?),
            Self::Pieces { store, layout } => Box::new(StoreSource::new(store, layout)),
        })
    }
}

/// What a node holding `share` reads: the trunk of its layers (not a helper's) and
/// their experts. Neither the embedding nor the output head: a node of the trunk loads
/// them off (`StageSpec::embed` and `head` are false), the client keeps those.
fn pieces_of(layout: &Layout, share: &Share) -> std::collections::BTreeSet<PieceId> {
    let held = Holdings {
        tramos: vec![Tramo {
            layers: share.layers.start as u32..share.layers.end as u32,
            trunk: !share.helper,
            experts: share.experts.clone(),
        }],
        ..Default::default()
    };
    choose::pieces(layout, &held)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::manifest::{Manifest, SourceFormat, SourceSpec, generate};
    use crate::testserver::Server;
    use iamule_model::testing;
    use sha2::{Digest, Sha256};

    /// The tiny model behind a range server, and its store.
    fn online(dir: &tempfile::TempDir) -> (Server, PieceStore, Vec<u8>) {
        let bytes = testing::tiny_moe_gguf_of(6);
        let path = dir.path().join("tiny.gguf");
        std::fs::write(&path, &bytes).unwrap();
        let sha: String = Sha256::digest(&bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        let spec = SourceSpec {
            path: &path,
            format: SourceFormat::Gguf,
            url: String::new(),
            name: String::new(),
            sha256: sha,
        };
        let mut manifest = generate("tiny", &[spec]).unwrap();
        let server = Server::start(bytes.clone());
        manifest.files[0].url = server.url.clone();
        let manifest: &'static Manifest = Box::leak(Box::new(manifest));
        let store = PieceStore::open(dir.path().join("pieces"), manifest).unwrap();
        (server, store, bytes)
    }

    fn share(layers: std::ops::Range<usize>, helper: bool) -> Share {
        Share {
            layers,
            experts: 0..testing::TINY_EXPERTS,
            helper,
        }
    }

    #[test]
    fn a_partial_share_downloads_only_its_pieces() {
        let dir = tempfile::tempdir().unwrap();
        let (server, store, bytes) = online(&dir);
        let file_len = bytes.len();
        let weights = Weights::pieces(store).unwrap();
        let Weights::Pieces { store, layout } = &weights else {
            unreachable!()
        };
        let first = share(0..1, false);
        assert!(weights.prepare(&first, true).unwrap());

        let wanted = pieces_of(layout, &first);
        assert!(wanted.contains(&PieceId::Trunk(0)));
        assert!(!wanted.contains(&PieceId::Trunk(1)));
        assert!(!wanted.contains(&PieceId::Ends));
        for id in layout.pieces.keys() {
            assert_eq!(store.has(id), wanted.contains(id), "{}", id.key());
        }
        // Headers and one layer's pieces: well short of the file.
        assert!(
            (server.sent() as usize) < file_len,
            "{} of {file_len} bytes requested",
            server.sent()
        );

        // The stage of that share loads from those pieces alone.
        let config = weights.config().unwrap();
        let spec = iamule_model::StageSpec {
            layers: 0..1,
            embed: false,
            head: false,
            experts: 0..config.expert_count as u32,
        };
        iamule_model::Stage::load(
            &mut *weights.source().unwrap(),
            spec,
            &candle_core::Device::Cpu,
        )
        .unwrap();
    }

    #[test]
    fn a_helper_holds_only_experts() {
        let dir = tempfile::tempdir().unwrap();
        let (_server, store, _) = online(&dir);
        let weights = Weights::pieces(store).unwrap();
        let Weights::Pieces { layout, .. } = &weights else {
            unreachable!()
        };
        let wanted = pieces_of(layout, &share(1..2, true));
        assert!(!wanted.is_empty());
        assert!(
            wanted
                .iter()
                .all(|id| matches!(id, PieceId::Expert { layer: 1, .. }))
        );
    }

    /// Every piece of `layer` the model has: its trunk and its experts.
    fn layer_pieces(layout: &Layout, layer: u32) -> std::collections::BTreeSet<PieceId> {
        let of = |id: &PieceId| match id {
            PieceId::Trunk(l) | PieceId::Expert { layer: l, .. } => *l == layer,
            _ => false,
        };
        layout.pieces.keys().copied().filter(of).collect()
    }

    #[test]
    fn the_last_layers_share_asks_for_exactly_its_pieces() {
        let dir = tempfile::tempdir().unwrap();
        let (server, store, bytes) = online(&dir);
        let weights = Weights::pieces(store).unwrap();
        let Weights::Pieces { store, layout } = &weights else {
            unreachable!()
        };
        let last = share(5..6, false);
        let wanted = pieces_of(layout, &last);
        assert_eq!(wanted, layer_pieces(layout, 5));
        assert!(wanted.len() > 1, "a trunk and its experts");
        assert!(weights.prepare(&last, true).unwrap());
        for id in layout.pieces.keys() {
            assert_eq!(store.has(id), wanted.contains(id), "{}", id.key());
        }
        assert!((server.sent() as usize) < bytes.len());
    }

    #[test]
    fn an_exact_local_copy_serves_a_share_without_the_network() {
        let dir = tempfile::tempdir().unwrap();
        let (server, store, bytes) = online(&dir);
        let root = crate::local_gguf::library_with(&bytes);
        crate::local_gguf::with_root(root.path(), || {
            let weights = Weights::pieces(store).unwrap();
            let Weights::Pieces { store, layout } = &weights else {
                unreachable!()
            };
            let last = share(5..6, false);
            // Nothing to ask the person: the pieces are read from the local file.
            assert!(weights.prepare(&last, false).unwrap());
            for id in pieces_of(layout, &last) {
                assert!(store.has(&id), "{}", id.key());
            }
            assert_eq!(store.disk_bytes(), 0, "the pieces are read from the file");
        });
        assert_eq!(server.sent(), 0, "the server was never asked");
    }

    #[test]
    fn a_given_file_loads_its_share_as_it_is() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tiny.gguf");
        std::fs::write(&path, testing::tiny_moe_gguf_of(6)).unwrap();
        let weights = Weights::File(path);
        let config = weights.config().unwrap();
        assert_eq!(config.trunk_len(), 6);
        // Nothing to fetch, whatever the share.
        assert!(weights.prepare(&share(5..6, false), false).unwrap());
        let spec = iamule_model::StageSpec {
            layers: 5..6,
            embed: false,
            head: false,
            experts: 0..config.expert_count as u32,
        };
        iamule_model::Stage::load(
            &mut *weights.source().unwrap(),
            spec,
            &candle_core::Device::Cpu,
        )
        .unwrap();
    }
}
