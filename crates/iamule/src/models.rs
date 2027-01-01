//! The models IAMule knows about, and fetching them on first use.
//!
//! Every file is pinned by size and SHA-256, so it does not matter where the
//! bytes come from: a download that does not match is discarded.

use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use sha2::{Digest, Sha256};

use crate::transfers::{
    self, BadChecksum, Exhausted, Kind, Origin, Purpose, StopReason, Transfer, Why,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelFile<'a> {
    pub name: &'a str,
    pub url: &'a str,
    pub size: u64,
    pub sha256: &'a str,
}

/// The dense model a fixed share of `serve` and `bench` take by default.
pub const TARGET: ModelFile = ModelFile {
    name: "Qwen3-4B-Q4_K_M.gguf",
    url: "https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf",
    size: 2_497_280_256,
    sha256: "7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5",
};

/// The small model clients draft with.
pub const DRAFT: ModelFile = ModelFile {
    name: "Qwen3-0.6B-Q8_0.gguf",
    url: "https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf",
    size: 639_446_688,
    sha256: "9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031",
};

/// Qwen3-14B: the middle rung of the ladder (dense, 40 layers, Qwen's tokenizer
/// and 0.6B draft).
pub const QWEN3_14B: ModelFile = ModelFile {
    name: "Qwen3-14B-Q4_K_M.gguf",
    url: "https://huggingface.co/Qwen/Qwen3-14B-GGUF/resolve/main/Qwen3-14B-Q4_K_M.gguf",
    size: 9_001_752_960,
    sha256: "500a8806e85ee9c83f3ae08420295592451379b4f8cf2d0f41c15dffeb6b81f0",
};

/// The mixture-of-experts model the distributed-experts work is tested against.
pub const QWEN3_30B_A3B: ModelFile = ModelFile {
    name: "Qwen3-30B-A3B-Q4_K_M.gguf",
    url: "https://huggingface.co/Qwen/Qwen3-30B-A3B-GGUF/resolve/main/Qwen3-30B-A3B-Q4_K_M.gguf",
    size: 18_556_685_824,
    sha256: "0d003f6662faee786ed5da3e31b29c978de5ae5d275c8794c606a7f3c01aa8f5",
};

/// Qwen3-4B-Instruct-2507: 262,144 tokens of context, no thinking. Qwen does
/// not publish GGUF files of the 2507 models; these are unsloth's, pinned by
/// size and SHA-256 like every file.
pub const QWEN3_4B_2507: ModelFile = ModelFile {
    name: "Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
    url: "https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/main/Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
    size: 2_497_281_120,
    sha256: "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597",
};

/// Qwen3-30B-A3B-Instruct-2507: the mixture of experts with 262,144 tokens of
/// context, no thinking (unsloth's GGUF, as above).
pub const QWEN3_30B_A3B_2507: ModelFile = ModelFile {
    name: "Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf",
    url: "https://huggingface.co/unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF/resolve/main/Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf",
    size: 18_556_686_752,
    sha256: "6c997b8af17debdfb01d890214400ccbab00db6acc0ba8da5de1cc906c4774d0",
};

/// GLM-4.7-Flash: a 30B mixture of experts with MLA attention and 202,752
/// tokens of context (unsloth's GGUF, pinned like every file).
pub const GLM_4_7_FLASH: ModelFile = ModelFile {
    name: "GLM-4.7-Flash-Q4_K_M.gguf",
    url: "https://huggingface.co/unsloth/GLM-4.7-Flash-GGUF/resolve/main/GLM-4.7-Flash-Q4_K_M.gguf",
    size: 18_312_339_808,
    sha256: "29837ed2c0fc5f51981adf8ac8083fcf80743c598381f13e9f06cbad0498b174",
};

/// The last chunk of GLM-4.7-Flash's original safetensors: it holds the MTP layer
/// (`model.layers.47.*`), which the GGUF lacks. Only that layer is used.
pub const GLM_MTP: ModelFile = ModelFile {
    name: "GLM-4.7-Flash-mtp-00048-of-00048.safetensors",
    url: "https://huggingface.co/zai-org/GLM-4.7-Flash/resolve/main/model-00048-of-00048.safetensors",
    size: 1_287_438_264,
    sha256: "35fff90a30ca808d86dc24f9e3eda119832ab69fb1f88ae4cccfbf0e5ee409a1",
};

/// The tokenizer of GLM-4.7-Flash. Its name differs from [`TOKENIZER`]'s so
/// both can live in the same directory.
pub const GLM_TOKENIZER: ModelFile = ModelFile {
    name: "GLM-4.7-Flash-tokenizer.json",
    url: "https://huggingface.co/zai-org/GLM-4.7-Flash/resolve/main/tokenizer.json",
    size: 20_217_442,
    sha256: "19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d",
};

/// GLM-4.5-Air comes in two GGUFs: the trunk and the MTP block are split across them.
pub const GLM45_AIR_1: ModelFile = ModelFile {
    name: "GLM-4.5-Air-Q4_K_M-00001-of-00002.gguf",
    url: "https://huggingface.co/unsloth/GLM-4.5-Air-GGUF/resolve/main/Q4_K_M/GLM-4.5-Air-Q4_K_M-00001-of-00002.gguf",
    size: 50_000_746_752,
    sha256: "3e7e5d25a6db33b7c90f8c5203d6f490d6c0a4f04a46f228af0e33727db5df5e",
};

pub const GLM45_AIR_2: ModelFile = ModelFile {
    name: "GLM-4.5-Air-Q4_K_M-00002-of-00002.gguf",
    url: "https://huggingface.co/unsloth/GLM-4.5-Air-GGUF/resolve/main/Q4_K_M/GLM-4.5-Air-Q4_K_M-00002-of-00002.gguf",
    size: 22_975_001_632,
    sha256: "ac6e50523d45c53faf3bf72d8fe109f3dd54bc6abe98a7773a3636112ead82a6",
};

/// The last original safetensors shard: its `model.layers.46.*` is the MTP layer.
pub const GLM45_AIR_MTP: ModelFile = ModelFile {
    name: "GLM-4.5-Air-mtp-00047-of-00047.safetensors",
    url: "https://huggingface.co/zai-org/GLM-4.5-Air/resolve/main/model-00047-of-00047.safetensors",
    size: 4_750_169_496,
    sha256: "fd077dc9b9e37b276df529f84227c59c3477f03c53b2538f2bccb2c9806e7c96",
};

pub const GLM45_AIR_TOKENIZER: ModelFile = ModelFile {
    name: "GLM-4.5-Air-tokenizer.json",
    url: "https://huggingface.co/zai-org/GLM-4.5-Air/resolve/main/tokenizer.json",
    size: 19_970_699,
    sha256: "9340665016419c825c4bdabbcc9acc43b7ca2c68ce142724afa829abb1be5efd",
};

/// Qwen3.5-35B-A3B: a mixture of experts (256 experts, 8 used and one shared)
/// whose blocks are 30 linear attention and 10 full attention, with 262,144
/// tokens of context and Apache-2.0 (unsloth's GGUF, pinned like every file).
pub const QWEN35_35B_A3B: ModelFile = ModelFile {
    name: "Qwen3.5-35B-A3B-Q4_K_M.gguf",
    url: "https://huggingface.co/unsloth/Qwen3.5-35B-A3B-GGUF/resolve/main/Qwen3.5-35B-A3B-Q4_K_M.gguf",
    size: 22_016_023_168,
    sha256: "3b46d1066bc91cc2d613e3bc22ce691dd77e6f0d33c9060690d24ce6de494375",
};

/// Vision projector for Qwen3.5-35B-A3B (Apache-2.0, unsloth's F16 mmproj).
pub const QWEN35_35B_A3B_MMPROJ: ModelFile = ModelFile {
    name: "Qwen3.5-35B-A3B-mmproj-F16.gguf",
    url: "https://huggingface.co/unsloth/Qwen3.5-35B-A3B-GGUF/resolve/main/mmproj-F16.gguf",
    size: 899_283_648,
    sha256: "a516ab92e8240da4734d68352bdfba84c16e830ee40010b8fac80d69c77272ff",
};

/// The tokenizer of Qwen3.5 (a larger vocabulary than Qwen3's, so its own file).
/// Qwen3.6 publishes the same bytes, so it reuses this file.
pub const QWEN35_TOKENIZER: ModelFile = ModelFile {
    name: "Qwen3.5-35B-A3B-tokenizer.json",
    url: "https://huggingface.co/Qwen/Qwen3.5-35B-A3B/resolve/main/tokenizer.json",
    size: 12_807_982,
    sha256: "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
};

/// Qwen3.6-35B-A3B: the same mixture of experts as Qwen3.5 (256 experts, 8 used
/// and one shared, 30 linear blocks and 10 full-attention blocks, `qwen35moe`)
/// in unsloth's UD-Q4_K_M GGUF. Optional and off the ladder: it does not fit in
/// 15 GB of RAM and publishes no draft.
pub const QWEN36_35B_A3B: ModelFile = ModelFile {
    name: "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
    url: "https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/resolve/main/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
    size: 22_134_528_992,
    sha256: "ac0e2c1189e055faa36eff361580e79c5bd6f8e76bffb4ce547f167d53e31a61",
};

/// Vision projector for Qwen3.6-35B-A3B (Apache-2.0, unsloth's F16 mmproj).
pub const QWEN36_35B_A3B_MMPROJ: ModelFile = ModelFile {
    name: "Qwen3.6-35B-A3B-mmproj-F16.gguf",
    url: "https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/resolve/main/mmproj-F16.gguf",
    size: 899_283_680,
    sha256: "8971ee4f331ff0a4c609374f32984b3d4e6dc086c0aa35f1d637fad1829e887f",
};

/// Qwen3.5-0.8B: a dense model whose blocks are 18 linear attention and 6 full
/// attention ones (24 in groups of three plus one), with 262,144 tokens of
/// context and Apache-2.0 (unsloth's GGUF, pinned like every file). At 533 MB
/// it is the smallest model of the catalogue.
pub const QWEN35_0_8B: ModelFile = ModelFile {
    name: "Qwen3.5-0.8B-Q4_K_M.gguf",
    url: "https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/resolve/main/Qwen3.5-0.8B-Q4_K_M.gguf",
    size: 532_517_120,
    sha256: "bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517",
};

/// Vision projector for Qwen3.5-0.8B (Apache-2.0, unsloth's F16 mmproj).
pub const QWEN35_0_8B_MMPROJ: ModelFile = ModelFile {
    name: "Qwen3.5-0.8B-mmproj-F16.gguf",
    url: "https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/resolve/main/mmproj-F16.gguf",
    size: 204_987_232,
    sha256: "56e4c6cfe73b0c82e3e82bc518d7591997e61d81f723fc41a586f4fa69ea2453",
};

/// Qwen3.5-2B: the same dense geometry as the 0.8B (18 linear and 6 full
/// attention blocks) with wider tensors, in unsloth's Q4_K_M GGUF.
pub const QWEN35_2B: ModelFile = ModelFile {
    name: "Qwen3.5-2B-Q4_K_M.gguf",
    url: "https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/Qwen3.5-2B-Q4_K_M.gguf",
    size: 1_280_835_840,
    sha256: "aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223",
};

/// Vision projector for Qwen3.5-2B (Apache-2.0, unsloth's F16 mmproj).
pub const QWEN35_2B_MMPROJ: ModelFile = ModelFile {
    name: "Qwen3.5-2B-mmproj-F16.gguf",
    url: "https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/mmproj-F16.gguf",
    size: 668_227_264,
    sha256: "7035e9cb8d7c6a9681d07eef9a364783e86ea4cd73faab2eabb4f43a101830c7",
};

/// Qwen3.5-4B: a dense model whose blocks are 24 linear attention and 8 full
/// attention ones (32 in groups of three plus one), with 262,144 tokens of
/// context and Apache-2.0 (unsloth's GGUF, pinned like every file).
pub const QWEN35_4B: ModelFile = ModelFile {
    name: "Qwen3.5-4B-Q4_K_M.gguf",
    url: "https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/main/Qwen3.5-4B-Q4_K_M.gguf",
    size: 2_740_937_888,
    sha256: "00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4",
};

/// Vision projector for Qwen3.5-4B (Apache-2.0, unsloth's F16 mmproj).
pub const QWEN35_4B_MMPROJ: ModelFile = ModelFile {
    name: "Qwen3.5-4B-mmproj-F16.gguf",
    url: "https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/main/mmproj-F16.gguf",
    size: 672_423_616,
    sha256: "cd88edcf8d031894960bb0c9c5b9b7e1fea6ebee02b9f7ce925a00d12891f864",
};

/// Qwen3.5-9B: the same dense geometry as the 4B (24 linear and 8 full
/// attention blocks) with wider tensors, in unsloth's Q4_K_M GGUF.
pub const QWEN35_9B: ModelFile = ModelFile {
    name: "Qwen3.5-9B-Q4_K_M.gguf",
    url: "https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/resolve/main/Qwen3.5-9B-Q4_K_M.gguf",
    size: 5_680_522_464,
    sha256: "03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8",
};

/// Vision projector for Qwen3.5-9B (Apache-2.0, unsloth's F16 mmproj).
pub const QWEN35_9B_MMPROJ: ModelFile = ModelFile {
    name: "Qwen3.5-9B-mmproj-F16.gguf",
    url: "https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/resolve/main/mmproj-F16.gguf",
    size: 918_166_080,
    sha256: "f70dc3509053962b0d0d3ee8a7eacebf5d60aa560cad78254ae8698516ae029f",
};

/// SenseNova-Loop-9B: a dense Qwen3.5-style model (linear and full attention in
/// groups of four) whose blocks 4..28 run twice with a two-stream mHC residual:
/// 56 logical layers over 32 physical blocks, Apache-2.0, in the authors' Q4_K_M.
pub const SENSENOVA_LOOP_9B: ModelFile = ModelFile {
    name: "SenseNova-Loop-9B-Q4_K_M.gguf",
    url: "https://huggingface.co/sensenova/SenseNova-Loop-9B-GGUF/resolve/main/SenseNova-Loop-9B-Q4_K_M.gguf",
    size: 5_818_631_168,
    sha256: "e3b64397ee6f0280004e7c7842df6a49135bdd1497c8bf13b1cf8aaa35fd7e80",
};

/// Vision projector for SenseNova-Loop-9B (Apache-2.0, authors' F16 mmproj).
pub const SENSENOVA_LOOP_9B_MMPROJ: ModelFile = ModelFile {
    name: "mmproj-SenseNova-Loop-9B-F16.gguf",
    url: "https://huggingface.co/sensenova/SenseNova-Loop-9B-GGUF/resolve/main/mmproj-SenseNova-Loop-9B-F16.gguf",
    size: 918_165_984,
    sha256: "1bb6afd085020f555b3dca73b6d2139f3a7b28455228b0f07285d0f0ebc61481",
};

/// Qwen3.8-27B: a dense model whose blocks are 48 linear attention and 16 full
/// attention ones (64 in groups of three plus one), with 262,144 tokens of
/// context and Apache-2.0 (bartowski's GGUF, pinned like every file). At 17.4 GB
/// it fits neither in 8 GB of VRAM nor in 15 GB of RAM, so it stays opt-in.
pub const QWEN38_27B: ModelFile = ModelFile {
    // bartowski's Q4_K_M, not unsloth's UD-Q4_K_M: the UD one quantizes 142
    // tensors with IQ4_XS and a few with IQ4_NL/IQ3_S, which candle cannot
    // read ("unknown dtype"), while this one stays on standard types
    // (q4_k/q5_k/q6_k/q8_0/f32, q4_0 for the MTP block).
    name: "Qwen3.8-27B-Q4_K_M.gguf",
    url: "https://huggingface.co/bartowski/Qwen3.8-27B-GGUF/resolve/main/Qwen3.8-27B-Q4_K_M.gguf",
    size: 17_442_399_968,
    sha256: "880a52af8317974f7b4b064a6bc29ff49e188b91aa218e08eea3078b6b1cc673",
};

/// Vision projector for Qwen3.8-27B (Apache-2.0, bartowski's f16 mmproj).
pub const QWEN38_27B_MMPROJ: ModelFile = ModelFile {
    name: "mmproj-Qwen3.8-27B-f16.gguf",
    url: "https://huggingface.co/bartowski/Qwen3.8-27B-GGUF/resolve/main/mmproj-Qwen3.8-27B-f16.gguf",
    size: 927_607_008,
    sha256: "cb0a71fe9b84af2552fc6260acf8e9773a29d115c683aba01c72a7ac537b212b",
};

/// The tokenizer of Qwen3.8 (a larger vocabulary than Qwen3.5's, so its own file).
pub const QWEN38_TOKENIZER: ModelFile = ModelFile {
    name: "Qwen3.8-27B-tokenizer.json",
    url: "https://huggingface.co/Qwen/Qwen3.8-27B/resolve/main/tokenizer.json",
    size: 12_809_320,
    sha256: "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3",
};

/// The MTP layer of Qwen3.5-35B-A3B spans two safetensors shards: the block's
/// attention projections and `mtp.fc.weight` live in shard 13 of 14, and the
/// rest (q/k/v norms, the shared expert, the routed experts and the MTP's own
/// `pre_fc_norm_*` and `norm`) in shard 14. Pinned by size and SHA-256.
pub const QWEN35_35B_A3B_MTP_1: ModelFile = ModelFile {
    name: "Qwen3.5-35B-A3B-mtp-00013-of-00014.safetensors",
    url: "https://huggingface.co/Qwen/Qwen3.5-35B-A3B/resolve/main/model.safetensors-00013-of-00014.safetensors",
    size: 5_367_839_544,
    sha256: "da8cc27a2a99eeba5674bfef03c80b3c4f08edfd839ad319a7702fcaedfd874f",
};

pub const QWEN35_35B_A3B_MTP_2: ModelFile = ModelFile {
    name: "Qwen3.5-35B-A3B-mtp-00014-of-00014.safetensors",
    url: "https://huggingface.co/Qwen/Qwen3.5-35B-A3B/resolve/main/model.safetensors-00014-of-00014.safetensors",
    size: 2_224_764_664,
    sha256: "d5e08a7dd670d7ef8da38e7af29cb8cdf42ecded5dfb2d9fcaf06cae79dfaa41",
};

/// The MTP layer of Qwen3.6-35B-A3B also spans two safetensors shards. The MTP
/// block's attention, `fc` and own norms are in shard 26; the merged experts
/// `mlp.experts.gate_up_proj` is alone in shard 25 (Qwen3.6 merges the routed
/// experts into two tensors). Pinned by size and SHA-256.
pub const QWEN36_35B_A3B_MTP_1: ModelFile = ModelFile {
    name: "Qwen3.6-35B-A3B-mtp-00025-of-00026.safetensors",
    url: "https://huggingface.co/Qwen/Qwen3.6-35B-A3B/resolve/main/model-00025-of-00026.safetensors",
    size: 3_832_888_256,
    sha256: "778e7f76602f05042b69ba7f3ec91f1fdffef390540b16074041c258fb81d154",
};

pub const QWEN36_35B_A3B_MTP_2: ModelFile = ModelFile {
    name: "Qwen3.6-35B-A3B-mtp-00026-of-00026.safetensors",
    url: "https://huggingface.co/Qwen/Qwen3.6-35B-A3B/resolve/main/model-00026-of-00026.safetensors",
    size: 2_231_416_848,
    sha256: "1a97404220077ed3d4182e10385b152004cab608377f50cec9f54a6b8d28b613",
};

/// MiniCPM5-15B-A2.5B: 28 MoE blocks (one dense, then 27 with routed experts),
/// gated GQA and sigmoid routing (openbmb's GGUF, pinned like every file).
pub const MINICPM5_15B_A2_5B: ModelFile = ModelFile {
    name: "MiniCPM5-15B-A2.5B-Q4_K_M.gguf",
    url: "https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Q4_K_M.gguf",
    size: 9_115_883_936,
    sha256: "658e7b698a9ad0a7bd061b9a676a48c5c6acc0cf8bb98e327d6b3c8b306cf523",
};

pub const MINICPM5_TOKENIZER: ModelFile = ModelFile {
    name: "MiniCPM5-15B-A2.5B-tokenizer.json",
    url: "https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B/resolve/main/tokenizer.json",
    size: 9_894_271,
    sha256: "3e065a558a034185fe299917b398685c1facd0169a9eea1e629eb30c171fed81",
};

/// Flint's tokenizer. It has its own file and vocabulary.
pub const FLINT_TOKENIZER: ModelFile = ModelFile {
    name: "Flint-v1.1-tokenizer.json",
    url: "https://huggingface.co/RecursiveSI/flint-v1.1/resolve/main/tokenizer.json",
    size: 10_879_128,
    sha256: "a263cce0b7e2b03f7ee07ce809783ef4b47f160c3f268a4ea1524f638da45b68",
};

/// Flint-v1.1: a 49-layer MoE with two dense blocks, 256 experts, six used per
/// token and one shared expert.
pub const FLINT: ModelFile = ModelFile {
    name: "Flint-v1.1-Q4_K_M.gguf",
    url: "https://huggingface.co/ggml-org/Flint-v1.1-GGUF/resolve/main/Flint-v1.1-Q4_K_M.gguf",
    size: 23_387_911_136,
    sha256: "fc382a81e3be5b848eb2d38e90037ee334ec3f7ffcaaffef2988f858ca09c637",
};

/// Maxwell-V1-Flash's tokenizer (the `maxwell-model/Maxwell-V1-Flash` repository's own file).
pub const MAXWELL_TOKENIZER: ModelFile = ModelFile {
    name: "Maxwell-V1-Flash-tokenizer.json",
    url: "https://huggingface.co/maxwell-model/Maxwell-V1-Flash/resolve/main/tokenizer.json",
    size: 9_664_766,
    sha256: "aa0354a4208d6b778a48b221caae044edb94a43aa896c639b10497948087af20",
};

/// Maxwell-V1-Flash (`maxwell-moe`, Apache-2.0): 36.8B parameters of which 3B are active,
/// 45 blocks with three dense ones, 256 experts (12 used) and one shared expert. Nobody
/// publishes a Q4_K_M; this is the Q8_0 of AtomicChat, whose llama.cpp port defines the format.
pub const MAXWELL_V1_FLASH: ModelFile = ModelFile {
    name: "Maxwell-V1-Flash-Q8_0.gguf",
    url: "https://huggingface.co/AtomicChat/Maxwell-V1-Flash-GGUF/resolve/main/Maxwell-V1-Flash-Q8_0.gguf",
    size: 38_401_194_144,
    sha256: "95840b5116c6223c9c779b536fed3f586d8e10f303b2f2ff1deeba591a6549ec",
};

/// Raon-1-mini's tokenizer (the `KRAFTON/Raon-1-mini` repository's own file).
pub const RAON_TOKENIZER: ModelFile = ModelFile {
    name: "Raon-1-mini-tokenizer.json",
    url: "https://huggingface.co/KRAFTON/Raon-1-mini/resolve/main/tokenizer.json",
    size: 12_219_054,
    sha256: "47752d33008f5dd7cc91d875f1b798d1f1ad8f6a0e84aac9e67cbb49f9da16af",
};

/// Raon-1-mini (`raon1`, Apache-2.0): 28.8B parameters of which 4.3B are active, 25 blocks
/// (18 of Raon delta attention and 7 of gated latent attention), 128 experts (6 used) and one
/// shared. The official Q4_K_M of KRAFTON.
pub const RAON_1_MINI: ModelFile = ModelFile {
    name: "raon-1-mini-Q4_K_M.gguf",
    url: "https://huggingface.co/KRAFTON/Raon-1-mini-gguf/resolve/main/raon-1-mini-Q4_K_M.gguf",
    size: 19_686_485_760,
    sha256: "38e9910ce20dc2a48b88f017b2348d76a093775550f267ef60f12a8e56e704c8",
};

/// Inkling-2-Mini: 24 blocks, core 6..18 run three times, 128 experts of which
/// 8 fire. The GGUF is one file; the tokenizer is the model's own.
pub const INKLING2_MINI: ModelFile = ModelFile {
    name: "Inkling-2-Mini-UD-Q4_K_M.gguf",
    url: "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/Inkling-2-Mini-UD-Q4_K_M.gguf",
    size: 16_610_544_608,
    sha256: "78fcedcf93c5d1bfe83e225513b71392bb52259be0eaa5f8899c856a2e5834ae",
};

/// Vision projector for Inkling-2-Mini (Apache-2.0, unsloth's F16 mmproj). Not connected yet.
pub const INKLING2_MINI_MMPROJ: ModelFile = ModelFile {
    name: "Inkling-2-Mini-mmproj-F16.gguf",
    url: "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/mmproj-F16.gguf",
    size: 639_348_160,
    sha256: "3bff75ffeb2d6e0371ba7bd42e30d26a7d98aea681fa44b03b5a20891cfa2c5f",
};

pub const INKLING2_TOKENIZER: ModelFile = ModelFile {
    name: "Inkling-2-Mini-tokenizer.json",
    url: "https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/main/tokenizer.json",
    size: 26_178_678,
    sha256: "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6",
};

/// Nanbeige4.3's tokenizer (the `Nanbeige/Nanbeige4.3-33B` repository's own file).
pub const NANBEIGE_TOKENIZER: ModelFile = ModelFile {
    name: "Nanbeige4.3-33B-tokenizer.json",
    url: "https://huggingface.co/Nanbeige/Nanbeige4.3-33B/resolve/main/tokenizer.json",
    size: 18_450_979,
    sha256: "1d858a0fc007f22af6ae18bfa1ae52d30e398aa9cd1ea06e7777176869346a3f",
};

/// Nanbeige4.3-33B (Apache-2.0): a dense `llama` model with 52 blocks and
/// grouped-query attention (56 heads, 8 key/value heads), bartowski's Q4_K_M.
pub const NANBEIGE43_33B: ModelFile = ModelFile {
    name: "Nanbeige4.3-33B-Q4_K_M.gguf",
    url: "https://huggingface.co/bartowski/Nanbeige_Nanbeige4.3-33B-GGUF/resolve/main/Nanbeige_Nanbeige4.3-33B-Q4_K_M.gguf",
    size: 20_788_825_216,
    sha256: "2cef79855ca47ee6571e166db32a07089e34f3cf78e0397b262d124ddb814c37",
};

/// The tokenizer of the three `gemma4` models (Gemma 4 and the Nemotron Bolt
/// models built on it): Google's own file, the same in every repository.
pub const GEMMA4_TOKENIZER: ModelFile = ModelFile {
    name: "gemma-4-tokenizer.json",
    url: "https://huggingface.co/google/gemma-4-26B-A4B-it/resolve/main/tokenizer.json",
    size: 32_169_626,
    sha256: "cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f",
};

/// Gemma 4 26B-A4B (Apache-2.0): 30 layers, 128 experts (8 used) beside a dense
/// feed-forward, 262,144 tokens of context. unsloth's UD-Q4_K_M.
pub const GEMMA4_26B_A4B: ModelFile = ModelFile {
    name: "gemma-4-26B-A4B-it-UD-Q4_K_M.gguf",
    url: "https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/resolve/main/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf",
    size: 16_947_541_728,
    sha256: "f2c28b3dc4776931ac6f879e11f203dec637ea0f14267a86ec8f6165f63f293f",
};

/// Vision projector for Gemma 4 26B A4B (Apache-2.0 under the Gemma 4 terms, unsloth's F16 mmproj). Not connected yet.
pub const GEMMA4_26B_A4B_MMPROJ: ModelFile = ModelFile {
    name: "gemma-4-26B-A4B-it-mmproj-F16.gguf",
    url: "https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/resolve/main/mmproj-F16.gguf",
    size: 1_193_058_784,
    sha256: "418a6d8723067cd712235facbbc5cba6c8fbbd413fc1292d2aace5a027d5a42f",
};

/// NVIDIA Nemotron 3.5 Bolt E4B (openmdw-1.1): `gemma4` with per-layer
/// embeddings and keys shared by its last 18 layers. unsloth's UD-Q4_K_XL.
pub const NEMOTRON_BOLT_E4B: ModelFile = ModelFile {
    name: "NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL.gguf",
    url: "https://huggingface.co/unsloth/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF/resolve/main/NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL.gguf",
    size: 5_060_482_240,
    sha256: "84ff34f5834b929043f5ae74799e8d562d4056998f6a5923ceb44831e8ad84d6",
};

/// Vision projector for Nemotron 3.5 Bolt E4B (OpenMDW-1.1, unsloth's F16 mmproj). Not connected yet.
pub const NEMOTRON_BOLT_E4B_MMPROJ: ModelFile = ModelFile {
    name: "NVIDIA-Nemotron-3.5-Bolt-E4B-mmproj-F16.gguf",
    url: "https://huggingface.co/unsloth/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF/resolve/main/mmproj-F16.gguf",
    size: 990_373_568,
    sha256: "6bc77b7ac2b62cf61bc86757605e45e39f6345373f0a6b76cc5b1ed97f2e233e",
};

/// NVIDIA Nemotron 3.5 Bolt E2B (openmdw-1.1): the smaller one, with the last
/// 20 of its 35 layers sharing keys. unsloth publishes no GGUF of it: this is
/// NVIDIA's own Q4_K_M.
pub const NEMOTRON_BOLT_E2B: ModelFile = ModelFile {
    name: "Nemotron-3.5-Bolt-E2B-Q4_K_M.gguf",
    url: "https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-2GB/resolve/main/Nemotron-3.5-Bolt-E2B-Q4_K_M.gguf",
    size: 4_094_252_352,
    sha256: "ca72b685d193c997f7a118aa00d95bf82b6ca69de7b91e540b4b602ac570c014",
};

/// gpt-oss-20b's tokenizer (o200k_harmony), from OpenAI's repository.
pub const GPT_OSS_TOKENIZER: ModelFile = ModelFile {
    name: "gpt-oss-20b-tokenizer.json",
    url: "https://huggingface.co/openai/gpt-oss-20b/resolve/main/tokenizer.json",
    size: 27_868_174,
    sha256: "0614fe83cadab421296e664e1f48f4261fa8fef6e03e63bb75c20f38e37d07d3",
};

/// gpt-oss-20b (Apache-2.0): a 24-block MoE with 32 experts, four used per
/// token, sliding-window attention on even blocks and attention sinks.
/// ggml-org's GGUF: experts in MXFP4, the rest in Q8_0.
pub const GPT_OSS_20B: ModelFile = ModelFile {
    name: "gpt-oss-20b-MXFP4.gguf",
    url: "https://huggingface.co/ggml-org/gpt-oss-20b-GGUF/resolve/main/gpt-oss-20b-MXFP4.gguf",
    size: 12_109_566_624,
    sha256: "27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901",
};

/// Hy3's tokenizer (the `tencent/Hy3` repository's own file).
pub const HY3_TOKENIZER: ModelFile = ModelFile {
    name: "Hy3-tokenizer.json",
    url: "https://huggingface.co/tencent/Hy3/resolve/main/tokenizer.json",
    size: 9_527_406,
    sha256: "446e0b59cd941637c0ddfd84e12ee1f49480fd12097f86a9d2fec8ebd0c7ff6c",
};

/// Hy3 (Apache-2.0, 299B): 80 blocks of grouped-query attention (one dense, then
/// 79 with 192 experts) plus an MTP block, in five parts of bartowski's Q4_K_M
/// (182 GB). No PC holds it: nodes and clients fetch its pieces.
pub const HY3_1: ModelFile = ModelFile {
    name: "Hy3-Q4_K_M-00001-of-00005.gguf",
    url: "https://huggingface.co/bartowski/Hy3-GGUF/resolve/main/Hy3-Q4_K_M/Hy3-Q4_K_M-00001-of-00005.gguf",
    size: 39_892_779_776,
    sha256: "7a9c538242b0b2593265a60ff5fd0e8c99732380d8e8559109a98bccc18dbbfe",
};

pub const HY3_2: ModelFile = ModelFile {
    name: "Hy3-Q4_K_M-00002-of-00005.gguf",
    url: "https://huggingface.co/bartowski/Hy3-GGUF/resolve/main/Hy3-Q4_K_M/Hy3-Q4_K_M-00002-of-00005.gguf",
    size: 39_891_027_296,
    sha256: "c606247f300bca6c79269acfe5dab24668d80fd0184a77e6ab3bcba3f96fa6e9",
};

pub const HY3_3: ModelFile = ModelFile {
    name: "Hy3-Q4_K_M-00003-of-00005.gguf",
    url: "https://huggingface.co/bartowski/Hy3-GGUF/resolve/main/Hy3-Q4_K_M/Hy3-Q4_K_M-00003-of-00005.gguf",
    size: 39_891_027_296,
    sha256: "1306e7caf4fdd6bc6ae70adb83650ae02e3dfef13198ee93346a77e0ef92d42a",
};

pub const HY3_4: ModelFile = ModelFile {
    name: "Hy3-Q4_K_M-00004-of-00005.gguf",
    url: "https://huggingface.co/bartowski/Hy3-GGUF/resolve/main/Hy3-Q4_K_M/Hy3-Q4_K_M-00004-of-00005.gguf",
    size: 39_533_479_008,
    sha256: "9026fac5306a2c2368c754b4d5f4377e2e116f65e9072d17d984d13846539756",
};

pub const HY3_5: ModelFile = ModelFile {
    name: "Hy3-Q4_K_M-00005-of-00005.gguf",
    url: "https://huggingface.co/bartowski/Hy3-GGUF/resolve/main/Hy3-Q4_K_M/Hy3-Q4_K_M-00005-of-00005.gguf",
    size: 22_949_913_984,
    sha256: "90a1a949c064ff0aacdaf6ef45f69191cc4e160ea69c93225d09c02252993d8a",
};

/// The tokenizer of Nemotron-3.5-Lightning-30B-A3B, from its BF16 repository.
pub const NEMOTRON_LIGHTNING_TOKENIZER: ModelFile = ModelFile {
    name: "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-tokenizer.json",
    url: "https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/resolve/main/tokenizer.json",
    size: 17_077_484,
    sha256: "623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7",
};

/// Nemotron-3.5-Lightning-30B-A3B (OpenMDW-1.1): 52 blocks in the
/// `nemotron_h_moe` layout — 23 Mamba2 blocks, 23 MoE blocks of 128 relu²
/// experts (6 used per position) plus a shared one, and 6 full-attention
/// blocks without RoPE.
pub const NEMOTRON_LIGHTNING_30B_A3B: ModelFile = ModelFile {
    name: "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q4_0.gguf",
    url: "https://huggingface.co/ggml-org/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF/resolve/main/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q4_0.gguf",
    size: 18_898_091_616,
    sha256: "b09a3de2c7459c63590e23f4ddc52670d12dc7c28fd834e71cb6c917423b133b",
};

/// The tokenizer of Nemotron-Labs-Cascade-3-30B-A3B.
pub const NEMOTRON_CASCADE3_TOKENIZER: ModelFile = ModelFile {
    name: "Nemotron-Labs-Cascade-3-30B-A3B-tokenizer.json",
    url: "https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/resolve/main/tokenizer.json",
    size: 17_078_326,
    sha256: "3e2ca77237bf38244493a2cc8259ee308923fe008459f886178a523b981f66f8",
};

/// Nemotron-Labs-Cascade-3-30B-A3B (OpenMDW-1.1): Lightning's `nemotron_h_moe`
/// layout, in a community GGUF with the same tensor types as ggml-org's
/// Lightning Q4_0.
pub const NEMOTRON_CASCADE3_30B_A3B: ModelFile = ModelFile {
    name: "cascade-3-Q4_0-experts-Q8_0.gguf",
    url: "https://huggingface.co/Jpluethe/Nemotron-Labs-Cascade-3-30B-A3B-GGUF/resolve/main/cascade-3-Q4_0-experts-Q8_0.gguf",
    size: 18_898_091_424,
    sha256: "7c339b1f80e0087f77f35e75eaf4479d0970d4ee775e9390a2b93e7483548b48",
};

/// The tokenizer of Muse-Glimmer-1.5-30B.
pub const MUSE_GLIMMER_TOKENIZER: ModelFile = ModelFile {
    name: "Muse-Glimmer-1.5-30B-tokenizer.json",
    url: "https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/resolve/main/tokenizer.json",
    size: 28_129_897,
    sha256: "c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d",
};

/// Muse-Glimmer-1.5-30B (Apache 2.0, with Meta's usage policy): 52 dense blocks,
/// three with a sliding window of 2048 for each full one, in Meta's 4-bit
/// quantization-aware GGUF, stored as Q4_K. Text only.
pub const MUSE_GLIMMER_15_30B: ModelFile = ModelFile {
    name: "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
    url: "https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/resolve/main/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
    size: 15_686_273_440,
    sha256: "ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91",
};

/// Vision projector for Muse Glimmer 1.5 30B (Apache-2.0, the authors' INT4 mmproj). Not connected yet.
pub const MUSE_GLIMMER_15_30B_MMPROJ: ModelFile = ModelFile {
    name: "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf",
    url: "https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/resolve/main/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf",
    size: 1_664_293_760,
    sha256: "7b7ccaf0d05732d42c6c41add16616086cffdf426c7c55b9460db82429da2827",
};

/// Qwen3.5-122B-A10B: 48 layers (36 linear, 12 full attention), 256 experts (8 used,
/// 1 shared), split across 3 GGUF parts in unsloth's Q4_K_M.
pub const QWEN35_122B_A10B_1: ModelFile = ModelFile {
    name: "Qwen3.5-122B-A10B-Q4_K_M-00001-of-00003.gguf",
    url: "https://huggingface.co/unsloth/Qwen3.5-122B-A10B-GGUF/resolve/main/Q4_K_M/Qwen3.5-122B-A10B-Q4_K_M-00001-of-00003.gguf",
    size: 10_943_552,
    sha256: "467c9bd92ea518539cf75bf5a5fbfbd35e9a0b40d766ccaa67bf120e12041df3",
};

pub const QWEN35_122B_A10B_2: ModelFile = ModelFile {
    name: "Qwen3.5-122B-A10B-Q4_K_M-00002-of-00003.gguf",
    url: "https://huggingface.co/unsloth/Qwen3.5-122B-A10B-GGUF/resolve/main/Q4_K_M/Qwen3.5-122B-A10B-Q4_K_M-00002-of-00003.gguf",
    size: 49_968_146_912,
    sha256: "90db14846413aebdac365b57206441437cac5f7e5037d94b325f0167f902e6e7",
};

pub const QWEN35_122B_A10B_3: ModelFile = ModelFile {
    name: "Qwen3.5-122B-A10B-Q4_K_M-00003-of-00003.gguf",
    url: "https://huggingface.co/unsloth/Qwen3.5-122B-A10B-GGUF/resolve/main/Q4_K_M/Qwen3.5-122B-A10B-Q4_K_M-00003-of-00003.gguf",
    size: 26_557_874_144,
    sha256: "e3c24b8ebec070bb4f69ea0aca25a16531da7440cd515529953e046882901f97",
};

/// Vision projector for Qwen3.5-122B-A10B (Apache-2.0, unsloth's F16 mmproj).
pub const QWEN35_122B_A10B_MMPROJ: ModelFile = ModelFile {
    name: "Qwen3.5-122B-A10B-mmproj-F16.gguf",
    url: "https://huggingface.co/unsloth/Qwen3.5-122B-A10B-GGUF/resolve/main/mmproj-F16.gguf",
    size: 908_724_960,
    sha256: "691af71bd41d437ce4a1d989f589c4b492237d702b33819ed8f897f9fae6e725",
};

/// The MTP layer of Qwen3.5-122B-A10B spans three safetensors shards: shard 37
/// holds `mtp.layers.0.self_attn.q_proj.weight`, shard 38 holds `o_proj` and `fc`,
/// and shard 39 holds the routed experts, shared expert, and the MTP norms.
pub const QWEN35_122B_A10B_MTP_1: ModelFile = ModelFile {
    name: "Qwen3.5-122B-A10B-mtp-00037-of-00039.safetensors",
    url: "https://huggingface.co/Qwen/Qwen3.5-122B-A10B/resolve/main/model.safetensors-00037-of-00039.safetensors",
    size: 6_398_416_496,
    sha256: "453b46b318b30e52fd8814414f2628ea31270923ec41abe613d6e0bb23effa17",
};

pub const QWEN35_122B_A10B_MTP_2: ModelFile = ModelFile {
    name: "Qwen3.5-122B-A10B-mtp-00038-of-00039.safetensors",
    url: "https://huggingface.co/Qwen/Qwen3.5-122B-A10B/resolve/main/model.safetensors-00038-of-00039.safetensors",
    size: 6_439_563_496,
    sha256: "1db48e4b3046dfa807a8dedce36fe216e5e8dac735be687cdea4ffbd191a8b08",
};

pub const QWEN35_122B_A10B_MTP_3: ModelFile = ModelFile {
    name: "Qwen3.5-122B-A10B-mtp-00039-of-00039.safetensors",
    url: "https://huggingface.co/Qwen/Qwen3.5-122B-A10B/resolve/main/model.safetensors-00039-of-00039.safetensors",
    size: 5_407_023_640,
    sha256: "862e646d86395d6150d3b8b05a2b6b469570c4829f9402d8ab48e1fae2609f04",
};

/// Qwen3.5-397B-A17B (Apache-2.0): 60 layers (45 linear, 15 full attention), 512
/// experts (10 used, 1 shared), split across 6 GGUF parts in unsloth's Q4_K_M.
pub const QWEN35_397B_A17B_1: ModelFile = ModelFile {
    name: "Qwen3.5-397B-A17B-Q4_K_M-00001-of-00006.gguf",
    url: "https://huggingface.co/unsloth/Qwen3.5-397B-A17B-GGUF/resolve/main/Q4_K_M/Qwen3.5-397B-A17B-Q4_K_M-00001-of-00006.gguf",
    size: 10_943_552,
    sha256: "63c290c9be83e1b4dd41833d81bd933afd535d65657579b9f92f5c3f76e0218d",
};

pub const QWEN35_397B_A17B_2: ModelFile = ModelFile {
    name: "Qwen3.5-397B-A17B-Q4_K_M-00002-of-00006.gguf",
    url: "https://huggingface.co/unsloth/Qwen3.5-397B-A17B-GGUF/resolve/main/Q4_K_M/Qwen3.5-397B-A17B-Q4_K_M-00002-of-00006.gguf",
    size: 49_136_153_056,
    sha256: "dc94995a3605f3130700e96df51ee56cf93bd9340fe891918403450556453ed7",
};

pub const QWEN35_397B_A17B_3: ModelFile = ModelFile {
    name: "Qwen3.5-397B-A17B-Q4_K_M-00003-of-00006.gguf",
    url: "https://huggingface.co/unsloth/Qwen3.5-397B-A17B-GGUF/resolve/main/Q4_K_M/Qwen3.5-397B-A17B-Q4_K_M-00003-of-00006.gguf",
    size: 49_735_103_552,
    sha256: "2952dadb60137f413d5f70f6ca3c06007e24198e712c882a094432f58f76c230",
};

pub const QWEN35_397B_A17B_4: ModelFile = ModelFile {
    name: "Qwen3.5-397B-A17B-Q4_K_M-00004-of-00006.gguf",
    url: "https://huggingface.co/unsloth/Qwen3.5-397B-A17B-GGUF/resolve/main/Q4_K_M/Qwen3.5-397B-A17B-Q4_K_M-00004-of-00006.gguf",
    size: 49_914_377_024,
    sha256: "c7b99959e8fb78c8cfc9b71f3da07a2b4a6d39bf377dfa226f0a7b730c8cf3ba",
};

pub const QWEN35_397B_A17B_5: ModelFile = ModelFile {
    name: "Qwen3.5-397B-A17B-Q4_K_M-00005-of-00006.gguf",
    url: "https://huggingface.co/unsloth/Qwen3.5-397B-A17B-GGUF/resolve/main/Q4_K_M/Qwen3.5-397B-A17B-Q4_K_M-00005-of-00006.gguf",
    size: 49_654_346_688,
    sha256: "eeea4540f7289ab3baad2b3f2b4b6798e70a1802b9b4b269799a1f04d75b0af0",
};

pub const QWEN35_397B_A17B_6: ModelFile = ModelFile {
    name: "Qwen3.5-397B-A17B-Q4_K_M-00006-of-00006.gguf",
    url: "https://huggingface.co/unsloth/Qwen3.5-397B-A17B-GGUF/resolve/main/Q4_K_M/Qwen3.5-397B-A17B-Q4_K_M-00006-of-00006.gguf",
    size: 45_642_707_040,
    sha256: "d3bf93bb9fe007910ae9c0fd130d7776d7c6149635c9e7f158312308beb9b754",
};

/// Vision projector for Qwen3.5-397B-A17B (Apache-2.0, unsloth's F16 mmproj).
pub const QWEN35_397B_A17B_MMPROJ: ModelFile = ModelFile {
    name: "Qwen3.5-397B-A17B-mmproj-F16.gguf",
    url: "https://huggingface.co/unsloth/Qwen3.5-397B-A17B-GGUF/resolve/main/mmproj-F16.gguf",
    size: 918_166_240,
    sha256: "906de10b2bec29942a8e2003397fa2348cbb5c47b24efc4f6e224529a2d96404",
};

/// The MTP layer of Qwen3.5-397B-A17B spans the last four safetensors shards (91 to 94).
pub const QWEN35_397B_A17B_MTP_1: ModelFile = ModelFile {
    name: "Qwen3.5-397B-A17B-mtp-00091-of-00094.safetensors",
    url: "https://huggingface.co/Qwen/Qwen3.5-397B-A17B/resolve/main/model.safetensors-00091-of-00094.safetensors",
    size: 9_638_517_720,
    sha256: "3633797c27c32b194da65eaff2c5c27eb184bd547577c4124498bb8ae51e670f",
};

pub const QWEN35_397B_A17B_MTP_2: ModelFile = ModelFile {
    name: "Qwen3.5-397B-A17B-mtp-00092-of-00094.safetensors",
    url: "https://huggingface.co/Qwen/Qwen3.5-397B-A17B/resolve/main/model.safetensors-00092-of-00094.safetensors",
    size: 9_658_656_328,
    sha256: "66cd7e6aecdcd4c69bfc7e8c072cbc4ae3771897785279a0ff2da6a0eb4a8211",
};

pub const QWEN35_397B_A17B_MTP_3: ModelFile = ModelFile {
    name: "Qwen3.5-397B-A17B-mtp-00093-of-00094.safetensors",
    url: "https://huggingface.co/Qwen/Qwen3.5-397B-A17B/resolve/main/model.safetensors-00093-of-00094.safetensors",
    size: 9_663_818_112,
    sha256: "15f424c1a22772238bb0efcf53291f29ec00f5c08d84b644ae54ee31486475e1",
};

pub const QWEN35_397B_A17B_MTP_4: ModelFile = ModelFile {
    name: "Qwen3.5-397B-A17B-mtp-00094-of-00094.safetensors",
    url: "https://huggingface.co/Qwen/Qwen3.5-397B-A17B/resolve/main/model.safetensors-00094-of-00094.safetensors",
    size: 4_741_119_112,
    sha256: "75b5c72a8dc8f07946dab6bdccec6663f332b24c9be8c59c215e0eabd5204467",
};

/// Qwen4-35B-A3B (`qwen4exp`): 40 layers (30 linear, 10 full attention), 256
/// experts (8 used, 1 shared), hyper-connections and a per-layer token table
/// (PLE), in three GGUF parts of ggml-org's Q4_K_M. The first holds only metadata.
pub const QWEN4_35B_A3B_1: ModelFile = ModelFile {
    name: "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",
    url: "https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/resolve/main/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",
    size: 10_948_032,
    sha256: "3541f3a49fa532033534566924d059f408365636fb0bb7e43743e3a1868e972c",
};

pub const QWEN4_35B_A3B_2: ModelFile = ModelFile {
    name: "Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf",
    url: "https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/resolve/main/Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf",
    size: 27_989_660_224,
    sha256: "5adee87dac6970b651dae0221d822f8ffbe99f3dbd49b9f654c750ae091a0634",
};

pub const QWEN4_35B_A3B_3: ModelFile = ModelFile {
    name: "Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf",
    url: "https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/resolve/main/Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf",
    size: 4_897_230_240,
    sha256: "70d8ede707bb6c36bdd91c3d728b76378e61a991177cdcc7b65bee70dde5f5e7",
};

/// Vision projector for Qwen4-35B-A3B (Apache-2.0, ggml-org's Q8_0 mmproj). Not connected yet.
pub const QWEN4_35B_A3B_MMPROJ: ModelFile = ModelFile {
    name: "mmproj-Qwen4-35B-A3B-Q8_0.gguf",
    url: "https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-Q8_0.gguf",
    size: 614_194_208,
    sha256: "a9a7a9f782a7865bf7df063814d0c7914d4c726979c397f9bcad7bd8a79cc491",
};

/// The tokenizer of Qwen4-35B-A3B: the `tokenizer-compat` build, readable by the
/// `tokenizers` crate.
pub const QWEN4_TOKENIZER: ModelFile = ModelFile {
    name: "Qwen4-35B-A3B-tokenizer.json",
    url: "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main/tokenizer-compat/tokenizer.json",
    size: 13_305_274,
    sha256: "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e",
};

// Wired into ModelId in #123, once the engine (#122) and the manifest exist.
/// GLM-5.3-Flash (`glm5-next`, MIT), the only quantization Unsloth publishes:
/// six shards of `UD-Q4_K_XL`, 199.7 GB in all. The first holds only metadata.
/// Sizes and hashes are the ones Hugging Face lists for the LFS files.
pub const GLM53_FLASH_1: ModelFile = ModelFile {
    name: "GLM-5.3-Flash-UD-Q4_K_XL-00001-of-00006.gguf",
    url: "https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF/resolve/main/UD-Q4_K_XL/GLM-5.3-Flash-UD-Q4_K_XL-00001-of-00006.gguf",
    size: 9_429_984,
    sha256: "b59c030090f012b38213bc8c4f78ce10767f2693d730d0dbcd3dc16a5f69e2bc",
};

pub const GLM53_FLASH_2: ModelFile = ModelFile {
    name: "GLM-5.3-Flash-UD-Q4_K_XL-00002-of-00006.gguf",
    url: "https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF/resolve/main/UD-Q4_K_XL/GLM-5.3-Flash-UD-Q4_K_XL-00002-of-00006.gguf",
    size: 49_198_039_200,
    sha256: "d3ecb6ff3957a99878f9a0352676a0913748a431a9a4a1b1ffa5ade9b8947a74",
};

pub const GLM53_FLASH_3: ModelFile = ModelFile {
    name: "GLM-5.3-Flash-UD-Q4_K_XL-00003-of-00006.gguf",
    url: "https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF/resolve/main/UD-Q4_K_XL/GLM-5.3-Flash-UD-Q4_K_XL-00003-of-00006.gguf",
    size: 49_988_626_304,
    sha256: "328073c004e7c5395b208247feed26089db247b94dd8fa4ab0f2569d86c1d770",
};

pub const GLM53_FLASH_4: ModelFile = ModelFile {
    name: "GLM-5.3-Flash-UD-Q4_K_XL-00004-of-00006.gguf",
    url: "https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF/resolve/main/UD-Q4_K_XL/GLM-5.3-Flash-UD-Q4_K_XL-00004-of-00006.gguf",
    size: 48_700_701_344,
    sha256: "6803ab7effa6da4a0b02c9c7865952fdd6c5b2e10e53903348da369e90bd13f9",
};

pub const GLM53_FLASH_5: ModelFile = ModelFile {
    name: "GLM-5.3-Flash-UD-Q4_K_XL-00005-of-00006.gguf",
    url: "https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF/resolve/main/UD-Q4_K_XL/GLM-5.3-Flash-UD-Q4_K_XL-00005-of-00006.gguf",
    size: 49_026_026_752,
    sha256: "852f3df9dacde3d196796f9fe738468e80c8701555ff0a8c30bc010fb8974dd8",
};

pub const GLM53_FLASH_6: ModelFile = ModelFile {
    name: "GLM-5.3-Flash-UD-Q4_K_XL-00006-of-00006.gguf",
    url: "https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF/resolve/main/UD-Q4_K_XL/GLM-5.3-Flash-UD-Q4_K_XL-00006-of-00006.gguf",
    size: 2_784_497_888,
    sha256: "c6ba510fafc1e12cc0addbc361a329c0c592ab96980098e7e25e107d8faa983e",
};

/// Vision projector for GLM-5.3-Flash (MIT, unsloth's F16 mmproj). Not connected yet.
pub const GLM53_FLASH_MMPROJ: ModelFile = ModelFile {
    name: "GLM-5.3-Flash-mmproj-F16.gguf",
    url: "https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF/resolve/main/mmproj-F16.gguf",
    size: 1_128_047_296,
    sha256: "922b809664d6a89cc1e40bfeaa63618000edc6651baf4082ce0718a784adf947",
};

pub const GLM53_FLASH_TOKENIZER: ModelFile = ModelFile {
    name: "GLM-5.3-Flash-tokenizer.json",
    url: "https://huggingface.co/zai-org/GLM-5.3-Flash/resolve/main/tokenizer.json",
    size: 20_217_442,
    sha256: "19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d",
};

/// OpenAI's Whisper small (Apache-2.0), used for speech to text on the CPU.
/// Every file is prefixed with `whisper-small-` so it can live beside the other
/// models' weights, configs and tokenizers without a name clash.
/// Sizes and hashes are those of Hugging Face revision
/// `973afd24965f72e36ca33b3055d56a652f456b4d`.
pub const WHISPER_SMALL: [ModelFile; 4] = [
    ModelFile {
        name: "whisper-small-config.json",
        url: "https://huggingface.co/openai/whisper-small/resolve/main/config.json",
        size: 1_967,
        sha256: "e6a2b489da1b5aed65a8eb8d1e7466fa867ad5643a8bc138ba708bd56b2875c4",
    },
    ModelFile {
        name: "whisper-small-tokenizer.json",
        url: "https://huggingface.co/openai/whisper-small/resolve/main/tokenizer.json",
        size: 2_480_466,
        sha256: "27fc476bfe7f17299480be2273fc0608e4d5a99aba2ab5dec5374b4482d1a566",
    },
    ModelFile {
        name: "whisper-small-preprocessor_config.json",
        url: "https://huggingface.co/openai/whisper-small/resolve/main/preprocessor_config.json",
        size: 184_990,
        sha256: "9b5cd03a36fbb8a627c64d98a5b5b126ead95a77720723944487311f0110b666",
    },
    ModelFile {
        name: "whisper-small-model.safetensors",
        url: "https://huggingface.co/openai/whisper-small/resolve/main/model.safetensors",
        size: 966_995_080,
        sha256: "1d7734884874f1a1513ed9aa760a4f8e97aaa02fd6d93a3a85d27b2ae9ca596b",
    },
];

/// PaddlePaddle's PP-OCRv6 tiny (Apache-2.0), used to read scanned PDF pages on the CPU:
/// the detector, the recognizer and the latter's `inference.yml`, which holds its
/// dictionary. From `PaddlePaddle/PP-OCRv6_tiny_det_onnx` (revision `2ba1506c`) and
/// `PaddlePaddle/PP-OCRv6_tiny_rec_onnx` (revision `2612ab37`) on Hugging Face.
pub const PPOCR: [ModelFile; 3] = [
    ModelFile {
        name: "ppocr-v6-tiny-det.onnx",
        url: "https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_det_onnx/resolve/main/inference.onnx",
        size: 1_780_590,
        sha256: "193bab7a04fca699a6c82e6abb5b81bdb28177f0abd4062552b04908dafb19f8",
    },
    ModelFile {
        name: "ppocr-v6-tiny-rec.onnx",
        url: "https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_rec_onnx/resolve/main/inference.onnx",
        size: 4_462_639,
        sha256: "9ef676d6ed3c88256a2d92c640c44f25b0c40947e111b14b8be8f594091563e6",
    },
    ModelFile {
        name: "ppocr-v6-tiny-rec.yml",
        url: "https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_rec_onnx/resolve/main/inference.yml",
        size: 55_571,
        sha256: "66170210bad538e83fff3c4a3867e547d6bf20b50d64b20347c4b913f3034ea1",
    },
];

/// An orientative rating, 1 to 4 stars, of what a model does; `None` is no data.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Stars {
    pub reasoning: Option<u8>,
    pub code: Option<u8>,
    pub agents: Option<u8>,
}

/// What a model takes besides text. Video goes in as frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Media {
    pub image: bool,
    pub video: bool,
    pub audio: bool,
}

/// The models the network can run; the CLI picks one by name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, clap::ValueEnum)]
pub enum ModelId {
    #[value(name = "qwen3-30b-a3b")]
    Qwen3_30bA3b,
    #[value(name = "qwen3-4b")]
    Qwen3_4b,
    #[value(name = "qwen3-14b")]
    Qwen3_14b,
    #[value(name = "qwen3-30b-a3b-2507")]
    Qwen3_30bA3b2507,
    #[value(name = "qwen3-4b-2507")]
    Qwen3_4b2507,
    #[default]
    #[value(name = "glm-4.7-flash")]
    Glm47Flash,
    #[value(name = "glm-4.5-air")]
    Glm45Air,
    #[value(name = "qwen3.5-35b-a3b")]
    Qwen35_35bA3b,
    #[value(name = "qwen3.6-35b-a3b")]
    Qwen36_35bA3b,
    #[value(name = "qwen3.5-0.8b")]
    Qwen35_0_8b,
    #[value(name = "qwen3.5-2b")]
    Qwen35_2b,
    #[value(name = "qwen3.5-4b")]
    Qwen35_4b,
    #[value(name = "qwen3.5-9b")]
    Qwen35_9b,
    #[value(name = "qwen3.8-27b")]
    Qwen38_27b,
    #[value(name = "minicpm5-15b-a2.5b")]
    MiniCpm5_15bA2_5b,
    #[value(name = "qwen3.5-122b-a10b")]
    Qwen35_122bA10b,
    #[value(name = "qwen3.5-397b-a17b")]
    Qwen35_397bA17b,
    #[value(name = "flint-v1.1")]
    Flint1_1,
    #[value(name = "nanbeige4.3-33b")]
    Nanbeige43_33b,
    #[value(name = "qwen4-35b-a3b")]
    Qwen4_35bA3b,
    #[value(name = "gemma-4-26b-a4b")]
    Gemma4_26bA4b,
    #[value(name = "nemotron-bolt-e4b")]
    NemotronBoltE4b,
    #[value(name = "nemotron-bolt-e2b")]
    NemotronBoltE2b,
    #[value(name = "gpt-oss-20b")]
    GptOss20b,
    #[value(name = "hy3")]
    Hy3,
    #[value(name = "nemotron-3.5-lightning-30b-a3b")]
    NemotronLightning30bA3b,
    #[value(name = "maxwell-v1-flash")]
    MaxwellV1Flash,
    #[value(name = "raon-1-mini")]
    Raon1Mini,
    #[value(name = "inkling-2-mini")]
    Inkling2Mini,
    #[value(name = "glm-5.3-flash")]
    Glm53Flash,
    #[value(name = "sensenova-loop-9b")]
    SenseNovaLoop9b,
    #[value(name = "nemotron-cascade-3-30b-a3b")]
    NemotronCascade3_30bA3b,
    #[value(name = "muse-glimmer-1.5-30b")]
    MuseGlimmer15_30b,
}

impl ModelId {
    /// The model's rating. One whose tool format IAMule does not speak has no
    /// stars for agents. A new model has no data until it is rated.
    pub fn stars(self) -> Stars {
        use ModelId::*;
        // Reasoning, code, agents; 0 is no data.
        let (reasoning, code, agents) = match self {
            Qwen35_0_8b | Qwen35_2b => (1, 1, 0),
            Qwen3_4b | NemotronBoltE4b | Glm47Flash | Qwen3_30bA3b => (2, 0, 0),
            Qwen35_4b | Qwen35_9b | NemotronLightning30bA3b => (3, 2, 2),
            Qwen3_14b => (2, 1, 1),
            GptOss20b => (2, 2, 2),
            Gemma4_26bA4b => (3, 3, 3),
            Qwen38_27b | Glm53Flash => (4, 4, 4),
            Qwen35_35bA3b | Glm45Air => (3, 0, 0),
            Qwen36_35bA3b => (3, 3, 2),
            Qwen35_122bA10b | Qwen35_397bA17b => (4, 3, 3),
            Hy3 => (4, 4, 3),
            Qwen3_4b2507
            | NemotronBoltE2b
            | SenseNovaLoop9b
            | MiniCpm5_15bA2_5b
            | Inkling2Mini
            | Raon1Mini
            | MuseGlimmer15_30b
            | NemotronCascade3_30bA3b
            | Qwen3_30bA3b2507
            | Nanbeige43_33b
            | Qwen4_35bA3b
            | MaxwellV1Flash
            | Flint1_1 => (0, 0, 0),
        };
        let rated = |stars: u8| (stars > 0).then_some(stars);
        Stars {
            reasoning: rated(reasoning),
            code: rated(code),
            agents: rated(agents).filter(|_| crate::tools::dialect(self).is_some()),
        }
    }

    /// Whether the model uses GLM's chat tokens, as GLM-4.7, GLM-4.5-Air and GLM-5.3 do.
    pub fn is_glm(self) -> bool {
        matches!(
            self,
            ModelId::Glm47Flash | ModelId::Glm45Air | ModelId::Glm53Flash
        )
    }

    /// Whether the model is a `gemma4` one (Gemma 4, Nemotron Bolt), which has
    /// its own chat format.
    pub fn is_gemma(self) -> bool {
        matches!(
            self,
            ModelId::Gemma4_26bA4b | ModelId::NemotronBoltE4b | ModelId::NemotronBoltE2b
        )
    }

    /// The first layer of the run that must stay on one node, in a model whose
    /// last layers read the keys of earlier ones (see `ModelConfig::shared_tail`).
    /// Checked against the GGUF by a test.
    pub fn shared_tail(self) -> Option<u32> {
        match self {
            ModelId::NemotronBoltE4b => Some(22),
            ModelId::NemotronBoltE2b => Some(13),
            _ => None,
        }
    }

    /// Whether the model is a mixture of experts.
    pub fn is_moe(self) -> bool {
        matches!(
            self,
            ModelId::Gemma4_26bA4b
                | ModelId::Qwen3_30bA3b
                | ModelId::Qwen3_30bA3b2507
                | ModelId::Glm47Flash
                | ModelId::Glm45Air
                | ModelId::Qwen35_35bA3b
                | ModelId::Qwen36_35bA3b
                | ModelId::MiniCpm5_15bA2_5b
                | ModelId::Qwen35_122bA10b
                | ModelId::Qwen35_397bA17b
                | ModelId::Flint1_1
                | ModelId::Qwen4_35bA3b
                | ModelId::GptOss20b
                | ModelId::Hy3
                | ModelId::NemotronLightning30bA3b
                | ModelId::NemotronCascade3_30bA3b
                | ModelId::MaxwellV1Flash
                | ModelId::Raon1Mini
                | ModelId::Inkling2Mini
                | ModelId::Glm53Flash
        )
    }

    /// Whether the model can write a think block before its answer. The
    /// Instruct 2507 models do not, and their chat format has none. GLM
    /// does, though IAMule asks it for a direct answer.
    pub fn thinks(self) -> bool {
        matches!(
            self,
            ModelId::Qwen3_30bA3b
                | ModelId::Qwen3_4b
                | ModelId::Qwen3_14b
                | ModelId::Glm47Flash
                | ModelId::Glm45Air
                | ModelId::Qwen35_35bA3b
                | ModelId::Qwen36_35bA3b
                | ModelId::Qwen35_0_8b
                | ModelId::Qwen35_2b
                | ModelId::Qwen35_4b
                | ModelId::Qwen35_9b
                | ModelId::Qwen38_27b
                | ModelId::MiniCpm5_15bA2_5b
                | ModelId::Qwen35_122bA10b
                | ModelId::Qwen35_397bA17b
                | ModelId::Qwen4_35bA3b
                | ModelId::Hy3
                | ModelId::MaxwellV1Flash
                | ModelId::Raon1Mini
                | ModelId::Glm53Flash
                | ModelId::SenseNovaLoop9b
        )
    }

    /// Bytes of f16 cache one position takes across all the layers of the model
    /// (what `Stage::cache_bytes_per_position` adds up): keys and values for the
    /// Qwens, one latent row for GLM. Checked against the GGUF by a test.
    pub fn kv_bytes_per_position(self) -> u64 {
        match self {
            ModelId::Qwen3_14b => 163_840,
            ModelId::Qwen3_4b | ModelId::Qwen3_4b2507 => 147_456,
            ModelId::Qwen3_30bA3b | ModelId::Qwen3_30bA3b2507 => 98_304,
            ModelId::Glm47Flash => 54_144,
            // 46 trunk blocks × 8 key/value heads × 128 × 2 (keys and values) × 2 bytes.
            ModelId::Glm45Air => 188_416,
            // 10 full-attention blocks × 2 key/value heads × 256 × 2 (keys and values)
            // × 2 bytes. The 30 linear blocks add a fixed 62.8 MiB per conversation
            // ([`ModelId::fixed_state_bytes`]). Qwen3.6 has the same geometry.
            ModelId::Qwen35_35bA3b | ModelId::Qwen36_35bA3b => 20_480,
            // 6 full-attention blocks × 2 key/value heads × 256 × 2 (keys and values)
            // × 2 bytes. The 18 linear blocks add a fixed 19.3 MiB per conversation
            // ([`ModelId::fixed_state_bytes`]).
            ModelId::Qwen35_0_8b | ModelId::Qwen35_2b => 12_288,
            // 8 full-attention blocks × 4 key/value heads × 256 × 2 (keys and values)
            // × 2 bytes. The 24 linear blocks add a fixed 50.2 MiB per conversation
            // ([`ModelId::fixed_state_bytes`]).
            ModelId::Qwen35_4b | ModelId::Qwen35_9b => 32_768,
            // 16 full-attention blocks × 4 key/value heads × 256 × 2 (keys and values)
            // × 2 bytes. The 48 linear blocks add a fixed 149.6 MiB per conversation
            // ([`ModelId::fixed_state_bytes`]).
            ModelId::Qwen38_27b => 65_536,
            // 28 blocks × 2 key/value heads × 128 × 2 (keys and values) × 2 bytes.
            ModelId::MiniCpm5_15bA2_5b => 28_672,
            // 12 full-attention blocks × 2 key/value heads × 256 × 2 (keys and values)
            // × 2 bytes. The 36 linear blocks add a fixed 149 MiB per conversation
            // ([`ModelId::fixed_state_bytes`]).
            ModelId::Qwen35_122bA10b => 24_576,
            // 15 full-attention blocks × 2 key/value heads × 256 × 2 (keys and values)
            // × 2 bytes. The 45 linear blocks add a fixed 186 MiB per conversation
            // ([`ModelId::fixed_state_bytes`]).
            ModelId::Qwen35_397bA17b => 30_720,
            // 14 full-attention blocks × 4 key/value heads × 128 × 2 (keys and values)
            // × 2 bytes.
            ModelId::Flint1_1 => 28_672,
            // 52 blocks × 8 key/value heads × 128 × 2 (keys and values) × 2 bytes.
            ModelId::Nanbeige43_33b => 212_992,
            // 10 full-attention blocks × 2 key/value heads × 256 × 2 (keys and values)
            // × 2 bytes. The 30 linear blocks add a fixed 63.1 MiB per conversation
            // ([`ModelId::fixed_state_bytes`]).
            ModelId::Qwen4_35bA3b => 20_480,
            // The layers that grow with the conversation (the sliding ones keep a ring,
            // see `fixed_state_bytes`): 5 full-attention layers × 2 key/value heads × 512
            // × 2 (keys and values) × 2 bytes.
            ModelId::Gemma4_26bA4b => 20_480,
            // 4 full-attention layers × 2 heads × 512 and the sliding layer 22, whose keys
            // the last layers read (so it keeps them all): 2 heads × 256; × 2 × 2 bytes.
            ModelId::NemotronBoltE4b => 18_432,
            // 3 full-attention layers × 1 head × 512 and the sliding layer 13: 1 head × 256.
            ModelId::NemotronBoltE2b => 7_168,
            // 12 full-attention blocks × 8 key/value heads × 64 × 2 (keys and values)
            // × 2 bytes. The 12 sliding blocks keep a fixed ring per conversation,
            // which `ModelConfig::cache_bytes` counts.
            ModelId::GptOss20b => 24_576,
            // 13 full-attention blocks × 2 key/value heads × 128 × 2 (keys and values) ×
            // 2 bytes. The 39 sliding blocks keep a fixed ring per conversation
            // ([`ModelId::fixed_state_bytes`]).
            ModelId::MuseGlimmer15_30b => 13 * 2 * 128 * 2 * 2,
            // 80 trunk blocks × 8 key/value heads × 128 × 2 (keys and values) × 2 bytes.
            ModelId::Hy3 => 327_680,
            // 6 full-attention blocks × 2 key/value heads × 128 × 2 (keys and values)
            // × 2 bytes. The 23 Mamba2 blocks add a fixed 47.6 MiB per conversation
            // ([`ModelId::fixed_state_bytes`]).
            ModelId::NemotronLightning30bA3b | ModelId::NemotronCascade3_30bA3b => 6_144,
            // 45 blocks × 4 key/value heads × 128 × 2 (keys and values) × 2 bytes.
            ModelId::MaxwellV1Flash => 92_160,
            // 11 DSA blocks × 3200 bytes per position (MLA latent, one row per position).
            ModelId::Glm53Flash => 11 * 3_200,
            // 7 blocks of latent attention × (512 + 64) × 2 bytes; the 18 RDA blocks keep
            // a fixed state ([`ModelId::fixed_state_bytes`]).
            ModelId::Raon1Mini => 8_064,
            // 8 full-attention visits × 8 key/value heads × 128 × 2 × 2 bytes.
            // Visits: layers 5, 11, 17 and 23, plus the two extra passes of 11 and 17.
            // Sliding-window visits are rings and are not part of this count.
            ModelId::Inkling2Mini => 32_768,
            // 14 full-attention logical layers (every fourth of the 56, a loop visit
            // keeping its own keys) × 4 key/value heads × 256 × 2 (keys and values) × 2 bytes.
            ModelId::SenseNovaLoop9b => 14 * 4 * 256 * 2 * 2,
        }
    }

    /// Bytes a conversation takes whatever its length: the state of the linear
    /// attention blocks (convolution and delta rule matrix, 30 blocks of Qwen3.5
    /// and 48 of Qwen3.8, in f32) or of the Mamba2 blocks (convolution and
    /// scan state `(heads, head_dim, state)`, 23 blocks of Nemotron Lightning).
    pub fn fixed_state_bytes(self) -> u64 {
        match self {
            // 65_863_680 bytes: 30 linear blocks, each a convolution plus the delta-rule state.
            ModelId::Qwen35_35bA3b | ModelId::Qwen36_35bA3b => 30 * (3 * 8192 + 32 * 128 * 128) * 4,
            // 20_201_472 bytes: 18 linear blocks with 16 key and 16 value heads.
            ModelId::Qwen35_0_8b | ModelId::Qwen35_2b => 18 * (3 * 6_144 + 16 * 128 * 128) * 4,
            // 52_690_944 bytes: 24 linear blocks with 16 key and 32 value heads.
            ModelId::Qwen35_4b | ModelId::Qwen35_9b => 24 * (3 * 8_192 + 32 * 128 * 128) * 4,
            ModelId::Qwen38_27b => 48 * (3 * 10_240 + 48 * 128 * 128) * 4,
            ModelId::Qwen35_122bA10b => 36 * (3 * 12_288 + 64 * 128 * 128) * 4,
            ModelId::Qwen35_397bA17b => 45 * (3 * 12_288 + 64 * 128 * 128) * 4,
            // 30 linear blocks as Qwen3.5-35B's, plus the 9 positions of the PLE's
            // convolution history over the 8192-wide residual of block 1.
            ModelId::Qwen4_35bA3b => 30 * (3 * 8192 + 32 * 128 * 128) * 4 + 9 * 8192 * 4,
            // The rings of the sliding layers that keep their own keys, each of
            // window + 16 positions: 25 layers × 8 heads × 256 × 2 × 2 bytes × (1024 + 16).
            ModelId::Gemma4_26bA4b => 25 * (8 * 256 * 2 * 2) * (1024 + 16),
            // 19 layers × 2 heads × 256 × 2 × 2 bytes × (512 + 16).
            ModelId::NemotronBoltE4b => 19 * (2 * 256 * 2 * 2) * (512 + 16),
            // 11 layers × 1 head × 256 × 2 × 2 bytes × (512 + 16).
            ModelId::NemotronBoltE2b => 11 * (256 * 2 * 2) * (512 + 16),
            // 23 Mamba2 blocks, each a convolution state (3 × 6144) plus the
            // scan state (64 heads × 64 × 128), in f32.
            ModelId::NemotronLightning30bA3b | ModelId::NemotronCascade3_30bA3b => {
                23 * (3 * 6_144 + 64 * 64 * 128) * 4
            }
            // The rings of the 39 sliding blocks, each of window + 16 positions:
            // 2 heads × 128 × 2 × 2 bytes × (2048 + 16).
            ModelId::MuseGlimmer15_30b => 39 * (2 * 128 * 2 * 2) * (2048 + 16),
            // 34 KDA blocks × 4_489_216 bytes of fixed recurrent state.
            ModelId::Glm53Flash => 34 * 4_489_216,
            // 42 linear logical layers (each visit of the loop has its own state), each a
            // convolution (3 × 8192) plus the delta-rule state (32 × 128 × 128), in f32.
            ModelId::SenseNovaLoop9b => 42 * (3 * 8_192 + 32 * 128 * 128) * 4,
            // 50_503_680 bytes: 18 RDA blocks of 40 heads of 128, each the convolutions of
            // q, k and v (3 × 3 × 5120) plus the delta-rule state.
            ModelId::Raon1Mini => 18 * (3 * 3 * 5_120 + 40 * 128 * 128) * 4,
            _ => 0,
        }
    }

    /// The same for the draft the client runs: the Qwens' 0.6B or GLM's MTP
    /// layer (one block).
    pub fn draft_kv_bytes_per_position(self) -> u64 {
        match self {
            ModelId::Glm47Flash => 1_152,
            // The MTP draft caches one GQA block of 8 heads × 128 × 2 (keys and values) × 2 bytes.
            ModelId::Glm45Air => 4_096,
            ModelId::Qwen35_35bA3b
            | ModelId::Qwen35_0_8b
            | ModelId::Qwen35_2b
            | ModelId::Qwen35_4b
            | ModelId::Qwen35_9b
            | ModelId::MiniCpm5_15bA2_5b
            | ModelId::Qwen35_122bA10b
            | ModelId::Qwen35_397bA17b
            | ModelId::Flint1_1
            | ModelId::Nanbeige43_33b
            | ModelId::Qwen4_35bA3b
            | ModelId::Gemma4_26bA4b
            | ModelId::NemotronBoltE4b
            | ModelId::NemotronBoltE2b
            | ModelId::GptOss20b
            | ModelId::Hy3
            | ModelId::NemotronLightning30bA3b
            | ModelId::NemotronCascade3_30bA3b
            | ModelId::MaxwellV1Flash
            | ModelId::Raon1Mini
            | ModelId::Inkling2Mini
            | ModelId::Glm53Flash
            | ModelId::SenseNovaLoop9b
            | ModelId::MuseGlimmer15_30b => 0,
            _ => 114_688,
        }
    }

    /// Bytes de una fila de la cabeza de salida en el tipo del GGUF: la copia
    /// recortada al vocabulario del borrador ocupa tantas filas como ids. GLM
    /// es Q4_K con 2048 de ancho (2048 / 256 * 144). Los Qwen no recortan.
    pub fn head_row_bytes(self) -> u64 {
        match self {
            ModelId::Glm47Flash => 1_152,
            _ => 0,
        }
    }

    /// The first GGUF of this model. Models split into several GGUFs are
    /// fetched and loaded through [`ModelId::files`].
    pub fn file(self) -> ModelFile<'static> {
        self.files()[0]
    }

    /// Every GGUF of this model, in order.
    pub fn files(self) -> &'static [ModelFile<'static>] {
        match self {
            ModelId::Qwen3_30bA3b => std::slice::from_ref(&QWEN3_30B_A3B),
            ModelId::Qwen3_4b => std::slice::from_ref(&TARGET),
            ModelId::Qwen3_14b => std::slice::from_ref(&QWEN3_14B),
            ModelId::Qwen3_30bA3b2507 => std::slice::from_ref(&QWEN3_30B_A3B_2507),
            ModelId::Qwen3_4b2507 => std::slice::from_ref(&QWEN3_4B_2507),
            ModelId::Glm47Flash => std::slice::from_ref(&GLM_4_7_FLASH),
            ModelId::Glm45Air => &[GLM45_AIR_1, GLM45_AIR_2],
            ModelId::Qwen35_35bA3b => std::slice::from_ref(&QWEN35_35B_A3B),
            ModelId::Qwen36_35bA3b => std::slice::from_ref(&QWEN36_35B_A3B),
            ModelId::Qwen35_0_8b => std::slice::from_ref(&QWEN35_0_8B),
            ModelId::Qwen35_2b => std::slice::from_ref(&QWEN35_2B),
            ModelId::Qwen35_4b => std::slice::from_ref(&QWEN35_4B),
            ModelId::Qwen35_9b => std::slice::from_ref(&QWEN35_9B),
            ModelId::SenseNovaLoop9b => std::slice::from_ref(&SENSENOVA_LOOP_9B),
            ModelId::Qwen38_27b => std::slice::from_ref(&QWEN38_27B),
            ModelId::MiniCpm5_15bA2_5b => std::slice::from_ref(&MINICPM5_15B_A2_5B),
            ModelId::Qwen35_122bA10b => {
                &[QWEN35_122B_A10B_1, QWEN35_122B_A10B_2, QWEN35_122B_A10B_3]
            }
            ModelId::Qwen35_397bA17b => &[
                QWEN35_397B_A17B_1,
                QWEN35_397B_A17B_2,
                QWEN35_397B_A17B_3,
                QWEN35_397B_A17B_4,
                QWEN35_397B_A17B_5,
                QWEN35_397B_A17B_6,
            ],
            ModelId::Flint1_1 => std::slice::from_ref(&FLINT),
            ModelId::Nanbeige43_33b => std::slice::from_ref(&NANBEIGE43_33B),
            ModelId::Qwen4_35bA3b => &[QWEN4_35B_A3B_1, QWEN4_35B_A3B_2, QWEN4_35B_A3B_3],
            ModelId::Gemma4_26bA4b => std::slice::from_ref(&GEMMA4_26B_A4B),
            ModelId::NemotronBoltE4b => std::slice::from_ref(&NEMOTRON_BOLT_E4B),
            ModelId::NemotronBoltE2b => std::slice::from_ref(&NEMOTRON_BOLT_E2B),
            ModelId::GptOss20b => std::slice::from_ref(&GPT_OSS_20B),
            ModelId::Hy3 => &[HY3_1, HY3_2, HY3_3, HY3_4, HY3_5],
            ModelId::NemotronLightning30bA3b => std::slice::from_ref(&NEMOTRON_LIGHTNING_30B_A3B),
            ModelId::NemotronCascade3_30bA3b => std::slice::from_ref(&NEMOTRON_CASCADE3_30B_A3B),
            ModelId::MuseGlimmer15_30b => std::slice::from_ref(&MUSE_GLIMMER_15_30B),
            ModelId::MaxwellV1Flash => std::slice::from_ref(&MAXWELL_V1_FLASH),
            ModelId::Raon1Mini => std::slice::from_ref(&RAON_1_MINI),
            ModelId::Inkling2Mini => std::slice::from_ref(&INKLING2_MINI),
            ModelId::Glm53Flash => &[
                GLM53_FLASH_1,
                GLM53_FLASH_2,
                GLM53_FLASH_3,
                GLM53_FLASH_4,
                GLM53_FLASH_5,
                GLM53_FLASH_6,
            ],
        }
    }

    /// The safetensors shards with the model's MTP layer, in order, if it has
    /// one. Most models have a single shard (GLM); Qwen3.5/3.6 split the MTP
    /// layer across two safetensors shards.
    pub fn mtp_files(self) -> &'static [ModelFile<'static>] {
        match self {
            ModelId::Glm47Flash => std::slice::from_ref(&GLM_MTP),
            ModelId::Glm45Air => std::slice::from_ref(&GLM45_AIR_MTP),
            ModelId::Qwen35_35bA3b => &[QWEN35_35B_A3B_MTP_1, QWEN35_35B_A3B_MTP_2],
            ModelId::Qwen36_35bA3b => &[QWEN36_35B_A3B_MTP_1, QWEN36_35B_A3B_MTP_2],
            ModelId::Qwen35_122bA10b => &[
                QWEN35_122B_A10B_MTP_1,
                QWEN35_122B_A10B_MTP_2,
                QWEN35_122B_A10B_MTP_3,
            ],
            ModelId::Qwen35_397bA17b => &[
                QWEN35_397B_A17B_MTP_1,
                QWEN35_397B_A17B_MTP_2,
                QWEN35_397B_A17B_MTP_3,
                QWEN35_397B_A17B_MTP_4,
            ],
            _ => &[],
        }
    }

    /// The first safetensors shard with the model's MTP layer, if it has one.
    pub fn mtp(self) -> Option<ModelFile<'static>> {
        self.mtp_files().first().copied()
    }

    /// The tokenizer of this model.
    pub fn tokenizer(self) -> ModelFile<'static> {
        match self {
            ModelId::Glm47Flash => GLM_TOKENIZER,
            ModelId::Glm45Air => GLM45_AIR_TOKENIZER,
            ModelId::Qwen35_35bA3b
            | ModelId::Qwen36_35bA3b
            | ModelId::Qwen35_0_8b
            | ModelId::Qwen35_2b
            | ModelId::Qwen35_4b
            | ModelId::Qwen35_9b
            | ModelId::SenseNovaLoop9b
            | ModelId::Qwen35_122bA10b
            | ModelId::Qwen35_397bA17b => QWEN35_TOKENIZER,
            ModelId::Qwen38_27b => QWEN38_TOKENIZER,
            ModelId::MiniCpm5_15bA2_5b => MINICPM5_TOKENIZER,
            ModelId::Flint1_1 => FLINT_TOKENIZER,
            ModelId::Nanbeige43_33b => NANBEIGE_TOKENIZER,
            ModelId::Hy3 => HY3_TOKENIZER,
            ModelId::Qwen4_35bA3b => QWEN4_TOKENIZER,
            model if model.is_gemma() => GEMMA4_TOKENIZER,
            ModelId::GptOss20b => GPT_OSS_TOKENIZER,
            ModelId::NemotronLightning30bA3b => NEMOTRON_LIGHTNING_TOKENIZER,
            ModelId::NemotronCascade3_30bA3b => NEMOTRON_CASCADE3_TOKENIZER,
            ModelId::MuseGlimmer15_30b => MUSE_GLIMMER_TOKENIZER,
            ModelId::MaxwellV1Flash => MAXWELL_TOKENIZER,
            ModelId::Raon1Mini => RAON_TOKENIZER,
            ModelId::Inkling2Mini => INKLING2_TOKENIZER,
            ModelId::Glm53Flash => GLM53_FLASH_TOKENIZER,
            _ => TOKENIZER,
        }
    }

    /// The vision projector (`mmproj`) of this model, if it supports vision.
    pub fn mmproj(self) -> Option<ModelFile<'static>> {
        match self {
            ModelId::Qwen35_0_8b => Some(QWEN35_0_8B_MMPROJ),
            ModelId::Qwen35_2b => Some(QWEN35_2B_MMPROJ),
            ModelId::Qwen35_4b => Some(QWEN35_4B_MMPROJ),
            ModelId::Qwen35_9b => Some(QWEN35_9B_MMPROJ),
            ModelId::Qwen35_35bA3b => Some(QWEN35_35B_A3B_MMPROJ),
            ModelId::Qwen35_122bA10b => Some(QWEN35_122B_A10B_MMPROJ),
            ModelId::Qwen35_397bA17b => Some(QWEN35_397B_A17B_MMPROJ),
            ModelId::Qwen36_35bA3b => Some(QWEN36_35B_A3B_MMPROJ),
            ModelId::Qwen38_27b => Some(QWEN38_27B_MMPROJ),
            ModelId::SenseNovaLoop9b => Some(SENSENOVA_LOOP_9B_MMPROJ),
            _ => None,
        }
    }

    /// The vision projector published for this model while its image path is not
    /// connected: pinned, but not part of `mmproj()`, `media()` or the catalogue files.
    #[allow(dead_code)] // Wired by the task that connects these families.
    pub fn unconnected_mmproj(self) -> Option<ModelFile<'static>> {
        match self {
            ModelId::Gemma4_26bA4b => Some(GEMMA4_26B_A4B_MMPROJ),
            ModelId::MuseGlimmer15_30b => Some(MUSE_GLIMMER_15_30B_MMPROJ),
            ModelId::Glm53Flash => Some(GLM53_FLASH_MMPROJ),
            ModelId::Qwen4_35bA3b => Some(QWEN4_35B_A3B_MMPROJ),
            ModelId::Inkling2Mini => Some(INKLING2_MINI_MMPROJ),
            ModelId::NemotronBoltE4b => Some(NEMOTRON_BOLT_E4B_MMPROJ),
            _ => None,
        }
    }

    /// What this model accepts besides text.
    pub fn media(self) -> Media {
        let vision = self.mmproj().is_some();
        Media {
            image: vision,
            video: vision,
            audio: false,
        }
    }

    /// The small model a client drafts with, if the model has no draft of
    /// its own.
    pub fn draft(self) -> Option<ModelFile<'static>> {
        match self {
            // GLM drafts with its MTP layer. Qwen3.5, Qwen3.6 and Qwen3.8 have a
            // larger vocabulary than the 0.6B's and publish no MTP file (Qwen3.8's
            // MTP layer, inside its GGUF, is not wired as a draft yet), so they
            // run without a draft.
            ModelId::Glm47Flash
            | ModelId::Glm45Air
            | ModelId::Qwen35_35bA3b
            | ModelId::Qwen36_35bA3b
            | ModelId::Qwen35_0_8b
            | ModelId::Qwen35_2b
            | ModelId::Qwen35_4b
            | ModelId::Qwen35_9b
            | ModelId::Qwen38_27b
            | ModelId::MiniCpm5_15bA2_5b
            | ModelId::Qwen35_122bA10b
            | ModelId::Qwen35_397bA17b
            | ModelId::Flint1_1
            | ModelId::Nanbeige43_33b
            | ModelId::Qwen4_35bA3b
            | ModelId::GptOss20b
            | ModelId::Hy3
            | ModelId::NemotronLightning30bA3b
            | ModelId::NemotronCascade3_30bA3b
            | ModelId::MaxwellV1Flash
            | ModelId::Raon1Mini
            | ModelId::Inkling2Mini
            | ModelId::Glm53Flash
            | ModelId::SenseNovaLoop9b
            | ModelId::MuseGlimmer15_30b => None,
            // Gemma's own drafts (the MTP `gemma4-assistant`, Nemotron's `dflash`) are
            // other engines; the Qwen 0.6B has another vocabulary.
            model if model.is_gemma() => None,
            _ => Some(DRAFT),
        }
    }

    /// Whether nobody downloads the model's GGUFs whole: it is far larger than a
    /// PC, so nodes and clients fetch only their pieces. A fixed rule, apart from
    /// the panel's size-based `needs_network` mark: the API refuses these models
    /// on a PC alone.
    pub fn pieces_only(self) -> bool {
        matches!(self, ModelId::Hy3 | ModelId::Glm53Flash)
    }

    /// Whether the model reads images.
    pub fn sees_images(self) -> bool {
        self.media().image
    }

    /// Whether the model's cache can drop its last positions, as speculation
    /// does with a rejected proposal. The linear blocks of Qwen3.5 and Qwen3.6
    /// keep a state that has folded the positions in, but `Recurrent::truncate`
    /// now rolls it back inside the marks window of the last call, so every
    /// model rolls back (Qwen3.8 inherits this) except Nemotron Lightning and
    /// Cascade 3 (their Mamba2 blocks keep no marks) and Inkling-2-Mini (its
    /// recurrent loop keeps a short-convolution history per visit that cannot
    /// drop positions: `Inkling::resume` answers `BEYOND_LAST_CALL`). A rejected
    /// proposal cannot be dropped there. The `llama.dll` path keeps its own check
    /// (`bench.rs`): its `seq_rm` cannot roll a linear block back, so lookup stays
    /// at 0 for hybrid models there.
    pub fn rolls_back(self) -> bool {
        !matches!(
            self,
            ModelId::NemotronLightning30bA3b
                | ModelId::NemotronCascade3_30bA3b
                | ModelId::Inkling2Mini
        )
    }
}

/// The files to download to use a library model. The small draft is a whole
/// GGUF with no piece manifest.
pub fn model_files(id: Option<ModelId>) -> Vec<ModelFile<'static>> {
    match id {
        Some(id) => {
            let mut files = Vec::new();
            if !id.pieces_only() {
                files.push(id.file());
            }
            files.push(id.tokenizer());
            files.extend(id.draft());
            files.extend(id.mtp_files());
            files
        }
        None => vec![DRAFT],
    }
}

/// The names of every file of the catalogue: GGUFs, MTP shards, tokenizers, the draft, the
/// mmproj files and Whisper.
pub fn catalogue_file_names() -> std::collections::BTreeSet<&'static str> {
    let mut names = std::collections::BTreeSet::from([DRAFT.name]);
    for model in <ModelId as clap::ValueEnum>::value_variants() {
        names.extend(
            model
                .files()
                .iter()
                .chain(model.mtp_files())
                .chain([&model.tokenizer()])
                .chain(model.mmproj().iter())
                .map(|file| file.name),
        );
    }
    names.extend(WHISPER_SMALL.iter().chain(&PPOCR).map(|file| file.name));
    names
}

/// The model by the name the CLI and the API know it: `qwen3-14b`.
impl std::fmt::Display for ModelId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match clap::ValueEnum::to_possible_value(self) {
            Some(value) => f.write_str(value.get_name()),
            None => write!(f, "{self:?}"),
        }
    }
}

/// Qwen's tokenizer.
pub const TOKENIZER: ModelFile = ModelFile {
    name: "tokenizer.json",
    url: "https://huggingface.co/Qwen/Qwen3-4B/resolve/main/tokenizer.json",
    size: 11_422_654,
    sha256: "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
};

/// How long a connection may stay silent (no byte arrives) before a read gives up.
/// There is no limit on the total time, so a slow link can still finish a big file.
pub(crate) const IDLE_TIMEOUT: Duration = Duration::from_secs(30);

/// A client whose reads give up after `idle` of silence. It trusts the certificates the
/// operating system trusts, not a list of its own: on a PC whose antivirus or company
/// proxy inspects HTTPS, a list of its own refuses every download. What is downloaded
/// is checked against a pinned SHA-256 either way.
fn agent(idle: Duration) -> ureq::Agent {
    let tls = ureq::tls::TlsConfig::builder()
        .root_certs(ureq::tls::RootCerts::PlatformVerifier)
        .build();
    ureq::Agent::config_builder()
        .tls_config(tls)
        .timeout_resolve(Some(Duration::from_secs(30)))
        .timeout_connect(Some(Duration::from_secs(30)))
        .timeout_recv_response(Some(Duration::from_secs(60)))
        .timeout_per_read(Some(idle))
        .build()
        .new_agent()
}

/// The HTTP client every download goes through. A connection that goes silent fails
/// after `IDLE_TIMEOUT` instead of blocking forever.
pub(crate) fn http() -> &'static ureq::Agent {
    #[cfg(test)]
    if let Some(short) = SHORT_IDLE.with(|c| c.get()) {
        return short;
    }
    static AGENT: OnceLock<ureq::Agent> = OnceLock::new();
    AGENT.get_or_init(|| agent(IDLE_TIMEOUT))
}

/// Every place a file can be downloaded from, in order of preference: its URL as given,
/// then its ModelScope mirror when the URL is a Hugging Face one. Never empty.
pub(crate) fn mirrors(url: &str) -> Vec<String> {
    let mut sources = vec![url.to_string()];
    if let Some(mirror) = modelscope_mirror(url) {
        sources.push(mirror);
    }
    #[cfg(test)]
    if let Some(extra) = TEST_SOURCES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(url)
    {
        sources.extend(extra.iter().cloned());
    }
    sources
}

/// The first `Ok` of `f` over `sources`, in order. Each failure is logged as `what` from
/// that source; if all fail, the last error. `sources` must not be empty.
pub(crate) fn first_ok<S: std::fmt::Display, T>(
    sources: impl IntoIterator<Item = S>,
    what: impl std::fmt::Display,
    mut f: impl FnMut(&S) -> Result<T>,
) -> Result<T> {
    let mut last = None;
    for source in sources {
        match f(&source) {
            Ok(value) => return Ok(value),
            Err(e) => {
                tracing::warn!("{what} from source {source}: {e:#}");
                last = Some(e);
            }
        }
    }
    Err(last.expect("has a source"))
}

/// `huggingface.co/<owner>/<repo>/resolve/main/<file>` as ModelScope serves it. Zhipu's
/// organisation is `zai-org` on Hugging Face and `ZhipuAI` on ModelScope; Whisper small
/// lives at `openai-mirror/whisper-small` on ModelScope.
fn modelscope_mirror(url: &str) -> Option<String> {
    let path = url.strip_prefix("https://huggingface.co/")?;
    let (owner_repo, file) = path.split_once("/resolve/main/")?;
    let owner_repo = match owner_repo {
        "openai/whisper-small" => "openai-mirror/whisper-small".to_string(),
        _ => owner_repo
            .strip_prefix("zai-org/")
            .map_or_else(|| owner_repo.to_string(), |name| format!("ZhipuAI/{name}")),
    };
    Some(format!(
        "https://www.modelscope.cn/models/{owner_repo}/resolve/master/{file}"
    ))
}

#[cfg(test)]
static TEST_SOURCES: std::sync::LazyLock<
    std::sync::Mutex<std::collections::HashMap<String, Vec<String>>>,
> = std::sync::LazyLock::new(Default::default);

/// Gives `url` extra sources until the guard drops, so the tests of downloads from several
/// sources can point at their own servers (a reused port must not inherit them).
#[cfg(test)]
pub(crate) fn set_mirrors(url: &str, others: Vec<String>) -> MirrorGuard {
    TEST_SOURCES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(url.to_string(), others);
    MirrorGuard(url.to_string())
}

/// Removes the extra sources of its URL when dropped.
#[cfg(test)]
#[must_use]
pub(crate) struct MirrorGuard(String);

#[cfg(test)]
impl Drop for MirrorGuard {
    fn drop(&mut self) {
        TEST_SOURCES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&self.0);
    }
}

#[cfg(test)]
thread_local! {
    /// The client this thread uses instead of the shared one, set by `with_short_idle`.
    static SHORT_IDLE: std::cell::Cell<Option<&'static ureq::Agent>> =
        const { std::cell::Cell::new(None) };
}

/// Runs `f` with a client that gives up after one second of silence on this thread, so
/// the tests of stalled connections are quick. Other tests keep the real timeout.
#[cfg(test)]
pub(crate) fn with_short_idle<R>(f: impl FnOnce() -> R) -> R {
    let short: &'static ureq::Agent = Box::leak(Box::new(agent(Duration::from_secs(1))));
    SHORT_IDLE.with(|c| c.set(Some(short)));
    let out = f();
    SHORT_IDLE.with(|c| c.set(None));
    out
}

/// How a request failed: a network or server hiccup worth another try, or an answer
/// (or a local error) that will not change.
pub(crate) enum Failure {
    Retry(anyhow::Error),
    Fatal(anyhow::Error),
}

/// Whether a failed request is worth repeating: the network dropped or went silent, or
/// the server is busy (5xx, 429). Other answers, 4xx say, will not change.
pub(crate) fn is_retryable(e: &ureq::Error) -> bool {
    match e {
        ureq::Error::StatusCode(c) => *c >= 500 || *c == 429,
        other => is_network(other),
    }
}

/// Whether `e` is the network failing: it dropped, went silent or could not be reached.
pub(crate) fn is_network(e: &ureq::Error) -> bool {
    matches!(
        e,
        ureq::Error::Timeout(_)
            | ureq::Error::Io(_)
            | ureq::Error::ConnectionFailed
            | ureq::Error::HostNotFound
    )
}

/// Where new downloads go: the first models folder (see `models_dir` for how the
/// folders are chosen).
pub fn default_dir() -> PathBuf {
    crate::models_dir::current().path.clone()
}

/// Models directory for the tests with real GGUFs: that of `IAMULE_TEST_MODEL`
/// when given, so they also work from a worktree with no `models/` beside the
/// crate.
#[cfg(test)]
pub(crate) fn test_models_dir() -> PathBuf {
    std::env::var_os("IAMULE_TEST_MODEL")
        .and_then(|path| Path::new(&path).parent().map(Path::to_path_buf))
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models"))
}

/// The GGUF to load in a test that names a model directly: `IAMULE_TEST_MODEL`
/// when set (so the test can run against the full GGUF or the `first4` cut
/// indifferently — both fit the same code path, and the `first4` is the only
/// one that fits 15 GB of RAM), or the manifest's file name in the test models
/// directory otherwise.
#[cfg(test)]
pub(crate) fn test_model_path(id: ModelId) -> PathBuf {
    if let Some(path) = std::env::var_os("IAMULE_TEST_MODEL") {
        PathBuf::from(path)
    } else {
        test_models_dir().join(id.file().name)
    }
}

/// The files not yet in `dirs` (absent, or not the expected size). Only the size
/// is checked, so a corrupt file of the right size counts as present here;
/// `ensure` verifies the bytes and replaces it.
/// A file counts as present if any folder of `dirs` has it.
pub fn missing_in<'a>(dirs: &[impl AsRef<Path>], files: &[ModelFile<'a>]) -> Vec<ModelFile<'a>> {
    let present = |f: &ModelFile| {
        dirs.iter()
            .any(|dir| fs::metadata(dir.as_ref().join(f.name)).is_ok_and(|m| m.len() == f.size))
    };
    files.iter().filter(|f| !present(f)).copied().collect()
}

/// Whether every GGUF of `model` is in the models folders (by size, as `missing_in`).
pub fn on_disk(model: ModelId) -> bool {
    missing_in(crate::models_dir::folders(), model.files()).is_empty()
}

/// Callers that still pass one file of a split model get all of its GGUFs.
fn with_split_ggufs<'a>(files: &[ModelFile<'a>]) -> Vec<ModelFile<'a>> {
    let split = files.iter().any(|f| f.name == GLM45_AIR_1.name)
        && !files.iter().any(|f| f.name == GLM45_AIR_2.name);
    let mut out = Vec::with_capacity(files.len() + usize::from(split));
    for f in files {
        if split && f.name == GLM45_AIR_1.name {
            out.extend_from_slice(ModelId::Glm45Air.files());
        } else {
            out.push(*f);
        }
    }
    out
}

/// Makes sure `files` are in `dir`: an exact local copy is reused first (LM
/// Studio, a Hugging Face snapshot, an Ollama blob from `hf.co/…` or another
/// `models/` folder), then it asks and downloads what is missing. Answers
/// `false` if the user declined the download.
pub fn ensure(dir: &Path, files: &[ModelFile], assume_yes: bool) -> Result<bool> {
    ensure_for(dir, files, assume_yes, "", &Why::client())
}

/// `ensure`, saying what the files are for and which catalogue model they belong to,
/// so the Downloads screen can show it.
pub fn ensure_for(
    dir: &Path,
    files: &[ModelFile],
    assume_yes: bool,
    model: &str,
    why: &Why,
) -> Result<bool> {
    let files = &with_split_ggufs(files);
    let mut todo = Vec::new();
    for file in files {
        // An exact copy in any of the models folders is already installed.
        if exact_in(crate::models_dir::folders(), file) {
            continue;
        }
        // `install` also checks the destination: a file of the right size but
        // wrong bytes is replaced without any network request.
        match crate::local_gguf::install(file, dir, model, why) {
            Ok(true) => continue,
            Ok(false) => {}
            // A copy that fails (the source changed, an I/O error on the library
            // disk) must not abort the start: the verified download is the fallback.
            Err(e) => tracing::warn!(file = file.name, "local GGUF not usable: {e:#}"),
        }
        todo.push(*file);
    }
    if todo.is_empty() {
        return Ok(true);
    }
    let total: u64 = todo.iter().map(|f| f.size).sum();
    eprintln!(
        "IAMule needs to download {} ({}) into {}:",
        if todo.len() == 1 {
            "1 file"
        } else {
            "some files"
        },
        human(total),
        dir.display()
    );
    for f in &todo {
        eprintln!("  {}  {}", f.name, human(f.size));
    }
    if !assume_yes && !confirm_download()? {
        return Ok(false);
    }
    fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    // Every file is queued before the first one downloads, so the screen shows the line.
    let mut queued = todo
        .iter()
        .map(|f| begin_transfer(f, model, why))
        .collect::<Vec<_>>()
        .into_iter();
    for (f, transfer) in todo.iter().zip(queued.by_ref()) {
        // One download of a file at a time: two would write the same `.part`.
        let lock = file_lock(f.name);
        let _one = lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if exact_in(crate::models_dir::folders(), f) {
            transfer.done();
            continue;
        }
        if let Err(e) = download_tracked(f, dir, transfer) {
            // The files behind it did not even start: they stop for the same reason.
            let (reason, status) = StopReason::of(&e, false);
            for rest in queued {
                rest.stopped(reason, status);
            }
            return Err(e);
        }
        crate::local_gguf::mark_verified(&dir.join(f.name), f);
    }
    Ok(true)
}

/// Whether any of `folders` holds an exact copy of `file` (size and SHA-256).
/// The lock of the download of the file `name`, in this process.
fn file_lock(name: &str) -> std::sync::Arc<std::sync::Mutex<()>> {
    type Locks = std::collections::HashMap<String, std::sync::Arc<std::sync::Mutex<()>>>;
    static LOCKS: OnceLock<std::sync::Mutex<Locks>> = OnceLock::new();
    let mut locks = (LOCKS.get_or_init(Default::default).lock())
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    locks.entry(name.to_string()).or_default().clone()
}

fn exact_in(folders: &[PathBuf], file: &ModelFile) -> bool {
    (folders.iter()).any(|dir| crate::local_gguf::is_exact(&dir.join(file.name), file))
}

fn begin_transfer(f: &ModelFile, model: &str, why: &Why) -> Transfer {
    let kind = if why.purpose == Purpose::Libraries {
        Kind::Library
    } else {
        Kind::File
    };
    transfers::global().begin(kind, f.name, model, f.size, why)
}

/// `download`, its progress shown on the console and on the Downloads screen.
pub fn download_shown(f: &ModelFile, dir: &Path, model: &str, why: &Why) -> Result<()> {
    download_tracked(f, dir, begin_transfer(f, model, why))
}

fn download_tracked(f: &ModelFile, dir: &Path, transfer: Transfer) -> Result<()> {
    let mut last = Instant::now();
    let started = Instant::now();
    let mut first = None;
    let downloaded = download_steps(f, dir, &mut |step| match step {
        Step::Bytes(done) => {
            transfer.advance(done);
            let first = *first.get_or_insert(done);
            if last.elapsed() >= Duration::from_millis(500) || done == f.size {
                last = Instant::now();
                let rate = (done - first) as f64 / started.elapsed().as_secs_f64().max(1e-3);
                eprint!(
                    "\r  {}  {:>3.0}%  {} of {}  {}/s      ",
                    f.name,
                    100.0 * done as f64 / f.size as f64,
                    human(done),
                    human(f.size),
                    human(rate as u64)
                );
            }
        }
        Step::Source(url) => {
            let (origin, host) = origin_of(url);
            transfer.origin(origin, host);
        }
        Step::Retry(attempt) => transfer.retrying(attempt),
        Step::Verifying => transfer.verifying(),
    });
    match downloaded {
        Ok(()) => {
            transfer.done();
            eprintln!("\r  {}  done, verified{:40}", f.name, "");
            Ok(())
        }
        Err(e) => {
            let (reason, status) = StopReason::of(&e, false);
            transfer.stopped(reason, status);
            Err(e).with_context(|| format!("downloading {}", f.name))
        }
    }
}

/// The origin a download URL stands for, and its host.
pub(crate) fn origin_of(url: &str) -> (Origin, &str) {
    let host = url
        .split_once("://")
        .map_or(url, |(_, rest)| rest)
        .split('/')
        .next()
        .unwrap_or_default();
    if host == "huggingface.co" {
        (Origin::HuggingFace, host)
    } else {
        (Origin::Mirror, host)
    }
}

/// What a download reports while it runs.
pub(crate) enum Step<'a> {
    /// Bytes on disk so far.
    Bytes(u64),
    /// The source (URL) the next bytes come from.
    Source(&'a str),
    /// Attempt number (2 or more) after a failed one.
    Retry(u32),
    /// All bytes are on disk; the SHA-256 is being computed.
    Verifying,
}

pub fn confirm(question: &str) -> Result<bool> {
    confirm_from(io::stdin().lock(), question)
}

/// Asks before a download just described on stderr.
pub fn confirm_download() -> Result<bool> {
    confirm(if crate::term::spanish() {
        "¿Lo descargo ahora? [S/n] "
    } else {
        "Download now? [Y/n] "
    })
}

/// `confirm` reading the answer from `input`: a console, a pipe or a test.
fn confirm_from(mut input: impl BufRead, question: &str) -> Result<bool> {
    eprint!("{question}");
    io::stderr().flush()?;
    let mut answer = String::new();
    // End of input (no console: the desktop app starts the node with a null stdin) counts
    // as "no": never download unasked, and never wait.
    if input.read_line(&mut answer)? == 0 {
        eprintln!();
        return Ok(false);
    }
    Ok(matches!(
        answer.trim().to_lowercase().as_str(),
        "" | "y" | "yes" | "s" | "si" | "sí"
    ))
}

/// Attempts to finish one file when the network fails midway.
const DOWNLOAD_ATTEMPTS: u32 = 5;

/// The wait before the first retry of a download; each retry waits twice as long.
#[cfg(not(test))]
const RETRY_WAIT: Duration = Duration::from_secs(2);
/// Short in tests.
#[cfg(test)]
const RETRY_WAIT: Duration = Duration::from_millis(20);

/// One request for the rest of `file` (from byte `have` of the `.part` file), appended
/// to it. Returns the bytes on disk when the body ends. A network error is `Retry` and
/// leaves what arrived on disk; a local one (the disk, say) is `Fatal`.
fn transfer(
    file: &ModelFile,
    url: &str,
    part: &Path,
    mut have: u64,
    progress: &mut dyn FnMut(Step),
) -> std::result::Result<u64, Failure> {
    // Keeps the error's type: a full disk is told apart from other failures.
    let fatal = |e: std::io::Error| Failure::Fatal(e.into());
    let mut request = http().get(url);
    if have > 0 {
        request = request.header("Range", format!("bytes={have}-"));
    }
    let mut response = request.call().map_err(|e| {
        let retry = is_retryable(&e);
        let e = anyhow::Error::new(e);
        if retry {
            Failure::Retry(e)
        } else {
            Failure::Fatal(e)
        }
    })?;
    // A server that ignores Range sends the whole file again.
    let resumed = response.status().as_u16() == 206;
    if !resumed {
        have = 0;
    }
    let mut out = OpenOptions::new()
        .create(true)
        .write(true)
        .append(resumed)
        .truncate(!resumed)
        .open(part)
        .map_err(fatal)?;
    let mut body = response.body_mut().with_config().limit(u64::MAX).reader();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        // A body that breaks is the network: say so, as a request that fails does.
        let n = body
            .read(&mut buf)
            .map_err(|e| Failure::Retry(ureq::Error::Io(e).into()))?;
        if n == 0 {
            break;
        }
        if have + n as u64 > file.size {
            return Err(Failure::Fatal(anyhow::anyhow!(
                "the server sent more than {} bytes",
                file.size
            )));
        }
        out.write_all(&buf[..n]).map_err(fatal)?;
        have += n as u64;
        progress(Step::Bytes(have));
    }
    out.flush().map_err(fatal)?;
    Ok(have)
}

/// Downloads `file` into `dir`, resuming a previous attempt, and keeps it only
/// if its size and SHA-256 match. `progress` receives the bytes on disk so far. Each
/// source is tried in turn; the bytes already on disk are the same in all of them, so the
/// next source resumes where the last stopped. A source that resumed bytes some other
/// left and then fails the checksum starts over from byte 0 once (the bad bytes may not be
/// its own).
#[cfg(test)]
pub fn download(file: &ModelFile, dir: &Path, mut progress: impl FnMut(u64)) -> Result<()> {
    download_steps(file, dir, &mut |step| {
        if let Step::Bytes(done) = step {
            progress(done);
        }
    })
}

/// `download`, reporting every `Step`.
pub(crate) fn download_steps(
    file: &ModelFile,
    dir: &Path,
    progress: &mut dyn FnMut(Step),
) -> Result<()> {
    let part = dir.join(format!("{}.part", file.name));
    first_ok(mirrors(file.url), file.name, |url| {
        progress(Step::Source(url));
        download_from(file, url, &part, progress)
    })?;
    replace_file(&part, &dir.join(file.name))
}

/// Moves `from` to `to` so it shows up all at once. On Windows `rename` already
/// replaces the destination; if the system insists on not doing so, the
/// destination is removed and the rename repeated. `from` is already verified
/// when this is called.
pub(crate) fn replace_file(from: &Path, to: &Path) -> Result<()> {
    if let Err(e) = fs::rename(from, to) {
        if to.exists() {
            fs::remove_file(to)?;
            fs::rename(from, to)?;
        } else {
            return Err(e.into());
        }
    }
    Ok(())
}

/// `download` from one source, up to the verified `.part` file (not renamed). A file
/// that fails the checksum is deleted; if this source had resumed it, it is fetched
/// again from the start.
fn download_from(
    file: &ModelFile,
    url: &str,
    part: &Path,
    progress: &mut dyn FnMut(Step),
) -> Result<()> {
    let mut have = fs::metadata(part).map_or(0, |m| m.len());
    if have > file.size {
        fs::remove_file(part)?;
        have = 0;
    }
    let resumed = have > 0;

    let mut attempt = 1;
    while have < file.size {
        let failure = match transfer(file, url, part, have, progress) {
            Ok(now) => {
                have = now;
                // A body that ended early without an error is a failed attempt too.
                anyhow::anyhow!(
                    "the download stopped at {} of {}; run again to resume",
                    human(have),
                    human(file.size)
                )
            }
            Err(Failure::Fatal(e)) => return Err(e),
            // What arrived is on disk: the next attempt resumes from there.
            Err(Failure::Retry(e)) => {
                have = fs::metadata(part).map_or(0, |m| m.len());
                e
            }
        };
        if have >= file.size {
            break;
        }
        if attempt >= DOWNLOAD_ATTEMPTS {
            return Err(failure.context(Exhausted(DOWNLOAD_ATTEMPTS)));
        }
        let wait = RETRY_WAIT * (1 << (attempt - 1));
        tracing::warn!(
            "download of {} interrupted at {have} bytes (attempt {attempt} of {DOWNLOAD_ATTEMPTS}), retrying in {wait:?}: {failure:#}",
            file.name
        );
        std::thread::sleep(wait);
        attempt += 1;
        progress(Step::Retry(attempt));
    }
    // An incomplete file is kept so the next attempt resumes it.
    ensure!(
        have == file.size,
        "the download stopped at {} of {}; run again to resume",
        human(have),
        human(file.size)
    );

    progress(Step::Verifying);
    let actual = sha256_hex(part)?;
    if actual != file.sha256 {
        fs::remove_file(part)?;
        if resumed {
            tracing::warn!(
                "{} resumed from {url} failed the checksum; fetching it again from the start",
                file.name
            );
            return download_from(file, url, part, progress);
        }
        return Err(anyhow::Error::new(BadChecksum).context(format!(
            "expected {}, got {actual}; the file was discarded",
            file.sha256
        )));
    }
    Ok(())
}

pub(crate) fn sha256_hex(path: &Path) -> Result<String> {
    sha256_hex_watched(path, |_| Ok(()))
}

/// `sha256_hex`, telling `on_read` how many bytes each read brought; an error of
/// `on_read` stops the reading.
pub(crate) fn sha256_hex_watched(
    path: &Path,
    mut on_read: impl FnMut(u64) -> Result<()>,
) -> Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        on_read(n as u64)?;
    }
    Ok(hex_of(hasher))
}

/// Lowercase hex of a finished hash.
pub(crate) fn hex_of(hasher: Sha256) -> String {
    hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

pub fn human(bytes: u64) -> String {
    const GB: f64 = (1u64 << 30) as f64;
    const MB: f64 = (1u64 << 20) as f64;
    let b = bytes as f64;
    if b >= GB {
        format!("{:.2} GB", b / GB)
    } else {
        format!("{:.1} MB", b / MB)
    }
}

#[cfg(test)]
mod tests {
    use std::io::BufReader;

    use super::*;
    use crate::testserver::{Mode, Server};

    #[test]
    fn confirm_reads_the_answer_from_any_reader_and_no_input_is_no() {
        let ask = |input: &str| confirm_from(input.as_bytes(), "? ").unwrap();
        // A pipe (`echo y | iamule download`) answers like a console.
        for yes in ["y\n", "Y\n", "yes\n", "s\n", "sí\n", "\n"] {
            assert!(ask(yes), "{yes:?}");
        }
        for no in ["n\n", "no\n", "x\n", ""] {
            assert!(!ask(no), "{no:?}");
        }
    }

    #[test]
    fn glm53_flash_shards_are_listed_in_order() {
        let shards = [
            GLM53_FLASH_1,
            GLM53_FLASH_2,
            GLM53_FLASH_3,
            GLM53_FLASH_4,
            GLM53_FLASH_5,
            GLM53_FLASH_6,
        ];
        for (i, shard) in shards.iter().enumerate() {
            let suffix = format!("-0000{}-of-00006.gguf", i + 1);
            assert!(shard.name.ends_with(&suffix), "{}", shard.name);
            assert!(shard.url.ends_with(&format!("UD-Q4_K_XL/{}", shard.name)));
            assert_eq!(shard.sha256.len(), 64);
        }
        // Total listed by Hugging Face for the UD-Q4_K_XL folder.
        assert_eq!(shards.iter().map(|s| s.size).sum::<u64>(), 199_707_321_472);
        assert_eq!(GLM53_FLASH_TOKENIZER.sha256.len(), 64);
    }

    #[test]
    fn mirrors_map_urls_to_their_sources() {
        let hf = "https://huggingface.co/Qwen/Qwen3-14B-GGUF/resolve/main/Qwen3-14B-Q4_K_M.gguf";
        let zai = "https://huggingface.co/zai-org/GLM-4.7-Flash/resolve/main/model-00048-of-00048.safetensors";
        let whisper = WHISPER_SMALL[0].url;
        let cuda = crate::cuda_libs::LIBS[0].archive.url;
        let local = "http://127.0.0.1:1234/file";
        for (url, want) in [
            (
                hf,
                vec![
                    hf,
                    "https://www.modelscope.cn/models/Qwen/Qwen3-14B-GGUF/resolve/master/Qwen3-14B-Q4_K_M.gguf",
                ],
            ),
            (
                zai,
                vec![
                    zai,
                    "https://www.modelscope.cn/models/ZhipuAI/GLM-4.7-Flash/resolve/master/model-00048-of-00048.safetensors",
                ],
            ),
            (
                whisper,
                vec![
                    whisper,
                    "https://www.modelscope.cn/models/openai-mirror/whisper-small/resolve/master/config.json",
                ],
            ),
            (local, vec![local]),
            (cuda, vec![cuda]),
        ] {
            assert_eq!(mirrors(url), want, "{url}");
        }
    }

    /// The Hugging Face API on 2026-12-25 confirmed the URL, size and LFS SHA-256
    /// of `model.safetensors`; the other three are pinned by their downloaded bytes.
    #[test]
    fn whisper_small_files_are_pinned_and_catalogued() {
        let catalogue = catalogue_file_names();
        for file in WHISPER_SMALL {
            assert!(file.name.starts_with("whisper-small-"));
            assert!(
                file.url
                    .starts_with("https://huggingface.co/openai/whisper-small/resolve/main/")
            );
            assert!(crate::manifest::is_sha256_hex(file.sha256), "{}", file.name);
            assert!(catalogue.contains(file.name), "{}", file.name);
            assert_eq!(mirrors(file.url).len(), 2, "{}", file.url);
        }
    }

    #[test]
    fn every_pinned_file_has_a_modelscope_mirror() {
        use clap::ValueEnum;
        for id in ModelId::value_variants() {
            let files = [Some(id.file()), Some(id.tokenizer()), id.draft(), id.mtp()];
            for file in files.into_iter().flatten() {
                assert_eq!(mirrors(file.url).len(), 2, "{}", file.url);
            }
        }
    }

    /// Downloads compare their hash with `==` to `hex_of`, which is lowercase.
    #[test]
    fn every_pinned_sha256_is_lowercase_hex() {
        use clap::ValueEnum;
        for id in ModelId::value_variants() {
            let files = (id.files().iter().chain(id.mtp_files()).copied())
                .chain([id.tokenizer()])
                .chain(id.draft());
            for file in files {
                assert!(
                    crate::manifest::is_sha256_hex(file.sha256),
                    "{}: {}",
                    file.name,
                    file.sha256
                );
            }
        }
    }

    /// Hugging Face API verification on 2026-12-25 confirmed the URL, byte size,
    /// LFS SHA-256 and Apache-2.0 license of every mmproj pin; this test guards
    /// the local invariants that need no network access.
    #[test]
    fn vision_files_are_pinned() {
        use clap::ValueEnum;
        let catalogue = catalogue_file_names();
        let mut non_vision = std::collections::BTreeSet::from([DRAFT.name]);
        for id in ModelId::value_variants() {
            non_vision.extend(
                id.files()
                    .iter()
                    .chain(id.mtp_files())
                    .chain([&id.tokenizer()])
                    .map(|file| file.name),
            );
        }
        let mut seen = std::collections::BTreeSet::new();
        for id in ModelId::value_variants() {
            let Some(file) = id.mmproj() else {
                continue;
            };
            assert!(
                crate::manifest::is_sha256_hex(file.sha256),
                "{}: {}",
                file.name,
                file.sha256
            );
            assert!(file.size > 100_000_000, "{}: {}", file.name, file.size);
            assert!(
                file.url.starts_with("https://huggingface.co/"),
                "{}: {}",
                file.name,
                file.url
            );
            assert_eq!(mirrors(file.url).len(), 2, "{}", file.url);
            assert!(
                !non_vision.contains(file.name),
                "mmproj name collides with another catalogue file: {}",
                file.name
            );
            assert!(
                seen.insert(file.name),
                "duplicate mmproj name: {}",
                file.name
            );
            assert!(
                catalogue.contains(file.name),
                "missing from catalogue_file_names: {}",
                file.name
            );
        }
        assert_eq!(seen.len(), 10);
    }

    /// Hugging Face API verification on 2026-12-28 confirmed the URL, byte size, LFS
    /// SHA-256 and license of every pin (docs/2026-12-28-issue-253-ficheros-vision.md);
    /// this test guards the local invariants and that none of them is connected.
    #[test]
    fn unconnected_vision_files_are_pinned() {
        use clap::ValueEnum;
        let catalogue = catalogue_file_names();
        let mut seen = std::collections::BTreeSet::new();
        for id in ModelId::value_variants() {
            let Some(file) = id.unconnected_mmproj() else {
                continue;
            };
            assert!(id.mmproj().is_none(), "{id} is already connected");
            assert!(!id.media().image, "{id} must not announce images yet");
            assert!(
                crate::manifest::is_sha256_hex(file.sha256),
                "{}: {}",
                file.name,
                file.sha256
            );
            assert!(file.size > 100_000_000, "{}: {}", file.name, file.size);
            assert!(
                file.url.starts_with("https://huggingface.co/"),
                "{}: {}",
                file.name,
                file.url
            );
            assert_eq!(mirrors(file.url).len(), 2, "{}", file.url);
            assert!(
                !catalogue.contains(file.name),
                "unconnected mmproj is already a catalogue file: {}",
                file.name
            );
            assert!(
                seen.insert(file.name),
                "duplicate mmproj name: {}",
                file.name
            );
        }
        assert_eq!(seen.len(), 6);
        assert_eq!(
            ModelId::Qwen4_35bA3b.unconnected_mmproj(),
            Some(QWEN4_35B_A3B_MMPROJ)
        );
        assert_eq!(ModelId::NemotronBoltE2b.unconnected_mmproj(), None);
    }

    #[test]
    fn media_follows_the_vision_file() {
        use clap::ValueEnum;
        for id in ModelId::value_variants() {
            let has_vision = id.mmproj().is_some();
            assert_eq!(
                id.media(),
                Media {
                    image: has_vision,
                    video: has_vision,
                    audio: false,
                },
                "{id}"
            );
        }
        assert!(!ModelId::Qwen4_35bA3b.media().image);
        assert!(!ModelId::Gemma4_26bA4b.media().image);
    }

    #[test]
    fn vision_files_are_never_downloaded_with_the_model() {
        use clap::ValueEnum;
        for id in ModelId::value_variants() {
            let Some(mmproj) = id.mmproj() else {
                continue;
            };
            assert!(!id.files().contains(&mmproj), "{id} files()");
            assert!(
                !model_files(Some(*id)).contains(&mmproj),
                "{id} model_files()"
            );
        }
    }

    fn body() -> Vec<u8> {
        (0..300_000u32).map(|i| (i % 251) as u8).collect()
    }

    fn hash_of(bytes: &[u8]) -> String {
        Sha256::digest(bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect()
    }

    /// Two servers with the same body: `a` in `mode`, `b` its second source.
    fn mirrored_pair(mode: Mode) -> (Server, Server, MirrorGuard) {
        let (a, b) = (Server::start(body()), Server::start(body()));
        a.set_mode(mode);
        let guard = set_mirrors(&a.url, vec![b.url.clone()]);
        (a, b, guard)
    }

    fn model_file<'a>(url: &'a str, sha256: &'a str) -> ModelFile<'a> {
        ModelFile {
            name: "m.gguf",
            url,
            size: body().len() as u64,
            sha256,
        }
    }

    #[test]
    fn downloads_and_verifies_a_file() {
        let dir = tempfile::tempdir().unwrap();
        let url = Server::start(body()).url;
        let sha = hash_of(&body());
        let file = ModelFile {
            name: "m.gguf",
            url: &url,
            size: body().len() as u64,
            sha256: &sha,
        };
        assert_eq!(missing_in(&[dir.path()], &[file]).len(), 1);
        let mut seen = 0;
        download(&file, dir.path(), |done| seen = done).unwrap();
        assert_eq!(seen, file.size);
        assert_eq!(fs::read(dir.path().join("m.gguf")).unwrap(), body());
        assert!(!dir.path().join("m.gguf.part").exists());
        assert!(missing_in(&[dir.path()], &[file]).is_empty());
    }

    #[test]
    fn an_exact_copy_in_another_folder_counts_as_installed() {
        let (first, second) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let folders = [first.path().to_path_buf(), second.path().to_path_buf()];
        let sha = hash_of(&body());
        let file = model_file("http://unused.invalid/m.gguf", &sha);
        assert!(!exact_in(&folders, &file));
        // A truncated copy in the first folder does not count...
        fs::write(first.path().join("m.gguf"), &body()[..3]).unwrap();
        assert!(!exact_in(&folders, &file));
        // ...and the exact one in the second does.
        fs::write(second.path().join("m.gguf"), body()).unwrap();
        assert!(exact_in(&folders, &file));
    }

    #[test]
    fn the_files_behind_a_failed_one_stop_for_the_same_reason() {
        use crate::transfers::{State, StopReason};
        let dir = tempfile::tempdir().unwrap();
        let server = Server::start(body());
        server.set_mode(Mode::Gone);
        let sha = hash_of(&body());
        let file = |name| ModelFile {
            name,
            url: &server.url,
            size: body().len() as u64,
            sha256: &sha,
        };
        let files = [file("queued-first.gguf"), file("queued-second.gguf")];
        ensure_for(dir.path(), &files, true, "queue-test", &Why::client()).unwrap_err();
        let rows: Vec<_> = crate::transfers::global()
            .rows()
            .into_iter()
            .filter(|r| r.model == "queue-test")
            .collect();
        assert_eq!(rows.len(), 2);
        for row in rows {
            assert_eq!(row.state, State::Stopped, "{}", row.name);
            assert_eq!(row.reason, Some(StopReason::Server));
            assert_eq!(row.http_status, Some(404));
        }
    }

    #[test]
    fn a_gone_source_falls_to_the_next() {
        let dir = tempfile::tempdir().unwrap();
        let (a, _b, _mirrors) = mirrored_pair(Mode::Gone);
        let sha = hash_of(&body());
        let file = model_file(&a.url, &sha);
        download(&file, dir.path(), |_| {}).unwrap();
        assert_eq!(fs::read(dir.path().join("m.gguf")).unwrap(), body());
    }

    #[test]
    fn a_download_resumes_from_the_other_source() {
        let dir = tempfile::tempdir().unwrap();
        let (a, b, _mirrors) = mirrored_pair(Mode::Gone);
        let sha = hash_of(&body());
        let file = model_file(&a.url, &sha);
        let half = body().len() / 2;
        fs::write(dir.path().join("m.gguf.part"), &body()[..half]).unwrap();
        download(&file, dir.path(), |_| {}).unwrap();
        assert_eq!(b.starts.recv().unwrap(), half as u64);
        assert_eq!(fs::read(dir.path().join("m.gguf")).unwrap(), body());
    }

    #[test]
    fn a_source_that_resumed_bad_bytes_starts_over() {
        let dir = tempfile::tempdir().unwrap();
        let (a, b, _mirrors) = mirrored_pair(Mode::Gone);
        let sha = hash_of(&body());
        let file = model_file(&a.url, &sha);
        let half = body().len() / 2;
        // What a failed source left: the right length, the wrong bytes.
        fs::write(dir.path().join("m.gguf.part"), vec![0xAA; half]).unwrap();
        download(&file, dir.path(), |_| {}).unwrap();
        assert_eq!(b.starts.recv().unwrap(), half as u64);
        assert_eq!(b.starts.recv().unwrap(), 0);
        assert_eq!(fs::read(dir.path().join("m.gguf")).unwrap(), body());
    }

    #[test]
    fn a_corrupt_source_is_left_for_the_next() {
        let dir = tempfile::tempdir().unwrap();
        let (a, _b, _mirrors) = mirrored_pair(Mode::Corrupt);
        let sha = hash_of(&body());
        let file = model_file(&a.url, &sha);
        download(&file, dir.path(), |_| {}).unwrap();
        assert_eq!(fs::read(dir.path().join("m.gguf")).unwrap(), body());
    }

    #[test]
    fn resumes_a_partial_download() {
        let dir = tempfile::tempdir().unwrap();
        let server = Server::start(body());
        let (url, requests) = (server.url.clone(), server.starts);
        let sha = hash_of(&body());
        let file = ModelFile {
            name: "m.gguf",
            url: &url,
            size: body().len() as u64,
            sha256: &sha,
        };
        fs::write(dir.path().join("m.gguf.part"), &body()[..100_000]).unwrap();
        download(&file, dir.path(), |_| {}).unwrap();
        assert_eq!(requests.recv().unwrap(), 100_000);
        assert_eq!(fs::read(dir.path().join("m.gguf")).unwrap(), body());
    }

    #[test]
    fn a_stalled_download_resumes_by_itself() {
        let dir = tempfile::tempdir().unwrap();
        let server = Server::start(body());
        server.set_mode(Mode::StallFirst);
        let url = server.url.clone();
        let sha = hash_of(&body());
        let file = ModelFile {
            name: "m.gguf",
            url: &url,
            size: body().len() as u64,
            sha256: &sha,
        };
        with_short_idle(|| download(&file, dir.path(), |_| {})).unwrap();
        assert_eq!(fs::read(dir.path().join("m.gguf")).unwrap(), body());
    }

    #[test]
    fn discards_a_file_with_the_wrong_checksum() {
        let dir = tempfile::tempdir().unwrap();
        let url = Server::start(body()).url;
        let file = ModelFile {
            name: "m.gguf",
            url: &url,
            size: body().len() as u64,
            sha256: "00",
        };
        let err = download(&file, dir.path(), |_| {}).unwrap_err();
        assert!(format!("{err:#}").contains("checksum mismatch"), "{err:#}");
        assert!(!dir.path().join("m.gguf").exists());
        assert!(!dir.path().join("m.gguf.part").exists());
    }

    #[test]
    fn an_exact_local_copy_is_used_without_a_request() {
        let dir = tempfile::tempdir().unwrap();
        let server = Server::start(body());
        let sha = hash_of(&body());
        let file = model_file(&server.url, &sha);
        let library = crate::local_gguf::library_with(&body());
        let ready = crate::local_gguf::with_root(library.path(), || {
            ensure(dir.path(), &[file], true).unwrap()
        });
        assert!(ready);
        assert_eq!(fs::read(dir.path().join(file.name)).unwrap(), body());
        assert_eq!(server.starts.try_iter().count(), 0);
    }

    #[test]
    fn a_file_of_the_right_size_with_wrong_bytes_is_replaced_without_a_request() {
        let dir = tempfile::tempdir().unwrap();
        let server = Server::start(body());
        let sha = hash_of(&body());
        let file = model_file(&server.url, &sha);
        let mut wrong = body();
        wrong[3] ^= 0xFF;
        fs::write(dir.path().join(file.name), &wrong).unwrap();
        let library = tempfile::tempdir().unwrap();
        fs::write(library.path().join("model.gguf"), body()).unwrap();
        let ready = crate::local_gguf::with_root(library.path(), || {
            ensure(dir.path(), &[file], true).unwrap()
        });
        assert!(ready);
        assert_eq!(fs::read(dir.path().join(file.name)).unwrap(), body());
        assert_eq!(server.starts.try_iter().count(), 0);
    }

    #[test]
    fn a_file_of_the_right_size_with_wrong_bytes_is_replaced_by_a_download() {
        let dir = tempfile::tempdir().unwrap();
        let server = Server::start(body());
        let sha = hash_of(&body());
        let file = model_file(&server.url, &sha);
        let mut wrong = body();
        wrong[3] ^= 0xFF;
        fs::write(dir.path().join(file.name), &wrong).unwrap();
        // With no local copy, the repair goes through the verified download.
        assert!(ensure(dir.path(), &[file], true).unwrap());
        assert_eq!(fs::read(dir.path().join(file.name)).unwrap(), body());
        assert_eq!(server.starts.try_iter().count(), 1);
    }

    #[test]
    fn keeps_an_incomplete_download_for_the_next_attempt() {
        let dir = tempfile::tempdir().unwrap();
        let url = Server::start(body()[..200_000].to_vec()).url;
        let sha = hash_of(&body());
        let file = ModelFile {
            name: "m.gguf",
            url: &url,
            size: body().len() as u64,
            sha256: &sha,
        };
        let err = download(&file, dir.path(), |_| {}).unwrap_err();
        assert!(
            format!("{err:#}").contains("run again to resume"),
            "{err:#}"
        );
        assert_eq!(
            fs::metadata(dir.path().join("m.gguf.part")).unwrap().len(),
            200_000
        );
    }

    /// Qwen3.8-27B: dense (no experts), thinks, keeps a fixed state (its linear
    /// blocks fold positions in; it rolls back inside the marks window), and has
    /// no draft nor a separate MTP file.
    #[test]
    fn qwen38_is_dense_with_fixed_state_and_no_draft() {
        let id = ModelId::Qwen38_27b;
        assert!(!id.is_moe());
        assert!(id.thinks());
        // 16 full-attention blocks x 4 key/value heads x 256 x 2 (keys and values) x f16.
        assert_eq!(id.kv_bytes_per_position(), 65_536);
        // 48 linear blocks: (conv 3 x 10_240 + delta 48 x 128 x 128), in f32.
        assert_eq!(id.fixed_state_bytes(), 156_893_184);
        assert!(id.rolls_back());
        assert!(id.draft().is_none());
        assert!(id.mtp().is_none());
    }

    /// 17.4 GB fit neither in 8 GB of VRAM nor in 15 GB of RAM: the model stays
    /// opt-in (`--model-id`), off the built-in ladder.
    #[test]
    fn qwen38_is_off_the_builtin_ladder() {
        let ladder = crate::ladder::Ladder::builtin();
        assert!(ladder.rungs.iter().all(|r| r.id != ModelId::Qwen38_27b));
    }

    /// The small dense Qwen3.5 models (0.8B, 2B, 4B and 9B): no experts, they
    /// think, their linear blocks keep a fixed state per conversation (and roll
    /// back inside the marks window, like every model since #75), and they
    /// have no draft nor a separate MTP file. They share Qwen3.5's tokenizer.
    #[test]
    fn qwen35_small_are_dense_with_fixed_state_and_no_draft() {
        for (id, kv, state) in [
            // 6 full-attention blocks x 2 key/value heads x 256 x 2 (keys and
            // values) x f16; 18 linear blocks: (conv 3 x 6_144 + delta 16 x
            // 128 x 128), in f32.
            (ModelId::Qwen35_0_8b, 12_288, 20_201_472),
            (ModelId::Qwen35_2b, 12_288, 20_201_472),
            // 8 full-attention blocks x 4 key/value heads x 256 x 2 (keys and
            // values) x f16; 24 linear blocks: (conv 3 x 8_192 + delta 32 x
            // 128 x 128), in f32.
            (ModelId::Qwen35_4b, 32_768, 52_690_944),
            (ModelId::Qwen35_9b, 32_768, 52_690_944),
        ] {
            assert!(!id.is_moe(), "{id}");
            assert!(id.thinks(), "{id}");
            assert_eq!(id.kv_bytes_per_position(), kv, "{id}");
            assert_eq!(id.fixed_state_bytes(), state, "{id}");
            assert!(id.rolls_back(), "{id}");
            assert_eq!(id.draft_kv_bytes_per_position(), 0, "{id}");
            assert!(id.draft().is_none(), "{id}");
            assert!(id.mtp().is_none(), "{id}");
            assert_eq!(id.tokenizer().sha256, QWEN35_TOKENIZER.sha256, "{id}");
        }
    }

    /// SenseNova-Loop-9B is a dense Qwen3.5-style model whose loop runs 56 logical
    /// layers: its cache counts every visit, it has no draft nor MTP file, shares
    /// Qwen3.5's tokenizer and stays off the built-in ladder until its speed is known.
    #[test]
    fn sensenova_loop_9b_is_offered_outside_the_ladder() {
        let id = ModelId::SenseNovaLoop9b;
        assert_eq!(id.to_string(), "sensenova-loop-9b");
        assert_eq!(
            <ModelId as clap::ValueEnum>::from_str("sensenova-loop-9b", false).unwrap(),
            id
        );
        assert_eq!(id.file().name, "SenseNova-Loop-9B-Q4_K_M.gguf");
        assert_eq!(id.file().size, 5_818_631_168);
        assert!(!id.is_moe());
        assert!(id.thinks());
        // 14 full-attention logical layers; 42 linear ones with 32 value heads.
        assert_eq!(id.kv_bytes_per_position(), 57_344);
        assert_eq!(
            id.fixed_state_bytes(),
            42 * (3 * 8_192 + 32 * 128 * 128) * 4
        );
        assert!(id.rolls_back());
        assert!(id.draft().is_none());
        assert!(id.mtp().is_none());
        assert_eq!(id.tokenizer().sha256, QWEN35_TOKENIZER.sha256);
        let ladder = crate::ladder::Ladder::builtin();
        assert!(ladder.rungs.iter().all(|r| r.id != id));
    }

    #[test]
    #[ignore = "downloads 18.6 GB"]
    fn fetch_the_moe_model() {
        let dir = test_models_dir();
        fs::create_dir_all(&dir).unwrap();
        assert!(ensure(&dir, &[QWEN3_30B_A3B], true).unwrap());
        let len = fs::metadata(dir.join(QWEN3_30B_A3B.name)).unwrap().len();
        assert_eq!(len, QWEN3_30B_A3B.size);
    }

    fn tokens_of(path: &Path) -> Vec<String> {
        use candle_core::quantized::gguf_file::Content;
        let mut reader = BufReader::new(File::open(path).unwrap());
        let content = Content::read(&mut reader).unwrap();
        content.metadata["tokenizer.ggml.tokens"]
            .to_vec()
            .unwrap()
            .iter()
            .map(|v| v.to_string().unwrap().clone())
            .collect()
    }

    #[test]
    fn models_without_a_draft_reserve_no_draft_kv_cache() {
        assert_eq!(ModelId::MiniCpm5_15bA2_5b.draft(), None);
        assert_eq!(ModelId::MiniCpm5_15bA2_5b.draft_kv_bytes_per_position(), 0);
        assert_eq!(ModelId::Qwen35_35bA3b.draft_kv_bytes_per_position(), 0);
    }

    #[test]
    #[ignore = "needs the 30B model"]
    fn draft_and_moe_share_the_tokenizer() {
        let dir = test_models_dir();
        let draft = tokens_of(&dir.join(DRAFT.name));
        let moe = tokens_of(&dir.join(QWEN3_30B_A3B.name));
        assert!(!draft.is_empty());
        assert_eq!(draft, moe);
    }

    #[test]
    fn hy3_is_a_five_part_moe_fetched_by_pieces() {
        let id = ModelId::Hy3;
        assert_eq!(id.to_string(), "hy3");
        assert!(id.is_moe() && id.thinks() && id.rolls_back() && id.pieces_only());
        assert_eq!(id.files().len(), 5);
        assert_eq!(
            id.files().iter().map(|f| f.size).sum::<u64>(),
            182_158_227_360
        );
        assert_eq!(id.kv_bytes_per_position(), 327_680);
        assert_eq!(
            (id.fixed_state_bytes(), id.draft_kv_bytes_per_position()),
            (0, 0)
        );
        assert_eq!((id.draft(), id.mtp()), (None, None));
        assert_eq!(id.tokenizer().name, "Hy3-tokenizer.json");
        // A client downloads the tokenizer; the GGUFs come by pieces.
        let files = model_files(Some(id));
        assert!(
            files.iter().all(|f| !f.name.ends_with(".gguf")),
            "{files:?}"
        );
        assert!(files.iter().any(|f| f.name == "Hy3-tokenizer.json"));
    }

    #[test]
    fn only_the_models_that_need_the_network_are_fetched_by_pieces_alone() {
        use clap::ValueEnum;
        let only: Vec<_> = ModelId::value_variants()
            .iter()
            .filter(|m| m.pieces_only())
            .collect();
        assert_eq!(only, [&ModelId::Hy3, &ModelId::Glm53Flash]);
        assert!(
            model_files(Some(ModelId::Qwen3_4b))
                .iter()
                .any(|f| f.name == TARGET.name)
        );
    }

    /// The figures the report quotes: what a network must offer to choose and to keep Hy3.
    #[test]
    fn hy3_network_needs_are_what_the_report_says() {
        use crate::ladder::{LADDER_UP_MARGIN, Ladder, Rung};
        let ladder = Ladder {
            rungs: vec![Rung::of(ModelId::Hy3)],
        };
        let rung = &ladder.rungs[0];
        assert!(ladder.needed(0, LADDER_UP_MARGIN) > 1.3 * rung.need as f64);
        assert!(
            rung.coordinator < 2_000_000_000,
            "a client coordinates Hy3 in under 2 GB of files"
        );
    }

    #[test]
    fn hy3_is_off_the_builtin_ladder() {
        assert!(
            !crate::ladder::Ladder::builtin()
                .ids()
                .contains(&ModelId::Hy3)
        );
    }

    /// As with GLM-4.5-Air, the MTP block inside the GGUF (block 80) is in the
    /// layout and its pieces count in what the nodes need, though no node runs it.
    #[test]
    fn hy3_rung_counts_the_mtp_block_like_glm45_air() {
        use crate::manifest::Manifest;
        use iamule_model::PieceId;
        let rung = crate::ladder::Rung::of(ModelId::Hy3);
        let files: u64 = ModelId::Hy3.files().iter().map(|f| f.size).sum();
        assert!(
            rung.need < files && rung.need > files - 2_000_000_000,
            "{}",
            rung.need
        );
        let m = Manifest::builtin(ModelId::Hy3);
        assert!(m.piece(&PieceId::Trunk(80)).is_some());
        assert!(
            m.piece(&PieceId::Expert {
                layer: 80,
                expert: 191
            })
            .is_some()
        );
        assert!(m.piece(&PieceId::Mtp).is_none());
    }

    /// Qwen3.6-35B-A3B reuses Qwen3.5's shape (cache, fixed state) and only its
    /// GGUF differs. Like Qwen3.5 it rolls back inside the marks window of its
    /// last call (so lookup, the draft and `keep_prefix` work on it) and, like
    /// Qwen3.5, ships the MTP layer in two safetensors shards. The tokenizer is
    /// the same file.
    #[test]
    fn qwen36_matches_qwen35_except_its_file() {
        let id = ModelId::Qwen36_35bA3b;
        let qwen35 = ModelId::Qwen35_35bA3b;
        assert_eq!(id.kv_bytes_per_position(), qwen35.kv_bytes_per_position());
        assert_eq!(id.fixed_state_bytes(), qwen35.fixed_state_bytes());
        assert!(id.rolls_back());
        assert!(id.draft().is_none());
        assert!(id.mtp().is_some());
        assert_eq!(id.mtp_files().len(), qwen35.mtp_files().len());
        assert!(id.is_moe());
        assert!(id.thinks());
        assert_eq!(id.file().name, QWEN36_35B_A3B.name);
        assert_eq!(id.file().sha256, QWEN36_35B_A3B.sha256);
        assert_ne!(id.file().sha256, qwen35.file().sha256);
        assert_eq!(id.tokenizer().sha256, qwen35.tokenizer().sha256);
        assert_eq!(id.to_string(), "qwen3.6-35b-a3b");
    }

    /// Qwen3.5-122B-A10B: MoE, 3 parts, 24 KiB KV per position, 156 MB fixed state,
    /// rolls back, no draft, 3 MTP shards.
    #[test]
    fn qwen35_122b_is_moe_with_fixed_state_and_mtp() {
        let id = ModelId::Qwen35_122bA10b;
        assert!(id.is_moe());
        assert!(id.thinks());
        assert_eq!(id.files().len(), 3);
        assert_eq!(id.kv_bytes_per_position(), 24_576);
        assert_eq!(id.fixed_state_bytes(), 156_303_360);
        assert!(id.rolls_back());
        assert_eq!(id.draft(), None);
        assert!(id.mtp().is_some());
        assert_eq!(id.mtp_files().len(), 3);
        assert_eq!(
            id.tokenizer().sha256,
            ModelId::Qwen35_35bA3b.tokenizer().sha256
        );
    }

    /// Qwen3.5-397B-A17B: MoE, 6 parts, 30 KiB KV per position, 195 MB fixed state,
    /// rolls back, no draft, 4 MTP shards.
    #[test]
    fn qwen35_397b_is_moe_with_fixed_state_and_mtp() {
        let id = ModelId::Qwen35_397bA17b;
        assert!(id.is_moe());
        assert!(id.thinks());
        assert_eq!(id.files().len(), 6);
        assert_eq!(
            id.files().iter().map(|f| f.size).sum::<u64>(),
            244_093_630_912
        );
        assert_eq!(id.kv_bytes_per_position(), 30_720);
        assert_eq!(id.fixed_state_bytes(), 195_379_200);
        assert!(id.rolls_back());
        assert_eq!(id.draft(), None);
        assert_eq!(id.draft_kv_bytes_per_position(), 0);
        assert!(id.mtp().is_some());
        assert_eq!(id.mtp_files().len(), 4);
        assert_eq!(
            id.tokenizer().sha256,
            ModelId::Qwen35_35bA3b.tokenizer().sha256
        );
        assert_eq!(id.to_string(), "qwen3.5-397b-a17b");
    }

    /// Qwen3.5-397B stays off the built-in ladder: at ~244 GB it only runs on a
    /// network that offers hundreds of GB.
    #[test]
    fn qwen35_397b_is_off_the_builtin_ladder() {
        assert!(
            !crate::ladder::Ladder::builtin()
                .ids()
                .contains(&ModelId::Qwen35_397bA17b)
        );
    }

    /// The columns of what one stage sends the next: the streams of the
    /// residual times the hidden size of its GGUF, plus the PLE rows of
    /// `qwen4exp` on their way to its PLE block. A model without an arm here
    /// does not build: read its header and see that its frames still fit.
    fn carried_columns(id: ModelId) -> usize {
        use ModelId::*;
        match id {
            Qwen35_0_8b => 1024,
            NemotronBoltE2b => 1536,
            Qwen3_30bA3b | Qwen3_30bA3b2507 | Glm47Flash | Qwen35_2b | Qwen35_35bA3b
            | Qwen36_35bA3b | MiniCpm5_15bA2_5b | Flint1_1 => 2048,
            Inkling2Mini => 2304,
            Qwen3_4b | Qwen3_4b2507 | Qwen35_4b | NemotronBoltE4b => 2560,
            NemotronLightning30bA3b | NemotronCascade3_30bA3b => 2688,
            Gemma4_26bA4b => 2816,
            GptOss20b => 2880,
            Qwen35_122bA10b => 3072,
            Glm45Air | Qwen35_9b | Qwen35_397bA17b | Hy3 => 4096,
            Qwen3_14b | Qwen38_27b => 5120,
            MuseGlimmer15_30b => 6656,
            Nanbeige43_33b => 7168,
            MaxwellV1Flash => 4 * 2048,
            SenseNovaLoop9b => 2 * 4096,
            Qwen4_35bA3b => 4 * 2048 + 16 * 128,
            Raon1Mini => 4 * 2560,
            Glm53Flash => 4 * 4096,
        }
    }

    #[test]
    fn the_widest_stage_message_of_every_model_fits_a_frame() {
        for &id in <ModelId as clap::ValueEnum>::value_variants() {
            // A whole chunk of positions, and room for the rest of the request.
            let bytes = iamule_model::CHUNK * carried_columns(id) * 4 + 4096;
            assert!(
                bytes <= iamule_net::MAX_MESSAGE_BYTES,
                "{id:?}: {bytes} bytes"
            );
        }
    }

    /// Qwen4-35B-A3B: a mixture of experts with a fixed state, three files and
    /// no draft; the state counts the PLE's convolution tail.
    #[test]
    fn qwen4_is_moe_with_fixed_state_three_files_and_no_draft() {
        let id = ModelId::Qwen4_35bA3b;
        assert!(id.is_moe() && id.thinks() && id.rolls_back());
        assert_eq!(
            (id.kv_bytes_per_position(), id.fixed_state_bytes()),
            (20_480, 66_158_592)
        );
        assert_eq!(id.files().len(), 3);
        assert_eq!(
            id.files().iter().map(|f| f.size).sum::<u64>(),
            32_897_838_496
        );
        assert!(id.draft().is_none() && id.mtp().is_none());
        assert_eq!(id.draft_kv_bytes_per_position(), 0);
        assert_eq!(id.tokenizer().sha256, QWEN4_TOKENIZER.sha256);
        assert_eq!(id.to_string(), "qwen4-35b-a3b");
    }

    /// Qwen4 does not fit most PCs: it stays off the built-in ladder.
    #[test]
    fn qwen4_is_off_the_builtin_ladder() {
        assert!(
            !crate::ladder::Ladder::builtin()
                .ids()
                .contains(&ModelId::Qwen4_35bA3b)
        );
    }

    /// Qwen3.5-122B stays off the built-in ladder: at ~76.5 GB it does not fit
    /// on a single node and has no small draft.
    #[test]
    fn qwen35_122b_is_off_the_builtin_ladder() {
        assert!(
            !crate::ladder::Ladder::builtin()
                .ids()
                .contains(&ModelId::Qwen35_122bA10b)
        );
    }

    /// The cache bytes per position the code states for each model and its draft
    /// are what their GGUF says, for the models present (the others are skipped).
    #[test]
    #[ignore = "needs the models in the directory of IAMULE_TEST_MODEL"]
    fn kv_per_position_matches_the_gguf() {
        use iamule_model::ModelConfig;

        let dir = test_models_dir();
        let per_position = |file: &ModelFile| {
            let path = dir.join(file.name);
            path.exists().then(|| {
                let config = ModelConfig::read(&path).unwrap();
                // One position across all layers: SWA-aware (a SWA block caps at its window,
                // but one position is still one position), so this matches the per-position
                // count the catalogue states for every model checked here.
                config.cache_bytes(0..config.num_layers, 1)
            })
        };
        let mut checked = 0;
        for id in [
            ModelId::Qwen3_14b,
            ModelId::Qwen3_4b,
            ModelId::Qwen3_4b2507,
            ModelId::Qwen3_30bA3b,
            ModelId::Qwen3_30bA3b2507,
            ModelId::Glm47Flash,
            ModelId::Qwen35_35bA3b,
            ModelId::Qwen36_35bA3b,
            ModelId::Qwen35_0_8b,
            ModelId::Qwen35_2b,
            ModelId::Qwen35_4b,
            ModelId::Qwen35_9b,
            ModelId::Qwen38_27b,
            ModelId::MiniCpm5_15bA2_5b,
            ModelId::Qwen35_122bA10b,
            ModelId::Qwen35_397bA17b,
            ModelId::Qwen4_35bA3b,
            ModelId::Hy3,
            ModelId::MaxwellV1Flash,
            ModelId::Raon1Mini,
            ModelId::SenseNovaLoop9b,
        ] {
            match per_position(&id.file()) {
                Some(bytes) => {
                    assert_eq!(id.kv_bytes_per_position(), bytes, "{id}");
                    checked += 1;
                }
                None => eprintln!("{id}: {} is not here, skipped", id.file().name),
            }
        }
        // The `gemma4` models: one position across all layers is the layers that grow
        // plus the rings of the sliding ones (which `fixed_state_bytes` counts).
        for id in [
            ModelId::Gemma4_26bA4b,
            ModelId::NemotronBoltE4b,
            ModelId::NemotronBoltE2b,
        ] {
            let path = dir.join(id.file().name);
            if path.exists() {
                let config = ModelConfig::read(&path).unwrap();
                assert_eq!(
                    config.cache_bytes(0..config.num_layers, 1),
                    id.kv_bytes_per_position() + id.fixed_state_bytes(),
                    "{id}"
                );
                assert_eq!(
                    id.shared_tail(),
                    config.shared_tail().map(|t| t as u32),
                    "{id}"
                );
                checked += 1;
            }
        }
        // The state the linear blocks of Qwen3.5, Qwen3.6 and Qwen3.8 keep per conversation.
        for id in [
            ModelId::Qwen35_35bA3b,
            ModelId::Qwen36_35bA3b,
            ModelId::Qwen35_0_8b,
            ModelId::Qwen35_2b,
            ModelId::Qwen35_4b,
            ModelId::Qwen35_9b,
            ModelId::Qwen38_27b,
            ModelId::Qwen35_122bA10b,
            ModelId::Qwen35_397bA17b,
            ModelId::Qwen4_35bA3b,
            ModelId::SenseNovaLoop9b,
        ] {
            let path = dir.join(id.file().name);
            if path.exists() {
                let config = ModelConfig::read(&path).unwrap();
                assert_eq!(
                    id.fixed_state_bytes(),
                    config.fixed_state_bytes(0..config.num_layers),
                    "{id}"
                );
            }
        }
        match per_position(&DRAFT) {
            Some(bytes) => {
                assert_eq!(ModelId::Qwen3_4b.draft_kv_bytes_per_position(), bytes);
                checked += 1;
            }
            None => eprintln!("the draft is not here, skipped"),
        }
        assert!(checked > 0, "no model in {}", dir.display());
    }

    /// Writes `Qwen3-30B-A3B-first4.gguf`: the 30B without the blocks after
    /// the fourth, tensors copied byte-exact, `block_count` set to 4.
    #[test]
    #[ignore = "needs the 30B model"]
    fn make_moe_fixture() {
        write_first4(
            &[QWEN3_30B_A3B.name],
            "qwen3moe",
            "Qwen3-30B-A3B-first4.gguf",
        );
    }

    /// Writes `gemma-4-26B-A4B-it-first6.gguf`: the first six blocks of Gemma 4
    /// (five sliding and the first full-attention one), with the token table,
    /// final norm and head.
    #[test]
    #[ignore = "needs the Gemma 4 26B-A4B model"]
    fn make_gemma4_fixture() {
        write_first(
            &[GEMMA4_26B_A4B.name],
            "gemma4",
            "gemma-4-26B-A4B-it-first6.gguf",
            6,
        );
    }

    /// Writes `Qwen3.5-35B-A3B-first4.gguf`: its first four blocks (three with
    /// linear attention and the fourth with full attention), with the token
    /// table, final norm and head.
    #[test]
    #[ignore = "needs the Qwen3.5-35B-A3B model"]
    fn make_qwen35_fixture() {
        write_first4(
            &[QWEN35_35B_A3B.name],
            "qwen35moe",
            "Qwen3.5-35B-A3B-first4.gguf",
        );
    }

    /// Writes `Qwen3.6-35B-A3B-first4.gguf`: the same four-block cut as Qwen3.5
    /// (`qwen35moe`, three linear blocks and one full-attention block).
    #[test]
    #[ignore = "needs the Qwen3.6-35B-A3B model"]
    fn make_qwen36_fixture() {
        write_first4(
            &[QWEN36_35B_A3B.name],
            "qwen35moe",
            "Qwen3.6-35B-A3B-first4.gguf",
        );
    }

    /// Writes `Qwen4-35B-A3B-first4.gguf`: three linear blocks (the PLE in the
    /// second) and one full-attention block, with the PLE table cut to 16,857
    /// rows: the first rows of each of its 16 heads, so that both engines hash
    /// to the same rows of the same file. The `indexer.*` tensors of the last
    /// block stay (llama.cpp requires them; IAMule does not read them).
    #[test]
    #[ignore = "needs the three Qwen4-35B-A3B Q4_K_M files"]
    fn make_qwen4_fixture() {
        use candle_core::quantized::gguf_file::{Content, Value};
        use candle_core::quantized::{GgmlDType, QStorage, QTensor};
        use candle_core::{Device, Shape};
        use iamule_model::PLE_TABLE;
        use std::io::{Seek, SeekFrom};

        const VOCABS: [u64; 16] = [
            1009, 1013, 1019, 1021, 1031, 1033, 1039, 1049, 1051, 1061, 1063, 1069, 1087, 1091,
            1093, 1097,
        ];
        const WIDTH: usize = 128;
        let model = ModelId::Qwen4_35bA3b;
        let dir = test_models_dir();
        let numbers = |value: &Value| -> Vec<u64> {
            value
                .to_vec()
                .unwrap()
                .iter()
                .map(|v| v.to_u64().or_else(|_| v.to_u32().map(u64::from)).unwrap())
                .collect()
        };
        let of = |numbers: Vec<u64>| Value::Array(numbers.into_iter().map(Value::U64).collect());

        // The table and where each head's rows start in it.
        let mut table = None;
        let mut head_offsets = Vec::new();
        for file in model.files() {
            let mut reader = BufReader::new(File::open(dir.join(file.name)).unwrap());
            let content = Content::read(&mut reader).unwrap();
            if let Some(offsets) = content.metadata.get("qwen4exp.ple.head_offsets") {
                head_offsets = numbers(offsets);
            }
            if let Some(info) = content.tensor_infos.get(PLE_TABLE) {
                assert_eq!(info.ggml_dtype, GgmlDType::IQ4_NL);
                table = Some((file.name, content.tensor_data_offset + info.offset));
            }
        }
        let (table_file, table_start) = table.expect("the table is in one of the files");
        assert_eq!(head_offsets.len(), VOCABS.len());
        let row_bytes = 18 * WIDTH / 32;
        let mut reader = BufReader::new(File::open(dir.join(table_file)).unwrap());
        let mut data = Vec::new();
        for (&offset, &rows) in head_offsets.iter().zip(&VOCABS) {
            reader
                .seek(SeekFrom::Start(table_start + offset * row_bytes as u64))
                .unwrap();
            let mut head = vec![0u8; rows as usize * row_bytes];
            reader.read_exact(&mut head).unwrap();
            data.extend(head);
        }
        let rows: u64 = VOCABS.iter().sum();
        let storage = QStorage::from_data(data.into(), &Device::Cpu, GgmlDType::IQ4_NL).unwrap();
        let reduced = QTensor::new(storage, Shape::from((rows as usize, WIDTH))).unwrap();
        let new_offsets: Vec<u64> = VOCABS
            .iter()
            .scan(0, |sum, &rows| {
                let at = *sum;
                *sum += rows;
                Some(at)
            })
            .collect();
        write_first4_cut(
            &model.files().iter().map(|f| f.name).collect::<Vec<_>>(),
            "qwen4exp",
            "Qwen4-35B-A3B-first4.gguf",
            Cut {
                skip: vec![PLE_TABLE],
                extra: vec![(PLE_TABLE.to_string(), reduced)],
                replace: vec![
                    ("qwen4exp.ple.head_vocab_sizes".into(), of(VOCABS.to_vec())),
                    ("qwen4exp.ple.head_offsets".into(), of(new_offsets)),
                ],
                ..Cut::default()
            },
        );
    }

    /// Writes `Qwen3.5-122B-A10B-first4.gguf`: three linear blocks and one
    /// full-attention block, with the token table, final norm and head.
    #[test]
    #[ignore = "needs the Qwen3.5-122B-A10B model"]
    fn make_qwen35_122b_fixture() {
        write_first4(
            &ModelId::Qwen35_122bA10b
                .files()
                .iter()
                .map(|f| f.name)
                .collect::<Vec<_>>(),
            "qwen35moe",
            "Qwen3.5-122B-A10B-first4.gguf",
        );
    }

    /// Writes `Qwen3.5-397B-A17B-first4.gguf`: three linear blocks and one
    /// full-attention block, with the token table, final norm and head, and only
    /// the first 128 of the 512 experts (a cut with all of them weighs ~17 GB and
    /// does not fit in the 15 GB of this PC). The routing then picks among 128, so
    /// the file exercises the geometry of the model, not its 512 experts.
    #[test]
    #[ignore = "needs the Qwen3.5-397B-A17B model"]
    fn make_qwen35_397b_fixture() {
        use candle_core::quantized::gguf_file::Value;
        write_first4_cut(
            // Parts 1 (metadata) and 2 (blocks 0 to 11, token table, norm and head)
            // hold everything a four-block cut needs.
            &ModelId::Qwen35_397bA17b.files()[..2]
                .iter()
                .map(|f| f.name)
                .collect::<Vec<_>>(),
            "qwen35moe",
            "Qwen3.5-397B-A17B-first4.gguf",
            Cut {
                experts: Some(128),
                replace: vec![("qwen35moe.expert_count".into(), Value::U32(128))],
                ..Cut::default()
            },
        );
    }

    /// Writes `Qwen3.8-27B-first4.gguf`: its first four blocks (three with
    /// linear attention and the fourth with full attention), with the token
    /// table, final norm and head. The cut drops the MTP layer, so
    /// `qwen35.nextn_predict_layers` is set to 0.
    #[test]
    #[ignore = "needs the Qwen3.8-27B model"]
    fn make_qwen38_fixture() {
        write_first4(&[QWEN38_27B.name], "qwen35", "Qwen3.8-27B-first4.gguf");
    }

    /// Writes `Qwen3.5-2B-first4.gguf` and `Qwen3.5-9B-first4.gguf`: the same
    /// four-block cut as Qwen3.8 (`qwen35`, three linear blocks and one
    /// full-attention block), with the token table, final norm and head.
    #[test]
    #[ignore = "needs the Qwen3.5-2B and Qwen3.5-9B models"]
    fn make_qwen35_small_fixtures() {
        write_first4(&[QWEN35_2B.name], "qwen35", "Qwen3.5-2B-first4.gguf");
        write_first4(&[QWEN35_9B.name], "qwen35", "Qwen3.5-9B-first4.gguf");
    }

    /// Writes `GLM-4.7-Flash-first4.gguf`: GLM's dense block and its first
    /// three blocks with experts, with the token table, final norm and head.
    #[test]
    #[ignore = "needs the GLM-4.7-Flash model"]
    fn make_glm_fixture() {
        write_first4(
            &[GLM_4_7_FLASH.name],
            "deepseek2",
            "GLM-4.7-Flash-first4.gguf",
        );
    }

    /// GLM-4.5-Air cut to its first four blocks: one dense and three with experts,
    /// as one file with `glm4moe.nextn_predict_layers` at 0 (the cut drops the MTP
    /// block), so candle and llama.cpp read the same trunk of four layers.
    #[test]
    #[ignore = "needs the GLM-4.5-Air model"]
    fn make_glm45_air_fixture() {
        write_first4(
            &ModelId::Glm45Air
                .files()
                .iter()
                .map(|f| f.name)
                .collect::<Vec<_>>(),
            "glm4moe",
            "GLM-4.5-Air-first4.gguf",
        );
    }

    /// The two cuts `make_glm53_fixture` writes from the verified shards: name, bytes,
    /// SHA-256.
    const GLM53_FIXTURES: [(&str, u64, &str); 2] = [
        (
            "GLM-5.3-Flash-first4.gguf",
            6_825_687_424,
            "b86cc9bfe7c69d483438382ce91ce7914a42ca1a8ed61e9c3691f39f3638ece0",
        ),
        (
            "GLM-5.3-Flash-first4-topk8.gguf",
            6_825_687_424,
            "3e3a2aecb1b5b62a2f098b904d08601453f200e0bb59ce4878d314de9c0d2692",
        ),
    ];

    /// Refuses a shard that is not the verified one: a shard cut short or still
    /// downloading would give a cut that looks right and is not. The shards' SHA-256
    /// is checked once, whole, and written down in the record of the issue; the size
    /// is what a test can check cheaply on every run.
    fn assert_verified_shards(dir: &Path, shards: &[&ModelFile]) {
        for shard in shards {
            let size = std::fs::metadata(dir.join(shard.name))
                .unwrap_or_else(|e| panic!("{}: {e}", shard.name))
                .len();
            assert_eq!(
                size, shard.size,
                "{} is {size} bytes, not the {} of the verified shard",
                shard.name, shard.size
            );
        }
    }

    /// Writes `GLM-5.3-Flash-first4.gguf` and `GLM-5.3-Flash-first4-topk8.gguf`: three KDA
    /// blocks and the first DSA block (the first with experts), with the token table, final
    /// norm and head, from shards 1 and 2 in `IAMULE_GLM53_DIR`. Only the first 6.9 GB of
    /// shard 2 are read. The second file lowers the indexer's `top_k` to 8 so that a short
    /// prompt already has more pools than it may keep. The shards must be the verified
    /// ones (size here; SHA-256 d3ecb6ff... for shard 2, checked once with `Get-FileHash`),
    /// and `glm53_fixtures_have_the_pinned_hashes` fixes what comes out.
    #[test]
    #[ignore = "needs shards 1 and 2 of GLM-5.3-Flash in IAMULE_GLM53_DIR"]
    fn make_glm53_fixture() {
        use candle_core::quantized::gguf_file::Value;
        let src = PathBuf::from(std::env::var("IAMULE_GLM53_DIR").unwrap());
        assert_verified_shards(&src, &[&GLM53_FLASH_1, &GLM53_FLASH_2]);
        let names = [GLM53_FLASH_1.name, GLM53_FLASH_2.name];
        let cut = |replace| Cut {
            from: Some(src.clone()),
            replace,
            ..Cut::default()
        };
        write_first4_cut(&names, "glm5-next", GLM53_FIXTURES[0].0, cut(Vec::new()));
        write_first4_cut(
            &names,
            "glm5-next",
            GLM53_FIXTURES[1].0,
            cut(vec![(
                "glm5-next.attention.indexer.top_k".to_string(),
                Value::U32(8),
            )]),
        );
    }

    /// The cuts in the test models directory are the ones made from the verified shard 2:
    /// size and SHA-256 of each.
    #[test]
    #[ignore = "hashes GLM-5.3-Flash-first4.gguf and -topk8.gguf in the test models directory (13.6 GB)"]
    fn glm53_fixtures_have_the_pinned_hashes() {
        for (name, size, sha) in GLM53_FIXTURES {
            let path = test_models_dir().join(name);
            let measured_size = std::fs::metadata(&path).unwrap().len();
            assert_eq!(
                measured_size, size,
                "{name}: {measured_size} bytes, expected {size}"
            );
            let measured = sha256_hex(&path).unwrap();
            assert_eq!(measured, sha, "{name}: SHA-256 {measured}, expected {sha}");
        }
    }

    /// Writes `GLM-5.3-Flash-first4-nextn.gguf`: the four-block cut plus the NextN block
    /// (`blk.45` as `blk.4`), with only the first 64 of the 288 experts of each bank so
    /// that it fits this PC (about 4.6 GB). Needs the shards that hold `blk.45` (5 and 6)
    /// as well as 1 and 2 in `IAMULE_GLM53_DIR`.
    #[test]
    #[ignore = "needs shards 1, 2, 5 and 6 of GLM-5.3-Flash in IAMULE_GLM53_DIR"]
    fn make_glm53_nextn_fixture() {
        use candle_core::quantized::gguf_file::Value;
        let src = PathBuf::from(std::env::var("IAMULE_GLM53_DIR").unwrap());
        let shards = [
            &GLM53_FLASH_1,
            &GLM53_FLASH_2,
            &GLM53_FLASH_5,
            &GLM53_FLASH_6,
        ];
        assert_verified_shards(&src, &shards);
        let names: Vec<&str> = shards.iter().map(|shard| shard.name).collect();
        write_first4_cut(
            &names,
            "glm5-next",
            "GLM-5.3-Flash-first4-nextn.gguf",
            Cut {
                from: Some(src),
                experts: Some(64),
                nextn_block: Some(45),
                replace: vec![("glm5-next.expert_count".to_string(), Value::U32(64))],
                ..Cut::default()
            },
        );
    }

    /// Writes `MiniCPM5-15B-A2.5B-first4.gguf`: one dense block and three with
    /// experts, with the token table, final norm and head.
    #[test]
    #[ignore = "needs the MiniCPM5-15B-A2.5B model"]
    fn make_minicpm5_fixture() {
        write_first4(
            &[MINICPM5_15B_A2_5B.name],
            "minicpm5_moe",
            "MiniCPM5-15B-A2.5B-first4.gguf",
        );
    }

    /// Writes `Flint-v1.1-cut.gguf`: Flint's first four blocks — two dense, one
    /// sliding-window and one full-attention, with the `attention.sliding_window_pattern`
    /// and `attention.nope` arrays trimmed to four entries to match `block_count = 4`.
    /// The cut keeps the token table, final norm and head, so candle and llama.cpp read
    /// the same trunk of four layers (sinks + NoPE). The full Flint (39.8B MoE, ~23.4 GB)
    /// does not fit this PC's RAM; only this four-block cut is exercised.
    #[test]
    #[ignore = "needs the Flint-v1.1 model (ggml-org/Flint-v1.1-GGUF, Q4_K_M)"]
    fn make_flint_fixture() {
        write_first4(&["Flint-v1.1-Q4_K_M.gguf"], "flint", "Flint-v1.1-cut.gguf");
    }

    /// Writes `Inkling-2-Mini-first4.gguf`: blocks 0, 5, 6 and 11 renumbered
    /// 0..3. The core is 2..4 for three passes, attention residuals group by 2,
    /// and global attention sits on the new blocks 1 and 3.
    #[test]
    #[ignore = "needs Inkling-2-Mini-UD-Q4_K_M.gguf"]
    fn make_inkling2_fixture() {
        use candle_core::quantized::gguf_file::Value;
        let pattern = Value::Array(vec![
            Value::Bool(true),
            Value::Bool(false),
            Value::Bool(true),
            Value::Bool(false),
        ]);
        let meta = [
            ("inkling2_loop.loop.start", Value::U32(2)),
            ("inkling2_loop.loop.end", Value::U32(4)),
            ("inkling2_loop.loop.count", Value::U32(3)),
            ("inkling2_loop.attn_res.block_size", Value::U32(2)),
            ("inkling2_loop.attention.sliding_window_pattern", pattern),
        ];
        write_first_cut(
            &["Inkling-2-Mini-UD-Q4_K_M.gguf"],
            "inkling2_loop",
            "Inkling-2-Mini-first4.gguf",
            4,
            Cut {
                pick: Some(vec![0, 5, 6, 11]),
                replace: meta.into_iter().map(|(k, v)| (k.to_string(), v)).collect(),
                ..Cut::default()
            },
        );
    }

    /// Inkling-2-Mini stays off the built-in ladder until its speed is known.
    #[test]
    fn inkling2_is_off_the_builtin_ladder() {
        assert!(
            !crate::ladder::Ladder::builtin()
                .ids()
                .contains(&ModelId::Inkling2Mini)
        );
        assert!(ModelId::Inkling2Mini.is_moe());
        assert!(!ModelId::Inkling2Mini.thinks());
        assert!(ModelId::Inkling2Mini.draft().is_none());
        assert!(!ModelId::Inkling2Mini.rolls_back());
        assert_eq!(ModelId::Inkling2Mini.kv_bytes_per_position(), 32_768);
        assert_eq!(ModelId::Inkling2Mini.to_string(), "inkling-2-mini");
    }

    /// The catalogue's per-position cache matches the GGUF of the real MiniCPM5.
    #[test]
    #[ignore = "needs MiniCPM5-15B-A2.5B-Q4_K_M.gguf in the test models directory"]
    fn minicpm5_header_has_28672_cache_bytes_per_position() {
        use iamule_model::ModelConfig;
        let path = test_models_dir().join(MINICPM5_15B_A2_5B.name);
        let config = ModelConfig::read(&path).unwrap();
        assert_eq!(config.num_layers, 28);
        assert_eq!(
            ModelId::MiniCpm5_15bA2_5b.kv_bytes_per_position(),
            config.layer_cache_bytes_per_position() * config.num_layers as u64
        );
    }

    /// Writes `Hy3-first4.gguf`: Hy3's dense block and its first three blocks with
    /// experts, with the token table, final norm and head. Only the first of the
    /// five parts is read: it holds the ends and blocks 0 to 17. The cut drops the
    /// MTP block, so `hy_v3.nextn_predict_layers` goes to 0.
    #[test]
    #[ignore = "needs the first part of Hy3 (Hy3-Q4_K_M-00001-of-00005.gguf)"]
    fn make_hy3_fixture() {
        write_first4(&[HY3_1.name], "hy_v3", "Hy3-first4.gguf");
    }

    /// Writes `Maxwell-V1-Flash-first4.gguf`: the three dense blocks and the first
    /// one with experts, with the token table, the head and the mHC head mixer.
    #[test]
    #[ignore = "needs Maxwell-V1-Flash-Q8_0.gguf in the test models directory"]
    fn make_maxwell_fixture() {
        write_first4(
            &[MAXWELL_V1_FLASH.name],
            "maxwell-moe",
            "Maxwell-V1-Flash-first4.gguf",
        );
    }

    /// Writes `raon-1-mini-first4.gguf`: three RDA blocks (one dense, two with experts) and
    /// the first gated latent-attention block, with the token table and the head. None of
    /// them carries effort steering, so upstream llama.cpp loads the cut.
    #[test]
    #[ignore = "needs raon-1-mini-Q4_K_M.gguf in the test models directory"]
    fn make_raon_fixture() {
        write_first4(&[RAON_1_MINI.name], "raon1", "raon-1-mini-first4.gguf");
    }

    /// Nanbeige4.3-33B cut to its first four blocks, byte-exact, for the
    /// parity test against llama.cpp. Run once from the full GGUF.
    #[test]
    #[ignore = "writes Nanbeige4.3-33B-first4.gguf from the full GGUF in the test models directory"]
    fn make_nanbeige_fixture() {
        write_first4(
            &[NANBEIGE43_33B.name],
            "llama",
            "Nanbeige4.3-33B-first4.gguf",
        );
    }

    /// The catalogue's per-position cache matches the real Nanbeige GGUF header.
    #[test]
    #[ignore = "needs Nanbeige4.3-33B-Q4_K_M.gguf in the test models directory"]
    fn nanbeige_header_has_212992_cache_bytes_per_position() {
        use iamule_model::ModelConfig;

        let path = test_models_dir().join(NANBEIGE43_33B.name);
        let config = ModelConfig::read(&path).unwrap();
        assert_eq!(config.num_layers, 52);
        assert_eq!(
            config.cache_bytes(0..config.num_layers, 1),
            ModelId::Nanbeige43_33b.kv_bytes_per_position()
        );
    }

    #[test]
    fn gpt_oss_is_a_moe_with_its_own_tokenizer_and_no_draft() {
        let m = ModelId::GptOss20b;
        assert_eq!(m.to_string(), "gpt-oss-20b");
        assert!(m.is_moe() && !m.thinks() && m.draft().is_none() && m.mtp().is_none());
        assert_eq!(m.file().size, 12_109_566_624);
        assert_eq!(m.tokenizer().name, "gpt-oss-20b-tokenizer.json");
        assert_eq!(m.kv_bytes_per_position(), 24_576);
    }

    /// gpt-oss-20b cut to its first four blocks (two sliding, two full), byte-exact,
    /// for the parity test against llama.cpp. Run once from the full GGUF.
    #[test]
    #[ignore = "writes gpt-oss-20b-first4.gguf from the full GGUF in the test models directory"]
    fn make_gpt_oss_fixture() {
        write_first4(&[GPT_OSS_20B.name], "gpt-oss", "gpt-oss-20b-first4.gguf");
    }

    /// The catalogue's per-position cache matches the real GGUF header; the twelve
    /// sliding blocks add a fixed ring of 128 + 16 positions each.
    #[test]
    #[ignore = "needs gpt-oss-20b-MXFP4.gguf in the test models directory"]
    fn gpt_oss_header_has_24576_cache_bytes_per_position() {
        use iamule_model::ModelConfig;

        let config = ModelConfig::read(&test_models_dir().join(GPT_OSS_20B.name)).unwrap();
        assert_eq!(config.num_layers, 24);
        assert_eq!(ModelId::GptOss20b.kv_bytes_per_position(), 24_576);
        assert_eq!(
            config.cache_bytes(0..config.num_layers, 1)
                - ModelId::GptOss20b.kv_bytes_per_position(),
            3_538_944
        );
    }

    #[test]
    fn nemotron_lightning_is_a_moe_with_its_own_tokenizer_and_no_draft() {
        let m = ModelId::NemotronLightning30bA3b;
        assert_eq!(m.to_string(), "nemotron-3.5-lightning-30b-a3b");
        assert!(m.is_moe() && !m.thinks() && m.draft().is_none() && m.mtp().is_none());
        assert_eq!(m.file().size, 18_898_091_616);
        assert_eq!(
            m.tokenizer().name,
            "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-tokenizer.json"
        );
        assert_eq!(m.kv_bytes_per_position(), 6_144);
        assert_eq!(m.fixed_state_bytes(), 49_930_240);
        // Mamba2 blocks keep no marks: a rejected lookup proposal cannot be dropped.
        assert!(!m.rolls_back());
    }

    #[test]
    fn muse_glimmer_is_dense_with_its_own_tokenizer_and_no_draft() {
        let m = ModelId::MuseGlimmer15_30b;
        assert_eq!(m.to_string(), "muse-glimmer-1.5-30b");
        assert!(!m.is_moe() && !m.thinks() && m.draft().is_none() && m.mtp().is_none());
        assert_eq!(m.file().size, 15_686_273_440);
        assert_eq!(m.tokenizer().name, "Muse-Glimmer-1.5-30B-tokenizer.json");
        assert_eq!(m.kv_bytes_per_position(), 13_312);
        assert_eq!(m.fixed_state_bytes(), 82_427_904);
        assert_eq!(m.draft_kv_bytes_per_position(), 0);
        assert!(m.rolls_back());
    }

    /// Muse-Glimmer-1.5-30B cut to its first four blocks (three sliding, one
    /// full), byte-exact, for the parity test against llama.cpp.
    #[test]
    #[ignore = "writes Muse-Glimmer-1.5-30B-first4.gguf from the full GGUF in the test models directory"]
    fn make_muse_glimmer_fixture() {
        write_first4(
            &[MUSE_GLIMMER_15_30B.name],
            "muse-glimmer",
            "Muse-Glimmer-1.5-30B-first4.gguf",
        );
    }

    #[test]
    #[ignore = "needs Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf in the test models directory"]
    fn muse_glimmer_header_matches_the_catalogue_cache_sizes() {
        use iamule_model::ModelConfig;

        let config = ModelConfig::read(&test_models_dir().join(MUSE_GLIMMER_15_30B.name)).unwrap();
        assert_eq!(config.num_layers, 52);
        let m = ModelId::MuseGlimmer15_30b;
        assert_eq!(
            config.cache_bytes(0..config.num_layers, 1),
            m.kv_bytes_per_position() + m.fixed_state_bytes()
        );
    }

    #[test]
    fn nemotron_cascade3_is_a_moe_with_its_own_tokenizer_and_no_draft() {
        let m = ModelId::NemotronCascade3_30bA3b;
        assert_eq!(m.to_string(), "nemotron-cascade-3-30b-a3b");
        assert!(m.is_moe() && !m.thinks() && m.draft().is_none() && m.mtp().is_none());
        assert_eq!(m.file().size, 18_898_091_424);
        assert_eq!(
            m.tokenizer().name,
            "Nemotron-Labs-Cascade-3-30B-A3B-tokenizer.json"
        );
        assert_eq!(m.kv_bytes_per_position(), 6_144);
        assert_eq!(m.fixed_state_bytes(), 49_930_240);
        assert_eq!(m.draft_kv_bytes_per_position(), 0);
        // Mamba2 blocks keep no marks: a rejected lookup proposal cannot be dropped.
        assert!(!m.rolls_back());
    }

    #[test]
    #[ignore = "needs the GLM-4.7 and GLM-5.3 tokenizer.json files in the test models directory"]
    fn glm53_flash_chat_tokens_match_glm4() {
        // The real tokenizers confirm the GLM chat format: the chat delimiters
        // have the same ids in both.
        let ids = |file: ModelFile| {
            let path = test_models_dir().join(file.name);
            let json = std::fs::read_to_string(&path).expect("tokenizer.json");
            let json: serde_json::Value = serde_json::from_str(&json).unwrap();
            let added = json["added_tokens"].as_array().expect("added_tokens");
            ["<|system|>", "<|user|>", "<|assistant|>", "<|observation|>"].map(|token| {
                added
                    .iter()
                    .find(|t| t["content"] == token)
                    .unwrap_or_else(|| panic!("missing chat token {token}"))["id"]
                    .as_u64()
                    .unwrap()
            })
        };
        let glm5 = ids(GLM53_FLASH_TOKENIZER);
        assert_eq!(glm5, ids(GLM_TOKENIZER));
        eprintln!("chat token ids: {glm5:?}");
    }

    #[test]
    fn glm53_flash_is_a_moe_without_draft_and_needs_network() {
        let id = ModelId::Glm53Flash;
        assert!(id.is_moe());
        assert!(id.is_glm());
        assert!(id.thinks());
        assert!(id.pieces_only());
        assert!(id.rolls_back());
        assert!(id.draft().is_none());
        assert!(id.mtp().is_none());
        assert!(id.mtp_files().is_empty());
        assert_eq!(id.files().len(), 6);
        assert_eq!(id.files()[0].name, GLM53_FLASH_1.name);
        assert_eq!(id.files()[5].name, GLM53_FLASH_6.name);
        assert_eq!(id.tokenizer(), GLM53_FLASH_TOKENIZER);
        assert_eq!(id.kv_bytes_per_position(), 11 * 3_200);
        assert_eq!(id.fixed_state_bytes(), 34 * 4_489_216);
        assert_eq!(id.draft_kv_bytes_per_position(), 0);
    }

    /// Nemotron-3.5-Lightning-30B-A3B cut to its first six blocks (three Mamba2,
    /// two MoE and one full-attention), byte-exact, for the parity test against
    /// llama.cpp. Run once from the full GGUF.
    #[test]
    #[ignore = "writes NVIDIA-Nemotron-3.5-Lightning-30B-A3B-first6.gguf from the full GGUF in the test models directory"]
    fn make_nemotron_lightning_fixture() {
        write_first(
            &[NEMOTRON_LIGHTNING_30B_A3B.name],
            "nemotron_h_moe",
            "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-first6.gguf",
            6,
        );
    }

    /// The catalogue's per-position cache matches the real GGUF header; the 23
    /// Mamba2 blocks add the fixed state `ModelId::fixed_state_bytes` counts.
    #[test]
    #[ignore = "needs NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q4_0.gguf in the test models directory"]
    fn nemotron_lightning_header_has_6144_cache_bytes_per_position() {
        use iamule_model::ModelConfig;

        let config =
            ModelConfig::read(&test_models_dir().join(NEMOTRON_LIGHTNING_30B_A3B.name)).unwrap();
        assert_eq!(config.num_layers, 52);
        assert_eq!(
            config.cache_bytes(0..config.num_layers, 1),
            ModelId::NemotronLightning30bA3b.kv_bytes_per_position()
        );
        assert_eq!(
            config.fixed_state_bytes(0..config.num_layers),
            ModelId::NemotronLightning30bA3b.fixed_state_bytes()
        );
    }

    /// Nemotron-Labs-Cascade-3-30B-A3B cut to its first six blocks, as
    /// Lightning's, for the parity test against llama.cpp.
    #[test]
    #[ignore = "writes cascade-3-first6.gguf from the full GGUF in the test models directory"]
    fn make_nemotron_cascade3_fixture() {
        write_first(
            &[NEMOTRON_CASCADE3_30B_A3B.name],
            "nemotron_h_moe",
            "cascade-3-first6.gguf",
            6,
        );
    }

    #[test]
    #[ignore = "needs cascade-3-Q4_0-experts-Q8_0.gguf in the test models directory"]
    fn nemotron_cascade3_header_has_6144_cache_bytes_per_position() {
        use iamule_model::ModelConfig;

        let config =
            ModelConfig::read(&test_models_dir().join(NEMOTRON_CASCADE3_30B_A3B.name)).unwrap();
        assert_eq!(config.num_layers, 52);
        assert_eq!(
            config.cache_bytes(0..config.num_layers, 1),
            ModelId::NemotronCascade3_30bA3b.kv_bytes_per_position()
        );
        assert_eq!(
            config.fixed_state_bytes(0..config.num_layers),
            ModelId::NemotronCascade3_30bA3b.fixed_state_bytes()
        );
    }

    /// The catalogue's per-position cache matches the real Flint GGUF header.
    #[test]
    #[ignore = "needs Flint-v1.1-Q4_K_M.gguf in the test models directory"]
    fn flint_header_has_28672_cache_bytes_per_position() {
        use iamule_model::ModelConfig;

        let path = test_models_dir().join(FLINT.name);
        let config = ModelConfig::read(&path).unwrap();
        assert_eq!(config.num_layers, 49);
        assert_eq!(ModelId::Flint1_1.kv_bytes_per_position(), 28_672);
        assert_eq!(
            config.cache_bytes(0..config.num_layers, 1) - ModelId::Flint1_1.kv_bytes_per_position(),
            37_918_720
        );
    }

    /// The tiny `glm5-next` model with a NextN block, written to a temporary directory
    /// and cut to its first 2 blocks plus block 4 as the NextN one.
    fn cut_tiny_glm5(
        experts: Option<usize>,
        replace: Vec<(String, candle_core::quantized::gguf_file::Value)>,
        blocks: u32,
        nextn_block: Option<u32>,
    ) -> (tempfile::TempDir, PathBuf) {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("tiny.gguf"),
            iamule_model::testing::tiny_glm5_next_mtp_gguf(),
        )
        .unwrap();
        write_first_cut(
            &["tiny.gguf"],
            "glm5-next",
            "cut.gguf",
            blocks,
            Cut {
                from: Some(dir.path().to_path_buf()),
                into: Some(dir.path().to_path_buf()),
                experts,
                replace,
                nextn_block,
                ..Cut::default()
            },
        );
        let cut = dir.path().join("cut.gguf");
        (dir, cut)
    }

    #[test]
    fn a_cut_keeps_the_nextn_block_after_the_first_blocks() {
        use candle_core::Device;
        use candle_core::quantized::gguf_file::{Content, Value};
        use iamule_model::{GgufFile, ModelConfig, Mtp};
        // The cut's block 2 holds experts only if the model says so.
        let replace = vec![(
            "glm5-next.leading_dense_block_count".to_string(),
            Value::U32(1),
        )];
        let (_dir, path) = cut_tiny_glm5(None, replace, 2, Some(4));
        let config = ModelConfig::read(&path).unwrap();
        assert_eq!((config.num_layers, config.nextn_layers), (2, 1));
        let content = Content::read(&mut File::open(&path).unwrap()).unwrap();
        assert!(
            content
                .tensor_infos
                .contains_key("blk.2.nextn.eh_proj.weight")
        );
        assert!(
            !content
                .tensor_infos
                .keys()
                .any(|n| n.starts_with("blk.3.") || n.starts_with("blk.4."))
        );
        let array = |key: &str| {
            content.metadata[&format!("glm5-next.{key}")]
                .to_vec()
                .unwrap()
                .to_vec()
        };
        let heads: Vec<u32> = array("attention.head_count_kv")
            .iter()
            .map(|v| v.to_u32().unwrap())
            .collect();
        assert_eq!(heads, [0, 0, 1]);
        let clamps: Vec<f32> = array("swiglu_clamp_exp")
            .iter()
            .map(|v| v.to_f32().unwrap())
            .collect();
        assert_eq!(clamps, [10.0, 10.0, 6.0]);
        Mtp::load_nextn(&mut GgufFile::open(&path).unwrap(), &config, &Device::Cpu)
            .map(drop)
            .unwrap();
    }

    #[test]
    fn a_cut_to_fewer_experts_cuts_the_router_bias_too() {
        use candle_core::Device;
        use candle_core::quantized::gguf_file::{Content, Value};
        let replace = vec![("glm5-next.expert_count".to_string(), Value::U32(2))];
        let (dir, path) = cut_tiny_glm5(Some(2), replace, 4, None);
        let bias = |path: &Path| {
            let mut file = File::open(path).unwrap();
            let content = Content::read(&mut file).unwrap();
            content
                .tensor(&mut file, "blk.3.exp_probs_b.bias", &Device::Cpu)
                .unwrap()
                .dequantize(&Device::Cpu)
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
        };
        let (cut, whole) = (bias(&path), bias(&dir.path().join("tiny.gguf")));
        assert_eq!(cut, whole[..2]);
    }

    /// Writes `out` in the models directory: the model whose GGUF files are
    /// `names` (architecture `arch`) without the blocks after the fourth,
    /// tensors copied byte-exact, `{arch}.block_count` set to 4. A split model
    /// becomes a single file.
    fn write_first4(names: &[&str], arch: &str, out: &str) {
        write_first4_cut(names, arch, out, Cut::default());
    }

    /// What a cut changes beyond keeping the first blocks.
    #[derive(Default)]
    struct Cut {
        /// Tensors left out of the copy, never read from the files.
        skip: Vec<&'static str>,
        /// Tensors already built, added to the copy.
        extra: Vec<(String, candle_core::quantized::QTensor)>,
        /// Metadata that replaces the original's, key by key.
        replace: Vec<(String, candle_core::quantized::gguf_file::Value)>,
        /// Keep only the first N experts of each expert bank and of the router
        /// (their bytes are copied as they are, nothing is requantized). The
        /// caller sets `expert_count` through `replace`.
        experts: Option<usize>,
        /// Directory the source files are read from; the test models folder if `None`.
        from: Option<PathBuf>,
        /// Directory the cut is written to; the test models folder if `None`.
        into: Option<PathBuf>,
        /// A block after the trunk to keep as the NextN block: the first `blocks` blocks
        /// plus this one, which becomes `blk.{blocks}`, with `block_count` one higher,
        /// `nextn_predict_layers` at 1 and the per-block arrays cut to the first `blocks`
        /// entries plus this block's.
        nextn_block: Option<u32>,
        /// The source blocks to keep, renumbered from 0 in this order; the first
        /// locks if None.
        pick: Option<Vec<u32>>,
    }

    /// The first `experts` rows of the expert bank (or router) `name`, copied
    /// byte-exact: the expert is the outermost dimension, so they are a prefix.
    fn read_expert_prefix(
        content: &candle_core::quantized::gguf_file::Content,
        reader: &mut BufReader<File>,
        name: &str,
        experts: usize,
    ) -> candle_core::quantized::QTensor {
        use candle_core::Shape;
        use candle_core::quantized::{QStorage, QTensor};
        use std::io::{Read, Seek, SeekFrom};
        let info = &content.tensor_infos[name];
        let mut dims = info.shape.dims().to_vec();
        let bytes_per_expert = dims[1..].iter().product::<usize>() / info.ggml_dtype.block_size()
            * info.ggml_dtype.type_size();
        dims[0] = experts;
        reader
            .seek(SeekFrom::Start(content.tensor_data_offset + info.offset))
            .unwrap();
        let mut data = vec![0u8; experts * bytes_per_expert];
        reader.read_exact(&mut data).unwrap();
        let storage =
            QStorage::from_data(data.into(), &candle_core::Device::Cpu, info.ggml_dtype).unwrap();
        QTensor::new(storage, Shape::from(dims)).unwrap()
    }

    /// Whether `name` has one slice per expert.
    fn is_per_expert(name: &str) -> bool {
        name.ends_with("_exps.weight")
            || name.ends_with(".ffn_gate_inp.weight")
            || name.ends_with(".exp_probs_b.bias")
    }

    /// [`write_first4`] with the changes of `cut`.
    fn write_first4_cut(names: &[&str], arch: &str, out: &str, cut: Cut) {
        write_first_cut(names, arch, out, 4, cut);
    }

    /// `write_first4` for the first `blocks` blocks.
    fn write_first(names: &[&str], arch: &str, out: &str, blocks: u32) {
        write_first_cut(names, arch, out, blocks, Cut::default());
    }

    /// [`write_first`] with the changes of `cut`.
    fn write_first_cut(names: &[&str], arch: &str, out: &str, blocks: u32, cut: Cut) {
        use candle_core::Device;
        use candle_core::quantized::gguf_file::{Content, Value, write};

        let dir = test_models_dir();
        let src = cut.from.clone().unwrap_or_else(|| dir.clone());
        let mut readers: Vec<_> = names
            .iter()
            .map(|name| BufReader::new(File::open(src.join(name)).unwrap()))
            .collect();
        let contents: Vec<Content> = readers
            .iter_mut()
            .map(|reader| Content::read(reader).unwrap())
            .collect();
        let content = &contents[0];

        let kept: Vec<u32> = cut.pick.clone().unwrap_or_else(|| (0..blocks).collect());
        let blocks = kept.len() as u32;
        let block_of = |name: &str| {
            name.strip_prefix("blk.")
                .and_then(|rest| rest.split('.').next())
                .and_then(|n| n.parse::<u32>().ok())
        };
        let keep = |name: &str| match (name.starts_with("blk."), block_of(name)) {
            (false, _) => !cut.skip.contains(&name),
            (true, block) => block.is_some_and(|n| kept.contains(&n) || Some(n) == cut.nextn_block),
        };
        // The NextN block goes right after the kept ones.
        let renamed = |name: &str| match block_of(name) {
            Some(n) => {
                let to = kept
                    .iter()
                    .position(|block| *block == n)
                    .map_or(blocks, |pos| pos as u32);
                format!("blk.{to}{}", &name[format!("blk.{n}").len()..])
            }
            None => name.to_string(),
        };
        let mut tensors: Vec<(String, candle_core::quantized::QTensor)> = Vec::new();
        for (content, reader) in contents.iter().zip(&mut readers) {
            let mut names: Vec<&String> = content
                .tensor_infos
                .keys()
                .filter(|name| keep(name))
                .collect();
            names.sort();
            for name in names {
                let t = match cut.experts {
                    Some(n) if is_per_expert(name) => read_expert_prefix(content, reader, name, n),
                    _ => content.tensor(reader, name, &Device::Cpu).unwrap(),
                };
                tensors.push((renamed(name), t));
            }
        }
        tensors.extend(cut.extra);

        let block_count = Value::U32(blocks + u32::from(cut.nextn_block.is_some()));
        let block_count_key = format!("{arch}.block_count");
        // The cut keeps no MTP block, or exactly the one `nextn_block` names.
        let nextn_layers = Value::U32(u32::from(cut.nextn_block.is_some()));
        let softcap_key = format!("{arch}.final_logit_softcapping");
        let no_softcap = Value::F32(0.0);
        // A model whose metadata declares an MTP layer (GLM-4.5-Air, the dense
        // Qwen3.8) is cut here with that layer dropped, so the key goes to 0.
        let nextn_key = format!("{arch}.nextn_predict_layers");
        let has_nextn = content.metadata.contains_key(&nextn_key);
        // Per-layer arrays must be cut to the kept blocks, or llama.cpp rejects
        // the array's length: Qwen3.8's `recurrent_layers`, the SWA/NoPE patterns of a
        // sliding-window model (Spark, Flint, Inkling), the KDA layers and SwiGLU clamps
        // of GLM-5.3-Flash, and `gemma4`'s heads and feed-forward widths. Every array of
        // the model's namespace as long as the original block count is one.
        let original = content
            .metadata
            .get(&block_count_key)
            .and_then(|v| v.to_u32().ok());
        let trim_array = |key: &String| -> Option<(String, Value)> {
            content
                .metadata
                .get(key)
                .and_then(|v| v.to_vec().ok())
                .filter(|v| Some(v.len() as u32) == original)
                .map(|v| {
                    (
                        key.clone(),
                        Value::Array(
                            v.iter()
                                .enumerate()
                                .filter(|(at, _)| kept.contains(&(*at as u32)))
                                .map(|(_, item)| item)
                                .chain(cut.nextn_block.and_then(|n| v.get(n as usize)))
                                .cloned()
                                .collect(),
                        ),
                    )
                })
        };
        let trimmed: Vec<(String, Value)> = content
            .metadata
            .keys()
            .filter(|key| key.starts_with(&format!("{arch}.")))
            .filter_map(trim_array)
            .collect();
        let trimmed_keys: Vec<String> = trimmed.iter().map(|(k, _)| k.clone()).collect();
        let mut metadata: Vec<(&str, &Value)> = content
            .metadata
            .iter()
            .filter(|(k, _)| {
                **k != block_count_key
                    && **k != nextn_key
                    && !trimmed_keys.contains(*k)
                    && !cut.replace.iter().any(|(key, _)| key == *k)
                    && **k != softcap_key
                    && !k.starts_with("split.")
            })
            .map(|(key, value)| (key.as_str(), value))
            .collect();
        metadata.push((&block_count_key, &block_count));
        // A cut `gemma4` leaves the final norm tuned for the whole depth, so its
        // logits pile up against the soft cap and tie at exactly 30.0: with the cap
        // off (0, as in llama.cpp) the ranking of the top tokens stays meaningful.
        if arch == "gemma4" {
            metadata.push((&softcap_key, &no_softcap));
        }
        if has_nextn || cut.nextn_block.is_some() {
            metadata.push((&nextn_key, &nextn_layers));
        }
        for (key, value) in trimmed.iter().chain(&cut.replace) {
            metadata.push((key.as_str(), value));
        }
        let tensor_refs: Vec<(&str, &candle_core::quantized::QTensor)> = tensors
            .iter()
            .map(|(name, tensor)| (name.as_str(), tensor))
            .collect();

        let into = cut.into.clone().unwrap_or(dir);
        let mut w = io::BufWriter::new(File::create(into.join(out)).unwrap());
        write(&mut w, &metadata, &tensor_refs).unwrap();
        w.flush().unwrap();
    }
}
