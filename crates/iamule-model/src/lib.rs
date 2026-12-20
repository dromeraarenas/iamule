//! Model side of IAMule: running a slice of a transformer and decoding with it.

mod attention;
mod cached_attention;
#[cfg(test)]
mod candle_reference;
pub mod cuda;
mod disk;
mod dsa;
mod gemma;
pub mod generate;
pub mod ggml;
mod hyper;
mod inkling;
mod kda;
pub mod kv;
pub mod layout;
mod linear_attn;
mod lookup;
mod mamba2;
mod mhc;
mod mla;
pub mod moe;
pub mod mtp;
mod ngram_ple;
mod pace;
mod ple;
mod rope;
pub mod safetensors;
pub mod source;
pub mod stage;
#[cfg(any(test, feature = "testing"))]
pub mod testing;
pub mod vocab;

pub use disk::DiskLayers;
pub use gemma::GemmaDims;
pub use generate::{
    CHECKED_MAX, CHUNK, Continued, GenStats, GreedyLm, HiddenDraft, NoDraft, Reuse,
    continue_hidden_stream, continue_pipelined_stream, generate, generate_lookup,
    generate_pipelined, generate_pipelined_stream, generate_speculative, generate_stream,
};
pub use kv::BEYOND_LAST_CALL;
pub use kv::KvCache;
pub use layout::{ByteRange, Layout, PLE_CHUNK_ROWS, PLE_TABLE, PieceId, TensorSlice, header_len};
pub use lookup::LOOKUP_MAX;
pub use mamba2::Mamba2Dims;
pub use moe::{Expert, ExpertBank, ExpertCompute, NoExperts};
pub use mtp::{Mtp, MtpDraft, MtpSource};
pub use pace::Pace;
pub use ple::{FileRows, RowReader};
pub use safetensors::{SafeTensorInfo, SafetensorsHeader};
pub use source::{
    GgufFile, NO_TENSOR, RowTable, TensorSource, active_device, bind_gpu, computing_on,
    device_from, gpu_memory, off_gpu, stage_device,
};
pub use stage::{
    HyperDims, HyperMixing, ModelConfig, PleDims, ROWWISE_MAX, SharedLm, Stage, StageSpec, Visits,
};
pub use vocab::DraftVocab;
