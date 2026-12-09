use thiserror::Error;

use crate::ggml_type::GgmlType;

#[derive(Debug, Error)]
pub enum GgufError {
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("bad magic bytes: expected \"GGUF\", got {0:?}")]
    BadMagic([u8; 4]),
    #[error("gguf value type {0} is not a recognized scalar or array type")]
    UnsupportedValueType(u32),
    #[error("nested arrays are not supported")]
    NestedArray,
    #[error("string field is not valid utf-8")]
    InvalidUtf8,
    #[error("no dequantization implemented yet for {0:?}")]
    UnsupportedDequant(GgmlType),
    #[error("tensor data too short to dequantize: needed {needed} bytes, got {got}")]
    TruncatedTensorData { needed: usize, got: usize },
    #[error("expected a 3D [in, out, experts] tensor, got shape {0:?}")]
    NotExpertPacked(Vec<u64>),
    #[error("expert index {index} out of range (tensor has {num_experts} experts)")]
    ExpertIndexOutOfRange { index: usize, num_experts: u64 },
    #[error(
        "tensor/kv metadata claims a length of {claimed} bytes, larger than the {file_len}-byte file — corrupt or hostile GGUF"
    )]
    ClaimedLengthTooLarge { claimed: u64, file_len: u64 },
    #[error("{0:?} does not match the llama.cpp split naming convention `*-NNNNN-of-MMMMM.gguf`")]
    SplitFilenamePattern(std::path::PathBuf),
    #[error("split sibling shard not found: {0:?}")]
    SplitSiblingMissing(std::path::PathBuf),
    #[error("split.count metadata says {declared} shards, but {found} were opened")]
    SplitCountMismatch { declared: u64, found: u64 },
    #[error(
        "split.tensors.count metadata says {declared} tensors, but {found} were indexed across shards"
    )]
    SplitTensorCountMismatch { declared: u64, found: u64 },
    #[error("tensor {0:?} is present in more than one split shard")]
    DuplicateTensorName(String),
    #[error("tensor {0:?} not found in any split shard")]
    TensorNotFound(String),
    #[error("expected a 2D [row_len, num_rows] tensor, got shape {0:?}")]
    NotMatrixShaped(Vec<u64>),
    #[error("row index {index} out of range (tensor has {num_rows} rows)")]
    RowIndexOutOfRange { index: usize, num_rows: u64 },
}
