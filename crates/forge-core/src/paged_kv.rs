//! Provider-neutral paged KV descriptors and native external execution.
//!
//! ## Capability boundary (R11.7)
//!
//! The patched pinned llama.cpp/ggml backend supports opt-in external paged-KV
//! execution on CPU for validated standard-attention models. Native attention
//! reads and writes caller-registered host blocks directly through a bound
//! per-sequence block table; a paged context creates only metadata KV cells and
//! no internal contiguous K/V buffer. There is no hidden contiguous-cache copy
//! or repack during paged decode, and unsupported configurations fail
//! explicitly rather than falling back.
//!
//! The safe API provides:
//!
//! * provider-neutral paged layout/block-table descriptors matching an external
//!   manager's host block ownership model, including stable block ids,
//!   generation validation, immutable shared-prefix blocks, and logical token
//!   positions;
//! * native external execution (`ContextOptions::paged_kv` plus
//!   `Context::{paged_kv_configure, paged_kv_register_blocks,
//!   paged_kv_unregister_block, paged_kv_set_sequence,
//!   paged_kv_remove_sequence, paged_kv_sequence_info, paged_kv_copy_block,
//!   paged_kv_execution_state}`) with aligned host buffers, per-sequence block
//!   tables, completion/busy gating, explicit COW requirements and native
//!   access counters;
//! * the preserved R11.6 explicit synchronous copy/repack bridge
//!   (`Context::export_paged_kv` / `Context::import_paged_kv`) and observation
//!   (`Context::observe_paged_kv`) for migration/checkpoint scenarios.
//!
//! Initial validated native scope is CPU `llama`/`qwen2` standard-attention
//! models with homogeneous geometry and F32/F16/BF16 equal K/V layout formats;
//! quantized KV, SWA/MLA/PLE/MROPE/Alibi/soft-cap/hybrid/recurrent memory,
//! device KV and GPU/CUDA paged execution are explicit non-claims. See
//! `docs/PAGED_KV.md` and `docs/RAMFORGE_PAGED_KV_INTEGRATION_CONTRACT.md`.

use crate::batch::SeqId;
use crate::dtype::DType;
use crate::error::Error;
use std::collections::BTreeSet;
use std::fmt;

/// Native paged-KV boundary contract version.
pub const PAGED_KV_CONTRACT_VERSION: u32 = 1;

/// Native sequence-state magic written by the pinned llama.cpp serializer.
pub(crate) const STATE_SEQ_MAGIC: u32 = 0xaf14_3cd8;

/// Host paged K/V element formats supported by the explicit copy bridge.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PagedKvFormat {
    F32,
    F16,
    BF16,
}

impl PagedKvFormat {
    /// Bytes per scalar element.
    pub const fn element_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 => 2,
            Self::BF16 => 2,
        }
    }

    /// ggml type id used in native headers and serialized KV rows.
    pub const fn ggml_type(self) -> i32 {
        match self {
            Self::F32 => forge_sys::ggml_type::F32,
            Self::F16 => forge_sys::ggml_type::F16,
            Self::BF16 => forge_sys::ggml_type::BF16,
        }
    }

    /// Map a supported [`DType`] to a paged host format.
    pub fn from_dtype(dtype: DType) -> Option<Self> {
        match dtype {
            DType::F32 => Some(Self::F32),
            DType::F16 => Some(Self::F16),
            DType::BF16 => Some(Self::BF16),
            _ => None,
        }
    }

    /// Map a native ggml type id to a paged host format.
    pub fn from_ggml_type(id: i32) -> Option<Self> {
        match id {
            forge_sys::ggml_type::F32 => Some(Self::F32),
            forge_sys::ggml_type::F16 => Some(Self::F16),
            forge_sys::ggml_type::BF16 => Some(Self::BF16),
            _ => None,
        }
    }

    /// Stable format name (matches ggml spelling).
    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::BF16 => "BF16",
        }
    }
}

/// Stable external physical block identifier.
///
/// It is opaque to forgeCORE; the external owner allocates it and keeps it
/// stable until release. The id is never dereferenced or retained after a
/// bridge call returns.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PagedKvBlockId(u64);

impl PagedKvBlockId {
    /// Construct a block id from the provider's raw identifier.
    pub const fn new(raw: u64) -> Self {
        Self(raw)
    }

    /// Raw provider identifier.
    pub const fn get(self) -> u64 {
        self.0
    }
}

impl fmt::Display for PagedKvBlockId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.0)
    }
}

/// Core typed errors for the paged-KV boundary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PagedKvError {
    /// Layout geometry, format or bounds are invalid or unsupported.
    InvalidLayout(String),
    /// Block table is invalid, inconsistent or does not match the sequence.
    InvalidTable(String),
    /// Table belongs to a different native context instance.
    ContextMismatch { expected: u64, actual: u64 },
    /// Table belongs to a different sequence id.
    SequenceMismatch { expected: SeqId, actual: SeqId },
    /// Sequence id is outside the context's supported range.
    SequenceOutOfRange { sequence: SeqId, limit: u32 },
    /// Block generation does not match the table generation.
    StaleGeneration { expected: u64, actual: u64 },
    /// A physical block id appears more than once in one operation.
    DuplicateBlock(PagedKvBlockId),
    /// A mapped physical block was not supplied.
    MissingBlock(PagedKvBlockId),
    /// Supplied block buffer length does not match the exact paged layout.
    BlockSize {
        block: PagedKvBlockId,
        side: &'static str,
        expected: usize,
        actual: usize,
    },
    /// Export would overwrite an immutable/shared prefix block.
    CopyOnWriteRequired(PagedKvBlockId),
    /// Context has asynchronous work in flight and is not synchronized.
    Inflight,
    /// The context/backend cannot support this paged-KV operation.
    Unsupported(String),
    /// Native sequence positions/cells do not match the table.
    PositionMismatch(String),
    /// Native sequence-state bytes are structurally invalid.
    NativeStateMalformed(String),
    /// Import requires an empty destination sequence.
    DestinationNotEmpty(SeqId),
    /// Checked size arithmetic or temporary allocation failed.
    Allocation(String),
    /// Native sequence-state import/export call failed.
    Native(String),
    /// Native paged-KV control call returned an error status.
    NativeStatus {
        operation: &'static str,
        status: i32,
    },
}

impl fmt::Display for PagedKvError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidLayout(message) => write!(formatter, "invalid paged KV layout: {message}"),
            Self::InvalidTable(message) => write!(formatter, "invalid paged KV block table: {message}"),
            Self::ContextMismatch { expected, actual } => write!(
                formatter,
                "paged KV table/context mismatch: expected context {expected}, got {actual}"
            ),
            Self::SequenceMismatch { expected, actual } => write!(
                formatter,
                "paged KV table/sequence mismatch: expected sequence {expected}, got {actual}"
            ),
            Self::SequenceOutOfRange { sequence, limit } => write!(
                formatter,
                "paged KV sequence {sequence} is outside the supported range 0..{limit}"
            ),
            Self::StaleGeneration { expected, actual } => write!(
                formatter,
                "stale paged KV block generation: expected {expected}, got {actual}"
            ),
            Self::DuplicateBlock(block) => write!(formatter, "duplicate paged KV block {block}"),
            Self::MissingBlock(block) => write!(formatter, "missing paged KV block {block}"),
            Self::BlockSize {
                block,
                side,
                expected,
                actual,
            } => write!(
                formatter,
                "paged KV block {block} {side} buffer has {actual} bytes, expected {expected}"
            ),
            Self::CopyOnWriteRequired(block) => write!(
                formatter,
                "paged KV block {block} is immutable/shared; copy-on-write to a writable block is required"
            ),
            Self::Inflight => {
                formatter.write_str("paged KV operation requires a synchronized context with no in-flight work")
            }
            Self::Unsupported(message) => write!(formatter, "paged KV unsupported: {message}"),
            Self::PositionMismatch(message) => {
                write!(formatter, "paged KV position mismatch: {message}")
            }
            Self::NativeStateMalformed(message) => {
                write!(formatter, "malformed native KV sequence state: {message}")
            }
            Self::DestinationNotEmpty(sequence) => write!(
                formatter,
                "paged KV import requires an empty destination sequence; sequence {sequence} is not empty"
            ),
            Self::Allocation(message) => write!(formatter, "paged KV allocation failed: {message}"),
            Self::Native(message) => write!(formatter, "native paged KV failure: {message}"),
            Self::NativeStatus { operation, status } => {
                write!(formatter, "native paged KV {operation} failed with status {status}")
            }
        }
    }
}

impl std::error::Error for PagedKvError {}

impl From<PagedKvError> for Error {
    fn from(error: PagedKvError) -> Self {
        Error::context(error.to_string())
    }
}

/// Homogeneous geometry of one provider-neutral paged KV layout.
///
/// One physical block owns two byte buffers (`k` and `v`) sized
/// `n_layer * block_tokens * n_kv_head * head_dim_side * element_bytes`.
/// Within each side the canonical layout is
/// `[layer][slot_in_block][kv_head][head_dim]`, matching the host paged-KV
/// layout contract while keeping K and V separate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PagedKvLayout {
    format: PagedKvFormat,
    n_layer: u32,
    n_kv_head: u32,
    head_dim_k: u32,
    head_dim_v: u32,
    block_tokens: u32,
    row_bytes_k: usize,
    row_bytes_v: usize,
    block_bytes_k: usize,
    block_bytes_v: usize,
}

impl PagedKvLayout {
    /// Validate and construct a homogeneous paged KV layout.
    pub fn new(
        format: PagedKvFormat,
        n_layer: u32,
        n_kv_head: u32,
        head_dim_k: u32,
        head_dim_v: u32,
        block_tokens: u32,
    ) -> Result<Self, PagedKvError> {
        if n_layer == 0 {
            return Err(PagedKvError::InvalidLayout(
                "n_layer must be at least 1".to_string(),
            ));
        }
        if n_kv_head == 0 {
            return Err(PagedKvError::InvalidLayout(
                "n_kv_head must be at least 1".to_string(),
            ));
        }
        if head_dim_k == 0 || head_dim_v == 0 {
            return Err(PagedKvError::InvalidLayout(
                "head_dim_k and head_dim_v must be at least 1".to_string(),
            ));
        }
        if block_tokens == 0 {
            return Err(PagedKvError::InvalidLayout(
                "block_tokens must be at least 1".to_string(),
            ));
        }
        let elem = format.element_bytes();
        let row_bytes_k = checked_mul(
            checked_mul(n_kv_head as usize, head_dim_k as usize, "row K elements")?,
            elem,
            "K row bytes",
        )?;
        let row_bytes_v = checked_mul(
            checked_mul(n_kv_head as usize, head_dim_v as usize, "row V elements")?,
            elem,
            "V row bytes",
        )?;
        let block_bytes_k = checked_mul(
            checked_mul(n_layer as usize, block_tokens as usize, "K block elements")?,
            row_bytes_k,
            "K block bytes",
        )?;
        let block_bytes_v = checked_mul(
            checked_mul(n_layer as usize, block_tokens as usize, "V block elements")?,
            row_bytes_v,
            "V block bytes",
        )?;
        Ok(Self {
            format,
            n_layer,
            n_kv_head,
            head_dim_k,
            head_dim_v,
            block_tokens,
            row_bytes_k,
            row_bytes_v,
            block_bytes_k,
            block_bytes_v,
        })
    }

    pub const fn format(&self) -> PagedKvFormat {
        self.format
    }

    pub const fn n_layer(&self) -> u32 {
        self.n_layer
    }

    pub const fn n_kv_head(&self) -> u32 {
        self.n_kv_head
    }

    pub const fn head_dim_k(&self) -> u32 {
        self.head_dim_k
    }

    pub const fn head_dim_v(&self) -> u32 {
        self.head_dim_v
    }

    pub const fn block_tokens(&self) -> u32 {
        self.block_tokens
    }

    /// Bytes in one token row of one layer for K.
    pub const fn row_bytes_k(&self) -> usize {
        self.row_bytes_k
    }

    /// Bytes in one token row of one layer for V.
    pub const fn row_bytes_v(&self) -> usize {
        self.row_bytes_v
    }

    /// Exact bytes required in one `PagedKvBlock` K side.
    pub const fn block_bytes_k(&self) -> usize {
        self.block_bytes_k
    }

    /// Exact bytes required in one `PagedKvBlock` V side.
    pub const fn block_bytes_v(&self) -> usize {
        self.block_bytes_v
    }
}

/// One logical-to-physical block mapping in a sequence's block table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PagedKvBlockMapping {
    pub logical_block: u32,
    pub physical_block: PagedKvBlockId,
    pub first_position: u32,
    pub token_count: u32,
}

/// Validated logical-to-physical block table for one external paged sequence.
///
/// Positions are contiguous from zero. `first_position` is
/// `logical_block * block_tokens`; all blocks except possibly the last full
/// committed block contain exactly `block_tokens` positions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PagedKvBlockTable {
    context_id: u64,
    sequence_id: SeqId,
    generation: u64,
    block_tokens: u32,
    token_count: u32,
    mappings: Vec<PagedKvBlockMapping>,
}

impl PagedKvBlockTable {
    /// Build a table from the sequence's physical block list and committed
    /// token count. The block list order is logical block order.
    pub fn new(
        context_id: u64,
        sequence_id: SeqId,
        generation: u64,
        block_tokens: u32,
        token_count: u32,
        physical_blocks: &[PagedKvBlockId],
    ) -> Result<Self, PagedKvError> {
        if block_tokens == 0 {
            return Err(PagedKvError::InvalidTable(
                "block_tokens must be at least 1".to_string(),
            ));
        }
        let expected_blocks = if token_count == 0 {
            0
        } else {
            let tokens = token_count as usize;
            let block = block_tokens as usize;
            tokens.div_ceil(block)
        };
        if physical_blocks.len() != expected_blocks {
            return Err(PagedKvError::InvalidTable(format!(
                "token_count {token_count} with block_tokens {block_tokens} needs {expected_blocks} blocks, got {}",
                physical_blocks.len()
            )));
        }
        let mut seen = BTreeSet::new();
        let mut mappings = Vec::with_capacity(expected_blocks);
        for (index, &physical_block) in physical_blocks.iter().enumerate() {
            if !seen.insert(physical_block) {
                return Err(PagedKvError::DuplicateBlock(physical_block));
            }
            let logical_block = u32::try_from(index).map_err(|_| {
                PagedKvError::InvalidTable("logical block count overflows u32".to_string())
            })?;
            let first_position = logical_block.checked_mul(block_tokens).ok_or_else(|| {
                PagedKvError::InvalidTable("position base overflows u32".to_string())
            })?;
            let remaining = token_count - first_position;
            let count = remaining.min(block_tokens);
            mappings.push(PagedKvBlockMapping {
                logical_block,
                physical_block,
                first_position,
                token_count: count,
            });
        }
        Ok(Self {
            context_id,
            sequence_id,
            generation,
            block_tokens,
            token_count,
            mappings,
        })
    }

    /// Construct from explicit mapping entries, validating sequential logical
    /// block order, first positions, token counts and physical uniqueness.
    pub fn from_mappings(
        context_id: u64,
        sequence_id: SeqId,
        generation: u64,
        block_tokens: u32,
        mappings: Vec<PagedKvBlockMapping>,
    ) -> Result<Self, PagedKvError> {
        if block_tokens == 0 {
            return Err(PagedKvError::InvalidTable(
                "block_tokens must be at least 1".to_string(),
            ));
        }
        let mut seen = BTreeSet::new();
        let mut token_count = 0u32;
        let last_index = mappings.len().saturating_sub(1);
        for (index, mapping) in mappings.iter().enumerate() {
            let expected_logical = u32::try_from(index).map_err(|_| {
                PagedKvError::InvalidTable("logical block count overflows u32".to_string())
            })?;
            if mapping.logical_block != expected_logical {
                return Err(PagedKvError::InvalidTable(format!(
                    "mapping {index} has logical_block {}, expected {expected_logical}",
                    mapping.logical_block
                )));
            }
            let expected_first = expected_logical.checked_mul(block_tokens).ok_or_else(|| {
                PagedKvError::InvalidTable("first_position overflows u32".to_string())
            })?;
            if mapping.first_position != expected_first {
                return Err(PagedKvError::InvalidTable(format!(
                    "logical block {expected_logical} starts at {}, expected {expected_first}",
                    mapping.first_position
                )));
            }
            if mapping.token_count == 0 || mapping.token_count > block_tokens {
                return Err(PagedKvError::InvalidTable(format!(
                    "logical block {expected_logical} token_count {} is outside 1..={block_tokens}",
                    mapping.token_count
                )));
            }
            if index != last_index && mapping.token_count != block_tokens {
                return Err(PagedKvError::InvalidTable(format!(
                    "non-final logical block {expected_logical} has {} tokens, expected {block_tokens}",
                    mapping.token_count
                )));
            }
            if !seen.insert(mapping.physical_block) {
                return Err(PagedKvError::DuplicateBlock(mapping.physical_block));
            }
            token_count = mapping
                .first_position
                .checked_add(mapping.token_count)
                .ok_or_else(|| {
                    PagedKvError::InvalidTable("token_count overflows u32".to_string())
                })?;
        }
        Ok(Self {
            context_id,
            sequence_id,
            generation,
            block_tokens,
            token_count,
            mappings,
        })
    }

    pub const fn context_id(&self) -> u64 {
        self.context_id
    }

    pub const fn sequence_id(&self) -> SeqId {
        self.sequence_id
    }

    pub const fn generation(&self) -> u64 {
        self.generation
    }

    pub const fn block_tokens(&self) -> u32 {
        self.block_tokens
    }

    pub const fn token_count(&self) -> u32 {
        self.token_count
    }

    /// Ordered logical-to-physical mappings.
    pub fn mappings(&self) -> &[PagedKvBlockMapping] {
        &self.mappings
    }

    /// Lookup one logical block mapping.
    pub fn mapping(&self, logical_block: u32) -> Option<&PagedKvBlockMapping> {
        self.mappings.get(logical_block as usize)
    }

    /// Resolve a logical token position to `(physical block, slot in block)`.
    pub fn token_slot(&self, position: u32) -> Option<(PagedKvBlockId, u32)> {
        if position >= self.token_count {
            return None;
        }
        let logical_block = position / self.block_tokens;
        let slot = position - logical_block * self.block_tokens;
        let mapping = self.mapping(logical_block)?;
        (slot < mapping.token_count).then_some((mapping.physical_block, slot))
    }
}

/// Exclusive borrowed view of one externally owned writable block for export.
///
/// `k` and `v` must each have exactly [`PagedKvLayout::block_bytes_k`] /
/// [`PagedKvLayout::block_bytes_v`] bytes. The slices are borrowed only for the
/// synchronous export call; native execution never retains them.
#[derive(Debug)]
pub struct PagedKvBlockMut<'a> {
    pub id: PagedKvBlockId,
    pub generation: u64,
    /// Shared/immutable prefix blocks reject export with
    /// [`PagedKvError::CopyOnWriteRequired`].
    pub immutable: bool,
    pub k: &'a mut [u8],
    pub v: &'a mut [u8],
}

/// Shared borrowed view of one externally owned block for import/observation.
#[derive(Debug, Clone, Copy)]
pub struct PagedKvBlockRef<'a> {
    pub id: PagedKvBlockId,
    pub generation: u64,
    /// Immutable/shared blocks are valid read-only import sources.
    pub immutable: bool,
    pub k: &'a [u8],
    pub v: &'a [u8],
}

/// Aligned owned byte buffer for one host paged-KV block side (K or V).
///
/// Backed by 8-byte-aligned storage so the native CPU kernel can read/write
/// `F32`/`F16`/`BF16` elements directly without alignment concerns. Its heap
/// allocation address stays stable when the containing struct is moved, which
/// is required while the block is registered with a native context.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PagedKvHostBytes {
    words: Vec<u64>,
    len: usize,
}

impl PagedKvHostBytes {
    /// Allocate a zero-initialized aligned buffer of `len` bytes.
    pub fn zeroed(len: usize) -> Result<Self, PagedKvError> {
        let word_count = len
            .checked_add(7)
            .ok_or_else(|| PagedKvError::Allocation("host block size overflow".to_string()))?
            / 8;
        let words = vec![0u64; word_count];
        Ok(Self { words, len })
    }

    /// Copy bytes into a new aligned buffer.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, PagedKvError> {
        let mut out = Self::zeroed(bytes.len())?;
        out.as_mut_slice().copy_from_slice(bytes);
        Ok(out)
    }

    /// Immutable byte view (exact requested length).
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `words` owns at least `len` initialized bytes and stays
        // live for the returned borrow; u8 has no invalid bit patterns.
        unsafe { std::slice::from_raw_parts(self.words.as_ptr().cast::<u8>(), self.len) }
    }

    /// Mutable byte view (exact requested length; never resizes).
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: same as `as_slice`, with an exclusive borrow of self.
        unsafe { std::slice::from_raw_parts_mut(self.words.as_mut_ptr().cast::<u8>(), self.len) }
    }

    /// Byte length.
    pub const fn len(&self) -> usize {
        self.len
    }

    /// True when the buffer has zero bytes.
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// One externally supplied host block for native paged-KV execution.
///
/// The block buffers are moved into the ForgeCore context registry on
/// registration and remain at a stable aligned address until explicitly
/// unregistered. The native CPU attention kernel reads and writes these
/// buffers directly (no contiguous-cache copy or repack).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PagedKvExecutionBlock {
    pub id: PagedKvBlockId,
    pub generation: u64,
    pub immutable: bool,
    pub k: PagedKvHostBytes,
    pub v: PagedKvHostBytes,
}

impl PagedKvExecutionBlock {
    /// Allocate zeroed mutable block buffers matching `layout`.
    pub fn zeroed(
        id: PagedKvBlockId,
        generation: u64,
        immutable: bool,
        layout: &PagedKvLayout,
    ) -> Result<Self, PagedKvError> {
        Ok(Self {
            id,
            generation,
            immutable,
            k: PagedKvHostBytes::zeroed(layout.block_bytes_k())?,
            v: PagedKvHostBytes::zeroed(layout.block_bytes_v())?,
        })
    }

    /// Validate metadata and exact buffer sizes against `layout`.
    pub fn validate(&self, layout: &PagedKvLayout) -> Result<(), PagedKvError> {
        if self.id.get() == 0 {
            return Err(PagedKvError::InvalidTable(
                "paged KV block id 0 is reserved".to_string(),
            ));
        }
        if self.k.len() != layout.block_bytes_k() {
            return Err(PagedKvError::BlockSize {
                block: self.id,
                side: "K",
                expected: layout.block_bytes_k(),
                actual: self.k.len(),
            });
        }
        if self.v.len() != layout.block_bytes_v() {
            return Err(PagedKvError::BlockSize {
                block: self.id,
                side: "V",
                expected: layout.block_bytes_v(),
                actual: self.v.len(),
            });
        }
        Ok(())
    }
}

/// Live native paged-KV context facts and access counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PagedKvExecutionState {
    pub contract_version: u32,
    pub block_tokens: u32,
    pub n_layer: u32,
    pub n_head: u32,
    pub n_head_kv: u32,
    pub head_dim_k: u32,
    pub head_dim_v: u32,
    pub format_k: PagedKvFormat,
    pub format_v: PagedKvFormat,
    pub registered_blocks: u32,
    pub active_sequences: u32,
    pub native_attention_paged: bool,
    /// Number of native paged K/V cell-head row reads issued by attention.
    pub total_block_reads: u64,
    /// Number of token K/V elements stored into external blocks, summed over
    /// layers (one per token per layer).
    pub total_token_writes: u64,
    pub last_table_generation: u64,
}

/// One sequence's paged block-table facts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PagedKvSequenceInfo {
    pub generation: u64,
    pub committed_tokens: u32,
    pub capacity_tokens: u32,
    pub n_blocks: u32,
}

/// Engine-level paged-KV capability declaration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PagedKvCapabilities {
    pub contract_version: u32,
    /// True when the patched native CPU backend supports opt-in external
    /// paged-KV execution. The default contiguous path and the R11.6 copy
    /// bridge remain available separately.
    pub native_attention_external_blocks: bool,
    /// True: explicit synchronous native sequence-state copy/repack boundary.
    pub explicit_host_copy_boundary: bool,
    /// True: caller-owned host block slices can be copied to/from native state.
    pub host_block_storage: bool,
    /// False: no device KV tier or transfer is implemented.
    pub device_block_storage: bool,
}

impl PagedKvCapabilities {
    /// Capabilities of the pinned native backend in this release.
    pub const CURRENT: Self = Self {
        contract_version: PAGED_KV_CONTRACT_VERSION,
        native_attention_external_blocks: true,
        explicit_host_copy_boundary: true,
        host_block_storage: true,
        device_block_storage: false,
    };

    pub const fn current() -> Self {
        Self::CURRENT
    }

    pub const fn supports_format(&self, format: PagedKvFormat) -> bool {
        matches!(
            format,
            PagedKvFormat::F32 | PagedKvFormat::F16 | PagedKvFormat::BF16
        )
    }
}

/// Synchronous completion facts for one paged-KV boundary operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PagedKvCompletion {
    pub execution_generation: u64,
    pub synchronized: bool,
}

/// Result of one native paged-KV copy operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PagedKvTransferReport {
    pub context_id: u64,
    pub sequence_id: SeqId,
    pub table_generation: u64,
    pub block_tokens: u32,
    pub token_count: u32,
    pub first_position: Option<u32>,
    pub last_position: Option<u32>,
    pub layer_count: u32,
    pub block_count: u32,
    pub bytes_k: u64,
    pub bytes_v: u64,
    pub native_v_transposed: bool,
    /// Always false at this pin: native attention did not consume external
    /// blocks; data crossed an explicit copy/repack boundary.
    pub native_attention_consumed: bool,
    pub completion: PagedKvCompletion,
}

/// Truthful observation of one native sequence's live KV state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PagedKvNativeObservation {
    pub context_id: u64,
    pub execution_generation: u64,
    pub synchronized: bool,
    pub sequence_id: SeqId,
    pub pos_min: Option<u32>,
    pub pos_max: Option<u32>,
    /// Number of positions in the observed `[pos_min, pos_max]` span.
    pub committed_tokens: u32,
    /// Always false: native attention never binds external paged blocks.
    pub native_attention_paged: bool,
    /// Always 0: bridge calls never retain external block handles.
    pub retained_external_blocks: u32,
}

fn checked_mul(left: usize, right: usize, what: &str) -> Result<usize, PagedKvError> {
    left.checked_mul(right)
        .ok_or_else(|| PagedKvError::InvalidLayout(format!("{what} overflows usize")))
}

/// Parsed native standard single-cache sequence KV state.
pub(crate) struct ParsedNativeSequence<'a> {
    pub(crate) positions: Vec<u32>,
    pub(crate) v_trans: Option<bool>,
    pub(crate) k_row_bytes: usize,
    pub(crate) v_row_bytes: usize,
    pub(crate) k_layers: Vec<&'a [u8]>,
    pub(crate) v_layers: Vec<ParsedNativeV<'a>>,
}

pub(crate) enum ParsedNativeV<'a> {
    RowMajor(&'a [u8]),
    Transposed {
        data: &'a [u8],
        n_embd_v: usize,
        elem_bytes: usize,
    },
}

pub(crate) struct ByteCursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteCursor<'a> {
    pub(crate) fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    pub(crate) fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn take(&mut self, len: usize, what: &str) -> Result<&'a [u8], PagedKvError> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| PagedKvError::NativeStateMalformed(format!("{what} length overflow")))?;
        if end > self.data.len() {
            return Err(PagedKvError::NativeStateMalformed(format!(
                "truncated native sequence state while reading {what}"
            )));
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    pub(crate) fn read_u32(&mut self, what: &str) -> Result<u32, PagedKvError> {
        let bytes = self.take(4, what)?;
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    pub(crate) fn read_i32(&mut self, what: &str) -> Result<i32, PagedKvError> {
        let bytes = self.take(4, what)?;
        Ok(i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    pub(crate) fn read_u64(&mut self, what: &str) -> Result<u64, PagedKvError> {
        let bytes = self.take(8, what)?;
        let mut array = [0u8; 8];
        array.copy_from_slice(bytes);
        Ok(u64::from_le_bytes(array))
    }

    pub(crate) fn read_bytes(&mut self, len: usize, what: &str) -> Result<&'a [u8], PagedKvError> {
        self.take(len, what)
    }
}

/// Validate a serialized sequence state has the standard empty-cache header:
/// magic, sequence id, expected stream count, zero cells in every stream, no
/// trailing bytes.
pub(crate) fn validate_empty_standard_sequence_state(
    bytes: &[u8],
    expected_n_stream: u32,
    sequence: SeqId,
) -> Result<(), PagedKvError> {
    let mut cursor = ByteCursor::new(bytes);
    let magic = cursor.read_u32("state magic")?;
    if magic != STATE_SEQ_MAGIC {
        return Err(PagedKvError::Unsupported(
            "native sequence-state magic is not the standard llama_kv_cache layout".to_string(),
        ));
    }
    let seq_id = cursor.read_i32("state sequence id")?;
    let expected_seq = i32::try_from(sequence).map_err(|_| PagedKvError::SequenceOutOfRange {
        sequence,
        limit: i32::MAX as u32,
    })?;
    if seq_id != expected_seq {
        return Err(PagedKvError::NativeStateMalformed(format!(
            "state sequence id {seq_id} does not match requested sequence {expected_seq}"
        )));
    }
    let n_stream = cursor.read_u32("stream count")?;
    if n_stream != expected_n_stream {
        return Err(PagedKvError::Unsupported(format!(
            "native stream count {n_stream} does not match expected {expected_n_stream}"
        )));
    }
    for _ in 0..n_stream {
        let cells = cursor.read_u32("stream cell count")?;
        if cells != 0 {
            return Err(PagedKvError::Unsupported(
                "empty sequence-state probe unexpectedly contained cells".to_string(),
            ));
        }
    }
    if cursor.remaining() != 0 {
        return Err(PagedKvError::Unsupported(format!(
            "native sequence state carries {} additional bytes from a non-standard memory component",
            cursor.remaining()
        )));
    }
    Ok(())
}

/// Parse the standard single-attention-cache native sequence-state layout.
#[allow(clippy::too_many_arguments)]
pub(crate) fn parse_standard_sequence_state<'a>(
    bytes: &'a [u8],
    layout: &PagedKvLayout,
    sequence: SeqId,
    expected_n_stream: u32,
    expected_stream: u32,
) -> Result<ParsedNativeSequence<'a>, PagedKvError> {
    let mut cursor = ByteCursor::new(bytes);
    let magic = cursor.read_u32("state magic")?;
    if magic != STATE_SEQ_MAGIC {
        return Err(PagedKvError::Unsupported(
            "native sequence-state magic is not the standard llama_kv_cache layout".to_string(),
        ));
    }
    let seq_id = cursor.read_i32("state sequence id")?;
    let expected_seq = i32::try_from(sequence).map_err(|_| PagedKvError::SequenceOutOfRange {
        sequence,
        limit: i32::MAX as u32,
    })?;
    if seq_id != expected_seq {
        return Err(PagedKvError::NativeStateMalformed(format!(
            "state sequence id {seq_id} does not match requested sequence {expected_seq}"
        )));
    }
    let n_stream = cursor.read_u32("stream count")?;
    if n_stream != expected_n_stream {
        return Err(PagedKvError::Unsupported(format!(
            "native stream count {n_stream} does not match expected {expected_n_stream}"
        )));
    }

    let mut stream_with_cells = None;
    let mut positions = Vec::new();
    let mut v_trans = None;
    let mut k_row_bytes = layout.row_bytes_k();
    let mut v_row_bytes = layout.row_bytes_v();
    let mut k_layers = Vec::new();
    let mut v_layers = Vec::new();

    for stream in 0..n_stream {
        let cell_count = cursor.read_u32("stream cell count")?;
        if cell_count == 0 {
            continue;
        }
        if stream_with_cells.is_some() {
            return Err(PagedKvError::Unsupported(
                "multiple non-empty KV streams are not supported by the explicit copy bridge"
                    .to_string(),
            ));
        }
        if stream != expected_stream {
            return Err(PagedKvError::Unsupported(format!(
                "sequence cells are in native stream {stream}, expected stream {expected_stream}"
            )));
        }
        stream_with_cells = Some(stream);
        let cells = usize::try_from(cell_count).map_err(|_| {
            PagedKvError::NativeStateMalformed("cell count overflows usize".to_string())
        })?;
        positions.reserve(cells);
        for _ in 0..cells {
            let pos = cursor.read_i32("cell position")?;
            let n_seq_id = cursor.read_u32("cell sequence count")?;
            if n_seq_id != 1 {
                return Err(PagedKvError::Unsupported(format!(
                    "shared/ambiguous cell metadata (n_seq_id={n_seq_id}) is not supported"
                )));
            }
            let cell_seq = cursor.read_i32("cell sequence id")?;
            if cell_seq != expected_seq {
                return Err(PagedKvError::NativeStateMalformed(format!(
                    "cell sequence id {cell_seq} does not match sequence {expected_seq}"
                )));
            }
            let pos = u32::try_from(pos).map_err(|_| {
                PagedKvError::PositionMismatch(format!("negative native cell position {pos}"))
            })?;
            positions.push(pos);
        }
        let v_trans_raw = cursor.read_u32("v_trans flag")?;
        let is_v_trans = match v_trans_raw {
            0 => false,
            1 => true,
            other => {
                return Err(PagedKvError::NativeStateMalformed(format!(
                    "invalid v_trans flag {other}"
                )));
            }
        };
        v_trans = Some(is_v_trans);
        let n_layer = cursor.read_u32("layer count")?;
        if n_layer != layout.n_layer() {
            return Err(PagedKvError::InvalidLayout(format!(
                "native KV state has {n_layer} layers, layout specifies {}",
                layout.n_layer()
            )));
        }
        let layer_count = usize::try_from(n_layer).map_err(|_| {
            PagedKvError::NativeStateMalformed("layer count overflows usize".to_string())
        })?;
        let n_rot_k = cursor.read_u32("K rotation width")?;
        let n_rot_v = cursor.read_u32("V rotation width")?;
        if n_rot_k != 0 || n_rot_v != 0 {
            return Err(PagedKvError::Unsupported(format!(
                "native KV rotation widths (K={n_rot_k}, V={n_rot_v}) are not supported by the unquantized paged-KV bridge"
            )));
        }
        k_layers.reserve(layer_count);
        for layer in 0..layer_count {
            let k_type = cursor.read_i32("K type")?;
            let actual_format = PagedKvFormat::from_ggml_type(k_type).ok_or_else(|| {
                PagedKvError::Unsupported(format!(
                    "native K cache type id {k_type} is not one of F32/F16/BF16"
                ))
            })?;
            if actual_format != layout.format() {
                return Err(PagedKvError::InvalidLayout(format!(
                    "native K cache format {} does not match layout format {}",
                    actual_format.name(),
                    layout.format().name()
                )));
            }
            let row_bytes = cursor.read_u64("K row bytes")?;
            let row_bytes = usize::try_from(row_bytes).map_err(|_| {
                PagedKvError::InvalidLayout("native K row size overflows usize".to_string())
            })?;
            if row_bytes != layout.row_bytes_k() {
                return Err(PagedKvError::InvalidLayout(format!(
                    "native K row bytes {row_bytes} do not match layout {} at layer {layer}",
                    layout.row_bytes_k()
                )));
            }
            k_row_bytes = row_bytes;
            let total = checked_state_len(cells, row_bytes, "K layer")?;
            k_layers.push(cursor.read_bytes(total, "K layer data")?);
        }
        if !is_v_trans {
            for layer in 0..layer_count {
                let v_type = cursor.read_i32("V type")?;
                let actual_format = PagedKvFormat::from_ggml_type(v_type).ok_or_else(|| {
                    PagedKvError::Unsupported(format!(
                        "native V cache type id {v_type} is not one of F32/F16/BF16"
                    ))
                })?;
                if actual_format != layout.format() {
                    return Err(PagedKvError::InvalidLayout(format!(
                        "native V cache format {} does not match layout format {}",
                        actual_format.name(),
                        layout.format().name()
                    )));
                }
                let row_bytes = cursor.read_u64("V row bytes")?;
                let row_bytes = usize::try_from(row_bytes).map_err(|_| {
                    PagedKvError::InvalidLayout("native V row size overflows usize".to_string())
                })?;
                if row_bytes != layout.row_bytes_v() {
                    return Err(PagedKvError::InvalidLayout(format!(
                        "native V row bytes {row_bytes} do not match layout {} at layer {layer}",
                        layout.row_bytes_v()
                    )));
                }
                v_row_bytes = row_bytes;
                let total = checked_state_len(cells, row_bytes, "V layer")?;
                v_layers.push(ParsedNativeV::RowMajor(
                    cursor.read_bytes(total, "V layer data")?,
                ));
            }
        } else {
            for layer in 0..layer_count {
                let v_type = cursor.read_i32("V type")?;
                let actual_format = PagedKvFormat::from_ggml_type(v_type).ok_or_else(|| {
                    PagedKvError::Unsupported(format!(
                        "native V cache type id {v_type} is not one of F32/F16/BF16"
                    ))
                })?;
                if actual_format != layout.format() {
                    return Err(PagedKvError::InvalidLayout(format!(
                        "native V cache format {} does not match layout format {}",
                        actual_format.name(),
                        layout.format().name()
                    )));
                }
                let elem_bytes = cursor.read_u32("V element bytes")? as usize;
                if elem_bytes != layout.format().element_bytes() {
                    return Err(PagedKvError::InvalidLayout(format!(
                        "native V element bytes {elem_bytes} do not match layout {} at layer {layer}",
                        layout.format().element_bytes()
                    )));
                }
                let n_embd_v = cursor.read_u32("V embedding width")? as usize;
                let row_bytes = checked_mul(n_embd_v, elem_bytes, "V transposed row")?;
                if row_bytes != layout.row_bytes_v() {
                    return Err(PagedKvError::InvalidLayout(format!(
                        "native transposed V row bytes {row_bytes} do not match layout {} at layer {layer}",
                        layout.row_bytes_v()
                    )));
                }
                v_row_bytes = row_bytes;
                let total = checked_state_len(cells, row_bytes, "transposed V layer")?;
                let data = cursor.read_bytes(total, "transposed V layer data")?;
                v_layers.push(ParsedNativeV::Transposed {
                    data,
                    n_embd_v,
                    elem_bytes,
                });
            }
        }
    }

    if cursor.remaining() != 0 {
        return Err(PagedKvError::Unsupported(format!(
            "native sequence state carries {} trailing bytes from a non-standard memory component",
            cursor.remaining()
        )));
    }

    // Validate positions belong to 0..token_count and are unique.
    let mut seen = BTreeSet::new();
    for &position in &positions {
        if !seen.insert(position) {
            return Err(PagedKvError::PositionMismatch(format!(
                "duplicate native KV cell position {position}"
            )));
        }
    }
    Ok(ParsedNativeSequence {
        positions,
        v_trans,
        k_row_bytes,
        v_row_bytes,
        k_layers,
        v_layers,
    })
}

fn checked_state_len(cells: usize, row_bytes: usize, what: &str) -> Result<usize, PagedKvError> {
    cells.checked_mul(row_bytes).ok_or_else(|| {
        PagedKvError::NativeStateMalformed(format!("{what} byte length overflows usize"))
    })
}

/// Byte buffer writer for constructing native sequence-state transport blobs.
pub(crate) struct ByteWriter {
    data: Vec<u8>,
}

impl ByteWriter {
    pub(crate) fn with_capacity(capacity: usize) -> Result<Self, PagedKvError> {
        let mut data = Vec::new();
        data.try_reserve_exact(capacity)
            .map_err(|error| PagedKvError::Allocation(error.to_string()))?;
        Ok(Self { data })
    }

    pub(crate) fn write_u32(&mut self, value: u32) {
        self.data.extend_from_slice(&value.to_le_bytes());
    }

    pub(crate) fn write_i32(&mut self, value: i32) {
        self.data.extend_from_slice(&value.to_le_bytes());
    }

    pub(crate) fn write_u64(&mut self, value: u64) {
        self.data.extend_from_slice(&value.to_le_bytes());
    }

    pub(crate) fn write_bytes(&mut self, bytes: &[u8]) {
        self.data.extend_from_slice(bytes);
    }

    pub(crate) fn finish(self) -> Vec<u8> {
        self.data
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_validates_geometry_and_checked_sizes() {
        let layout = PagedKvLayout::new(PagedKvFormat::F16, 2, 4, 8, 8, 16).unwrap();
        assert_eq!(layout.row_bytes_k(), 64);
        assert_eq!(layout.row_bytes_v(), 64);
        assert_eq!(layout.block_bytes_k(), 2 * 16 * 64);
        assert_eq!(layout.block_bytes_v(), 2 * 16 * 64);
        assert!(PagedKvLayout::new(PagedKvFormat::F16, 0, 4, 8, 8, 16).is_err());
        assert!(PagedKvLayout::new(PagedKvFormat::F16, 2, 0, 8, 8, 16).is_err());
        assert!(PagedKvLayout::new(PagedKvFormat::F16, 2, 4, 0, 8, 16).is_err());
        assert!(PagedKvLayout::new(PagedKvFormat::F16, 2, 4, 8, 8, 0).is_err());
        assert!(PagedKvLayout::new(
            PagedKvFormat::F16,
            u32::MAX,
            u32::MAX,
            u32::MAX,
            u32::MAX,
            u32::MAX
        )
        .is_err());
    }

    #[test]
    fn table_constructor_maps_partial_last_block() {
        let blocks = [PagedKvBlockId::new(10), PagedKvBlockId::new(11)];
        let table = PagedKvBlockTable::new(7, 0, 3, 2, 3, &blocks).unwrap();
        assert_eq!(table.token_count(), 3);
        assert_eq!(table.mappings().len(), 2);
        assert_eq!(table.mappings()[0].first_position, 0);
        assert_eq!(table.mappings()[0].token_count, 2);
        assert_eq!(table.mappings()[1].first_position, 2);
        assert_eq!(table.mappings()[1].token_count, 1);
        assert_eq!(table.token_slot(2), Some((PagedKvBlockId::new(11), 0)));
        assert_eq!(table.token_slot(3), None);
    }

    #[test]
    fn table_rejects_duplicate_wrong_count_and_invalid_mappings() {
        let blocks = [PagedKvBlockId::new(1), PagedKvBlockId::new(1)];
        assert_eq!(
            PagedKvBlockTable::new(7, 0, 3, 2, 3, &blocks),
            Err(PagedKvError::DuplicateBlock(PagedKvBlockId::new(1)))
        );
        assert!(PagedKvBlockTable::new(7, 0, 3, 2, 3, &[PagedKvBlockId::new(1)]).is_err());
        assert!(PagedKvBlockTable::new(7, 0, 3, 0, 3, &[PagedKvBlockId::new(1)]).is_err());
        let bad = vec![
            PagedKvBlockMapping {
                logical_block: 0,
                physical_block: PagedKvBlockId::new(1),
                first_position: 0,
                token_count: 1,
            },
            PagedKvBlockMapping {
                logical_block: 1,
                physical_block: PagedKvBlockId::new(2),
                first_position: 2,
                token_count: 1,
            },
        ];
        assert!(PagedKvBlockTable::from_mappings(7, 0, 3, 2, bad).is_err());
    }

    #[test]
    fn empty_standard_state_probe_rejects_trailing_memory_components() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&STATE_SEQ_MAGIC.to_le_bytes());
        bytes.extend_from_slice(&0i32.to_le_bytes());
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        validate_empty_standard_sequence_state(&bytes, 1, 0).unwrap();
        bytes.extend_from_slice(&0u32.to_le_bytes());
        assert!(matches!(
            validate_empty_standard_sequence_state(&bytes, 1, 0),
            Err(PagedKvError::Unsupported(_))
        ));
    }

    #[test]
    fn format_mapping_and_capabilities_are_truthful() {
        assert_eq!(
            PagedKvFormat::from_dtype(DType::F16),
            Some(PagedKvFormat::F16)
        );
        assert_eq!(PagedKvFormat::from_dtype(DType::Q8_0), None);
        assert!(PagedKvCapabilities::current().native_attention_external_blocks);
        assert!(PagedKvCapabilities::current().explicit_host_copy_boundary);
        assert!(!PagedKvCapabilities::current().device_block_storage);
        assert!(PagedKvCapabilities::current().supports_format(PagedKvFormat::BF16));
    }
}
