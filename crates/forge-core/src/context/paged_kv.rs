//! Explicit native sequence-state copy bridge for externally managed paged KV.
//!
//! See [`crate::paged_kv`] for the capability boundary: this is a synchronous
//! host copy/repack bridge, not native PagedAttention.

use super::Context;
use crate::paged_kv::{
    parse_standard_sequence_state, validate_empty_standard_sequence_state, ByteWriter,
    PagedKvBlockMut, PagedKvBlockRef, PagedKvBlockTable, PagedKvCapabilities, PagedKvCompletion,
    PagedKvError, PagedKvFormat, PagedKvLayout, PagedKvNativeObservation, PagedKvTransferReport,
    ParsedNativeV, STATE_SEQ_MAGIC,
};
use std::collections::BTreeMap;
use std::ffi::CString;
use std::os::raw::c_char;

fn model_meta_has_key(context: &Context, key: &str) -> Result<bool, PagedKvError> {
    let key = CString::new(key).map_err(|_| {
        PagedKvError::Unsupported("model metadata key contains an interior NUL".to_string())
    })?;
    let mut buffer = [0u8; 64];
    // SAFETY: model_raw is live for the context; key is NUL-terminated and
    // buffer is valid for the call. A negative result means the key is absent.
    let len = unsafe {
        forge_sys::llama_model_meta_val_str(
            context.model_raw,
            key.as_ptr(),
            buffer.as_mut_ptr().cast::<c_char>(),
            buffer.len(),
        )
    };
    Ok(len >= 0)
}

fn model_layer_count(context: &Context) -> Result<u32, PagedKvError> {
    // SAFETY: model_raw is live for the context; pure getter.
    let value = unsafe { forge_sys::llama_model_n_layer(context.model_raw) };
    u32::try_from(value).map_err(|_| {
        PagedKvError::Unsupported(format!("model reports invalid layer count {value}"))
    })
}

fn model_kv_head_count(context: &Context) -> Result<u32, PagedKvError> {
    // SAFETY: model_raw is live for the context; pure getter.
    let value = unsafe { forge_sys::llama_model_n_head_kv(context.model_raw) };
    u32::try_from(value).map_err(|_| {
        PagedKvError::Unsupported(format!("model reports invalid KV head count {value}"))
    })
}

fn sequence_state_capacity(
    n_stream: u32,
    cells: usize,
    n_layer: usize,
    row_k: usize,
    row_v: usize,
) -> Result<usize, PagedKvError> {
    let stream_headers =
        12usize
            .checked_add((n_stream as usize).checked_mul(4).ok_or_else(|| {
                PagedKvError::Allocation("stream header size overflow".to_string())
            })?)
            .ok_or_else(|| PagedKvError::Allocation("state header size overflow".to_string()))?;
    if cells == 0 {
        return Ok(stream_headers);
    }
    let meta = cells
        .checked_mul(12)
        .ok_or_else(|| PagedKvError::Allocation("cell metadata size overflow".to_string()))?;
    let data_per_layer = cells
        .checked_mul(
            row_k
                .checked_add(row_v)
                .ok_or_else(|| PagedKvError::Allocation("row size overflow".to_string()))?,
        )
        .and_then(|bytes| bytes.checked_add(24))
        .ok_or_else(|| PagedKvError::Allocation("layer data size overflow".to_string()))?;
    let layers = n_layer
        .checked_mul(data_per_layer)
        .ok_or_else(|| PagedKvError::Allocation("layer total size overflow".to_string()))?;
    stream_headers
        .checked_add(meta)
        .and_then(|value| value.checked_add(8))
        .and_then(|value| value.checked_add(layers))
        .ok_or_else(|| PagedKvError::Allocation("state size overflow".to_string()))
}

impl Context {
    /// Capabilities of the pinned native paged-KV boundary.
    ///
    /// This is a truthful engine-level declaration: native attention consumes
    /// only the internal contiguous KV cache; the explicit host copy boundary
    /// is available when the per-context preconditions in `docs/PAGED_KV.md`
    /// are met.
    pub fn paged_kv_capabilities(&self) -> PagedKvCapabilities {
        PagedKvCapabilities::current()
    }

    /// Validate common context/layout/table preconditions for the explicit
    /// copy bridge. Returns the expected native stream count and v_trans flag.
    fn paged_kv_precondition(
        &mut self,
        sequence: u32,
        layout: &PagedKvLayout,
        table: &PagedKvBlockTable,
        require_empty: bool,
    ) -> Result<(u32, u32, bool, u64, u32, u32), PagedKvError> {
        let lifetime = self
            .lifetime_state()
            .map_err(|error| PagedKvError::Native(error.to_string()))?;
        if lifetime.inflight || !lifetime.synchronized {
            return Err(PagedKvError::Inflight);
        }
        if sequence >= self.n_seq_max {
            return Err(PagedKvError::SequenceOutOfRange {
                sequence,
                limit: self.n_seq_max,
            });
        }
        if table.context_id() != lifetime.context_id {
            return Err(PagedKvError::ContextMismatch {
                expected: lifetime.context_id,
                actual: table.context_id(),
            });
        }
        if table.sequence_id() != sequence {
            return Err(PagedKvError::SequenceMismatch {
                expected: sequence,
                actual: table.sequence_id(),
            });
        }
        if table.block_tokens() != layout.block_tokens() {
            return Err(PagedKvError::InvalidTable(format!(
                "table block_tokens {} does not match layout block_tokens {}",
                table.block_tokens(),
                layout.block_tokens()
            )));
        }
        if self.flash_attn == crate::context::FlashAttnType::Auto {
            return Err(PagedKvError::Unsupported(
                "paged KV copy bridge requires an explicit FlashAttnType::Enabled or Disabled context (Auto resolution is not guessed)"
                    .to_string(),
            ));
        }
        if self.dsv4_memory {
            return Err(PagedKvError::Unsupported(
                "DeepSeek-V4 custom memory layout is not supported by the explicit paged KV copy bridge"
                    .to_string(),
            ));
        }
        if !self.shift_allowed {
            return Err(PagedKvError::Unsupported(
                "multi-position (MROPE/IMROPE) KV caches are not supported by the explicit paged KV copy bridge"
                    .to_string(),
            ));
        }
        let format = match (
            PagedKvFormat::from_dtype(self.kv_type_k),
            PagedKvFormat::from_dtype(self.kv_type_v),
        ) {
            (Some(left), Some(right)) if left == right => left,
            _ => {
                return Err(PagedKvError::Unsupported(format!(
                    "paged KV copy bridge requires equal F32/F16/BF16 K and V cache formats; context requested {} / {}",
                    self.kv_type_k.name(),
                    self.kv_type_v.name()
                )));
            }
        };
        if layout.format() != format {
            return Err(PagedKvError::InvalidLayout(format!(
                "layout format {} does not match context KV cache format {}",
                layout.format().name(),
                format.name()
            )));
        }
        let model_layers = model_layer_count(self)?;
        let model_heads = model_kv_head_count(self)?;
        if layout.n_layer() != model_layers {
            return Err(PagedKvError::InvalidLayout(format!(
                "layout n_layer {} does not match model layer count {model_layers}",
                layout.n_layer()
            )));
        }
        if layout.n_kv_head() != model_heads {
            return Err(PagedKvError::InvalidLayout(format!(
                "layout n_kv_head {} does not match model KV head count {model_heads}",
                layout.n_kv_head()
            )));
        }
        let architecture = self.architecture.clone();
        for key in [
            format!("{architecture}.attention.key_length_mla"),
            format!("{architecture}.attention.value_length_mla"),
            format!("{architecture}.ple.heads_per_ngram"),
            format!("{architecture}.ple.layers"),
        ] {
            if model_meta_has_key(self, &key)? {
                return Err(PagedKvError::Unsupported(format!(
                    "model metadata key `{key}` selects a native KV/PLE layout that is not supported by the explicit paged KV copy bridge"
                )));
            }
        }
        if require_empty {
            let memory = self.memory().ok_or_else(|| {
                PagedKvError::Unsupported("model architecture has no KV memory object".to_string())
            })?;
            let pos_min = memory
                .pos_min(sequence)
                .map_err(|error| PagedKvError::Native(error.to_string()))?;
            let pos_max = memory
                .pos_max(sequence)
                .map_err(|error| PagedKvError::Native(error.to_string()))?;
            if pos_min.is_some() || pos_max.is_some() {
                return Err(PagedKvError::DestinationNotEmpty(sequence));
            }
        }
        let n_stream = if self.kv_unified { 1 } else { self.n_seq_max };
        let expected_stream = if self.kv_unified { 0 } else { sequence };
        if expected_stream >= n_stream {
            return Err(PagedKvError::SequenceOutOfRange {
                sequence,
                limit: n_stream,
            });
        }
        let v_trans = self.flash_attn == crate::context::FlashAttnType::Disabled;
        Ok((
            n_stream,
            expected_stream,
            v_trans,
            lifetime.context_id,
            model_layers,
            model_heads,
        ))
    }

    /// Copy one native sequence's committed KV state into caller-owned paged
    /// host blocks through an explicit synchronous copy/repack boundary.
    ///
    /// This operation never binds external blocks into native attention. The
    /// blocks are written only after the complete native state has been
    /// validated against the layout, table and block descriptors; stale,
    /// missing, wrongly sized or immutable/shared blocks fail without writing.
    pub fn export_paged_kv(
        &mut self,
        sequence: u32,
        layout: &PagedKvLayout,
        table: &PagedKvBlockTable,
        blocks: &mut [PagedKvBlockMut<'_>],
    ) -> Result<PagedKvTransferReport, PagedKvError> {
        let (n_stream, expected_stream, context_v_trans, context_id, model_layers, _model_heads) =
            self.paged_kv_precondition(sequence, layout, table, false)?;
        if layout.n_layer() != model_layers {
            return Err(PagedKvError::InvalidLayout(
                "layout layer count does not match native model".to_string(),
            ));
        }
        let state = self
            .export_seq_state(sequence)
            .map_err(|error| PagedKvError::Native(error.to_string()))?;
        let parsed = parse_standard_sequence_state(
            state.as_bytes(),
            layout,
            sequence,
            n_stream,
            expected_stream,
        )?;
        let token_count = table.token_count();
        let parsed_tokens = u32::try_from(parsed.positions.len()).map_err(|_| {
            PagedKvError::NativeStateMalformed("native cell count overflows u32".to_string())
        })?;
        if parsed_tokens != token_count {
            return Err(PagedKvError::PositionMismatch(format!(
                "native sequence has {parsed_tokens} committed cells, block table has {token_count} tokens"
            )));
        }
        let mut seen = vec![false; token_count as usize];
        let mut targets = Vec::with_capacity(parsed.positions.len());
        for &position in &parsed.positions {
            if position >= token_count {
                return Err(PagedKvError::PositionMismatch(format!(
                    "native cell position {position} is outside table token_count {token_count}"
                )));
            }
            if seen[position as usize] {
                return Err(PagedKvError::PositionMismatch(format!(
                    "duplicate native cell position {position}"
                )));
            }
            seen[position as usize] = true;
            let target = table.token_slot(position).ok_or_else(|| {
                PagedKvError::InvalidTable(format!("no mapping for position {position}"))
            })?;
            targets.push(target);
        }
        if seen.iter().any(|covered| !covered) {
            return Err(PagedKvError::PositionMismatch(
                "native sequence positions are not the contiguous range 0..token_count".to_string(),
            ));
        }
        let native_v_transposed = parsed.v_trans.unwrap_or(context_v_trans);
        if token_count > 0 && !native_v_transposed && parsed.v_layers.is_empty() {
            return Err(PagedKvError::NativeStateMalformed(
                "native state has cells but no V rows".to_string(),
            ));
        }
        let cells = parsed.positions.len();

        // Validate block views before any copy.
        let mut block_index: BTreeMap<u64, usize> = BTreeMap::new();
        for (index, block) in blocks.iter().enumerate() {
            if block_index.insert(block.id.get(), index).is_some() {
                return Err(PagedKvError::DuplicateBlock(block.id));
            }
        }
        let mut unique_refs: BTreeMap<u64, usize> = BTreeMap::new();
        for mapping in table.mappings() {
            let index = block_index
                .get(&mapping.physical_block.get())
                .copied()
                .ok_or(PagedKvError::MissingBlock(mapping.physical_block))?;
            let block = &blocks[index];
            if block.generation != table.generation() {
                return Err(PagedKvError::StaleGeneration {
                    expected: table.generation(),
                    actual: block.generation,
                });
            }
            if block.immutable {
                return Err(PagedKvError::CopyOnWriteRequired(block.id));
            }
            if block.k.len() != layout.block_bytes_k() {
                return Err(PagedKvError::BlockSize {
                    block: block.id,
                    side: "K",
                    expected: layout.block_bytes_k(),
                    actual: block.k.len(),
                });
            }
            if block.v.len() != layout.block_bytes_v() {
                return Err(PagedKvError::BlockSize {
                    block: block.id,
                    side: "V",
                    expected: layout.block_bytes_v(),
                    actual: block.v.len(),
                });
            }
            if unique_refs
                .insert(mapping.physical_block.get(), index)
                .is_some()
            {
                return Err(PagedKvError::DuplicateBlock(mapping.physical_block));
            }
        }

        let k_row = parsed.k_row_bytes;
        let v_row = parsed.v_row_bytes;
        let block_tokens = layout.block_tokens() as usize;
        let row_k_layout = layout.row_bytes_k();
        let row_v_layout = layout.row_bytes_v();
        let n_layer = layout.n_layer() as usize;
        let elem = layout.format().element_bytes();

        // All validation is complete; perform the explicit copy.
        for (cell_index, &(block_id, slot)) in targets.iter().enumerate() {
            let block_pos = unique_refs
                .get(&block_id.get())
                .copied()
                .ok_or(PagedKvError::MissingBlock(block_id))?;
            let slot = slot as usize;
            if slot >= block_tokens {
                return Err(PagedKvError::PositionMismatch(format!(
                    "slot {slot} is outside block_tokens {block_tokens}"
                )));
            }
            for layer in 0..n_layer {
                let k_start = cell_index * k_row;
                let k_src = parsed.k_layers[layer]
                    .get(k_start..k_start + k_row)
                    .ok_or_else(|| {
                        PagedKvError::NativeStateMalformed("K row slice out of bounds".to_string())
                    })?;
                let k_offset = (layer * block_tokens + slot) * row_k_layout;
                let k_dst = &mut blocks[block_pos].k[k_offset..k_offset + row_k_layout];
                if k_dst.len() != k_src.len() {
                    return Err(PagedKvError::NativeStateMalformed(
                        "K row length mismatch".to_string(),
                    ));
                }
                k_dst.copy_from_slice(k_src);

                let v_offset = (layer * block_tokens + slot) * row_v_layout;
                let v_dst = &mut blocks[block_pos].v[v_offset..v_offset + row_v_layout];
                match &parsed.v_layers[layer] {
                    ParsedNativeV::RowMajor(data) => {
                        let v_start = cell_index * v_row;
                        let v_src = data.get(v_start..v_start + v_row).ok_or_else(|| {
                            PagedKvError::NativeStateMalformed(
                                "V row slice out of bounds".to_string(),
                            )
                        })?;
                        if v_dst.len() != v_src.len() {
                            return Err(PagedKvError::NativeStateMalformed(
                                "V row length mismatch".to_string(),
                            ));
                        }
                        v_dst.copy_from_slice(v_src);
                    }
                    ParsedNativeV::Transposed {
                        data,
                        n_embd_v,
                        elem_bytes,
                    } => {
                        if *elem_bytes != elem || n_embd_v * elem != row_v_layout {
                            return Err(PagedKvError::NativeStateMalformed(
                                "transposed V geometry mismatch".to_string(),
                            ));
                        }
                        for j in 0..*n_embd_v {
                            let src_start = (j * cells + cell_index) * elem;
                            let src = data.get(src_start..src_start + elem).ok_or_else(|| {
                                PagedKvError::NativeStateMalformed(
                                    "transposed V element slice out of bounds".to_string(),
                                )
                            })?;
                            let dst_start = j * elem;
                            v_dst[dst_start..dst_start + elem].copy_from_slice(src);
                        }
                    }
                }
            }
        }

        let lifetime = self
            .lifetime_state()
            .map_err(|error| PagedKvError::Native(error.to_string()))?;
        let bytes_k = (token_count as u64)
            .checked_mul(n_layer as u64)
            .and_then(|value| value.checked_mul(row_k_layout as u64))
            .ok_or_else(|| {
                PagedKvError::Allocation("transferred byte count overflow".to_string())
            })?;
        let bytes_v = (token_count as u64)
            .checked_mul(n_layer as u64)
            .and_then(|value| value.checked_mul(row_v_layout as u64))
            .ok_or_else(|| {
                PagedKvError::Allocation("transferred byte count overflow".to_string())
            })?;
        Ok(PagedKvTransferReport {
            context_id,
            sequence_id: sequence,
            table_generation: table.generation(),
            block_tokens: layout.block_tokens(),
            token_count,
            first_position: (token_count > 0).then_some(0),
            last_position: token_count.checked_sub(1),
            layer_count: layout.n_layer(),
            block_count: table.mappings().len() as u32,
            bytes_k,
            bytes_v,
            native_v_transposed,
            native_attention_consumed: false,
            completion: PagedKvCompletion {
                execution_generation: lifetime.execution_generation,
                synchronized: lifetime.synchronized,
            },
        })
    }

    /// Restore caller-owned paged host blocks into an empty native sequence
    /// through the explicit synchronous copy/repack boundary.
    ///
    /// The destination sequence must be empty. All paged descriptors, blocks
    /// and the exact native state blob are validated before calling native
    /// import. If native validation rejects the import, the destination
    /// sequence remains empty; the context stays usable for ordinary decode.
    pub fn import_paged_kv(
        &mut self,
        sequence: u32,
        layout: &PagedKvLayout,
        table: &PagedKvBlockTable,
        blocks: &[PagedKvBlockRef<'_>],
    ) -> Result<PagedKvTransferReport, PagedKvError> {
        let (n_stream, expected_stream, v_trans, context_id, model_layers, _model_heads) =
            self.paged_kv_precondition(sequence, layout, table, true)?;
        if layout.n_layer() != model_layers {
            return Err(PagedKvError::InvalidLayout(
                "layout layer count does not match native model".to_string(),
            ));
        }
        // Probe the empty destination state with the public native serializer
        // to reject hybrid/recurrent/iswa/dsv4 memory classes before any native
        // mutation can happen.
        let probe = self
            .export_seq_state(sequence)
            .map_err(|error| PagedKvError::Native(error.to_string()))?;
        validate_empty_standard_sequence_state(probe.as_bytes(), n_stream, sequence)?;

        let mut block_index: BTreeMap<u64, usize> = BTreeMap::new();
        for (index, block) in blocks.iter().enumerate() {
            if block_index.insert(block.id.get(), index).is_some() {
                return Err(PagedKvError::DuplicateBlock(block.id));
            }
        }
        let mut unique_refs: BTreeMap<u64, PagedKvBlockRef<'_>> = BTreeMap::new();
        for mapping in table.mappings() {
            let index = block_index
                .get(&mapping.physical_block.get())
                .copied()
                .ok_or(PagedKvError::MissingBlock(mapping.physical_block))?;
            let block = blocks[index];
            if block.generation != table.generation() {
                return Err(PagedKvError::StaleGeneration {
                    expected: table.generation(),
                    actual: block.generation,
                });
            }
            if block.k.len() != layout.block_bytes_k() {
                return Err(PagedKvError::BlockSize {
                    block: block.id,
                    side: "K",
                    expected: layout.block_bytes_k(),
                    actual: block.k.len(),
                });
            }
            if block.v.len() != layout.block_bytes_v() {
                return Err(PagedKvError::BlockSize {
                    block: block.id,
                    side: "V",
                    expected: layout.block_bytes_v(),
                    actual: block.v.len(),
                });
            }
            if unique_refs
                .insert(mapping.physical_block.get(), block)
                .is_some()
            {
                return Err(PagedKvError::DuplicateBlock(mapping.physical_block));
            }
        }

        let token_count = table.token_count();
        let cells = token_count as usize;
        let block_tokens = layout.block_tokens() as usize;
        let n_layer = layout.n_layer() as usize;
        let row_k = layout.row_bytes_k();
        let row_v = layout.row_bytes_v();
        let elem = layout.format().element_bytes();
        let sequence_i32 =
            i32::try_from(sequence).map_err(|_| PagedKvError::SequenceOutOfRange {
                sequence,
                limit: i32::MAX as u32,
            })?;
        let position_i32 = |position: u32| -> Result<i32, PagedKvError> {
            i32::try_from(position).map_err(|_| {
                PagedKvError::InvalidTable(format!("position {position} overflows i32"))
            })
        };

        let capacity = sequence_state_capacity(n_stream, cells, n_layer, row_k, row_v)?;
        let mut writer = ByteWriter::with_capacity(capacity)?;
        writer.write_u32(STATE_SEQ_MAGIC);
        writer.write_i32(sequence_i32);
        writer.write_u32(n_stream);
        for stream in 0..n_stream {
            if stream != expected_stream {
                writer.write_u32(0);
                continue;
            }
            writer.write_u32(token_count);
            if token_count == 0 {
                continue;
            }
            for position in 0..token_count {
                writer.write_i32(position_i32(position)?);
                writer.write_u32(1);
                writer.write_i32(sequence_i32);
            }
            writer.write_u32(u32::from(v_trans));
            writer.write_u32(layout.n_layer());
            for layer in 0..n_layer {
                writer.write_i32(layout.format().ggml_type());
                writer.write_u64(row_k as u64);
                for position in 0..token_count {
                    let (block_id, slot) = table.token_slot(position).ok_or_else(|| {
                        PagedKvError::InvalidTable(format!(
                            "missing mapping for position {position}"
                        ))
                    })?;
                    let block = unique_refs
                        .get(&block_id.get())
                        .copied()
                        .ok_or(PagedKvError::MissingBlock(block_id))?;
                    let offset = (layer * block_tokens + slot as usize) * row_k;
                    let row = block.k.get(offset..offset + row_k).ok_or_else(|| {
                        PagedKvError::BlockSize {
                            block: block_id,
                            side: "K",
                            expected: layout.block_bytes_k(),
                            actual: block.k.len(),
                        }
                    })?;
                    writer.write_bytes(row);
                }
            }
            if !v_trans {
                for layer in 0..n_layer {
                    writer.write_i32(layout.format().ggml_type());
                    writer.write_u64(row_v as u64);
                    for position in 0..token_count {
                        let (block_id, slot) = table.token_slot(position).ok_or_else(|| {
                            PagedKvError::InvalidTable(format!(
                                "missing mapping for position {position}"
                            ))
                        })?;
                        let block = unique_refs
                            .get(&block_id.get())
                            .copied()
                            .ok_or(PagedKvError::MissingBlock(block_id))?;
                        let offset = (layer * block_tokens + slot as usize) * row_v;
                        let row = block.v.get(offset..offset + row_v).ok_or_else(|| {
                            PagedKvError::BlockSize {
                                block: block_id,
                                side: "V",
                                expected: layout.block_bytes_v(),
                                actual: block.v.len(),
                            }
                        })?;
                        writer.write_bytes(row);
                    }
                }
            } else {
                let n_embd_v = row_v / elem;
                let n_embd_v_u32 = u32::try_from(n_embd_v).map_err(|_| {
                    PagedKvError::InvalidLayout("V embedding width overflows u32".to_string())
                })?;
                for layer in 0..n_layer {
                    writer.write_i32(layout.format().ggml_type());
                    writer.write_u32(elem as u32);
                    writer.write_u32(n_embd_v_u32);
                    for element in 0..n_embd_v {
                        for position in 0..token_count {
                            let (block_id, slot) = table.token_slot(position).ok_or_else(|| {
                                PagedKvError::InvalidTable(format!(
                                    "missing mapping for position {position}"
                                ))
                            })?;
                            let block = unique_refs
                                .get(&block_id.get())
                                .copied()
                                .ok_or(PagedKvError::MissingBlock(block_id))?;
                            let offset =
                                ((layer * block_tokens + slot as usize) * row_v) + element * elem;
                            let bytes = block.v.get(offset..offset + elem).ok_or_else(|| {
                                PagedKvError::BlockSize {
                                    block: block_id,
                                    side: "V",
                                    expected: layout.block_bytes_v(),
                                    actual: block.v.len(),
                                }
                            })?;
                            writer.write_bytes(bytes);
                        }
                    }
                }
            }
        }
        let blob = writer.finish();
        if blob.len() != capacity {
            return Err(PagedKvError::NativeStateMalformed(format!(
                "constructed state length {} does not match expected capacity {capacity}",
                blob.len()
            )));
        }
        let state = crate::memory::SeqState::from_bytes(blob);
        self.import_seq_state(sequence, &state)
            .map_err(|error| PagedKvError::Native(error.to_string()))?;
        let lifetime = self
            .lifetime_state()
            .map_err(|error| PagedKvError::Native(error.to_string()))?;
        let bytes_k = (token_count as u64)
            .checked_mul(n_layer as u64)
            .and_then(|value| value.checked_mul(row_k as u64))
            .ok_or_else(|| {
                PagedKvError::Allocation("transferred byte count overflow".to_string())
            })?;
        let bytes_v = (token_count as u64)
            .checked_mul(n_layer as u64)
            .and_then(|value| value.checked_mul(row_v as u64))
            .ok_or_else(|| {
                PagedKvError::Allocation("transferred byte count overflow".to_string())
            })?;
        Ok(PagedKvTransferReport {
            context_id,
            sequence_id: sequence,
            table_generation: table.generation(),
            block_tokens: layout.block_tokens(),
            token_count,
            first_position: (token_count > 0).then_some(0),
            last_position: token_count.checked_sub(1),
            layer_count: layout.n_layer(),
            block_count: table.mappings().len() as u32,
            bytes_k,
            bytes_v,
            native_v_transposed: v_trans,
            native_attention_consumed: false,
            completion: PagedKvCompletion {
                execution_generation: lifetime.execution_generation,
                synchronized: lifetime.synchronized,
            },
        })
    }

    /// Observe live native sequence KV bounds truthfully.
    ///
    /// External blocks are never retained by the native context, so this
    /// reports zero retained external blocks and no native paged attention.
    pub fn observe_paged_kv(
        &mut self,
        sequence: u32,
    ) -> Result<PagedKvNativeObservation, PagedKvError> {
        let lifetime = self
            .lifetime_state()
            .map_err(|error| PagedKvError::Native(error.to_string()))?;
        if sequence >= self.n_seq_max {
            return Err(PagedKvError::SequenceOutOfRange {
                sequence,
                limit: self.n_seq_max,
            });
        }
        let memory = self.memory().ok_or_else(|| {
            PagedKvError::Unsupported("model architecture has no KV memory object".to_string())
        })?;
        let pos_min = memory
            .pos_min(sequence)
            .map_err(|error| PagedKvError::Native(error.to_string()))?;
        let pos_max = memory
            .pos_max(sequence)
            .map_err(|error| PagedKvError::Native(error.to_string()))?;
        let committed_tokens = match (pos_min, pos_max) {
            (Some(lo), Some(hi)) if hi >= lo => hi - lo + 1,
            _ => 0,
        };
        Ok(PagedKvNativeObservation {
            context_id: lifetime.context_id,
            execution_generation: lifetime.execution_generation,
            synchronized: lifetime.synchronized,
            sequence_id: sequence,
            pos_min,
            pos_max,
            committed_tokens,
            native_attention_paged: false,
            retained_external_blocks: 0,
        })
    }
}
