//! Opt-in CPU node-dispatch observation and bounded page/residency sampling.

use super::Context;
use crate::error::{Error, Result};
use crate::model::{PageSample, PageSampleStatus, TensorMappingInfo};
use std::cell::RefCell;
use std::collections::{BTreeMap, VecDeque};
use std::ffi::CStr;
use std::os::raw::{c_char, c_int, c_void};

/// Maximum number of CPU node-dispatch events retained in one context.
pub const MAX_NODE_DISPATCH_EVENTS: usize = 65_536;
pub const MAX_NODE_DISPATCH_SAMPLE_PAGES: u64 = 4096;
pub const MAX_NODE_DISPATCH_CACHE: usize = 65_536;
const NODE_NAME_CAPACITY: usize = 128;
const OP_NAME_CAPACITY: usize = 64;
const SOURCE_NAME_CAPACITY: usize = 128;
const MAX_DISPATCH_SOURCES: usize = 8;

/// Deterministic pre-dispatch sampling strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum NodeSamplingStrategy {
    /// Sample ranges in mapping/page order without adaptive reuse.
    Systematic,
    /// Prioritize ranges without a valid cached observation.
    #[default]
    Targeted,
    /// Reuse fresh complete range observations and sample stale/missing ranges.
    Adaptive,
}

/// Opt-in CPU node-dispatch observation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NodeDispatchOptions {
    /// Maximum retained events. Must be in `1..=MAX_NODE_DISPATCH_EVENTS`.
    pub max_events: usize,
    /// Maximum pages sampled per merged dispatch range. Zero disables
    /// pre-dispatch residency sampling.
    pub sample_pages: u64,
    /// Maximum unique pages sampled per dispatch. Zero disables sampling.
    pub sample_budget: u64,
    pub strategy: NodeSamplingStrategy,
    /// Maximum cached range observations retained by the context.
    pub cache_capacity: usize,
    /// Number of event sequences for which a complete cached range is fresh.
    /// Zero disables cache reuse.
    pub cache_ttl_events: u64,
}

impl Default for NodeDispatchOptions {
    fn default() -> Self {
        Self {
            max_events: 4096,
            sample_pages: 0,
            sample_budget: 0,
            strategy: NodeSamplingStrategy::Targeted,
            cache_capacity: 1024,
            cache_ttl_events: 1024,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NodeDispatchBackend {
    Cpu,
}

/// One CPU graph-node dispatch-start observation.
///
/// This is emitted before workers enter the node kernel. It does not prove
/// that every declared source was read, that a page fault occurred, that I/O
/// happened, or that the node completed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NodeDispatchEvent {
    pub model_instance_id: u64,
    pub context_id: u64,
    pub execution_sequence: u64,
    pub event_sequence: u64,
    pub node_index: u32,
    pub node_count: u32,
    pub n_threads: u32,
    pub backend: NodeDispatchBackend,
    pub node_name: Option<String>,
    pub node_name_truncated: bool,
    pub op_name: Option<String>,
    pub op_name_truncated: bool,
    /// Declared source tensor names, in native source order, truncated to
    /// `MAX_DISPATCH_SOURCES` entries.
    pub source_names: Vec<String>,
    /// Bounded per-source mapping ranges and reference counts. Residency is
    /// aggregated once in [`NodeDispatchEvent::dispatch_sample`].
    pub source_samples: Vec<NodeDispatchSource>,
    pub source_references: usize,
    pub sources_truncated: bool,
    /// Deduplicated page observation for the whole dispatch.
    pub dispatch_sample: Option<PageSample>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NodeDispatchSource {
    pub name: String,
    pub mapping_id: Option<u64>,
    pub mapping_generation: Option<u64>,
    pub page_start: Option<u64>,
    pub page_end: Option<u64>,
    /// Pages referenced by this source's validated mapping range.
    pub requested_pages: u64,
    /// Pages referenced only by this source within the dispatch.
    pub exclusive_pages: u64,
    /// Pages also referenced by at least one other source in this dispatch.
    pub shared_pages: u64,
    pub sampled_pages: u64,
    pub fresh_pages: u64,
    pub reused_pages: u64,
    pub resident_pages: u64,
    pub nonresident_pages: u64,
    pub unknown_pages: u64,
    pub failed_pages: u64,
    pub skipped_pages: u64,
    pub budget_excluded_pages: u64,
    pub unsampled_pages: u64,
    /// Reserved for future per-source samples. Currently always `None`;
    /// deduplicated residency is reported in
    /// [`NodeDispatchEvent::dispatch_sample`].
    pub sample: Option<PageSample>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NodeDispatchSummary {
    pub executions: u64,
    pub events: u64,
    pub dropped_events: u64,
    pub retained_events: usize,
    pub max_events: usize,
    pub cache_reuses: u64,
    pub cache_skips: u64,
    pub cache_evictions: u64,
    pub budget_total: u64,
    pub budget_remaining: u64,
}

#[derive(Clone, Copy)]
struct RawDispatchSource {
    name: [u8; SOURCE_NAME_CAPACITY],
    len: u16,
    truncated: bool,
    mapping_id: u64,
    mapping_generation: u64,
    page_start: u64,
    page_end: u64,
    page_size: u64,
    requested_pages: u64,
    exclusive_pages: u64,
    shared_pages: u64,
    sampled_pages: u64,
    fresh_pages: u64,
    reused_pages: u64,
    resident_pages: u64,
    nonresident_pages: u64,
    unknown_pages: u64,
    failed_pages: u64,
    skipped_pages: u64,
    budget_excluded_pages: u64,
    unsampled_pages: u64,
}

impl Default for RawDispatchSource {
    fn default() -> Self {
        Self {
            name: [0; SOURCE_NAME_CAPACITY],
            len: 0,
            truncated: false,
            mapping_id: 0,
            mapping_generation: 0,
            page_start: 0,
            page_end: 0,
            page_size: 0,
            requested_pages: 0,
            exclusive_pages: 0,
            shared_pages: 0,
            sampled_pages: 0,
            fresh_pages: 0,
            reused_pages: 0,
            resident_pages: 0,
            nonresident_pages: 0,
            unknown_pages: 0,
            failed_pages: 0,
            skipped_pages: 0,
            budget_excluded_pages: 0,
            unsampled_pages: 0,
        }
    }
}

#[derive(Clone, Copy)]
struct RawDispatchEvent {
    model_instance_id: u64,
    context_id: u64,
    execution_sequence: u64,
    event_sequence: u64,
    node_index: u32,
    node_count: u32,
    n_threads: u32,
    node_name: [u8; NODE_NAME_CAPACITY],
    node_name_len: u16,
    node_name_truncated: bool,
    op_name: [u8; OP_NAME_CAPACITY],
    op_name_len: u16,
    op_name_truncated: bool,
    sources: [RawDispatchSource; MAX_DISPATCH_SOURCES],
    source_count: u8,
    source_references: u16,
    sources_truncated: bool,
    dispatch_sample: PageSample,
}

impl Default for RawDispatchEvent {
    fn default() -> Self {
        Self {
            model_instance_id: 0,
            context_id: 0,
            execution_sequence: 0,
            event_sequence: 0,
            node_index: 0,
            node_count: 0,
            n_threads: 0,
            node_name: [0; NODE_NAME_CAPACITY],
            node_name_len: 0,
            node_name_truncated: false,
            op_name: [0; OP_NAME_CAPACITY],
            op_name_len: 0,
            op_name_truncated: false,
            sources: [RawDispatchSource::default(); MAX_DISPATCH_SOURCES],
            source_count: 0,
            source_references: 0,
            sources_truncated: false,
            dispatch_sample: PageSample::default(),
        }
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct DispatchRange {
    mapping_id: u64,
    mapping_generation: u64,
    page_start: u64,
    page_end: u64,
    page_size: u64,
}

fn merge_dispatch_ranges(
    mut ranges: [DispatchRange; MAX_DISPATCH_SOURCES],
    count: usize,
) -> ([DispatchRange; MAX_DISPATCH_SOURCES], usize) {
    ranges[..count].sort_unstable_by_key(|range| {
        (
            range.mapping_id,
            range.mapping_generation,
            range.page_start,
            range.page_end,
        )
    });
    let mut merged = [DispatchRange::default(); MAX_DISPATCH_SOURCES];
    let mut merged_count = 0usize;
    for range in ranges.iter().take(count) {
        if *range == DispatchRange::default() {
            continue;
        }
        if merged_count > 0 {
            let previous = &mut merged[merged_count - 1];
            if previous.mapping_id == range.mapping_id
                && previous.mapping_generation == range.mapping_generation
                && range.page_start <= previous.page_end
            {
                previous.page_end = previous.page_end.max(range.page_end);
                continue;
            }
        }
        merged[merged_count] = *range;
        merged_count += 1;
    }
    (merged, merged_count)
}

#[derive(Clone, Copy, Default)]
struct SourceStats {
    referenced_pages: u64,
    exclusive_pages: u64,
    shared_pages: u64,
    sampled_pages: u64,
    fresh_pages: u64,
    reused_pages: u64,
    resident_pages: u64,
    nonresident_pages: u64,
    unknown_pages: u64,
    failed_pages: u64,
    skipped_pages: u64,
    budget_excluded_pages: u64,
    unsampled_pages: u64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ObservedProvenance {
    Fresh,
    Reused,
    None,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum UnobservedClass {
    BudgetExcluded,
    Unsampled,
}

struct DispatchBuffer {
    max_events: usize,
    next_event_sequence: u64,
    execution_sequence: u64,
    total_events: u64,
    dropped_events: u64,
    events: VecDeque<RawDispatchEvent>,
}

#[derive(Clone, Default)]
struct CachedRange {
    mapping_id: u64,
    mapping_generation: u64,
    page_start: u64,
    page_end: u64,
    last_event_sequence: u64,
    sample: PageSample,
    states: Vec<(u64, u8)>,
}

pub(super) struct DispatchState {
    buffer: RefCell<DispatchBuffer>,
    model_instance_id: u64,
    context_id: u64,
    model: *const forge_sys::llama_model,
    mappings: BTreeMap<String, TensorMappingInfo>,
    sample_pages: u64,
    sample_budget: u64,
    execution_budget: RefCell<u64>,
    strategy: NodeSamplingStrategy,
    cache_capacity: usize,
    cache_ttl_events: u64,
    cache: RefCell<Vec<CachedRange>>,
    state_bytes: RefCell<Vec<u8>>,
    state_offsets: RefCell<Vec<u64>>,
    state_pairs: RefCell<Vec<(u64, u8)>>,
    cache_reuses: RefCell<u64>,
    cache_skips: RefCell<u64>,
    cache_evictions: RefCell<u64>,
}

impl DispatchState {
    pub(super) fn new(
        model_instance_id: u64,
        context_id: u64,
        model: *const forge_sys::llama_model,
        mappings: BTreeMap<String, TensorMappingInfo>,
        options: NodeDispatchOptions,
    ) -> Self {
        Self {
            buffer: RefCell::new(DispatchBuffer {
                max_events: options.max_events,
                next_event_sequence: 0,
                execution_sequence: 0,
                total_events: 0,
                dropped_events: 0,
                events: VecDeque::with_capacity(options.max_events),
            }),
            model_instance_id,
            context_id,
            model,
            mappings,
            sample_pages: options.sample_pages,
            sample_budget: options.sample_budget,
            execution_budget: RefCell::new(options.sample_budget),
            strategy: options.strategy,
            cache_capacity: options.cache_capacity,
            cache_ttl_events: options.cache_ttl_events,
            cache: RefCell::new(Vec::with_capacity(options.cache_capacity)),
            state_bytes: RefCell::new(Vec::new()),
            state_offsets: RefCell::new(Vec::new()),
            state_pairs: RefCell::new(Vec::new()),
            cache_reuses: RefCell::new(0),
            cache_skips: RefCell::new(0),
            cache_evictions: RefCell::new(0),
        }
    }

    pub(super) fn begin_execution(&self) {
        if let Ok(mut buffer) = self.buffer.try_borrow_mut() {
            buffer.execution_sequence = buffer.execution_sequence.saturating_add(1);
        }
        if let Ok(mut budget) = self.execution_budget.try_borrow_mut() {
            *budget = self.sample_budget;
        }
    }

    fn record(&self, node: *mut forge_sys::ggml_tensor, index: i32, count: i32, threads: i32) {
        let Ok(mut buffer) = self.buffer.try_borrow_mut() else {
            return;
        };
        let mut event = RawDispatchEvent {
            model_instance_id: self.model_instance_id,
            context_id: self.context_id,
            execution_sequence: buffer.execution_sequence,
            event_sequence: buffer.next_event_sequence,
            node_index: u32::try_from(index).unwrap_or(0),
            node_count: u32::try_from(count).unwrap_or(0),
            n_threads: u32::try_from(threads).unwrap_or(0),
            ..RawDispatchEvent::default()
        };
        let mut ranges = [DispatchRange::default(); MAX_DISPATCH_SOURCES];
        let mut range_count = 0usize;
        if !node.is_null() {
            // SAFETY: the scheduler owns the node for this callback. All
            // pointers are copied immediately; no native pointer is retained.
            let (len, truncated) =
                unsafe { copy_c_name(forge_sys::ggml_get_name(node), &mut event.node_name) };
            event.node_name_len = len;
            event.node_name_truncated = truncated;
            let (len, truncated) =
                unsafe { copy_c_name(forge_sys::llama_tensor_op_name(node), &mut event.op_name) };
            event.op_name_len = len;
            event.op_name_truncated = truncated;
            let source_count = unsafe { forge_sys::llama_tensor_src_count(node) };
            let source_total = usize::try_from(source_count).unwrap_or(0);
            let stored = source_total.min(MAX_DISPATCH_SOURCES);
            event.source_count = stored as u8;
            event.source_references = source_total.min(u16::MAX as usize) as u16;
            event.sources_truncated = source_total > stored;
            for (source_index, source) in event.sources.iter_mut().enumerate().take(stored) {
                let index = i32::try_from(source_index).unwrap_or(0);
                let name_pointer = unsafe { forge_sys::llama_tensor_src_name(node, index) };
                let (len, truncated) = unsafe { copy_c_name(name_pointer, &mut source.name) };
                source.len = len;
                source.truncated = truncated;
                if !name_pointer.is_null() {
                    // SAFETY: native name is NUL-terminated for the callback.
                    if let Ok(name) = unsafe { CStr::from_ptr(name_pointer) }.to_str() {
                        if let Some(mapping) = self.mappings.get(name) {
                            source.mapping_id = mapping.mapping_id.unwrap_or(0);
                            source.mapping_generation = mapping.mapping_generation.unwrap_or(0);
                            source.page_start = mapping.page_start;
                            source.page_end = mapping.page_end;
                            source.page_size = mapping.page_size;
                            if mapping.file_backed
                                && mapping.page_size > 0
                                && mapping.page_end > mapping.page_start
                            {
                                source.requested_pages =
                                    (mapping.page_end - mapping.page_start) / mapping.page_size;
                                if let Some(mapping_id) = mapping.mapping_id {
                                    ranges[range_count] = DispatchRange {
                                        mapping_id,
                                        mapping_generation: mapping.mapping_generation.unwrap_or(0),
                                        page_start: mapping.page_start,
                                        page_end: mapping.page_end,
                                        page_size: mapping.page_size,
                                    };
                                    range_count += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        // Deterministic merge of overlapping page ranges within this dispatch.
        let (merged, merged_count) = merge_dispatch_ranges(ranges, range_count);
        let unique_pages = merged
            .iter()
            .take(merged_count)
            .map(|range| range.page_end.saturating_sub(range.page_start) / range.page_size.max(1))
            .fold(0u64, u64::saturating_add);
        let mut aggregate = PageSample {
            requested_pages: unique_pages,
            page_size: self
                .mappings
                .values()
                .find_map(|mapping| (mapping.page_size > 0).then_some(mapping.page_size))
                .unwrap_or(0),
            mapping_generation: self.model_instance_id,
            ..PageSample::default()
        };
        let sampling_enabled = self.sample_pages > 0 && self.sample_budget > 0;
        let stored_sources = event.source_count as usize;
        let mut source_stats = [SourceStats::default(); MAX_DISPATCH_SOURCES];
        for (index, source) in event.sources.iter().take(stored_sources).enumerate() {
            source_stats[index].referenced_pages = source.requested_pages;
            if source.requested_pages > 0 {
                let shared = source_shared_pages(&event.sources[..stored_sources], index);
                source_stats[index].shared_pages = shared;
                source_stats[index].exclusive_pages = source.requested_pages.saturating_sub(shared);
            }
        }
        if sampling_enabled && !self.model.is_null() {
            let Ok(mut execution_budget) = self.execution_budget.try_borrow_mut() else {
                return;
            };
            let mut budget = *execution_budget;
            for range in merged.iter().take(merged_count) {
                let pages =
                    range.page_end.saturating_sub(range.page_start) / range.page_size.max(1);
                if pages == 0 {
                    continue;
                }
                let cached = self.cached_range(range, buffer.next_event_sequence);
                if self.strategy == NodeSamplingStrategy::Targeted && cached.is_some() {
                    if let Ok(mut skips) = self.cache_skips.try_borrow_mut() {
                        *skips = skips.saturating_add(1);
                    }
                    add_skipped_attribution(
                        range,
                        &event.sources[..stored_sources],
                        &mut source_stats,
                        &mut aggregate,
                    );
                    continue;
                }
                if self.strategy == NodeSamplingStrategy::Adaptive {
                    if let Some(cached) = cached {
                        let mut sample = cached.sample;
                        sample.reused_pages = sample.sampled_pages;
                        sample.fresh_sampled_pages = 0;
                        sample.sampled_at_sequence = buffer.next_event_sequence;
                        if let Ok(mut reuses) = self.cache_reuses.try_borrow_mut() {
                            *reuses = reuses.saturating_add(1);
                        }
                        add_range_attribution(
                            range,
                            &event.sources[..stored_sources],
                            &mut source_stats,
                            &cached.states,
                            ObservedProvenance::Reused,
                            UnobservedClass::Unsampled,
                            &mut aggregate,
                        );
                        copy_aggregate_mapping(&mut aggregate, &sample);
                        continue;
                    }
                }
                if budget == 0 {
                    add_range_attribution(
                        range,
                        &event.sources[..stored_sources],
                        &mut source_stats,
                        &[],
                        ObservedProvenance::None,
                        UnobservedClass::BudgetExcluded,
                        &mut aggregate,
                    );
                    continue;
                }
                let max_pages = pages.min(self.sample_pages).min(budget);
                if max_pages == 0 {
                    add_range_attribution(
                        range,
                        &event.sources[..stored_sources],
                        &mut source_stats,
                        &[],
                        ObservedProvenance::None,
                        UnobservedClass::Unsampled,
                        &mut aggregate,
                    );
                    continue;
                }
                let Ok(mut state_bytes) = self.state_bytes.try_borrow_mut() else {
                    continue;
                };
                let Ok(mut state_offsets) = self.state_offsets.try_borrow_mut() else {
                    continue;
                };
                let Ok(mut state_pairs) = self.state_pairs.try_borrow_mut() else {
                    continue;
                };
                let capacity = usize::try_from(max_pages).unwrap_or(0);
                state_bytes.resize(capacity, 0);
                state_offsets.resize(capacity, 0);
                state_pairs.clear();
                let mut sample = forge_sys::llama_page_sample_result {
                    page_states: state_bytes.as_mut_ptr(),
                    page_offsets: state_offsets.as_mut_ptr(),
                    state_capacity: max_pages,
                    ..forge_sys::llama_page_sample_result::default()
                };
                let rc = unsafe {
                    forge_sys::llama_model_sample_mapping_pages(
                        self.model,
                        range.mapping_id,
                        range.mapping_generation,
                        range.page_start,
                        range.page_end.min(
                            range
                                .page_start
                                .saturating_add(max_pages.saturating_mul(range.page_size)),
                        ),
                        max_pages,
                        &mut sample,
                    )
                };
                let written = usize::try_from(sample.states_written)
                    .unwrap_or(0)
                    .min(capacity);
                state_pairs
                    .extend((0..written).map(|index| (state_offsets[index], state_bytes[index])));
                let sampled = page_sample_from_raw(rc, sample);
                debug_assert_eq!(
                    state_pairs.len() as u64,
                    sampled.sampled_pages,
                    "native page states must cover every sampled page"
                );
                let budget_after = budget.saturating_sub(sampled.sampled_pages);
                let unobserved_class = if budget_after == 0 && sampled.sampled_pages < pages {
                    UnobservedClass::BudgetExcluded
                } else {
                    UnobservedClass::Unsampled
                };
                add_range_attribution(
                    range,
                    &event.sources[..stored_sources],
                    &mut source_stats,
                    &state_pairs,
                    ObservedProvenance::Fresh,
                    unobserved_class,
                    &mut aggregate,
                );
                copy_aggregate_mapping(&mut aggregate, &sampled);
                aggregate.truncated |= sampled.truncated;
                if sampled.error != 0 {
                    aggregate.error = sampled.error;
                }
                budget = budget_after;
                *execution_budget = budget;
                if sampled.status == PageSampleStatus::Complete && state_pairs.len() as u64 == pages
                {
                    self.cache_range(
                        range,
                        buffer.next_event_sequence,
                        sampled,
                        state_pairs.clone(),
                    );
                }
            }
        }
        for (index, source) in event.sources.iter_mut().take(stored_sources).enumerate() {
            let stats = &mut source_stats[index];
            stats.unsampled_pages = stats
                .referenced_pages
                .saturating_sub(stats.sampled_pages)
                .saturating_sub(stats.skipped_pages)
                .saturating_sub(stats.budget_excluded_pages);
            source.exclusive_pages = stats.exclusive_pages;
            source.shared_pages = stats.shared_pages;
            source.sampled_pages = stats.sampled_pages;
            source.fresh_pages = stats.fresh_pages;
            source.reused_pages = stats.reused_pages;
            source.resident_pages = stats.resident_pages;
            source.nonresident_pages = stats.nonresident_pages;
            source.unknown_pages = stats.unknown_pages;
            source.failed_pages = stats.failed_pages;
            source.skipped_pages = stats.skipped_pages;
            source.budget_excluded_pages = stats.budget_excluded_pages;
            source.unsampled_pages = stats.unsampled_pages;
        }
        aggregate.unsampled_pages = aggregate
            .requested_pages
            .saturating_sub(aggregate.sampled_pages)
            .saturating_sub(aggregate.skipped_pages)
            .saturating_sub(aggregate.budget_excluded_pages);
        aggregate.status = if !sampling_enabled || aggregate.sampled_pages == 0 {
            PageSampleStatus::Unknown
        } else if aggregate.sampled_pages < aggregate.requested_pages
            || aggregate.unknown_pages > 0
            || aggregate.failed_pages > 0
            || aggregate.skipped_pages > 0
            || aggregate.budget_excluded_pages > 0
            || aggregate.truncated
        {
            PageSampleStatus::Partial
        } else {
            PageSampleStatus::Complete
        };
        aggregate.truncated |= aggregate.sampled_pages < aggregate.requested_pages
            || aggregate.skipped_pages > 0
            || aggregate.budget_excluded_pages > 0;
        if sampling_enabled {
            event.dispatch_sample = aggregate;
        }
        buffer.next_event_sequence = buffer.next_event_sequence.saturating_add(1);
        buffer.total_events = buffer.total_events.saturating_add(1);
        if buffer.events.len() >= buffer.max_events {
            buffer.events.pop_front();
            buffer.dropped_events = buffer.dropped_events.saturating_add(1);
        }
        buffer.events.push_back(event);
    }

    fn cached_range(&self, range: &DispatchRange, sequence: u64) -> Option<CachedRange> {
        if !matches!(
            self.strategy,
            NodeSamplingStrategy::Targeted | NodeSamplingStrategy::Adaptive
        ) || self.cache_ttl_events == 0
        {
            return None;
        }
        let cache = self.cache.try_borrow().ok()?;
        cache.iter().find_map(|entry| {
            (entry.mapping_id == range.mapping_id
                && entry.mapping_generation == range.mapping_generation
                && entry.page_start == range.page_start
                && entry.page_end == range.page_end
                && sequence.saturating_sub(entry.last_event_sequence) <= self.cache_ttl_events
                && entry.sample.status == PageSampleStatus::Complete
                && entry.states.len() as u64 == entry.sample.requested_pages)
                .then(|| entry.clone())
        })
    }

    fn cache_range(
        &self,
        range: &DispatchRange,
        sequence: u64,
        sample: PageSample,
        states: Vec<(u64, u8)>,
    ) {
        if self.cache_capacity == 0 || self.strategy == NodeSamplingStrategy::Systematic {
            return;
        }
        let Ok(mut cache) = self.cache.try_borrow_mut() else {
            return;
        };
        if let Some(entry) = cache.iter_mut().find(|entry| {
            entry.mapping_id == range.mapping_id
                && entry.mapping_generation == range.mapping_generation
                && entry.page_start == range.page_start
                && entry.page_end == range.page_end
        }) {
            entry.last_event_sequence = sequence;
            entry.sample = sample;
            entry.states = states;
            return;
        }
        if cache.len() >= self.cache_capacity {
            if let Some(oldest) = cache
                .iter()
                .enumerate()
                .min_by_key(|(_, entry)| entry.last_event_sequence)
                .map(|(index, _)| index)
            {
                cache.remove(oldest);
                if let Ok(mut evictions) = self.cache_evictions.try_borrow_mut() {
                    *evictions = evictions.saturating_add(1);
                }
            }
        }
        cache.push(CachedRange {
            mapping_id: range.mapping_id,
            mapping_generation: range.mapping_generation,
            page_start: range.page_start,
            page_end: range.page_end,
            last_event_sequence: sequence,
            sample,
            states,
        });
    }

    fn events(&self) -> Vec<NodeDispatchEvent> {
        let Ok(buffer) = self.buffer.try_borrow() else {
            return Vec::new();
        };
        buffer.events.iter().map(raw_to_event).collect()
    }

    fn take_events(&self) -> Vec<NodeDispatchEvent> {
        let Ok(mut buffer) = self.buffer.try_borrow_mut() else {
            return Vec::new();
        };
        buffer
            .events
            .drain(..)
            .map(|raw| raw_to_event(&raw))
            .collect()
    }

    fn clear(&self) {
        if let Ok(mut buffer) = self.buffer.try_borrow_mut() {
            buffer.events.clear();
            buffer.dropped_events = 0;
        }
    }

    fn summary(&self) -> NodeDispatchSummary {
        let Ok(buffer) = self.buffer.try_borrow() else {
            return NodeDispatchSummary::default();
        };
        NodeDispatchSummary {
            executions: buffer.execution_sequence,
            events: buffer.total_events,
            dropped_events: buffer.dropped_events,
            retained_events: buffer.events.len(),
            max_events: buffer.max_events,
            cache_reuses: self
                .cache_reuses
                .try_borrow()
                .map(|value| *value)
                .unwrap_or(0),
            cache_skips: self
                .cache_skips
                .try_borrow()
                .map(|value| *value)
                .unwrap_or(0),
            cache_evictions: self
                .cache_evictions
                .try_borrow()
                .map(|value| *value)
                .unwrap_or(0),
            budget_total: self.sample_budget,
            budget_remaining: self
                .execution_budget
                .try_borrow()
                .map(|value| *value)
                .unwrap_or(0),
        }
    }
}

unsafe fn copy_c_name(pointer: *const c_char, destination: &mut [u8]) -> (u16, bool) {
    if pointer.is_null() {
        return (0, false);
    }
    // SAFETY: native names are NUL-terminated for the callback duration.
    let bytes = unsafe { CStr::from_ptr(pointer) }.to_bytes();
    let copied = bytes.len().min(destination.len());
    destination[..copied].copy_from_slice(&bytes[..copied]);
    (copied as u16, bytes.len() > copied)
}

fn text_from_raw(bytes: &[u8], len: u16) -> Option<String> {
    let len = (len as usize).min(bytes.len());
    (len > 0).then(|| String::from_utf8_lossy(&bytes[..len]).into_owned())
}

fn source_shared_pages(sources: &[RawDispatchSource], index: usize) -> u64 {
    let source = &sources[index];
    if source.requested_pages == 0 || source.page_size == 0 {
        return 0;
    }
    let mut intervals = [(0u64, 0u64); MAX_DISPATCH_SOURCES];
    let mut count = 0usize;
    for (other_index, other) in sources.iter().enumerate() {
        if other_index == index
            || other.mapping_id != source.mapping_id
            || other.mapping_generation != source.mapping_generation
            || other.page_size != source.page_size
            || other.requested_pages == 0
        {
            continue;
        }
        let start = source.page_start.max(other.page_start);
        let end = source.page_end.min(other.page_end);
        if start < end {
            intervals[count] = (start, end);
            count += 1;
        }
    }
    intervals[..count].sort_unstable_by_key(|interval| interval.0);
    let mut merged = [(0u64, 0u64); MAX_DISPATCH_SOURCES];
    let mut merged_count = 0usize;
    for &(start, end) in intervals.iter().take(count) {
        if merged_count > 0 && start <= merged[merged_count - 1].1 {
            merged[merged_count - 1].1 = merged[merged_count - 1].1.max(end);
        } else {
            merged[merged_count] = (start, end);
            merged_count += 1;
        }
    }
    merged
        .iter()
        .take(merged_count)
        .map(|(start, end)| (end - start) / source.page_size)
        .fold(0u64, u64::saturating_add)
}

fn add_range_attribution(
    range: &DispatchRange,
    sources: &[RawDispatchSource],
    stats: &mut [SourceStats; MAX_DISPATCH_SOURCES],
    states: &[(u64, u8)],
    provenance: ObservedProvenance,
    unobserved_class: UnobservedClass,
    global: &mut PageSample,
) {
    let range_pages = range.page_end.saturating_sub(range.page_start) / range.page_size.max(1);
    let observed = u64::try_from(states.len())
        .unwrap_or(u64::MAX)
        .min(range_pages);
    global.sampled_pages = global.sampled_pages.saturating_add(observed);
    match provenance {
        ObservedProvenance::Fresh => {
            global.fresh_sampled_pages = global.fresh_sampled_pages.saturating_add(observed);
        }
        ObservedProvenance::Reused => {
            global.reused_pages = global.reused_pages.saturating_add(observed);
        }
        ObservedProvenance::None => {}
    }
    for &(_, state) in states {
        match state {
            1 => global.resident_pages = global.resident_pages.saturating_add(1),
            0 => global.nonresident_pages = global.nonresident_pages.saturating_add(1),
            2 => global.unknown_pages = global.unknown_pages.saturating_add(1),
            _ => global.failed_pages = global.failed_pages.saturating_add(1),
        }
    }
    let unobserved = range_pages.saturating_sub(observed);
    match unobserved_class {
        UnobservedClass::BudgetExcluded => {
            global.budget_excluded_pages = global.budget_excluded_pages.saturating_add(unobserved);
        }
        UnobservedClass::Unsampled => {
            global.unsampled_pages = global.unsampled_pages.saturating_add(unobserved);
        }
    }
    for (source_index, source) in sources.iter().enumerate() {
        if source.requested_pages == 0
            || source.mapping_id != range.mapping_id
            || source.mapping_generation != range.mapping_generation
            || source.page_size != range.page_size
        {
            continue;
        }
        let start = range.page_start.max(source.page_start);
        let end = range.page_end.min(source.page_end);
        if start >= end {
            continue;
        }
        let source_pages = (end - start) / source.page_size.max(1);
        let mut source_observed = 0u64;
        for &(offset, state) in states {
            if offset < start || offset >= end {
                continue;
            }
            source_observed = source_observed.saturating_add(1);
            match state {
                1 => {
                    stats[source_index].resident_pages =
                        stats[source_index].resident_pages.saturating_add(1)
                }
                0 => {
                    stats[source_index].nonresident_pages =
                        stats[source_index].nonresident_pages.saturating_add(1)
                }
                2 => {
                    stats[source_index].unknown_pages =
                        stats[source_index].unknown_pages.saturating_add(1)
                }
                _ => {
                    stats[source_index].failed_pages =
                        stats[source_index].failed_pages.saturating_add(1)
                }
            }
        }
        let source_observed = source_observed.min(source_pages);
        stats[source_index].sampled_pages = stats[source_index]
            .sampled_pages
            .saturating_add(source_observed);
        match provenance {
            ObservedProvenance::Fresh => {
                stats[source_index].fresh_pages = stats[source_index]
                    .fresh_pages
                    .saturating_add(source_observed);
            }
            ObservedProvenance::Reused => {
                stats[source_index].reused_pages = stats[source_index]
                    .reused_pages
                    .saturating_add(source_observed);
            }
            ObservedProvenance::None => {}
        }
        let source_unobserved = source_pages.saturating_sub(source_observed);
        match unobserved_class {
            UnobservedClass::BudgetExcluded => {
                stats[source_index].budget_excluded_pages = stats[source_index]
                    .budget_excluded_pages
                    .saturating_add(source_unobserved);
            }
            UnobservedClass::Unsampled => {
                stats[source_index].unsampled_pages = stats[source_index]
                    .unsampled_pages
                    .saturating_add(source_unobserved);
            }
        }
    }
}

fn add_skipped_attribution(
    range: &DispatchRange,
    sources: &[RawDispatchSource],
    stats: &mut [SourceStats; MAX_DISPATCH_SOURCES],
    global: &mut PageSample,
) {
    let pages = range.page_end.saturating_sub(range.page_start) / range.page_size.max(1);
    global.skipped_pages = global.skipped_pages.saturating_add(pages);
    for (source_index, source) in sources.iter().enumerate() {
        if source.requested_pages == 0
            || source.mapping_id != range.mapping_id
            || source.mapping_generation != range.mapping_generation
            || source.page_size != range.page_size
        {
            continue;
        }
        let start = range.page_start.max(source.page_start);
        let end = range.page_end.min(source.page_end);
        if start >= end {
            continue;
        }
        stats[source_index].skipped_pages = stats[source_index]
            .skipped_pages
            .saturating_add((end - start) / source.page_size.max(1));
    }
}

fn copy_aggregate_mapping(aggregate: &mut PageSample, sample: &PageSample) {
    if aggregate.mapping_size == 0 {
        aggregate.mapping_id = sample.mapping_id;
        aggregate.mapping_generation = sample.mapping_generation;
        aggregate.mapping_size = sample.mapping_size;
        aggregate.tensor_offset = sample.tensor_offset;
        aggregate.tensor_size = sample.tensor_size;
        aggregate.page_start = sample.page_start;
        aggregate.page_end = sample.page_end;
    }
}

fn page_sample_from_raw(rc: i32, raw: forge_sys::llama_page_sample_result) -> PageSample {
    let status = if rc != 0 {
        PageSampleStatus::Error
    } else {
        match raw.error {
            0 if raw.truncated != 0 || raw.unknown_pages > 0 => PageSampleStatus::Partial,
            0 => PageSampleStatus::Complete,
            95 => PageSampleStatus::Unsupported,
            116 => PageSampleStatus::Stale,
            2 => PageSampleStatus::Missing,
            22 => PageSampleStatus::Error,
            _ => PageSampleStatus::Unknown,
        }
    };
    PageSample {
        requested_pages: raw.requested_pages,
        sampled_pages: raw.sampled_pages,
        unsampled_pages: raw.requested_pages.saturating_sub(raw.sampled_pages),
        skipped_pages: 0,
        budget_excluded_pages: 0,
        fresh_sampled_pages: raw.sampled_pages,
        reused_pages: 0,
        resident_pages: raw.resident_pages,
        nonresident_pages: raw.nonresident_pages,
        unknown_pages: raw.unknown_pages,
        failed_pages: raw.failed_pages,
        page_size: raw.page_size,
        max_pages: raw.max_pages,
        mapping_id: raw.mapping_id,
        mapping_generation: raw.mapping_generation,
        mapping_size: raw.mapping_size,
        sampled_at_sequence: 0,
        tensor_offset: raw.tensor_offset,
        tensor_size: raw.tensor_size,
        page_start: raw.page_start,
        page_end: raw.page_end,
        truncated: raw.truncated != 0,
        error: raw.error,
        status,
    }
}

fn raw_to_event(raw: &RawDispatchEvent) -> NodeDispatchEvent {
    let mut source_names = Vec::with_capacity(raw.source_count as usize);
    let mut source_samples = Vec::with_capacity(raw.source_count as usize);
    for source in raw.sources.iter().take(raw.source_count as usize) {
        if let Some(name) = text_from_raw(&source.name, source.len) {
            source_names.push(name.clone());
            source_samples.push(NodeDispatchSource {
                name,
                mapping_id: (source.requested_pages > 0 || source.mapping_generation != 0)
                    .then_some(source.mapping_id),
                mapping_generation: (source.mapping_generation != 0)
                    .then_some(source.mapping_generation),
                page_start: (source.requested_pages > 0).then_some(source.page_start),
                page_end: (source.requested_pages > 0).then_some(source.page_end),
                requested_pages: source.requested_pages,
                exclusive_pages: source.exclusive_pages,
                shared_pages: source.shared_pages,
                sampled_pages: source.sampled_pages,
                fresh_pages: source.fresh_pages,
                reused_pages: source.reused_pages,
                resident_pages: source.resident_pages,
                nonresident_pages: source.nonresident_pages,
                unknown_pages: source.unknown_pages,
                failed_pages: source.failed_pages,
                skipped_pages: source.skipped_pages,
                budget_excluded_pages: source.budget_excluded_pages,
                unsampled_pages: source.unsampled_pages,
                sample: None,
            });
        }
    }
    NodeDispatchEvent {
        model_instance_id: raw.model_instance_id,
        context_id: raw.context_id,
        execution_sequence: raw.execution_sequence,
        event_sequence: raw.event_sequence,
        node_index: raw.node_index,
        node_count: raw.node_count,
        n_threads: raw.n_threads,
        backend: NodeDispatchBackend::Cpu,
        node_name: text_from_raw(&raw.node_name, raw.node_name_len),
        node_name_truncated: raw.node_name_truncated,
        op_name: text_from_raw(&raw.op_name, raw.op_name_len),
        op_name_truncated: raw.op_name_truncated,
        source_names,
        source_samples,
        source_references: raw.source_references as usize,
        sources_truncated: raw.sources_truncated,
        dispatch_sample: (raw.dispatch_sample.requested_pages > 0
            || raw.dispatch_sample.error != 0)
            .then_some(raw.dispatch_sample),
    }
}

unsafe extern "C" fn dispatch_callback(
    node: *mut forge_sys::ggml_tensor,
    node_index: c_int,
    node_count: c_int,
    n_threads: c_int,
    user_data: *mut c_void,
) {
    if user_data.is_null() {
        return;
    }
    // SAFETY: user_data is the Box<DispatchState> owned by the live Context.
    // The callback performs only bounded copies and a bounded push.
    let state = unsafe { &*(user_data as *const DispatchState) };
    state.record(node, node_index, node_count, n_threads);
}

impl Context {
    /// Install or remove the opt-in CPU node-dispatch observer.
    ///
    /// Removal first synchronizes the context, so no callback can be in
    /// flight when the observation buffer is dropped. Returns an error when
    /// the backend does not expose the CPU observer.
    pub fn set_dispatch_observer(&mut self, options: Option<NodeDispatchOptions>) -> Result<()> {
        self.ensure_usable()?;
        self.synchronize();
        // SAFETY: raw is live; the setter only changes the CPU backend field.
        unsafe {
            let _ = forge_sys::llama_context_set_node_dispatch_observer(
                self.raw,
                None,
                std::ptr::null_mut(),
            );
        }
        self.dispatch = None;
        let Some(options) = options else {
            return Ok(());
        };
        if options.max_events == 0 || options.max_events > MAX_NODE_DISPATCH_EVENTS {
            return Err(Error::invalid(format!(
                "node dispatch max_events must be in 1..={MAX_NODE_DISPATCH_EVENTS}"
            )));
        }
        if options.sample_pages > MAX_NODE_DISPATCH_SAMPLE_PAGES
            || options.sample_budget > MAX_NODE_DISPATCH_SAMPLE_PAGES
        {
            return Err(Error::invalid(format!(
                "node dispatch sample limits must be in 0..={MAX_NODE_DISPATCH_SAMPLE_PAGES}"
            )));
        }
        if options.cache_capacity > MAX_NODE_DISPATCH_CACHE {
            return Err(Error::invalid(format!(
                "node dispatch cache_capacity must be in 0..={MAX_NODE_DISPATCH_CACHE}"
            )));
        }
        let context_id = self.lifetime_state()?.context_id;
        let state = Box::new(DispatchState::new(
            self.model_instance_id,
            context_id,
            self.model_raw,
            self.model_mappings.clone(),
            options,
        ));
        let pointer = (&*state as *const DispatchState)
            .cast_mut()
            .cast::<c_void>();
        // SAFETY: raw is live; state is boxed and retained in self.dispatch.
        let rc = unsafe {
            forge_sys::llama_context_set_node_dispatch_observer(
                self.raw,
                Some(dispatch_callback),
                pointer,
            )
        };
        if rc != 0 {
            // The observer was not installed; drop the state while no native
            // callback can reference it.
            return Err(Error::context(format!(
                "CPU node-dispatch observer unavailable (code {rc})"
            )));
        }
        self.dispatch = Some(state);
        Ok(())
    }

    /// Whether the CPU node-dispatch observer is currently installed.
    pub fn dispatch_observer_active(&self) -> bool {
        self.dispatch.is_some()
    }

    /// Bounded CPU node-dispatch event summary.
    pub fn dispatch_summary(&self) -> Option<NodeDispatchSummary> {
        self.dispatch.as_ref().map(|state| state.summary())
    }

    /// Copy retained CPU node-dispatch events.
    pub fn dispatch_events(&self) -> Vec<NodeDispatchEvent> {
        self.dispatch
            .as_ref()
            .map(|state| state.events())
            .unwrap_or_default()
    }

    /// Drain retained CPU node-dispatch events.
    pub fn take_dispatch_events(&self) -> Vec<NodeDispatchEvent> {
        self.dispatch
            .as_ref()
            .map(|state| state.take_events())
            .unwrap_or_default()
    }

    /// Clear retained CPU node-dispatch events.
    pub fn clear_dispatch_events(&self) {
        if let Some(state) = &self.dispatch {
            state.clear();
        }
    }
}

#[cfg(test)]
mod dispatch_range_tests {
    use super::*;

    fn range(mapping: u64, generation: u64, start: u64, end: u64) -> DispatchRange {
        DispatchRange {
            mapping_id: mapping,
            mapping_generation: generation,
            page_start: start,
            page_end: end,
            page_size: 4096,
        }
    }

    fn merge(ranges: &[DispatchRange]) -> ([DispatchRange; MAX_DISPATCH_SOURCES], usize) {
        let mut input = [DispatchRange::default(); MAX_DISPATCH_SOURCES];
        input[..ranges.len()].copy_from_slice(ranges);
        merge_dispatch_ranges(input, ranges.len())
    }

    #[test]
    fn identical_and_overlapping_ranges_merge_to_unique_pages() {
        let (merged, count) = merge(&[range(1, 1, 0, 3), range(1, 1, 1, 4)]);
        assert_eq!(count, 1);
        assert_eq!(merged[0].page_start, 0);
        assert_eq!(merged[0].page_end, 4);
        assert_eq!(merged[0].page_end - merged[0].page_start, 4);
    }

    #[test]
    fn adjacent_ranges_merge_and_distinct_mappings_do_not() {
        let (merged, count) = merge(&[range(1, 1, 0, 2), range(1, 1, 2, 3)]);
        assert_eq!(count, 1);
        assert_eq!(merged[0].page_end, 3);
        let (_, count) = merge(&[range(1, 1, 0, 2), range(2, 1, 0, 2)]);
        assert_eq!(count, 2);
        let (_, count) = merge(&[range(1, 1, 0, 2), range(1, 2, 0, 2)]);
        assert_eq!(count, 2);
    }

    #[test]
    fn empty_and_default_ranges_are_ignored() {
        let (_, count) = merge(&[]);
        assert_eq!(count, 0);
        let (_, count) = merge(&[DispatchRange::default()]);
        assert_eq!(count, 0);
    }
}

#[cfg(test)]
mod dispatch_attribution_tests {
    use super::*;

    fn source(
        mapping: u64,
        generation: u64,
        start: u64,
        end: u64,
        page_size: u64,
    ) -> RawDispatchSource {
        RawDispatchSource {
            mapping_id: mapping,
            mapping_generation: generation,
            page_start: start,
            page_end: end,
            page_size,
            requested_pages: end.saturating_sub(start) / page_size,
            ..RawDispatchSource::default()
        }
    }

    fn range(start: u64, end: u64, page_size: u64) -> DispatchRange {
        DispatchRange {
            mapping_id: 1,
            mapping_generation: 1,
            page_start: start,
            page_end: end,
            page_size,
        }
    }

    #[test]
    #[ignore = "manual range-merge microbenchmark"]
    fn dispatch_range_merge_microbench() {
        let page = 4096u64;
        let mut input = [DispatchRange::default(); MAX_DISPATCH_SOURCES];
        for (index, slot) in input.iter_mut().enumerate() {
            let start = (index as u64 % 3) * 64 * page + (index as u64) * 8 * page;
            *slot = DispatchRange {
                mapping_id: index as u64 / 4,
                mapping_generation: 1,
                page_start: start,
                page_end: start + 32 * page,
                page_size: page,
            };
        }
        let iterations = std::env::var("FORGE_MICROBENCH_ITERATIONS")
            .ok()
            .and_then(|value| value.parse::<u32>().ok())
            .unwrap_or(100_000);
        let started = std::time::Instant::now();
        let mut merged_count = 0usize;
        for _ in 0..iterations {
            let (merged, count) = merge_dispatch_ranges(input, MAX_DISPATCH_SOURCES);
            merged_count = count;
            std::hint::black_box(merged[0]);
        }
        let elapsed = started.elapsed().as_nanos();
        eprintln!(
            "range_merge iterations={iterations} merged_count={merged_count} ns_per_iter={}",
            elapsed / u128::from(iterations)
        );
    }

    #[test]
    fn shared_page_count_merges_overlaps_without_double_counting() {
        let page = 4096;
        let sources = [
            source(1, 1, 0, 4 * page, page),
            source(1, 1, 0, 4 * page, page),
            source(1, 1, 2 * page, 6 * page, page),
        ];
        assert_eq!(source_shared_pages(&sources[..3], 0), 4);
        assert_eq!(source_shared_pages(&sources[..3], 1), 4);
        assert_eq!(source_shared_pages(&sources[..3], 2), 2);
    }

    #[test]
    fn shared_page_count_is_mapping_and_generation_aware() {
        let page = 4096;
        let sources = [
            source(1, 1, 0, 4 * page, page),
            source(2, 1, 0, 4 * page, page),
            source(1, 2, 0, 4 * page, page),
        ];
        assert_eq!(source_shared_pages(&sources, 0), 0);
        assert_eq!(source_shared_pages(&sources, 1), 0);
        assert_eq!(source_shared_pages(&sources, 2), 0);
    }

    #[test]
    fn attribution_counts_each_shared_page_once_globally() {
        let page = 4096;
        let sources = [
            source(1, 1, 0, 4 * page, page),
            source(1, 1, 0, 2 * page, page),
        ];
        let mut stats = [SourceStats::default(); MAX_DISPATCH_SOURCES];
        stats[0].referenced_pages = 4;
        stats[0].shared_pages = 2;
        stats[0].exclusive_pages = 2;
        stats[1].referenced_pages = 2;
        stats[1].shared_pages = 2;
        stats[1].exclusive_pages = 0;
        let mut global = PageSample {
            requested_pages: 4,
            ..PageSample::default()
        };
        let states = [(0, 1), (page, 1), (2 * page, 0), (3 * page, 0)];
        add_range_attribution(
            &range(0, 4 * page, page),
            &sources,
            &mut stats,
            &states,
            ObservedProvenance::Fresh,
            UnobservedClass::Unsampled,
            &mut global,
        );
        assert_eq!(global.sampled_pages, 4);
        assert_eq!(global.fresh_sampled_pages, 4);
        assert_eq!(global.resident_pages, 2);
        assert_eq!(global.nonresident_pages, 2);
        assert_eq!(global.unknown_pages, 0);
        assert_eq!(global.unsampled_pages, 0);
        assert_eq!(stats[0].sampled_pages, 4);
        assert_eq!(stats[0].resident_pages, 2);
        assert_eq!(stats[0].nonresident_pages, 2);
        assert_eq!(stats[1].sampled_pages, 2);
        assert_eq!(stats[1].resident_pages, 2);
        assert_eq!(stats[1].nonresident_pages, 0);
    }

    #[test]
    fn attribution_keeps_failed_pages_distinct_from_unknown() {
        let page = 4096;
        let sources = [source(1, 1, 0, 4 * page, page)];
        let mut stats = [SourceStats::default(); MAX_DISPATCH_SOURCES];
        stats[0].referenced_pages = 4;
        let mut global = PageSample {
            requested_pages: 4,
            ..PageSample::default()
        };
        let states = [(0, 1), (page, 2), (2 * page, 3)];
        add_range_attribution(
            &range(0, 4 * page, page),
            &sources,
            &mut stats,
            &states,
            ObservedProvenance::Fresh,
            UnobservedClass::Unsampled,
            &mut global,
        );
        assert_eq!(global.sampled_pages, 3);
        assert_eq!(global.resident_pages, 1);
        assert_eq!(global.unknown_pages, 1);
        assert_eq!(global.failed_pages, 1);
        assert_eq!(global.unsampled_pages, 1);
        assert_eq!(stats[0].failed_pages, 1);
        assert_eq!(stats[0].unknown_pages, 1);
    }

    #[test]
    fn attribution_keeps_budget_skip_and_unknown_distinct() {
        let page = 4096;
        let sources = [source(1, 1, 0, 4 * page, page)];
        let mut stats = [SourceStats::default(); MAX_DISPATCH_SOURCES];
        stats[0].referenced_pages = 4;
        let mut global = PageSample {
            requested_pages: 4,
            ..PageSample::default()
        };
        let states = [(0, 1), (page, 2)];
        add_range_attribution(
            &range(0, 4 * page, page),
            &sources,
            &mut stats,
            &states,
            ObservedProvenance::Reused,
            UnobservedClass::Unsampled,
            &mut global,
        );
        assert_eq!(global.sampled_pages, 2);
        assert_eq!(global.reused_pages, 2);
        assert_eq!(global.resident_pages, 1);
        assert_eq!(global.unknown_pages, 1);
        assert_eq!(global.unsampled_pages, 2);
        assert_eq!(global.budget_excluded_pages, 0);

        let mut budget_global = PageSample {
            requested_pages: 4,
            ..PageSample::default()
        };
        let mut budget_stats = [SourceStats::default(); MAX_DISPATCH_SOURCES];
        budget_stats[0].referenced_pages = 4;
        add_range_attribution(
            &range(0, 4 * page, page),
            &sources,
            &mut budget_stats,
            &[],
            ObservedProvenance::None,
            UnobservedClass::BudgetExcluded,
            &mut budget_global,
        );
        assert_eq!(budget_global.budget_excluded_pages, 4);
        assert_eq!(budget_global.unsampled_pages, 0);
        assert_eq!(budget_global.unknown_pages, 0);
        assert_eq!(budget_stats[0].budget_excluded_pages, 4);
    }

    #[test]
    fn skipped_attribution_preserves_shared_sources() {
        let page = 4096;
        let sources = [
            source(1, 1, 0, 4 * page, page),
            source(1, 1, 0, 2 * page, page),
        ];
        let mut stats = [SourceStats::default(); MAX_DISPATCH_SOURCES];
        stats[0].referenced_pages = 4;
        stats[1].referenced_pages = 2;
        let mut global = PageSample {
            requested_pages: 4,
            ..PageSample::default()
        };
        add_skipped_attribution(&range(0, 4 * page, page), &sources, &mut stats, &mut global);
        assert_eq!(global.skipped_pages, 4);
        assert_eq!(stats[0].skipped_pages, 4);
        assert_eq!(stats[1].skipped_pages, 2);
    }
}
