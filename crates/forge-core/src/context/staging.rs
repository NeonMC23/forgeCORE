//! CUDA-resident staged layer extension and lifecycle observation.
//!
//! This module is the CUDA-specific boundary; generic context execution does
//! not depend on CUDA types beyond the opaque native APIs exposed here.

use super::Context;
use crate::error::{Error, Result};
use std::ffi::CStr;

/// Independent CUDA-resident layer storage installed in a context.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StagedLayerInfo {
    pub layer: u32,
    pub tensor_count: u32,
    pub device_bytes: u64,
    pub graph_substitutions: u64,
    pub promoted_from_standby: bool,
}

/// One tensor in a staged layer and its device-visible byte range.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StagedTensorInfo {
    pub name: String,
    pub device_ptr: u64,
    pub bytes: u64,
    pub layer: u32,
}

/// Native graph lifecycle phase. Observational: only successful graph
/// invalidation proves that no cached graph can consume previous staged sources.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraphPhase {
    Idle,
    Building,
    Prepared,
    Executing,
    CompletionPending,
    Quiescing,
    Invalidating,
    Invalidated,
    Rebuilding,
    Failed,
    Destroying,
    Unknown(u32),
}

impl GraphPhase {
    pub fn from_raw(raw: u32) -> Self {
        match raw {
            0 => Self::Idle,
            1 => Self::Building,
            2 => Self::Prepared,
            3 => Self::Executing,
            4 => Self::CompletionPending,
            5 => Self::Quiescing,
            6 => Self::Invalidating,
            7 => Self::Invalidated,
            8 => Self::Rebuilding,
            9 => Self::Failed,
            10 => Self::Destroying,
            other => Self::Unknown(other),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::Building => "building",
            Self::Prepared => "prepared",
            Self::Executing => "executing",
            Self::CompletionPending => "completion_pending",
            Self::Quiescing => "quiescing",
            Self::Invalidating => "invalidating",
            Self::Invalidated => "invalidated",
            Self::Rebuilding => "rebuilding",
            Self::Failed => "failed",
            Self::Destroying => "destroying",
            Self::Unknown(_) => "unknown",
        }
    }
}

/// Coarse-grained native staged-residency lifecycle snapshot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StagingLifecycleState {
    pub graph_phase: GraphPhase,
    pub graph_invalidated: bool,
    pub resident_layers: u32,
    pub pending_layers: u32,
    pub resident_bytes: u64,
    pub pending_bytes: u64,
    pub pool_bytes: u64,
    pub pool_limit_bytes: u64,
    pub pool_buffers: u64,
    pub commit_count: u64,
    pub standby_bytes: u64,
    pub standby_limit_bytes: u64,
    pub standby_layers: u64,
    pub standby_hits: u64,
    pub allocation_count: u64,
    pub release_count: u64,
    pub reuse_count: u64,
    pub staging_failures: u64,
    pub graph_invalidation_count: u64,
    pub graph_rebuild_count: u64,
    pub scheduler_reset_count: u64,
    pub graph_build_ns: u64,
    pub last_graph_build_ns: u64,
    pub invalidation_failures: u64,
    pub quiescence_wait_ns: u64,
    pub last_quiescence_wait_ns: u64,
    pub eviction_supported: bool,
    pub allocation_reuse_supported: bool,
    pub transfer_compute_overlap_supported: bool,
}

fn staging_error(operation: &str, layer: Option<u32>, code: i32) -> Error {
    let kind = match code {
        1 => "not_staged",
        2 => "busy",
        3 => "no_cuda",
        4 => "allocation_failed",
        5 => "invalid_state",
        -1 => "invalid_argument",
        _ => "unknown",
    };
    match layer {
        Some(layer) => Error::staging(format!(
            "{operation} failed for layer {layer}: {kind} (native code {code})"
        )),
        None => Error::staging(format!("{operation} failed: {kind} (native code {code})")),
    }
}

impl Context {
    /// Allocate independent CUDA-resident storage for all `blk.N` weights.
    /// Must be called before the first graph build (native enforces no active
    /// graph); the caller then fills the exposed device pointers.
    pub fn stage_layer_cuda(&self, layer: u32) -> Result<()> {
        self.ensure_usable()?;
        let layer =
            i32::try_from(layer).map_err(|_| Error::invalid("layer index exceeds i32::MAX"))?;
        // SAFETY: self.raw is a live context; native validates layer/graph state.
        let rc = unsafe { forge_sys::llama_context_stage_layer_cuda(self.raw, layer) };
        if rc != 0 {
            return Err(Error::context(format!(
                "native CUDA staging failed for layer {layer}"
            )));
        }
        Ok(())
    }

    /// Exact aligned CUDA byte total for a layer, without allocating.
    pub fn staged_layer_bytes(&self, layer: u32) -> Result<u64> {
        let layer_i32 =
            i32::try_from(layer).map_err(|_| Error::invalid("layer index exceeds i32::MAX"))?;
        let mut bytes = 0u64;
        // SAFETY: live context; native validates layer and writes out.
        let rc = unsafe {
            forge_sys::llama_context_layer_staging_bytes(self.raw, layer_i32, &mut bytes)
        };
        if rc != 0 {
            return Err(Error::context(format!(
                "native staging byte query failed for layer {layer}"
            )));
        }
        Ok(bytes)
    }

    pub fn staged_layer_info(&self, layer: u32) -> Result<StagedLayerInfo> {
        let layer_i32 =
            i32::try_from(layer).map_err(|_| Error::invalid("layer index exceeds i32::MAX"))?;
        let mut raw = forge_sys::llama_staged_layer_info::default();
        // SAFETY: live context and writable out.
        let rc =
            unsafe { forge_sys::llama_context_staged_layer_info(self.raw, layer_i32, &mut raw) };
        if rc != 0 {
            return Err(Error::context(format!("layer {layer} is not staged")));
        }
        Ok(StagedLayerInfo {
            layer: u32::try_from(raw.layer).unwrap_or(layer),
            tensor_count: u32::try_from(raw.tensor_count).unwrap_or(0),
            device_bytes: raw.device_bytes,
            graph_substitutions: raw.graph_substitutions,
            promoted_from_standby: raw.promoted_from_standby != 0,
        })
    }

    pub fn staged_tensor_count(&self, layer: u32) -> Result<u32> {
        let layer =
            i32::try_from(layer).map_err(|_| Error::invalid("layer index exceeds i32::MAX"))?;
        // SAFETY: live context; native validates.
        let count = unsafe { forge_sys::llama_context_staged_tensor_count(self.raw, layer) };
        u32::try_from(count).map_err(|_| Error::context(format!("layer {layer} is not staged")))
    }

    pub fn staged_tensor_info(&self, layer: u32, index: u32) -> Result<StagedTensorInfo> {
        let layer_i32 =
            i32::try_from(layer).map_err(|_| Error::invalid("layer index exceeds i32::MAX"))?;
        let index_i32 =
            i32::try_from(index).map_err(|_| Error::invalid("tensor index exceeds i32::MAX"))?;
        let mut raw = forge_sys::llama_staged_tensor_info::default();
        // SAFETY: live context, valid index, writable out.
        let rc = unsafe {
            forge_sys::llama_context_staged_tensor_info(self.raw, layer_i32, index_i32, &mut raw)
        };
        if rc != 0 {
            return Err(Error::context(format!(
                "staged tensor {index} in layer {layer} is unavailable"
            )));
        }
        Ok(StagedTensorInfo {
            name: unsafe { CStr::from_ptr(raw.name.as_ptr()) }
                .to_string_lossy()
                .into_owned(),
            device_ptr: raw.device_ptr,
            bytes: raw.bytes,
            layer,
        })
    }

    /// Quiesce outstanding work and invalidate all cached graph results and
    /// scheduler mappings. After success no cached graph can consume the
    /// current staged sources, so they may be evicted or added before the next
    /// graph build. Idempotent.
    pub fn invalidate_graph(&self) -> Result<()> {
        self.ensure_usable()?;
        // SAFETY: self.raw is a live context; native performs quiescence and
        // only resets state it owns.
        let rc = unsafe { forge_sys::llama_context_invalidate_graph(self.raw) };
        if rc != 0 {
            return Err(staging_error("invalidate_graph", None, rc));
        }
        Ok(())
    }

    /// Release one staged layer after successful invalidation. The native layer
    /// refuses with `busy` when any graph, scheduler mapping or execution can
    /// still reference the allocation.
    pub fn evict_layer_cuda(&self, layer: u32) -> Result<()> {
        self.ensure_usable()?;
        let layer_i32 =
            i32::try_from(layer).map_err(|_| Error::invalid("layer index exceeds i32::MAX"))?;
        // SAFETY: live context; native validates state and layer.
        let rc = unsafe { forge_sys::llama_context_evict_layer_cuda(self.raw, layer_i32) };
        if rc != 0 {
            return Err(staging_error("evict_layer_cuda", Some(layer), rc));
        }
        Ok(())
    }

    /// Native lifecycle phases, staged bytes and mutation counters.
    pub fn staging_state(&self) -> Result<StagingLifecycleState> {
        let mut raw = forge_sys::llama_staging_state::default();
        // SAFETY: live context, writable out.
        let rc = unsafe { forge_sys::llama_context_staging_state(self.raw, &mut raw) };
        if rc != 0 {
            return Err(Error::context("native staging state query failed"));
        }
        Ok(StagingLifecycleState {
            graph_phase: GraphPhase::from_raw(raw.graph_phase),
            graph_invalidated: raw.graph_invalidated != 0,
            resident_layers: raw.resident_layers,
            pending_layers: raw.pending_layers,
            resident_bytes: raw.resident_bytes,
            pending_bytes: raw.pending_bytes,
            pool_bytes: raw.pool_bytes,
            pool_limit_bytes: raw.pool_limit_bytes,
            pool_buffers: raw.pool_buffers,
            commit_count: raw.commit_count,
            standby_bytes: raw.standby_bytes,
            standby_limit_bytes: raw.standby_limit_bytes,
            standby_layers: raw.standby_layers,
            standby_hits: raw.standby_hits,
            allocation_count: raw.allocation_count,
            release_count: raw.release_count,
            reuse_count: raw.reuse_count,
            staging_failures: raw.staging_failures,
            graph_invalidation_count: raw.graph_invalidation_count,
            graph_rebuild_count: raw.graph_rebuild_count,
            scheduler_reset_count: raw.scheduler_reset_count,
            graph_build_ns: raw.graph_build_ns,
            last_graph_build_ns: raw.last_graph_build_ns,
            invalidation_failures: raw.invalidation_failures,
            quiescence_wait_ns: raw.quiescence_wait_ns,
            last_quiescence_wait_ns: raw.last_quiescence_wait_ns,
            eviction_supported: raw.eviction_supported != 0,
            allocation_reuse_supported: raw.allocation_reuse_supported != 0,
            transfer_compute_overlap_supported: raw.transfer_compute_overlap_supported != 0,
        })
    }

    pub fn staged_layer_count(&self) -> Result<u32> {
        // SAFETY: live context.
        let count = unsafe { forge_sys::llama_context_staged_layer_count(self.raw) };
        u32::try_from(count).map_err(|_| Error::context("native staged layer count failed"))
    }

    pub fn staged_layer_at(&self, index: u32) -> Result<StagedLayerInfo> {
        let index_i32 =
            i32::try_from(index).map_err(|_| Error::invalid("layer index exceeds i32::MAX"))?;
        let mut raw = forge_sys::llama_staged_layer_info::default();
        // SAFETY: live context, valid index per native check, writable out.
        let rc = unsafe { forge_sys::llama_context_staged_layer_at(self.raw, index_i32, &mut raw) };
        if rc != 0 {
            return Err(Error::context(format!(
                "staged layer at index {index} is unavailable"
            )));
        }
        Ok(StagedLayerInfo {
            layer: u32::try_from(raw.layer).unwrap_or(0),
            tensor_count: u32::try_from(raw.tensor_count).unwrap_or(0),
            device_bytes: raw.device_bytes,
            graph_substitutions: raw.graph_substitutions,
            promoted_from_standby: raw.promoted_from_standby != 0,
        })
    }

    /// Allocate a layer into the pending double-buffered slot. Pending tensors
    /// are not substituted into an active graph, so this is allowed while the
    /// active selection executes.
    pub fn stage_layer_pending_cuda(&self, layer: u32) -> Result<()> {
        self.ensure_usable()?;
        let layer =
            i32::try_from(layer).map_err(|_| Error::invalid("layer index exceeds i32::MAX"))?;
        // SAFETY: live context; native validates layer and slot state.
        let rc = unsafe { forge_sys::llama_context_stage_layer_pending_cuda(self.raw, layer) };
        if rc != 0 {
            return Err(staging_error(
                "stage_layer_pending_cuda",
                Some(layer as u32),
                rc,
            ));
        }
        Ok(())
    }

    pub fn pending_layer_info(&self, layer: u32) -> Result<StagedLayerInfo> {
        let layer_i32 =
            i32::try_from(layer).map_err(|_| Error::invalid("layer index exceeds i32::MAX"))?;
        let mut raw = forge_sys::llama_staged_layer_info::default();
        // SAFETY: live context and writable out.
        let rc =
            unsafe { forge_sys::llama_context_pending_layer_info(self.raw, layer_i32, &mut raw) };
        if rc != 0 {
            return Err(Error::context(format!("layer {layer} is not pending")));
        }
        Ok(StagedLayerInfo {
            layer,
            tensor_count: u32::try_from(raw.tensor_count).unwrap_or(0),
            device_bytes: raw.device_bytes,
            graph_substitutions: raw.graph_substitutions,
            promoted_from_standby: raw.promoted_from_standby != 0,
        })
    }

    pub fn pending_tensor_count(&self, layer: u32) -> Result<u32> {
        let layer =
            i32::try_from(layer).map_err(|_| Error::invalid("layer index exceeds i32::MAX"))?;
        // SAFETY: live context; native validates.
        let count = unsafe { forge_sys::llama_context_pending_tensor_count(self.raw, layer) };
        u32::try_from(count).map_err(|_| Error::context(format!("layer {layer} is not pending")))
    }

    pub fn pending_tensor_info(&self, layer: u32, index: u32) -> Result<StagedTensorInfo> {
        let layer_i32 =
            i32::try_from(layer).map_err(|_| Error::invalid("layer index exceeds i32::MAX"))?;
        let index_i32 =
            i32::try_from(index).map_err(|_| Error::invalid("tensor index exceeds i32::MAX"))?;
        let mut raw = forge_sys::llama_staged_tensor_info::default();
        // SAFETY: live context, valid index, writable out.
        let rc = unsafe {
            forge_sys::llama_context_pending_tensor_info(self.raw, layer_i32, index_i32, &mut raw)
        };
        if rc != 0 {
            return Err(Error::context(format!(
                "pending tensor {index} in layer {layer} is unavailable"
            )));
        }
        Ok(StagedTensorInfo {
            name: unsafe { CStr::from_ptr(raw.name.as_ptr()) }
                .to_string_lossy()
                .into_owned(),
            device_ptr: raw.device_ptr,
            bytes: raw.bytes,
            layer,
        })
    }

    /// Activate the pending selection. Requires a successfully invalidated graph.
    pub fn commit_pending_cuda(&self) -> Result<()> {
        self.ensure_usable()?;
        // SAFETY: live context; native enforces invalidation and quiescence.
        let rc = unsafe { forge_sys::llama_context_commit_pending_cuda(self.raw) };
        if rc != 0 {
            return Err(staging_error("commit_pending_cuda", None, rc));
        }
        Ok(())
    }

    /// Atomically remove obsolete active layers, preserve all other active
    /// layers, and append the pending selection. Requires invalidation.
    pub fn commit_pending_delta_cuda(&self, remove_layers: &[u32]) -> Result<()> {
        self.ensure_usable()?;
        let mut raw = Vec::with_capacity(remove_layers.len());
        for layer in remove_layers {
            raw.push(
                i32::try_from(*layer)
                    .map_err(|_| Error::invalid("layer index exceeds i32::MAX"))?,
            );
        }
        // SAFETY: live context; native validates the complete delta before mutation.
        let rc = unsafe {
            forge_sys::llama_context_commit_pending_delta_cuda(self.raw, raw.as_ptr(), raw.len())
        };
        if rc != 0 {
            return Err(staging_error("commit_pending_delta_cuda", None, rc));
        }
        Ok(())
    }

    pub fn set_staging_standby_limit(&self, bytes: u64) -> Result<()> {
        self.ensure_usable()?;
        // SAFETY: live context; native trims standby layers.
        let rc = unsafe { forge_sys::llama_context_set_staging_standby_limit(self.raw, bytes) };
        if rc != 0 {
            return Err(staging_error("set_staging_standby_limit", None, rc));
        }
        Ok(())
    }

    pub fn standby_layer_count(&self) -> Result<u32> {
        // SAFETY: live context.
        let count = unsafe { forge_sys::llama_context_standby_layer_count(self.raw) };
        u32::try_from(count).map_err(|_| Error::context("native standby layer count failed"))
    }

    pub fn standby_layer_at(&self, index: u32) -> Result<StagedLayerInfo> {
        let index_i32 =
            i32::try_from(index).map_err(|_| Error::invalid("layer index exceeds i32::MAX"))?;
        let mut raw = forge_sys::llama_staged_layer_info::default();
        // SAFETY: live context, native validates index, writable out.
        let rc =
            unsafe { forge_sys::llama_context_standby_layer_at(self.raw, index_i32, &mut raw) };
        if rc != 0 {
            return Err(Error::context(format!(
                "standby layer at index {index} is unavailable"
            )));
        }
        Ok(StagedLayerInfo {
            layer: u32::try_from(raw.layer).unwrap_or(0),
            tensor_count: u32::try_from(raw.tensor_count).unwrap_or(0),
            device_bytes: raw.device_bytes,
            graph_substitutions: raw.graph_substitutions,
            promoted_from_standby: raw.promoted_from_standby != 0,
        })
    }

    pub fn discard_pending_cuda(&self) -> Result<()> {
        self.ensure_usable()?;
        // SAFETY: live context; pending buffers are not graph-referenced.
        let rc = unsafe { forge_sys::llama_context_discard_pending_cuda(self.raw) };
        if rc != 0 {
            return Err(staging_error("discard_pending_cuda", None, rc));
        }
        Ok(())
    }

    pub fn set_staging_pool_limit(&self, bytes: u64) -> Result<()> {
        self.ensure_usable()?;
        // SAFETY: live context; native trims retained buffers.
        let rc = unsafe { forge_sys::llama_context_set_staging_pool_limit(self.raw, bytes) };
        if rc != 0 {
            return Err(staging_error("set_staging_pool_limit", None, rc));
        }
        Ok(())
    }
}
