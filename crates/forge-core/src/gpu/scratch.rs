//! Bounded reusable GPU scratch buffers for provider transactions.
//!
//! Scratch buffers are owned by a pool tied to one GPU runtime. Active
//! buffers are handed out through exclusive RAII leases; a lease can be
//! moved, but never cloned or shared. Returning a buffer to the cache is a
//! best-effort optimization only after the owning transaction has proven that
//! no transfer or restoration can still reference it; on a fail-closed path
//! callers retain the lease (for example via `mem::forget` of the transaction
//! owner), so the buffer is never recycled.
//!
//! The pool never exposes buffer contents to callers. Paged-KV pre-image
//! staging fully overwrites the requested prefix and proves the staging
//! transfers before a scratch buffer becomes eligible for restoration, so
//! stale bytes from an earlier transaction cannot be read as a pre-image.

#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use super::safety;
use super::{
    GpuBuffer, GpuDeviceId, GpuError, GpuMemoryAccess, GpuMemoryPlacement, GpuRuntime,
    RuntimeInner, DEFAULT_GPU_BUFFER_ALIGNMENT,
};

/// Default bound on idle scratch bytes retained for reuse by one session.
pub(crate) const DEFAULT_SCRATCH_CACHE_BYTES: u64 = 64 * 1024 * 1024;

/// Default bound on idle scratch buffers retained for reuse by one session.
pub(crate) const DEFAULT_SCRATCH_CACHE_BUFFERS: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct GpuScratchSnapshot {
    pub max_cached_bytes: u64,
    pub max_cached_buffers: usize,
    pub cached_bytes: u64,
    pub cached_buffers: usize,
    pub active_leases: usize,
    pub active_capacity_bytes: u64,
    pub peak_reserved_bytes: u64,
    pub reuse_count: u64,
    pub allocation_requests: u64,
    pub allocation_failures: u64,
    pub allocation_retries: u64,
    pub allocation_retry_failures: u64,
    pub pressure_reclaim_events: u64,
    pub pressure_reclaimed_buffers: u64,
    pub pressure_reclaimed_bytes: u64,
    pub release_count: u64,
    pub discard_count: u64,
}

#[derive(Clone)]
pub(crate) struct GpuScratchPool {
    inner: Arc<GpuScratchPoolInner>,
}

struct GpuScratchPoolInner {
    runtime: Arc<RuntimeInner>,
    state: Mutex<GpuScratchPoolState>,
    #[cfg(test)]
    injected_allocation_failures: AtomicUsize,
}

struct GpuScratchPoolState {
    max_cached_bytes: u64,
    max_cached_buffers: usize,
    cached: Vec<CachedScratch>,
    cached_bytes: u64,
    active_leases: usize,
    active_capacity_bytes: u64,
    peak_reserved_bytes: u64,
    reuse_count: u64,
    allocation_requests: u64,
    allocation_failures: u64,
    allocation_retries: u64,
    allocation_retry_failures: u64,
    pressure_reclaim_events: u64,
    pressure_reclaimed_buffers: u64,
    pressure_reclaimed_bytes: u64,
    release_count: u64,
    discard_count: u64,
}

struct CachedScratch {
    device: GpuDeviceId,
    placement: GpuMemoryPlacement,
    capacity_bytes: u64,
    buffer: GpuBuffer,
}

impl GpuScratchPoolState {
    fn update_peak_reserved(&mut self) {
        let reserved = self.cached_bytes.saturating_add(self.active_capacity_bytes);
        self.peak_reserved_bytes = self.peak_reserved_bytes.max(reserved);
    }
}

/// Exclusive lease of one pooled scratch buffer.
///
/// The lease owns the only live `GpuBuffer` handle for the buffer while it is
/// checked out. Dropping it returns the buffer to the pool only when the
/// runtime is still open and the process is not fail-closed/quarantined; if
/// the cache is full or the buffer is not cacheable it is released instead.
pub(crate) struct GpuScratchLease {
    inner: Arc<GpuScratchPoolInner>,
    buffer: Option<GpuBuffer>,
    device: GpuDeviceId,
    placement: GpuMemoryPlacement,
    capacity_bytes: u64,
}

impl GpuScratchLease {
    pub(crate) fn buffer(&self) -> &GpuBuffer {
        self.buffer
            .as_ref()
            .expect("scratch lease buffer is live until drop")
    }

    pub(crate) fn capacity_bytes(&self) -> u64 {
        self.capacity_bytes
    }
}

impl Drop for GpuScratchLease {
    fn drop(&mut self) {
        let Some(buffer) = self.buffer.take() else {
            return;
        };
        self.inner
            .release(buffer, self.device, self.placement, self.capacity_bytes);
    }
}

impl GpuScratchPool {
    pub(crate) fn new(
        runtime: &GpuRuntime,
        max_cached_bytes: u64,
        max_cached_buffers: usize,
    ) -> Self {
        Self {
            inner: Arc::new(GpuScratchPoolInner {
                runtime: runtime.owner_inner(),
                state: Mutex::new(GpuScratchPoolState {
                    max_cached_bytes,
                    max_cached_buffers,
                    cached: Vec::new(),
                    cached_bytes: 0,
                    active_leases: 0,
                    active_capacity_bytes: 0,
                    peak_reserved_bytes: 0,
                    reuse_count: 0,
                    allocation_requests: 0,
                    allocation_failures: 0,
                    allocation_retries: 0,
                    allocation_retry_failures: 0,
                    pressure_reclaim_events: 0,
                    pressure_reclaimed_buffers: 0,
                    pressure_reclaimed_bytes: 0,
                    release_count: 0,
                    discard_count: 0,
                }),
                #[cfg(test)]
                injected_allocation_failures: AtomicUsize::new(0),
            }),
        }
    }

    #[cfg(test)]
    pub(crate) fn fail_next_allocations(&self, count: usize) {
        self.inner
            .injected_allocation_failures
            .store(count, Ordering::SeqCst);
    }

    /// Acquire an exclusive scratch buffer covering `bytes` bytes.
    ///
    /// A compatible idle buffer on the same device, placement and runtime is
    /// reused with best-fit capacity; otherwise a fresh owned buffer is
    /// allocated with the runtime's default alignment and read/write access.
    /// If that allocation returns typed `OutOfMemory` while idle cached buffers
    /// for the same device and placement exist, those idle buffers are dropped
    /// outside the pool lock and one bounded allocation retry is attempted.
    /// Active, forgotten, quarantined and transaction-retained buffers are never
    /// in the idle cache and are never reclaimed. No caller-visible destination
    /// memory is modified by acquisition.
    pub(crate) fn acquire(
        &self,
        runtime: &GpuRuntime,
        device: GpuDeviceId,
        placement: GpuMemoryPlacement,
        bytes: u64,
    ) -> Result<GpuScratchLease, GpuError> {
        if bytes == 0 {
            return Err(GpuError::InvalidArgument(
                "GPU scratch byte length must be nonzero".to_string(),
            ));
        }
        if !Arc::ptr_eq(&self.inner.runtime, &runtime.owner_inner()) {
            return Err(GpuError::InvalidArgument(
                "GPU scratch pool belongs to a different runtime".to_string(),
            ));
        }
        if runtime.is_shutdown() {
            return Err(GpuError::Shutdown);
        }
        if safety::process_restart_required() {
            return Err(GpuError::DeviceUnavailable(
                "process GPU safety state is quarantined; scratch acquisition refused".to_string(),
            ));
        }

        let reused = {
            let mut state = lock_state(&self.inner);
            let candidate = state
                .cached
                .iter()
                .enumerate()
                .filter(|(_, entry)| {
                    entry.device == device
                        && entry.placement == placement
                        && entry.capacity_bytes >= bytes
                })
                .min_by_key(|(_, entry)| entry.capacity_bytes)
                .map(|(index, _)| index);
            candidate.map(|index| {
                let entry = state.cached.remove(index);
                state.cached_bytes = state.cached_bytes.saturating_sub(entry.capacity_bytes);
                state.active_leases = state.active_leases.saturating_add(1);
                state.active_capacity_bytes = state
                    .active_capacity_bytes
                    .saturating_add(entry.capacity_bytes);
                state.reuse_count = state.reuse_count.saturating_add(1);
                state.update_peak_reserved();
                (entry.buffer, entry.capacity_bytes)
            })
        };
        if let Some((buffer, capacity_bytes)) = reused {
            return Ok(GpuScratchLease {
                inner: Arc::clone(&self.inner),
                buffer: Some(buffer),
                device,
                placement,
                capacity_bytes,
            });
        }

        let mut retried_after_reclaim = false;
        loop {
            match self.allocate_scratch_buffer(runtime, device, placement, bytes) {
                Ok(buffer) => {
                    {
                        let mut state = lock_state(&self.inner);
                        state.allocation_requests = state.allocation_requests.saturating_add(1);
                        state.active_leases = state.active_leases.saturating_add(1);
                        state.active_capacity_bytes =
                            state.active_capacity_bytes.saturating_add(bytes);
                        state.update_peak_reserved();
                    }
                    return Ok(GpuScratchLease {
                        inner: Arc::clone(&self.inner),
                        buffer: Some(buffer),
                        device,
                        placement,
                        capacity_bytes: bytes,
                    });
                }
                Err(error) => {
                    let failed_retry = retried_after_reclaim;
                    {
                        let mut state = lock_state(&self.inner);
                        state.allocation_requests = state.allocation_requests.saturating_add(1);
                        state.allocation_failures = state.allocation_failures.saturating_add(1);
                        if failed_retry {
                            state.allocation_retry_failures =
                                state.allocation_retry_failures.saturating_add(1);
                        }
                    }
                    if failed_retry
                        || !matches!(error, GpuError::OutOfMemory(_))
                        || runtime.is_shutdown()
                        || safety::process_restart_required()
                    {
                        return Err(error);
                    }
                    let reclaimed = self.reclaim_idle_for_pressure(device, placement);
                    if reclaimed.is_empty() {
                        return Err(error);
                    }
                    drop(reclaimed);
                    retried_after_reclaim = true;
                }
            }
        }
    }

    fn allocate_scratch_buffer(
        &self,
        runtime: &GpuRuntime,
        device: GpuDeviceId,
        placement: GpuMemoryPlacement,
        bytes: u64,
    ) -> Result<GpuBuffer, GpuError> {
        #[cfg(test)]
        {
            if self
                .inner
                .injected_allocation_failures
                .load(Ordering::SeqCst)
                > 0
            {
                self.inner
                    .injected_allocation_failures
                    .fetch_sub(1, Ordering::SeqCst);
                return Err(GpuError::OutOfMemory(
                    "injected scratch allocation failure".to_string(),
                ));
            }
        }
        runtime.allocate(
            device,
            placement,
            bytes,
            DEFAULT_GPU_BUFFER_ALIGNMENT,
            GpuMemoryAccess::ReadWrite,
        )
    }

    fn reclaim_idle_for_pressure(
        &self,
        device: GpuDeviceId,
        placement: GpuMemoryPlacement,
    ) -> Vec<GpuBuffer> {
        let mut state = lock_state(&self.inner);
        let cached = std::mem::take(&mut state.cached);
        let mut kept = Vec::with_capacity(cached.len());
        let mut reclaimed = Vec::new();
        let mut reclaimed_bytes = 0u64;
        for entry in cached {
            if entry.device == device && entry.placement == placement {
                reclaimed_bytes = reclaimed_bytes.saturating_add(entry.capacity_bytes);
                reclaimed.push(entry.buffer);
            } else {
                kept.push(entry);
            }
        }
        state.cached = kept;
        if reclaimed.is_empty() {
            return Vec::new();
        }
        state.cached_bytes = state.cached_bytes.saturating_sub(reclaimed_bytes);
        state.pressure_reclaim_events = state.pressure_reclaim_events.saturating_add(1);
        state.pressure_reclaimed_buffers = state
            .pressure_reclaimed_buffers
            .saturating_add(reclaimed.len() as u64);
        state.pressure_reclaimed_bytes = state
            .pressure_reclaimed_bytes
            .saturating_add(reclaimed_bytes);
        state.allocation_retries = state.allocation_retries.saturating_add(1);
        reclaimed
    }

    pub(crate) fn acquire_device(
        &self,
        runtime: &GpuRuntime,
        device: GpuDeviceId,
        bytes: u64,
    ) -> Result<GpuScratchLease, GpuError> {
        self.acquire(runtime, device, GpuMemoryPlacement::DeviceLocal, bytes)
    }

    /// Change the idle-cache bounds and immediately discard cache entries
    /// that no longer fit. Active leases are unaffected and remain tracked.
    pub(crate) fn set_cache_limit(&self, max_cached_bytes: u64, max_cached_buffers: usize) {
        let mut discarded = Vec::new();
        {
            let mut state = lock_state(&self.inner);
            state.max_cached_bytes = max_cached_bytes;
            state.max_cached_buffers = max_cached_buffers;
            let old = std::mem::take(&mut state.cached);
            let mut kept = Vec::new();
            let mut kept_bytes = 0u64;
            for entry in old {
                let fits = kept.len() < max_cached_buffers
                    && kept_bytes
                        .checked_add(entry.capacity_bytes)
                        .is_some_and(|total| total <= max_cached_bytes);
                if fits {
                    kept_bytes = kept_bytes.saturating_add(entry.capacity_bytes);
                    kept.push(entry);
                } else {
                    state.discard_count = state.discard_count.saturating_add(1);
                    discarded.push(entry.buffer);
                }
            }
            state.cached = kept;
            state.cached_bytes = kept_bytes;
        }
        drop(discarded);
    }

    pub(crate) fn snapshot(&self) -> GpuScratchSnapshot {
        let state = lock_state(&self.inner);
        GpuScratchSnapshot {
            max_cached_bytes: state.max_cached_bytes,
            max_cached_buffers: state.max_cached_buffers,
            cached_bytes: state.cached_bytes,
            cached_buffers: state.cached.len(),
            active_leases: state.active_leases,
            active_capacity_bytes: state.active_capacity_bytes,
            peak_reserved_bytes: state.peak_reserved_bytes,
            reuse_count: state.reuse_count,
            allocation_requests: state.allocation_requests,
            allocation_failures: state.allocation_failures,
            allocation_retries: state.allocation_retries,
            allocation_retry_failures: state.allocation_retry_failures,
            pressure_reclaim_events: state.pressure_reclaim_events,
            pressure_reclaimed_buffers: state.pressure_reclaimed_buffers,
            pressure_reclaimed_bytes: state.pressure_reclaimed_bytes,
            release_count: state.release_count,
            discard_count: state.discard_count,
        }
    }
}

impl GpuScratchPoolInner {
    fn release(
        &self,
        buffer: GpuBuffer,
        device: GpuDeviceId,
        placement: GpuMemoryPlacement,
        capacity_bytes: u64,
    ) {
        let mut state = lock_state(self);
        state.active_leases = state.active_leases.saturating_sub(1);
        state.active_capacity_bytes = state.active_capacity_bytes.saturating_sub(capacity_bytes);
        state.release_count = state.release_count.saturating_add(1);
        let runtime_open = !self.runtime.is_shutdown();
        let cacheable = runtime_open
            && !safety::process_restart_required()
            && capacity_bytes <= state.max_cached_bytes
            && state.cached.len() < state.max_cached_buffers
            && state
                .cached_bytes
                .checked_add(capacity_bytes)
                .is_some_and(|total| total <= state.max_cached_bytes);
        if cacheable {
            state.cached.push(CachedScratch {
                device,
                placement,
                capacity_bytes,
                buffer,
            });
            state.cached_bytes = state.cached_bytes.saturating_add(capacity_bytes);
            state.update_peak_reserved();
        } else {
            state.discard_count = state.discard_count.saturating_add(1);
            drop(state);
            drop(buffer);
        }
    }
}

fn lock_state(pool: &GpuScratchPoolInner) -> std::sync::MutexGuard<'_, GpuScratchPoolState> {
    pool.state
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::GpuBackend;

    fn cpu_runtime_and_device() -> (GpuRuntime, GpuDeviceId) {
        let runtime = GpuRuntime::new().expect("runtime");
        let device = runtime
            .devices()
            .expect("devices")
            .into_iter()
            .find(|device| device.backend == GpuBackend::Cpu)
            .expect("cpu device")
            .id;
        (runtime, device)
    }

    fn acquire_host_scratch(
        pool: &GpuScratchPool,
        runtime: &GpuRuntime,
        device: GpuDeviceId,
        bytes: u64,
    ) -> GpuScratchLease {
        pool.acquire(runtime, device, GpuMemoryPlacement::HostPageable, bytes)
            .expect("host scratch")
    }

    #[test]
    fn scratch_pool_reuses_compatible_buffer_after_release() {
        let (runtime, device) = cpu_runtime_and_device();
        let pool = GpuScratchPool::new(&runtime, 1024, 4);
        let lease = acquire_host_scratch(&pool, &runtime, device, 64);
        assert_eq!(lease.capacity_bytes(), 64);
        let id = lease.buffer().id();
        let active = pool.snapshot();
        assert_eq!(active.active_leases, 1);
        assert_eq!(active.active_capacity_bytes, 64);
        assert_eq!(active.allocation_requests, 1);
        assert_eq!(active.cached_buffers, 0);
        drop(lease);

        let idle = pool.snapshot();
        assert_eq!(idle.active_leases, 0);
        assert_eq!(idle.active_capacity_bytes, 0);
        assert_eq!(idle.cached_buffers, 1);
        assert_eq!(idle.cached_bytes, 64);
        assert_eq!(idle.release_count, 1);

        let reused = acquire_host_scratch(&pool, &runtime, device, 32);
        assert_eq!(reused.capacity_bytes(), 64);
        assert_eq!(reused.buffer().id(), id);
        let after_reuse = pool.snapshot();
        assert_eq!(after_reuse.allocation_requests, 1);
        assert_eq!(after_reuse.reuse_count, 1);
        assert_eq!(after_reuse.cached_buffers, 0);
        assert_eq!(after_reuse.active_capacity_bytes, 64);
        drop(reused);
    }

    #[test]
    fn scratch_pool_enforces_exclusive_active_ownership_and_cache_bounds() {
        let (runtime, device) = cpu_runtime_and_device();
        let pool = GpuScratchPool::new(&runtime, 64, 1);
        let first = acquire_host_scratch(&pool, &runtime, device, 64);
        let second = acquire_host_scratch(&pool, &runtime, device, 64);
        assert_ne!(first.buffer().id(), second.buffer().id());
        let both = pool.snapshot();
        assert_eq!(both.active_leases, 2);
        assert_eq!(both.active_capacity_bytes, 128);
        assert_eq!(both.allocation_requests, 2);
        assert_eq!(both.peak_reserved_bytes, 128);

        drop(first);
        drop(second);
        let bounded = pool.snapshot();
        assert_eq!(bounded.active_leases, 0);
        assert_eq!(bounded.cached_buffers, 1);
        assert_eq!(bounded.cached_bytes, 64);
        assert!(bounded.cached_bytes <= bounded.max_cached_bytes);
        assert!(bounded.cached_buffers <= bounded.max_cached_buffers);
        assert_eq!(bounded.discard_count, 1);

        let reused = acquire_host_scratch(&pool, &runtime, device, 64);
        let fresh = acquire_host_scratch(&pool, &runtime, device, 64);
        assert_ne!(reused.buffer().id(), fresh.buffer().id());
        let after = pool.snapshot();
        assert_eq!(after.reuse_count, 1);
        assert_eq!(after.allocation_requests, 3);
    }

    #[test]
    fn scratch_pool_zero_cache_limit_discards_released_buffer() {
        let (runtime, device) = cpu_runtime_and_device();
        let pool = GpuScratchPool::new(&runtime, 0, 0);
        let lease = acquire_host_scratch(&pool, &runtime, device, 32);
        let id = lease.buffer().id();
        drop(lease);
        let idle = pool.snapshot();
        assert_eq!(idle.cached_buffers, 0);
        assert_eq!(idle.cached_bytes, 0);
        assert_eq!(idle.discard_count, 1);

        let next = acquire_host_scratch(&pool, &runtime, device, 32);
        assert_ne!(next.buffer().id(), id);
    }

    #[test]
    fn scratch_pool_reclaims_idle_same_device_placement_on_oom_and_retries_once() {
        let (runtime, device) = cpu_runtime_and_device();
        let pool = GpuScratchPool::new(&runtime, 1024, 4);
        let active = acquire_host_scratch(&pool, &runtime, device, 16);
        let idle = acquire_host_scratch(&pool, &runtime, device, 64);
        let idle_id = idle.buffer().id();
        drop(idle);
        pool.fail_next_allocations(1);
        let fresh = acquire_host_scratch(&pool, &runtime, device, 128);
        assert_eq!(fresh.capacity_bytes(), 128);
        assert_ne!(fresh.buffer().id(), idle_id);
        assert_eq!(active.buffer().info().expect("active info").byte_length, 16);
        let snapshot = pool.snapshot();
        assert_eq!(snapshot.active_leases, 2);
        assert_eq!(snapshot.active_capacity_bytes, 16 + 128);
        assert_eq!(snapshot.cached_buffers, 0);
        assert_eq!(snapshot.cached_bytes, 0);
        assert_eq!(snapshot.allocation_requests, 4);
        assert_eq!(snapshot.allocation_failures, 1);
        assert_eq!(snapshot.allocation_retries, 1);
        assert_eq!(snapshot.allocation_retry_failures, 0);
        assert_eq!(snapshot.pressure_reclaim_events, 1);
        assert_eq!(snapshot.pressure_reclaimed_buffers, 1);
        assert_eq!(snapshot.pressure_reclaimed_bytes, 64);
        assert_eq!(snapshot.release_count, 1);
        assert_eq!(snapshot.discard_count, 0);
        drop(active);
        drop(fresh);
    }

    #[test]
    fn scratch_pool_oom_without_idle_cache_fails_without_retry() {
        let (runtime, device) = cpu_runtime_and_device();
        let pool = GpuScratchPool::new(&runtime, 1024, 4);
        pool.fail_next_allocations(1);
        let error = match pool.acquire(&runtime, device, GpuMemoryPlacement::HostPageable, 64) {
            Ok(_) => panic!("injected OOM must fail without cache"),
            Err(error) => error,
        };
        assert!(matches!(error, GpuError::OutOfMemory(_)), "{error:?}");
        let snapshot = pool.snapshot();
        assert_eq!(snapshot.active_leases, 0);
        assert_eq!(snapshot.cached_buffers, 0);
        assert_eq!(snapshot.allocation_requests, 1);
        assert_eq!(snapshot.allocation_failures, 1);
        assert_eq!(snapshot.allocation_retries, 0);
        assert_eq!(snapshot.allocation_retry_failures, 0);
        assert_eq!(snapshot.pressure_reclaim_events, 0);
        assert_eq!(snapshot.pressure_reclaimed_buffers, 0);
        assert_eq!(snapshot.pressure_reclaimed_bytes, 0);
    }

    #[test]
    fn scratch_pool_bounded_retry_stops_after_second_oom() {
        let (runtime, device) = cpu_runtime_and_device();
        let pool = GpuScratchPool::new(&runtime, 1024, 4);
        let idle = acquire_host_scratch(&pool, &runtime, device, 64);
        drop(idle);
        pool.fail_next_allocations(2);
        let error = match pool.acquire(&runtime, device, GpuMemoryPlacement::HostPageable, 128) {
            Ok(_) => panic!("second OOM must terminate the bounded retry"),
            Err(error) => error,
        };
        assert!(matches!(error, GpuError::OutOfMemory(_)), "{error:?}");
        let snapshot = pool.snapshot();
        assert_eq!(snapshot.active_leases, 0);
        assert_eq!(snapshot.cached_buffers, 0);
        assert_eq!(snapshot.cached_bytes, 0);
        assert_eq!(snapshot.allocation_requests, 3);
        assert_eq!(snapshot.allocation_failures, 2);
        assert_eq!(snapshot.allocation_retries, 1);
        assert_eq!(snapshot.allocation_retry_failures, 1);
        assert_eq!(snapshot.pressure_reclaim_events, 1);
        assert_eq!(snapshot.pressure_reclaimed_buffers, 1);
        assert_eq!(snapshot.pressure_reclaimed_bytes, 64);
        assert_eq!(snapshot.release_count, 1);
        assert_eq!(snapshot.discard_count, 0);
    }

    #[test]
    fn scratch_pool_pressure_reclaim_preserves_device_and_placement_compatibility() {
        let (runtime, device) = cpu_runtime_and_device();
        let pool = GpuScratchPool::new(&runtime, 1024, 4);
        let idle = acquire_host_scratch(&pool, &runtime, device, 32);
        drop(idle);
        pool.fail_next_allocations(1);
        let placement_error =
            match pool.acquire(&runtime, device, GpuMemoryPlacement::DeviceLocal, 64) {
                Ok(_) => panic!("injected placement OOM must fail"),
                Err(error) => error,
            };
        assert!(
            matches!(placement_error, GpuError::OutOfMemory(_)),
            "{placement_error:?}"
        );
        let other_device = GpuDeviceId::new(device.index() + 1);
        pool.fail_next_allocations(1);
        let device_error =
            match pool.acquire(&runtime, other_device, GpuMemoryPlacement::HostPageable, 64) {
                Ok(_) => panic!("injected device OOM must fail"),
                Err(error) => error,
            };
        assert!(
            matches!(device_error, GpuError::OutOfMemory(_)),
            "{device_error:?}"
        );
        let snapshot = pool.snapshot();
        assert_eq!(snapshot.cached_buffers, 1);
        assert_eq!(snapshot.cached_bytes, 32);
        assert_eq!(snapshot.allocation_requests, 3);
        assert_eq!(snapshot.allocation_failures, 2);
        assert_eq!(snapshot.allocation_retries, 0);
        assert_eq!(snapshot.allocation_retry_failures, 0);
        assert_eq!(snapshot.pressure_reclaim_events, 0);
        assert_eq!(snapshot.pressure_reclaimed_buffers, 0);
        assert_eq!(snapshot.pressure_reclaimed_bytes, 0);
        assert_eq!(snapshot.release_count, 1);
    }

    #[test]
    fn scratch_pool_non_oom_failure_does_not_reclaim_or_retry() {
        let (runtime, device) = cpu_runtime_and_device();
        let pool = GpuScratchPool::new(&runtime, 1024, 4);
        let idle = acquire_host_scratch(&pool, &runtime, device, 32);
        drop(idle);
        let error = match pool.acquire(&runtime, device, GpuMemoryPlacement::DeviceLocal, 64) {
            Ok(_) => panic!("CPU device must reject device-local scratch allocation"),
            Err(error) => error,
        };
        assert!(matches!(error, GpuError::Unsupported(_)), "{error:?}");
        let snapshot = pool.snapshot();
        assert_eq!(snapshot.cached_buffers, 1);
        assert_eq!(snapshot.cached_bytes, 32);
        assert_eq!(snapshot.allocation_requests, 2);
        assert_eq!(snapshot.allocation_failures, 1);
        assert_eq!(snapshot.allocation_retries, 0);
        assert_eq!(snapshot.allocation_retry_failures, 0);
        assert_eq!(snapshot.pressure_reclaim_events, 0);
        assert_eq!(snapshot.pressure_reclaimed_buffers, 0);
        assert_eq!(snapshot.pressure_reclaimed_bytes, 0);
        assert_eq!(snapshot.release_count, 1);
    }

    #[test]
    fn scratch_pool_records_allocation_failure_without_lease() {
        let (runtime, device) = cpu_runtime_and_device();
        let pool = GpuScratchPool::new(&runtime, 1024, 4);
        let error = match pool.acquire_device(&runtime, device, 64) {
            Ok(_) => panic!("CPU device must reject device-local scratch allocation"),
            Err(error) => error,
        };
        assert!(matches!(error, GpuError::Unsupported(_)), "{error:?}");
        let snapshot = pool.snapshot();
        assert_eq!(snapshot.active_leases, 0);
        assert_eq!(snapshot.active_capacity_bytes, 0);
        assert_eq!(snapshot.cached_buffers, 0);
        assert_eq!(snapshot.allocation_requests, 1);
        assert_eq!(snapshot.allocation_failures, 1);
    }

    #[test]
    fn forgotten_scratch_lease_is_not_recycled_or_released() {
        if std::env::var_os("FORGE_D09_SCRATCH_FORGET_CHILD").is_none() {
            let exe = std::env::current_exe().expect("test exe");
            let status = std::process::Command::new(exe)
                .args([
                    "--exact",
                    "gpu::scratch::tests::forgotten_scratch_lease_is_not_recycled_or_released",
                    "--nocapture",
                ])
                .env("FORGE_D09_SCRATCH_FORGET_CHILD", "1")
                .status()
                .expect("spawn child");
            assert!(
                status.success(),
                "child scratch forget test failed: {status}"
            );
            return;
        }
        let (runtime, device) = cpu_runtime_and_device();
        let pool = GpuScratchPool::new(&runtime, 1024, 4);
        let forgotten = acquire_host_scratch(&pool, &runtime, device, 64);
        let forgotten_id = forgotten.buffer().id();
        assert_eq!(pool.snapshot().active_leases, 1);
        std::mem::forget(forgotten);
        let idle = acquire_host_scratch(&pool, &runtime, device, 32);
        let idle_id = idle.buffer().id();
        drop(idle);
        pool.fail_next_allocations(1);
        let fresh = acquire_host_scratch(&pool, &runtime, device, 128);
        assert_ne!(fresh.buffer().id(), forgotten_id);
        assert_ne!(fresh.buffer().id(), idle_id);
        let retained = pool.snapshot();
        assert_eq!(retained.active_leases, 2);
        assert_eq!(retained.active_capacity_bytes, 64 + 128);
        assert_eq!(retained.cached_buffers, 0);
        assert_eq!(retained.cached_bytes, 0);
        assert_eq!(retained.release_count, 1);
        assert_eq!(retained.allocation_requests, 4);
        assert_eq!(retained.allocation_failures, 1);
        assert_eq!(retained.allocation_retries, 1);
        assert_eq!(retained.allocation_retry_failures, 0);
        assert_eq!(retained.pressure_reclaim_events, 1);
        assert_eq!(retained.pressure_reclaimed_buffers, 1);
        assert_eq!(retained.pressure_reclaimed_bytes, 32);
    }

    #[test]
    fn scratch_pool_validates_size_runtime_and_limit_trim() {
        let (runtime, device) = cpu_runtime_and_device();
        let pool = GpuScratchPool::new(&runtime, 256, 4);
        assert!(matches!(
            pool.acquire(&runtime, device, GpuMemoryPlacement::HostPageable, 0),
            Err(GpuError::InvalidArgument(_))
        ));

        let other_runtime = GpuRuntime::new().expect("second runtime");
        assert!(matches!(
            pool.acquire(&other_runtime, device, GpuMemoryPlacement::HostPageable, 32),
            Err(GpuError::InvalidArgument(_))
        ));
        other_runtime.shutdown().expect("shutdown other runtime");

        let a = acquire_host_scratch(&pool, &runtime, device, 128);
        let b = acquire_host_scratch(&pool, &runtime, device, 128);
        drop(a);
        drop(b);
        assert_eq!(pool.snapshot().cached_buffers, 2);
        pool.set_cache_limit(128, 1);
        let trimmed = pool.snapshot();
        assert_eq!(trimmed.max_cached_bytes, 128);
        assert_eq!(trimmed.max_cached_buffers, 1);
        assert_eq!(trimmed.cached_buffers, 1);
        assert_eq!(trimmed.cached_bytes, 128);
    }
}
