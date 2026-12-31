//! Shared native streaming resource substrate (R12.2).
//!
//! This module is the common lifecycle used by the CUDA dense streaming path
//! and intended for the future dynamic-expert (R12.3) and paged-KV (R12.4)
//! paths. It intentionally does not own policy: RAMforge chooses budgets,
//! placement, prefetch and eviction; forgeCORE enforces identity, generation,
//! lease, in-flight, binding and deferred-release safety.
//!
//! One resource has an immutable identity/generation and domain metadata,
//! owns an opaque payload, and moves through registration, binding, read/write
//! or operation leases, optional unbind, and release. Release is a request:
//! removing the registry entry prevents new users, while outstanding leases,
//! native operation tokens, or tensor/graph retentions keep the payload alive
//! until the last reference drops. This is the deferred-destruction rule.

use crate::gpu::safety::{
    self, GpuFailure, GpuFailureCause, GpuFailureCounters, GpuFailureSource,
    GpuRecoveryRequirement, GpuResourceSafetyObservation, GpuScopeHealth,
    GpuStreamingSafetyObservation,
};
use crate::gpu::{GpuDeviceId, GpuError};
use crate::streaming::{StreamingBindOutcome, StreamingError, StreamingResourceKind};
use std::any::Any;
use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::fmt;
use std::rc::Rc;
use std::time::{Duration, Instant};

/// Version of the shared native streaming resource lifecycle contract.
pub const NATIVE_STREAMING_RESOURCE_CONTRACT_VERSION: u32 = 1;

/// Version of the per-resource deferred-release completion contract.
pub const NATIVE_STREAMING_RELEASE_COMPLETION_CONTRACT_VERSION: u32 = 1;

/// Effective memory placement of a native streaming resource.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NativeStreamingPlacement {
    /// Stored inside the loaded model/backend allocation.
    ModelStorage,
    /// Externally owned pageable host memory.
    ExternalHost,
    /// Externally owned or runtime-pinned host memory.
    ExternalHostPinned,
    /// CUDA device-local memory addressed by a device pointer.
    ExternalDevice,
}

/// Provenance/ownership classification of a resource's backing memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NativeStreamingOwnership {
    /// Allocated and owned by the R12.0 runtime.
    RuntimeOwned,
    /// Externally registered memory (for example an R12.0 device view or host
    /// registration) that the owner keeps alive.
    Registered,
    /// Borrowed foreign memory whose lifetime is guaranteed by an external
    /// owner; no ownership transfer is implied.
    Borrowed,
    /// Owned by a ggml backend allocation; never freed by this registry.
    BackendOwned,
}

/// Shared descriptor supplied to the native streaming resource registry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeStreamingResourceDescriptor {
    pub kind: StreamingResourceKind,
    pub resource_id: u64,
    pub resource_generation: u64,
    /// Dense/expert tensor name (or provider label for a paged-KV block).
    pub tensor_name: Option<String>,
    pub expert: Option<u32>,
    pub layer: Option<u32>,
    pub byte_size: u64,
    pub alignment: u64,
    pub placement: NativeStreamingPlacement,
    pub ownership: NativeStreamingOwnership,
    pub immutable: bool,
    pub device: Option<GpuDeviceId>,
}

/// Snapshot of one live streaming resource.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeStreamingObservation {
    pub contract_version: u32,
    pub kind: StreamingResourceKind,
    pub resource_id: u64,
    pub resource_generation: u64,
    pub binding_generation: u64,
    pub tensor_name: Option<String>,
    pub expert: Option<u32>,
    pub layer: Option<u32>,
    pub byte_size: u64,
    pub alignment: u64,
    pub placement: NativeStreamingPlacement,
    pub ownership: NativeStreamingOwnership,
    pub device: Option<GpuDeviceId>,
    pub immutable: bool,
    pub bound: bool,
    pub release_requested: bool,
    pub active_readers: u32,
    pub active_writers: u32,
    pub inflight_operations: u32,
    pub consume_count: u64,
    pub read_count: u64,
    pub write_count: u64,
    pub copied_bytes: u64,
    pub direct_pointer_binding_verified: bool,
    pub bound_backend_name: Option<String>,
}

/// Aggregate registry state/counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct NativeStreamingState {
    pub contract_version: u32,
    pub live_resources: u32,
    pub bound_resources: u32,
    pub active_readers: u32,
    pub active_writers: u32,
    pub inflight_operations: u32,
    pub total_consumptions: u64,
    pub copied_bytes: u64,
    pub deferred_releases: u64,
    pub immediate_releases: u64,
    pub destroyed_resources: u64,
    pub binding_generation: u64,
    pub shutdown: bool,
}

/// Result of a release request. `deferred` means another owner (a tensor
/// history, operation lease or read/write lease) still keeps the payload
/// alive; the payload will drop when the last reference is released.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NativeStreamingReleaseOutcome {
    pub resource_id: u64,
    pub resource_generation: u64,
    pub binding_generation: u64,
    pub was_bound: bool,
    pub deferred: bool,
}

/// State of one resource's deferred release and physical destruction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NativeStreamingReleaseState {
    /// Resource is still logically active in the registry.
    Active,
    /// Logical release requested; payload is retired and waits for native
    /// operations, leases and retained references to drain.
    ReleaseRequested,
    /// Physical payload destruction completed.
    Destroyed,
    /// Release completion failed (reported only when a reliable failure was
    /// recorded; no failure is fabricated when destruction itself completed).
    Failed(String),
}

/// Exact snapshot of one resource generation's release progress.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeStreamingReleaseObservation {
    pub contract_version: u32,
    pub resource_id: u64,
    pub resource_generation: u64,
    pub state: NativeStreamingReleaseState,
    pub release_requested: bool,
    pub retired: bool,
    pub destroyed: bool,
    pub deferred: bool,
    pub outstanding_operations: u32,
    pub outstanding_read_leases: u32,
    pub outstanding_write_leases: u32,
    pub outstanding_retained_references: u32,
}

/// Handle to one exact `(resource_id, resource_generation)` release progress.
///
/// The handle owns only the release tracker, never the payload, so holding or
/// polling it never defers physical destruction. It remains bound to the exact
/// generation it was obtained for, even if the resource id is later reused.
pub struct NativeStreamingReleaseCompletion {
    tracker: Rc<RefCell<ReleaseTracker>>,
}

impl fmt::Debug for NativeStreamingReleaseCompletion {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let tracker = self.tracker.borrow();
        formatter
            .debug_struct("NativeStreamingReleaseCompletion")
            .field("resource_id", &tracker.resource_id)
            .field("resource_generation", &tracker.resource_generation)
            .field("state", &tracker.state)
            .finish()
    }
}

impl NativeStreamingReleaseCompletion {
    fn from_tracker(tracker: Rc<RefCell<ReleaseTracker>>) -> Self {
        Self { tracker }
    }

    pub fn resource_id(&self) -> u64 {
        self.tracker.borrow().resource_id
    }

    pub fn resource_generation(&self) -> u64 {
        self.tracker.borrow().resource_generation
    }

    /// Non-blocking snapshot of release/retirement/destruction state.
    pub fn query(&self) -> NativeStreamingReleaseObservation {
        self.tracker.borrow().observation()
    }

    /// Alias for [`Self::query`] returning the current snapshot.
    pub fn observation(&self) -> NativeStreamingReleaseObservation {
        self.query()
    }

    pub fn is_destroyed(&self) -> bool {
        matches!(
            self.tracker.borrow().state,
            NativeStreamingReleaseState::Destroyed
        )
    }

    /// Poll until physical destruction completes or `timeout` elapses.
    /// Returns `GpuError::NotReady` on timeout while leaving the resource
    /// release pending. No CUDA/global device synchronization is issued.
    pub fn wait_timeout(
        &self,
        timeout: Duration,
    ) -> Result<NativeStreamingReleaseObservation, GpuError> {
        let Some(deadline) = Instant::now().checked_add(timeout) else {
            return Err(GpuError::InvalidArgument(
                "deferred release completion wait timeout is too large".to_string(),
            ));
        };
        loop {
            let observation = self.query();
            match &observation.state {
                NativeStreamingReleaseState::Destroyed => return Ok(observation),
                NativeStreamingReleaseState::Failed(message) => {
                    return Err(GpuError::Internal(message.clone()))
                }
                NativeStreamingReleaseState::Active
                | NativeStreamingReleaseState::ReleaseRequested => {}
            }
            if Instant::now() >= deadline {
                return Err(GpuError::NotReady(
                    "deferred release completion wait timed out".to_string(),
                ));
            }
            std::thread::sleep(Duration::from_micros(50));
        }
    }
}

struct ReleaseTracker {
    resource_id: u64,
    resource_generation: u64,
    state: NativeStreamingReleaseState,
    deferred: bool,
    was_deferred: bool,
    outstanding_operations: u32,
    outstanding_read_leases: u32,
    outstanding_write_leases: u32,
    outstanding_retained_references: u32,
    binding_generation: u64,
    was_bound: bool,
}

impl ReleaseTracker {
    fn new(resource_id: u64, resource_generation: u64) -> Self {
        Self {
            resource_id,
            resource_generation,
            state: NativeStreamingReleaseState::Active,
            deferred: false,
            was_deferred: false,
            outstanding_operations: 0,
            outstanding_read_leases: 0,
            outstanding_write_leases: 0,
            outstanding_retained_references: 0,
            binding_generation: 0,
            was_bound: false,
        }
    }

    fn observation(&self) -> NativeStreamingReleaseObservation {
        let release_requested = !matches!(self.state, NativeStreamingReleaseState::Active);
        let destroyed = matches!(self.state, NativeStreamingReleaseState::Destroyed);
        let retired = matches!(
            self.state,
            NativeStreamingReleaseState::ReleaseRequested | NativeStreamingReleaseState::Destroyed
        );
        NativeStreamingReleaseObservation {
            contract_version: NATIVE_STREAMING_RELEASE_COMPLETION_CONTRACT_VERSION,
            resource_id: self.resource_id,
            resource_generation: self.resource_generation,
            state: self.state.clone(),
            release_requested,
            retired,
            destroyed,
            deferred: self.deferred,
            outstanding_operations: self.outstanding_operations,
            outstanding_read_leases: self.outstanding_read_leases,
            outstanding_write_leases: self.outstanding_write_leases,
            outstanding_retained_references: self.outstanding_retained_references,
        }
    }
}

/// Lease mode for direct resource access.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NativeStreamingLeaseMode {
    SharedRead,
    ExclusiveWrite,
}

/// Public reference to a resource identity/generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NativeStreamingResourceRef {
    pub resource_id: u64,
    pub resource_generation: u64,
}

impl NativeStreamingResourceRef {
    pub const fn new(resource_id: u64, resource_generation: u64) -> Self {
        Self {
            resource_id,
            resource_generation,
        }
    }
}

/// Crate-internal evidence attached when a native engine wraps a resource.
#[derive(Debug, Clone, Default)]
pub(crate) struct NativeBindingEvidence {
    pub direct_pointer_binding_verified: bool,
    pub bound_backend_name: Option<String>,
}

struct ResourceState {
    descriptor: NativeStreamingResourceDescriptor,
    binding_generation: u64,
    bound: bool,
    active_readers: u32,
    active_writers: u32,
    inflight_operations: u32,
    consume_count: u64,
    read_count: u64,
    write_count: u64,
    copied_bytes: u64,
    direct_pointer_binding_verified: bool,
    bound_backend_name: Option<String>,
    release_requested: bool,
}

#[derive(Default)]
struct SharedMetrics {
    live_resources: u32,
    bound_resources: u32,
    active_readers: u32,
    active_writers: u32,
    inflight_operations: u32,
    total_consumptions: u64,
    copied_bytes: u64,
    deferred_releases: u64,
    immediate_releases: u64,
    destroyed_resources: u64,
    binding_generation: u64,
    shutdown: bool,
    quarantine_failure: Option<GpuFailure>,
    quarantine_failures: u64,
    quarantine_operations_retained: u64,
    quarantine_resources: u64,
}

pub(crate) struct ResourceCore {
    state: RefCell<ResourceState>,
    payload: RefCell<Option<Box<dyn Any>>>,
    metrics: Rc<RefCell<SharedMetrics>>,
    tracker: Rc<RefCell<ReleaseTracker>>,
    quarantined: Cell<bool>,
}

impl fmt::Debug for ResourceCore {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let state = self.state.borrow();
        formatter
            .debug_struct("ResourceCore")
            .field("resource_id", &state.descriptor.resource_id)
            .field("resource_generation", &state.descriptor.resource_generation)
            .finish_non_exhaustive()
    }
}

impl ResourceCore {
    fn observation(&self) -> NativeStreamingObservation {
        let state = self.state.borrow();
        let descriptor = &state.descriptor;
        NativeStreamingObservation {
            contract_version: NATIVE_STREAMING_RESOURCE_CONTRACT_VERSION,
            kind: descriptor.kind,
            resource_id: descriptor.resource_id,
            resource_generation: descriptor.resource_generation,
            binding_generation: state.binding_generation,
            tensor_name: descriptor.tensor_name.clone(),
            expert: descriptor.expert,
            layer: descriptor.layer,
            byte_size: descriptor.byte_size,
            alignment: descriptor.alignment,
            placement: descriptor.placement,
            ownership: descriptor.ownership,
            device: descriptor.device,
            immutable: descriptor.immutable,
            bound: state.bound,
            release_requested: state.release_requested,
            active_readers: state.active_readers,
            active_writers: state.active_writers,
            inflight_operations: state.inflight_operations,
            consume_count: state.consume_count,
            read_count: state.read_count,
            write_count: state.write_count,
            copied_bytes: state.copied_bytes,
            direct_pointer_binding_verified: state.direct_pointer_binding_verified,
            bound_backend_name: state.bound_backend_name.clone(),
        }
    }
}

impl ResourceCore {
    pub(crate) fn retention(self: &Rc<Self>) -> NativeStreamingRetention {
        self.tracker.borrow_mut().outstanding_retained_references += 1;
        NativeStreamingRetention {
            core: Rc::clone(self),
        }
    }
}

impl Drop for ResourceCore {
    fn drop(&mut self) {
        let shared_quarantine = self.metrics.borrow().quarantine_failure.is_some();
        if self.quarantined.get() || shared_quarantine || safety::process_restart_required() {
            // Never drop the payload or claim Destroyed while completion is
            // uncertain. The payload remains allocated until process exit.
            let payload = self.payload.borrow_mut().take();
            if let Some(payload) = payload {
                std::mem::forget(payload);
            }
            return;
        }
        // Drop the domain payload before accounting for destroyed resources.
        let payload = self.payload.borrow_mut().take();
        drop(payload);
        {
            let mut tracker = self.tracker.borrow_mut();
            tracker.outstanding_operations = 0;
            tracker.outstanding_read_leases = 0;
            tracker.outstanding_write_leases = 0;
            tracker.outstanding_retained_references = 0;
            tracker.state = NativeStreamingReleaseState::Destroyed;
            tracker.deferred = false;
        }
        let mut metrics = self.metrics.borrow_mut();
        metrics.live_resources = metrics.live_resources.saturating_sub(1);
        if self.state.borrow().bound {
            metrics.bound_resources = metrics.bound_resources.saturating_sub(1);
        }
        metrics.destroyed_resources += 1;
    }
}

/// Opaque tensor/operation retention handle held by a [`Tensor`] allocation
/// so deferred release cannot destroy the payload while a native graph still
/// references the external data.
#[derive(Debug)]
pub(crate) struct NativeStreamingRetention {
    core: Rc<ResourceCore>,
}

impl Clone for NativeStreamingRetention {
    fn clone(&self) -> Self {
        self.core
            .tracker
            .borrow_mut()
            .outstanding_retained_references += 1;
        Self {
            core: Rc::clone(&self.core),
        }
    }
}

impl Drop for NativeStreamingRetention {
    fn drop(&mut self) {
        if safety::process_restart_required() {
            return;
        }
        let mut tracker = self.core.tracker.borrow_mut();
        tracker.outstanding_retained_references =
            tracker.outstanding_retained_references.saturating_sub(1);
    }
}

type StreamingBindingKey = (StreamingResourceKindKey, String, Option<u32>);
type StreamingBindingRef = (u64, u64);

/// Staged, fully validated replacement of one expert tensor's bound group.
///
/// Holds resource cores alive while a native group transaction is issued so
/// the Rust commit after native success cannot observe a released resource.
/// No registry state changes until [`NativeStreamingRegistry::commit_bind_expert_group`].
#[derive(Debug)]
pub(crate) struct PreparedExpertBindGroup {
    base_binding_generation: u64,
    new_generation: u64,
    tensor_name: String,
    entries: Vec<(StreamingBindingKey, u64, u64, Rc<ResourceCore>)>,
    replaced_count: u64,
    removed_count: u64,
    new_bound_count: u32,
}

/// Staged, fully validated unbind of an exact expert resource group.
#[derive(Debug)]
pub(crate) struct PreparedExpertUnbindGroup {
    base_binding_generation: u64,
    new_generation: u64,
    entries: Vec<(StreamingBindingKey, u64, u64, Rc<ResourceCore>)>,
}

struct RegistryInner {
    resources: BTreeMap<u64, Rc<ResourceCore>>,
    bindings: BTreeMap<StreamingBindingKey, StreamingBindingRef>,
    released: BTreeMap<(u64, u64), Rc<RefCell<ReleaseTracker>>>,
    binding_generation: u64,
    shutdown: bool,
    quarantined_holds: Vec<Rc<ResourceCore>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum StreamingResourceKindKey {
    Expert,
    Dense,
    PagedKv,
}

impl From<StreamingResourceKind> for StreamingResourceKindKey {
    fn from(kind: StreamingResourceKind) -> Self {
        match kind {
            StreamingResourceKind::Expert => Self::Expert,
            StreamingResourceKind::Dense => Self::Dense,
            StreamingResourceKind::PagedKv => Self::PagedKv,
        }
    }
}

pub(crate) struct NativeStreamingRegistry {
    inner: RefCell<RegistryInner>,
    metrics: Rc<RefCell<SharedMetrics>>,
}

impl NativeStreamingRegistry {
    pub(crate) fn new() -> Self {
        Self {
            inner: RefCell::new(RegistryInner {
                resources: BTreeMap::new(),
                bindings: BTreeMap::new(),
                released: BTreeMap::new(),
                binding_generation: 0,
                shutdown: false,
                quarantined_holds: Vec::new(),
            }),
            metrics: Rc::new(RefCell::new(SharedMetrics::default())),
        }
    }

    fn sync_quarantine(&self) {
        let quarantined = self.metrics.borrow().quarantine_failure.is_some()
            || safety::process_restart_required();
        if !quarantined {
            return;
        }
        let mut inner = self.inner.borrow_mut();
        for core in inner.resources.values() {
            core.quarantined.set(true);
        }
        if inner.quarantined_holds.len() < inner.resources.len() {
            let existing: Vec<*const ResourceCore> =
                inner.quarantined_holds.iter().map(Rc::as_ptr).collect();
            let missing: Vec<Rc<ResourceCore>> = inner
                .resources
                .values()
                .filter(|core| !existing.contains(&Rc::as_ptr(core)))
                .cloned()
                .collect();
            inner.quarantined_holds.extend(missing);
        }
    }

    fn is_quarantined(&self) -> bool {
        self.metrics.borrow().quarantine_failure.is_some()
    }

    fn ensure_not_quarantined(&self) -> Result<(), StreamingError> {
        if self.is_quarantined() || safety::process_restart_required() {
            Err(StreamingError::Busy)
        } else {
            Ok(())
        }
    }

    /// Latch a terminal binding-consistency failure. Used when a native/Rust
    /// rollback could not prove both sides returned to the same binding state:
    /// no later work or payload release may proceed against that state.
    pub(crate) fn mark_binding_inconsistency(&self, message: &str) {
        let failure =
            safety::new_failure(GpuFailureCause::Unknown, GpuFailureSource::Unknown, message);
        let resources = {
            let mut metrics = self.metrics.borrow_mut();
            if metrics.quarantine_failure.is_none() {
                metrics.quarantine_failure = Some(failure.clone());
                metrics.quarantine_failures = metrics.quarantine_failures.saturating_add(1);
                metrics.quarantine_resources = metrics
                    .quarantine_resources
                    .max(metrics.live_resources as u64);
            }
            metrics.live_resources as u64
        };
        self.sync_quarantine();
        let _ = safety::latch_process(&failure, 0, resources);
    }

    pub(crate) fn safety_observation(&self) -> GpuStreamingSafetyObservation {
        self.sync_quarantine();
        let inner = self.inner.borrow();
        let metrics = self.metrics.borrow();
        let process = safety::process_safety_observation();
        let process_latched = process.restart_required;
        let quarantined = metrics.quarantine_failure.is_some() || process_latched;
        let failure = metrics
            .quarantine_failure
            .clone()
            .or_else(|| process_latched.then(|| process.failure.clone()).flatten());
        let health = if quarantined {
            GpuScopeHealth::Quarantined
        } else {
            GpuScopeHealth::Healthy
        };
        let live_resources = inner.resources.len() as u32;
        let quarantined_resources = if quarantined {
            if process_latched {
                metrics.quarantine_resources.max(live_resources as u64)
            } else {
                metrics.quarantine_resources
            }
        } else {
            0
        };
        GpuStreamingSafetyObservation {
            contract_version: safety::GPU_SAFETY_CONTRACT_VERSION,
            health,
            recovery: if quarantined {
                GpuRecoveryRequirement::ProcessRestart
            } else {
                GpuRecoveryRequirement::None
            },
            fault_epoch: failure
                .as_ref()
                .map(|failure| failure.fault_epoch)
                .unwrap_or(if process_latched {
                    process.fault_epoch
                } else {
                    0
                }),
            failure,
            live_resources,
            quarantined_resources: quarantined_resources.min(u32::MAX as u64) as u32,
            retained_operations: metrics.quarantine_operations_retained.min(u32::MAX as u64) as u32,
            can_accept_work: !quarantined && !inner.shutdown,
            can_shutdown: !quarantined && !inner.shutdown,
            counters: GpuFailureCounters {
                failures_observed: metrics.quarantine_failures,
                operations_retained: metrics.quarantine_operations_retained,
                resources_quarantined: if process_latched {
                    metrics.quarantine_resources.max(live_resources as u64)
                } else {
                    metrics.quarantine_resources
                },
            },
        }
    }

    pub(crate) fn resource_safety(
        &self,
        resource_id: u64,
        generation: u64,
    ) -> Result<GpuResourceSafetyObservation, StreamingError> {
        self.sync_quarantine();
        let inner = self.inner.borrow();
        let metrics = self.metrics.borrow();
        let live = inner
            .resources
            .get(&resource_id)
            .is_some_and(|core| core.state.borrow().descriptor.resource_generation == generation);
        let released = inner.released.contains_key(&(resource_id, generation));
        if !live && !released {
            return Err(StreamingError::NotFound(format!(
                "resource_id {resource_id}"
            )));
        }
        let process = safety::process_safety_observation();
        let process_latched = process.restart_required;
        let quarantined = metrics.quarantine_failure.is_some() || process_latched;
        let failure = metrics
            .quarantine_failure
            .clone()
            .or_else(|| process_latched.then(|| process.failure.clone()).flatten());
        Ok(GpuResourceSafetyObservation {
            contract_version: safety::GPU_SAFETY_CONTRACT_VERSION,
            resource_id,
            resource_generation: generation,
            quarantined,
            fault_epoch: failure
                .as_ref()
                .map(|failure| failure.fault_epoch)
                .unwrap_or(if process_latched {
                    process.fault_epoch
                } else {
                    0
                }),
            failure,
        })
    }

    fn validate_descriptor(
        descriptor: &NativeStreamingResourceDescriptor,
    ) -> Result<(), StreamingError> {
        if descriptor.resource_id == 0 || descriptor.resource_generation == 0 {
            return Err(StreamingError::InvalidArgument(
                "resource id and generation must be nonzero".to_string(),
            ));
        }
        if descriptor.byte_size == 0 {
            return Err(StreamingError::InvalidArgument(
                "resource byte size must be nonzero".to_string(),
            ));
        }
        if descriptor.alignment == 0 || !descriptor.alignment.is_power_of_two() {
            return Err(StreamingError::InvalidArgument(
                "resource alignment must be a nonzero power of two".to_string(),
            ));
        }
        match descriptor.kind {
            StreamingResourceKind::Dense => {
                if descriptor.expert.is_some() {
                    return Err(StreamingError::InvalidArgument(
                        "dense resource must not carry an expert index".to_string(),
                    ));
                }
                if descriptor.tensor_name.as_deref().is_none_or(str::is_empty) {
                    return Err(StreamingError::InvalidArgument(
                        "dense resource requires a tensor name".to_string(),
                    ));
                }
            }
            StreamingResourceKind::Expert => {
                if descriptor.expert.is_none() {
                    return Err(StreamingError::InvalidArgument(
                        "expert resource requires an expert index".to_string(),
                    ));
                }
                if descriptor.tensor_name.as_deref().is_none_or(str::is_empty) {
                    return Err(StreamingError::InvalidArgument(
                        "expert resource requires a tensor name".to_string(),
                    ));
                }
            }
            StreamingResourceKind::PagedKv => {
                if descriptor.expert.is_some() {
                    return Err(StreamingError::InvalidArgument(
                        "paged KV resource must not carry an expert index".to_string(),
                    ));
                }
            }
        }
        if matches!(
            descriptor.placement,
            NativeStreamingPlacement::ExternalDevice
        ) && descriptor.device.is_none()
        {
            return Err(StreamingError::InvalidArgument(
                "external device resource requires a device id".to_string(),
            ));
        }
        Ok(())
    }

    pub(crate) fn validate_registration(
        &self,
        descriptor: &NativeStreamingResourceDescriptor,
    ) -> Result<(), StreamingError> {
        Self::validate_descriptor(descriptor)?;
        self.ensure_not_quarantined()?;
        let inner = self.inner.borrow();
        if inner.shutdown {
            return Err(StreamingError::Native {
                operation: "register_resource",
                status: forge_sys::stream::UNSUPPORTED,
            });
        }
        if inner.resources.contains_key(&descriptor.resource_id) {
            return Err(StreamingError::Duplicate(format!(
                "resource_id {}",
                descriptor.resource_id
            )));
        }
        if inner
            .released
            .contains_key(&(descriptor.resource_id, descriptor.resource_generation))
        {
            // A retired exact-generation tracker must never shadow a newer
            // live allocation. Reusing an id requires a fresh generation.
            return Err(StreamingError::Duplicate(format!(
                "resource_id {} generation {} already has release history; use a fresh generation",
                descriptor.resource_id, descriptor.resource_generation
            )));
        }
        Ok(())
    }

    fn commit_registration(
        &self,
        descriptor: NativeStreamingResourceDescriptor,
        payload: Box<dyn Any>,
        evidence: NativeBindingEvidence,
    ) -> Rc<ResourceCore> {
        assert!(
            Self::validate_descriptor(&descriptor).is_ok(),
            "prevalidated registration has an invalid descriptor"
        );
        let mut inner = self.inner.borrow_mut();
        assert!(
            !inner.shutdown,
            "prevalidated registration after registry shutdown"
        );
        assert!(
            !inner.resources.contains_key(&descriptor.resource_id),
            "prevalidated registration reuses live resource_id"
        );
        assert!(
            !inner
                .released
                .contains_key(&(descriptor.resource_id, descriptor.resource_generation)),
            "prevalidated registration reuses released resource generation"
        );
        let resource_id = descriptor.resource_id;
        let tracker = Rc::new(RefCell::new(ReleaseTracker::new(
            descriptor.resource_id,
            descriptor.resource_generation,
        )));
        let core = Rc::new(ResourceCore {
            tracker: Rc::clone(&tracker),
            state: RefCell::new(ResourceState {
                descriptor,
                binding_generation: 0,
                bound: false,
                active_readers: 0,
                active_writers: 0,
                inflight_operations: 0,
                consume_count: 0,
                read_count: 0,
                write_count: 0,
                copied_bytes: 0,
                direct_pointer_binding_verified: evidence.direct_pointer_binding_verified,
                bound_backend_name: evidence.bound_backend_name,
                release_requested: false,
            }),
            payload: RefCell::new(Some(payload)),
            metrics: Rc::clone(&self.metrics),
            quarantined: Cell::new(false),
        });
        inner.resources.insert(resource_id, Rc::clone(&core));
        self.metrics.borrow_mut().live_resources += 1;
        core
    }

    pub(crate) fn register(
        &self,
        descriptor: NativeStreamingResourceDescriptor,
        payload: Box<dyn Any>,
        evidence: NativeBindingEvidence,
    ) -> Result<Rc<ResourceCore>, StreamingError> {
        self.validate_registration(&descriptor)?;
        Ok(self.commit_registration(descriptor, payload, evidence))
    }

    /// Commit a registration whose fallible preconditions were already checked
    /// in the same single-threaded mutation sequence. This lets callers perform
    /// all Rust-side validation before a native mutation and commit the Rust
    /// mirror afterward without another fallible cleanup boundary.
    pub(crate) fn register_prevalidated(
        &self,
        descriptor: NativeStreamingResourceDescriptor,
        payload: Box<dyn Any>,
        evidence: NativeBindingEvidence,
    ) -> NativeStreamingObservation {
        self.commit_registration(descriptor, payload, evidence)
            .observation()
    }

    fn find_locked(
        inner: &RegistryInner,
        resource_id: u64,
        generation: u64,
    ) -> Result<Rc<ResourceCore>, StreamingError> {
        let Some(core) = inner.resources.get(&resource_id) else {
            return Err(StreamingError::NotFound(format!(
                "resource_id {resource_id}"
            )));
        };
        if core.state.borrow().descriptor.resource_generation != generation {
            return Err(StreamingError::StaleGeneration);
        }
        if core.state.borrow().release_requested {
            return Err(StreamingError::NotFound(format!(
                "resource_id {resource_id} is already released"
            )));
        }
        Ok(Rc::clone(core))
    }

    pub(crate) fn check_live(
        &self,
        resource_id: u64,
        generation: u64,
    ) -> Result<(), StreamingError> {
        let inner = self.inner.borrow();
        Self::find_locked(&inner, resource_id, generation).map(|_| ())
    }

    pub(crate) fn retention(
        &self,
        resource_id: u64,
        generation: u64,
    ) -> Result<NativeStreamingRetention, StreamingError> {
        let inner = self.inner.borrow();
        let core = Self::find_locked(&inner, resource_id, generation)?;
        Ok(core.retention())
    }

    pub(crate) fn observation(
        &self,
        resource_id: u64,
        generation: u64,
    ) -> Result<NativeStreamingObservation, StreamingError> {
        let inner = self.inner.borrow();
        let core = Self::find_locked(&inner, resource_id, generation)?;
        Ok(core.observation())
    }

    pub(crate) fn observations(&self) -> Vec<NativeStreamingObservation> {
        let inner = self.inner.borrow();
        inner
            .resources
            .values()
            .map(|core| core.observation())
            .collect()
    }

    pub(crate) fn state(&self) -> NativeStreamingState {
        let inner = self.inner.borrow();
        let metrics = self.metrics.borrow();
        NativeStreamingState {
            contract_version: NATIVE_STREAMING_RESOURCE_CONTRACT_VERSION,
            live_resources: metrics.live_resources,
            bound_resources: metrics.bound_resources,
            active_readers: metrics.active_readers,
            active_writers: metrics.active_writers,
            inflight_operations: metrics.inflight_operations,
            total_consumptions: metrics.total_consumptions,
            copied_bytes: metrics.copied_bytes,
            deferred_releases: metrics.deferred_releases,
            immediate_releases: metrics.immediate_releases,
            destroyed_resources: metrics.destroyed_resources,
            binding_generation: inner.binding_generation,
            shutdown: inner.shutdown || metrics.shutdown,
        }
    }

    fn binding_key(
        kind: StreamingResourceKind,
        tensor_name: String,
        expert: Option<u32>,
    ) -> (StreamingResourceKindKey, String, Option<u32>) {
        let expert = if kind == StreamingResourceKind::Expert {
            expert
        } else {
            None
        };
        (StreamingResourceKindKey::from(kind), tensor_name, expert)
    }

    pub(crate) fn bind(
        &self,
        resource_id: u64,
        generation: u64,
        expected_binding_generation: u64,
    ) -> Result<StreamingBindOutcome, StreamingError> {
        self.bind_group(
            &[NativeStreamingResourceRef::new(resource_id, generation)],
            expected_binding_generation,
        )
    }

    /// Atomically validate and bind a group of expert/dense resources.
    /// Validation and replacement preparation happen before any binding state
    /// is mutated; failure leaves the previous bindings unchanged.
    pub(crate) fn bind_group(
        &self,
        resources: &[NativeStreamingResourceRef],
        expected_binding_generation: u64,
    ) -> Result<StreamingBindOutcome, StreamingError> {
        if resources.is_empty() {
            return Err(StreamingError::InvalidArgument(
                "binding group must not be empty".to_string(),
            ));
        }
        self.ensure_not_quarantined()?;
        let mut inner = self.inner.borrow_mut();
        if inner.shutdown {
            return Err(StreamingError::Busy);
        }
        if expected_binding_generation != 0
            && expected_binding_generation != inner.binding_generation
        {
            return Err(StreamingError::StaleGeneration);
        }
        let mut seen_resources = BTreeMap::new();
        let mut seen_keys = BTreeMap::new();
        let mut prepared = Vec::with_capacity(resources.len());
        for resource in resources {
            if seen_resources
                .insert(resource.resource_id, resource.resource_generation)
                .is_some()
            {
                return Err(StreamingError::Duplicate(format!(
                    "binding group resource_id {}",
                    resource.resource_id
                )));
            }
            let core =
                Self::find_locked(&inner, resource.resource_id, resource.resource_generation)?;
            let (kind, tensor_name, expert) = {
                let state = core.state.borrow();
                if state.descriptor.kind == StreamingResourceKind::PagedKv {
                    return Err(StreamingError::Unsupported(
                        "paged KV blocks are bound through sequence block tables, not weight bindings"
                            .to_string(),
                    ));
                }
                let tensor_name = state.descriptor.tensor_name.clone().ok_or_else(|| {
                    StreamingError::InvalidArgument("missing tensor name".to_string())
                })?;
                if tensor_name.is_empty() {
                    return Err(StreamingError::InvalidArgument(
                        "empty tensor name".to_string(),
                    ));
                }
                (state.descriptor.kind, tensor_name, state.descriptor.expert)
            };
            let key = Self::binding_key(kind, tensor_name, expert);
            if seen_keys
                .insert(
                    key.clone(),
                    (resource.resource_id, resource.resource_generation),
                )
                .is_some()
            {
                return Err(StreamingError::Duplicate(format!(
                    "binding group contains duplicate slot {:?}",
                    key
                )));
            }
            prepared.push((
                key,
                resource.resource_id,
                resource.resource_generation,
                core,
            ));
        }
        let new_generation = inner.binding_generation.saturating_add(1);
        let mut replaced = 0u64;
        let mut new_bound_count = 0u64;
        // Commit phase: all validation is complete; only infallible mutations follow.
        for (key, resource_id, generation, core) in &prepared {
            let previous = inner.bindings.get(key).copied();
            let same = previous
                .is_some_and(|(old_id, old_gen)| old_id == *resource_id && old_gen == *generation);
            if let Some((old_id, old_gen)) = previous {
                if !same {
                    if let Some(old_core) = inner.resources.get(&old_id) {
                        let mut old_state = old_core.state.borrow_mut();
                        if old_state.descriptor.resource_generation == old_gen && old_state.bound {
                            old_state.bound = false;
                            replaced += 1;
                        }
                    }
                }
            }
            {
                let mut state = core.state.borrow_mut();
                state.bound = true;
                state.binding_generation = new_generation;
            }
            if !same {
                new_bound_count += 1;
            }
        }
        for (key, resource_id, generation, _) in &prepared {
            inner
                .bindings
                .insert(key.clone(), (*resource_id, *generation));
        }
        inner.binding_generation = new_generation;
        {
            let mut metrics = self.metrics.borrow_mut();
            metrics.binding_generation = new_generation;
            // replaced bindings decrement then new bindings increment; net is
            // new_bound_count - replaced, keeping bound_resources exact.
            metrics.bound_resources = metrics
                .bound_resources
                .saturating_sub(replaced as u32)
                .saturating_add(new_bound_count as u32);
        }
        Ok(StreamingBindOutcome {
            binding_generation: new_generation,
            bound_count: new_bound_count,
            replaced_count: replaced,
            removed_count: 0,
            copied_bytes: 0,
            released_bytes: 0,
        })
    }

    /// Validate and stage a complete replacement of one expert tensor's bound
    /// group without mutating registry or resource state.
    ///
    /// Every listed resource must be an Expert resource for `tensor_name`;
    /// the returned plan can be committed atomically after a native group
    /// transaction succeeds, or dropped with no state change on failure.
    pub(crate) fn prepare_bind_expert_group_replacing(
        &self,
        tensor_name: &str,
        resources: &[NativeStreamingResourceRef],
        expected_binding_generation: u64,
    ) -> Result<PreparedExpertBindGroup, StreamingError> {
        if tensor_name.is_empty() {
            return Err(StreamingError::InvalidArgument(
                "expert binding group requires a tensor name".to_string(),
            ));
        }
        if resources.is_empty() {
            return Err(StreamingError::InvalidArgument(
                "expert binding group must not be empty".to_string(),
            ));
        }
        self.ensure_not_quarantined()?;
        let inner = self.inner.borrow();
        if inner.shutdown {
            return Err(StreamingError::Busy);
        }
        if expected_binding_generation != 0
            && expected_binding_generation != inner.binding_generation
        {
            return Err(StreamingError::StaleGeneration);
        }
        let mut seen_resources = BTreeMap::new();
        let mut seen_experts = BTreeMap::new();
        let mut entries = Vec::with_capacity(resources.len());
        for resource in resources {
            if seen_resources
                .insert(resource.resource_id, resource.resource_generation)
                .is_some()
            {
                return Err(StreamingError::Duplicate(format!(
                    "expert binding group resource_id {}",
                    resource.resource_id
                )));
            }
            let core =
                Self::find_locked(&inner, resource.resource_id, resource.resource_generation)?;
            let expert = {
                let state = core.state.borrow();
                if state.descriptor.kind != StreamingResourceKind::Expert {
                    return Err(StreamingError::Unsupported(
                        "expert binding group accepts Expert resources only".to_string(),
                    ));
                }
                if state.descriptor.tensor_name.as_deref() != Some(tensor_name) {
                    return Err(StreamingError::InvalidArgument(format!(
                        "resource {} belongs to tensor {:?}, not {tensor_name:?}",
                        resource.resource_id, state.descriptor.tensor_name
                    )));
                }
                state.descriptor.expert.ok_or_else(|| {
                    StreamingError::InvalidArgument(format!(
                        "expert resource {} is missing its expert index",
                        resource.resource_id
                    ))
                })?
            };
            if seen_experts.insert(expert, resource.resource_id).is_some() {
                return Err(StreamingError::Duplicate(format!(
                    "expert binding group contains expert {expert} more than once"
                )));
            }
            entries.push((
                Self::binding_key(
                    StreamingResourceKind::Expert,
                    tensor_name.to_string(),
                    Some(expert),
                ),
                resource.resource_id,
                resource.resource_generation,
                core,
            ));
        }
        let prefix = (StreamingResourceKindKey::Expert, tensor_name.to_string());
        let existing: Vec<(StreamingBindingKey, StreamingBindingRef)> = inner
            .bindings
            .iter()
            .filter(|(key, _)| key.0 == prefix.0 && key.1 == prefix.1)
            .map(|(key, value)| (key.clone(), *value))
            .collect();
        let mut replaced_count = 0u64;
        let mut removed_count = 0u64;
        let mut new_bound = 0u32;
        for (key, (old_id, old_gen)) in &existing {
            let same = entries.iter().any(|(new_key, new_id, new_gen, _)| {
                new_key == key && new_id == old_id && new_gen == old_gen
            });
            if same {
                continue;
            }
            let same_expert_replacement = entries.iter().any(|(new_key, _, _, _)| new_key == key);
            if same_expert_replacement {
                replaced_count += 1;
            } else {
                removed_count += 1;
            }
        }
        for (key, resource_id, generation, _) in &entries {
            let same = inner
                .bindings
                .get(key)
                .is_some_and(|(old_id, old_gen)| old_id == resource_id && old_gen == generation);
            if !same {
                new_bound += 1;
            }
        }
        Ok(PreparedExpertBindGroup {
            base_binding_generation: inner.binding_generation,
            new_generation: inner.binding_generation.saturating_add(1),
            tensor_name: tensor_name.to_string(),
            entries,
            replaced_count,
            removed_count,
            new_bound_count: new_bound,
        })
    }

    /// Commit a previously staged expert group replacement. Fails closed with
    /// no mutation if the registry generation changed, shut down or became
    /// quarantined between staging and commit.
    pub(crate) fn commit_bind_expert_group(
        &self,
        prepared: PreparedExpertBindGroup,
    ) -> Result<StreamingBindOutcome, StreamingError> {
        self.ensure_not_quarantined()?;
        let mut inner = self.inner.borrow_mut();
        if inner.shutdown {
            return Err(StreamingError::Busy);
        }
        if inner.binding_generation != prepared.base_binding_generation {
            return Err(StreamingError::StaleGeneration);
        }
        let prefix = (
            StreamingResourceKindKey::Expert,
            prepared.tensor_name.clone(),
        );
        let existing: Vec<(StreamingBindingKey, StreamingBindingRef)> = inner
            .bindings
            .iter()
            .filter(|(key, _)| key.0 == prefix.0 && key.1 == prefix.1)
            .map(|(key, value)| (key.clone(), *value))
            .collect();
        for (key, (old_id, old_gen)) in &existing {
            let same = prepared
                .entries
                .iter()
                .any(|(new_key, new_id, new_gen, _)| {
                    new_key == key && new_id == old_id && new_gen == old_gen
                });
            if same {
                continue;
            }
            if let Some(old_core) = inner.resources.get(old_id) {
                let mut old_state = old_core.state.borrow_mut();
                if old_state.descriptor.resource_generation == *old_gen && old_state.bound {
                    old_state.bound = false;
                }
            }
        }
        for (key, resource_id, generation, core) in &prepared.entries {
            {
                let mut state = core.state.borrow_mut();
                state.bound = true;
                state.binding_generation = prepared.new_generation;
            }
            inner
                .bindings
                .insert(key.clone(), (*resource_id, *generation));
        }
        let new_keys: BTreeMap<_, _> = prepared
            .entries
            .iter()
            .map(|(key, _, _, _)| (key.clone(), ()))
            .collect();
        for (key, _) in &existing {
            if !new_keys.contains_key(key) {
                inner.bindings.remove(key);
            }
        }
        inner.binding_generation = prepared.new_generation;
        {
            let mut metrics = self.metrics.borrow_mut();
            metrics.binding_generation = prepared.new_generation;
            metrics.bound_resources = metrics
                .bound_resources
                .saturating_sub(prepared.replaced_count as u32)
                .saturating_sub(prepared.removed_count as u32)
                .saturating_add(prepared.new_bound_count);
        }
        Ok(StreamingBindOutcome {
            binding_generation: prepared.new_generation,
            bound_count: prepared.entries.len() as u64,
            replaced_count: prepared.replaced_count,
            removed_count: prepared.removed_count,
            copied_bytes: 0,
            released_bytes: 0,
        })
    }

    /// Atomically replace the complete bound expert group for one tensor.
    /// Every listed resource must be an Expert resource for `tensor_name`;
    /// previously bound experts of that tensor not in the list are unbound in
    /// the same commit. Any validation failure leaves all bindings unchanged.
    pub(crate) fn bind_expert_group_replacing(
        &self,
        tensor_name: &str,
        resources: &[NativeStreamingResourceRef],
        expected_binding_generation: u64,
    ) -> Result<StreamingBindOutcome, StreamingError> {
        let prepared = self.prepare_bind_expert_group_replacing(
            tensor_name,
            resources,
            expected_binding_generation,
        )?;
        self.commit_bind_expert_group(prepared)
    }

    pub(crate) fn unbind(
        &self,
        resource_id: u64,
        generation: u64,
        expected_binding_generation: u64,
    ) -> Result<StreamingBindOutcome, StreamingError> {
        self.unbind_group(
            &[NativeStreamingResourceRef::new(resource_id, generation)],
            expected_binding_generation,
        )
    }

    /// Validate and stage an exact unbind group without mutating registry or
    /// resource binding state. Any stale, duplicate or unbound member fails
    /// validation and leaves the registry untouched.
    pub(crate) fn prepare_unbind_group(
        &self,
        resources: &[NativeStreamingResourceRef],
        expected_binding_generation: u64,
    ) -> Result<PreparedExpertUnbindGroup, StreamingError> {
        if resources.is_empty() {
            return Err(StreamingError::InvalidArgument(
                "unbind group must not be empty".to_string(),
            ));
        }
        self.ensure_not_quarantined()?;
        let inner = self.inner.borrow();
        if inner.shutdown {
            return Err(StreamingError::Busy);
        }
        if expected_binding_generation != 0
            && expected_binding_generation != inner.binding_generation
        {
            return Err(StreamingError::StaleGeneration);
        }
        let mut seen_resources = BTreeMap::new();
        let mut seen_keys = BTreeMap::new();
        let mut entries = Vec::with_capacity(resources.len());
        for resource in resources {
            if seen_resources
                .insert(resource.resource_id, resource.resource_generation)
                .is_some()
            {
                return Err(StreamingError::Duplicate(format!(
                    "unbind group resource_id {}",
                    resource.resource_id
                )));
            }
            let core =
                Self::find_locked(&inner, resource.resource_id, resource.resource_generation)?;
            let (kind, tensor_name, expert) = {
                let state = core.state.borrow();
                let tensor_name = state.descriptor.tensor_name.clone().unwrap_or_default();
                (state.descriptor.kind, tensor_name, state.descriptor.expert)
            };
            let key = Self::binding_key(kind, tensor_name, expert);
            if seen_keys.insert(key.clone(), ()).is_some() {
                return Err(StreamingError::Duplicate(format!(
                    "unbind group contains duplicate slot {:?}",
                    key
                )));
            }
            if inner.bindings.get(&key).is_none_or(|&(id, gen)| {
                id != resource.resource_id || gen != resource.resource_generation
            }) {
                return Err(StreamingError::NotBound(format!(
                    "resource_id {}",
                    resource.resource_id
                )));
            }
            entries.push((
                key,
                resource.resource_id,
                resource.resource_generation,
                core,
            ));
        }
        Ok(PreparedExpertUnbindGroup {
            base_binding_generation: inner.binding_generation,
            new_generation: inner.binding_generation.saturating_add(1),
            entries,
        })
    }

    /// Commit a previously staged unbind group. Fails closed with no mutation
    /// if the registry generation changed, shut down or became quarantined.
    pub(crate) fn commit_unbind_group(
        &self,
        prepared: PreparedExpertUnbindGroup,
    ) -> Result<StreamingBindOutcome, StreamingError> {
        self.ensure_not_quarantined()?;
        let mut inner = self.inner.borrow_mut();
        if inner.shutdown {
            return Err(StreamingError::Busy);
        }
        if inner.binding_generation != prepared.base_binding_generation {
            return Err(StreamingError::StaleGeneration);
        }
        for (key, resource_id, generation, _) in &prepared.entries {
            if inner.bindings.get(key) != Some(&(*resource_id, *generation)) {
                return Err(StreamingError::NotBound(format!(
                    "resource_id {resource_id}"
                )));
            }
        }
        let new_generation = prepared.new_generation;
        for (key, _, _, core) in &prepared.entries {
            inner.bindings.remove(key);
            core.state.borrow_mut().bound = false;
        }
        inner.binding_generation = new_generation;
        {
            let mut metrics = self.metrics.borrow_mut();
            metrics.binding_generation = new_generation;
            metrics.bound_resources = metrics
                .bound_resources
                .saturating_sub(prepared.entries.len() as u32);
        }
        Ok(StreamingBindOutcome {
            binding_generation: new_generation,
            bound_count: 0,
            replaced_count: 0,
            removed_count: prepared.entries.len() as u64,
            copied_bytes: 0,
            released_bytes: 0,
        })
    }

    /// Atomically validate and unbind a group of resources. Previous binding
    /// state is untouched if any member is stale or not bound.
    pub(crate) fn unbind_group(
        &self,
        resources: &[NativeStreamingResourceRef],
        expected_binding_generation: u64,
    ) -> Result<StreamingBindOutcome, StreamingError> {
        let prepared = self.prepare_unbind_group(resources, expected_binding_generation)?;
        self.commit_unbind_group(prepared)
    }

    pub(crate) fn acquire_lease(
        &self,
        resource_id: u64,
        generation: u64,
        mode: NativeStreamingLeaseMode,
    ) -> Result<NativeStreamingLease, StreamingError> {
        self.ensure_not_quarantined()?;
        let inner = self.inner.borrow();
        if inner.shutdown {
            return Err(StreamingError::Busy);
        }
        let core = Self::find_locked(&inner, resource_id, generation)?;
        {
            let mut state = core.state.borrow_mut();
            match mode {
                NativeStreamingLeaseMode::SharedRead => {
                    if state.active_writers > 0 {
                        return Err(StreamingError::Conflict(
                            "exclusive write lease is active".to_string(),
                        ));
                    }
                    state.active_readers += 1;
                }
                NativeStreamingLeaseMode::ExclusiveWrite => {
                    if state.descriptor.immutable {
                        return Err(StreamingError::Unsupported(format!(
                            "resource_id {resource_id} is immutable"
                        )));
                    }
                    if state.active_readers > 0 || state.active_writers > 0 {
                        return Err(StreamingError::Conflict(
                            "resource has active readers or a writer".to_string(),
                        ));
                    }
                    state.active_writers += 1;
                }
            }
        }
        {
            let mut tracker = core.tracker.borrow_mut();
            match mode {
                NativeStreamingLeaseMode::SharedRead => tracker.outstanding_read_leases += 1,
                NativeStreamingLeaseMode::ExclusiveWrite => tracker.outstanding_write_leases += 1,
            }
        }
        let mut metrics = self.metrics.borrow_mut();
        match mode {
            NativeStreamingLeaseMode::SharedRead => metrics.active_readers += 1,
            NativeStreamingLeaseMode::ExclusiveWrite => metrics.active_writers += 1,
        }
        drop(metrics);
        Ok(NativeStreamingLease {
            core: Rc::clone(&core),
            resource_id,
            resource_generation: generation,
            mode,
            metrics: Rc::clone(&self.metrics),
        })
    }

    pub(crate) fn begin_operation(
        &self,
        resources: &[NativeStreamingResourceRef],
    ) -> Result<NativeStreamingOperationLease, StreamingError> {
        self.ensure_not_quarantined()?;
        if resources.is_empty() {
            return Err(StreamingError::InvalidArgument(
                "operation lease requires at least one resource".to_string(),
            ));
        }
        let inner = self.inner.borrow();
        if inner.shutdown {
            return Err(StreamingError::Busy);
        }
        let mut cores = Vec::with_capacity(resources.len());
        let mut seen = BTreeMap::new();
        for resource in resources {
            if seen
                .insert(resource.resource_id, resource.resource_generation)
                .is_some()
            {
                return Err(StreamingError::Duplicate(format!(
                    "operation lease resource_id {}",
                    resource.resource_id
                )));
            }
            let core =
                Self::find_locked(&inner, resource.resource_id, resource.resource_generation)?;
            cores.push(core);
        }
        for core in &cores {
            core.state.borrow_mut().inflight_operations += 1;
            core.tracker.borrow_mut().outstanding_operations += 1;
        }
        self.metrics.borrow_mut().inflight_operations += 1;
        Ok(NativeStreamingOperationLease {
            cores,
            resources: resources.to_vec(),
            metrics: Rc::clone(&self.metrics),
            quarantined: Cell::new(false),
            completion_io: RefCell::new(BTreeMap::new()),
            completion_recorded: Cell::new(false),
        })
    }

    pub(crate) fn sync_consumption_count(
        &self,
        resource_id: u64,
        generation: u64,
        count: u64,
    ) -> Result<(), StreamingError> {
        let inner = self.inner.borrow();
        let core = Self::find_locked(&inner, resource_id, generation)?;
        let mut state = core.state.borrow_mut();
        if count > state.consume_count {
            let delta = count - state.consume_count;
            state.consume_count = count;
            state.read_count = count;
            drop(state);
            self.metrics.borrow_mut().total_consumptions += delta;
        }
        Ok(())
    }

    /// Synchronize cumulative native paged-KV block counters (monotonic) into
    /// the shared observation state.
    pub(crate) fn sync_io_counts(
        &self,
        resource_id: u64,
        generation: u64,
        read_count: u64,
        write_count: u64,
    ) -> Result<(), StreamingError> {
        let inner = self.inner.borrow();
        let core = Self::find_locked(&inner, resource_id, generation)?;
        let mut delta_reads = 0u64;
        {
            let mut state = core.state.borrow_mut();
            if read_count > state.read_count {
                delta_reads = read_count - state.read_count;
                state.read_count = read_count;
                state.consume_count = read_count;
            }
            if write_count > state.write_count {
                state.write_count = write_count;
            }
        }
        if delta_reads > 0 {
            self.metrics.borrow_mut().total_consumptions += delta_reads;
        }
        Ok(())
    }

    pub(crate) fn record_consumption(
        &self,
        resource_id: u64,
        generation: u64,
        read: bool,
        write: bool,
    ) -> Result<(), StreamingError> {
        let inner = self.inner.borrow();
        let core = Self::find_locked(&inner, resource_id, generation)?;
        let mut state = core.state.borrow_mut();
        state.consume_count += 1;
        if read {
            state.read_count += 1;
        }
        if write {
            state.write_count += 1;
        }
        drop(state);
        self.metrics.borrow_mut().total_consumptions += 1;
        Ok(())
    }

    fn assert_release_preconditions(&self, resource_id: u64, generation: u64) {
        let inner = self.inner.borrow();
        let core = match Self::find_locked(&inner, resource_id, generation) {
            Ok(core) => core,
            Err(error) => panic!("prevalidated release is not live: {error:?}"),
        };
        let state = core.state.borrow();
        assert_eq!(
            state.descriptor.resource_generation, generation,
            "prevalidated release generation mismatch for resource {resource_id}"
        );
        assert!(
            !state.release_requested,
            "prevalidated release resource {resource_id} was already released"
        );
    }

    /// Infallible release commit for a live resource whose fallible
    /// preconditions were already validated. The caller executes this only
    /// after any native unregister step succeeded.
    fn release_core_commit(
        &self,
        resource_id: u64,
        generation: u64,
    ) -> (NativeStreamingReleaseOutcome, Rc<ResourceCore>) {
        self.sync_quarantine();
        let mut inner = self.inner.borrow_mut();
        let Some(core) = inner.resources.remove(&resource_id) else {
            panic!("prevalidated release resource {resource_id} disappeared");
        };
        {
            let state = core.state.borrow();
            assert_eq!(
                state.descriptor.resource_generation, generation,
                "prevalidated release generation mismatch for resource {resource_id}"
            );
            assert!(
                !state.release_requested,
                "prevalidated release resource {resource_id} was already released"
            );
        }
        let (kind, tensor_name, expert) = {
            let state = core.state.borrow();
            (
                state.descriptor.kind,
                state.descriptor.tensor_name.clone(),
                state.descriptor.expert,
            )
        };
        let mut was_bound = false;
        if let Some(name) = tensor_name {
            let key = Self::binding_key(kind, name, expert);
            if inner
                .bindings
                .get(&key)
                .is_some_and(|&(id, gen)| id == resource_id && gen == generation)
            {
                inner.bindings.remove(&key);
                was_bound = true;
            }
        }
        {
            let mut state = core.state.borrow_mut();
            state.release_requested = true;
            if state.bound {
                state.bound = false;
                was_bound = true;
            }
        }
        let binding_generation = if was_bound {
            let next = inner.binding_generation.saturating_add(1);
            inner.binding_generation = next;
            next
        } else {
            inner.binding_generation
        };
        if was_bound {
            let mut metrics = self.metrics.borrow_mut();
            metrics.bound_resources = metrics.bound_resources.saturating_sub(1);
            metrics.binding_generation = binding_generation;
        }
        let deferred = Rc::strong_count(&core) > 1;
        {
            let mut tracker = core.tracker.borrow_mut();
            tracker.state = NativeStreamingReleaseState::ReleaseRequested;
            tracker.deferred = deferred;
            tracker.was_deferred = deferred;
            tracker.binding_generation = binding_generation;
            tracker.was_bound = was_bound;
        }
        inner
            .released
            .insert((resource_id, generation), Rc::clone(&core.tracker));
        {
            let mut metrics = self.metrics.borrow_mut();
            if deferred {
                metrics.deferred_releases += 1;
            } else {
                metrics.immediate_releases += 1;
            }
        }
        (
            NativeStreamingReleaseOutcome {
                resource_id,
                resource_generation: generation,
                binding_generation,
                was_bound,
                deferred,
            },
            core,
        )
    }

    fn release_core(
        &self,
        resource_id: u64,
        generation: u64,
    ) -> Result<(NativeStreamingReleaseOutcome, Rc<ResourceCore>), StreamingError> {
        self.sync_quarantine();
        {
            let inner = self.inner.borrow();
            let _ = Self::find_locked(&inner, resource_id, generation)?;
        }
        Ok(self.release_core_commit(resource_id, generation))
    }

    /// Strict release used by existing R12/R13 APIs: releases an active
    /// resource and reports `NotFound` for an already released one.
    pub(crate) fn release(
        &self,
        resource_id: u64,
        generation: u64,
    ) -> Result<NativeStreamingReleaseOutcome, StreamingError> {
        let (outcome, core) = self.release_core(resource_id, generation)?;
        drop(core);
        Ok(outcome)
    }

    /// Commit a release whose fallible preconditions were validated before a
    /// native unregister. Panics only if the preflight invariant was violated;
    /// no recoverable error can remain after native state changed.
    pub(crate) fn release_prevalidated(
        &self,
        resource_id: u64,
        generation: u64,
    ) -> NativeStreamingReleaseOutcome {
        self.assert_release_preconditions(resource_id, generation);
        let (outcome, core) = self.release_core_commit(resource_id, generation);
        drop(core);
        outcome
    }

    /// Release with an exact-generation completion handle. Repeated requests
    /// for the same `(resource_id, generation)` return the same recorded
    /// outcome and the same tracker state deterministically without affecting
    /// any newer allocation reusing the id.
    pub(crate) fn release_with_completion(
        &self,
        resource_id: u64,
        generation: u64,
    ) -> Result<
        (
            NativeStreamingReleaseOutcome,
            NativeStreamingReleaseCompletion,
        ),
        StreamingError,
    > {
        if resource_id == 0 || generation == 0 {
            return Err(StreamingError::InvalidArgument(
                "resource id and generation must be nonzero".to_string(),
            ));
        }
        {
            let inner = self.inner.borrow();
            if let Some(tracker) = inner.released.get(&(resource_id, generation)) {
                let state = tracker.borrow();
                let outcome = NativeStreamingReleaseOutcome {
                    resource_id,
                    resource_generation: generation,
                    binding_generation: state.binding_generation,
                    was_bound: state.was_bound,
                    deferred: state.was_deferred,
                };
                return Ok((
                    outcome,
                    NativeStreamingReleaseCompletion::from_tracker(Rc::clone(tracker)),
                ));
            }
            if !inner.resources.contains_key(&resource_id)
                && inner.released.keys().any(|(id, _)| *id == resource_id)
            {
                return Err(StreamingError::StaleGeneration);
            }
            let _ = Self::find_locked(&inner, resource_id, generation)?;
        }
        let (outcome, core) = self.release_core(resource_id, generation)?;
        let completion = NativeStreamingReleaseCompletion::from_tracker(Rc::clone(&core.tracker));
        drop(core);
        Ok((outcome, completion))
    }

    /// Infallible completion-returning release for a prevalidated live resource.
    pub(crate) fn release_with_completion_prevalidated(
        &self,
        resource_id: u64,
        generation: u64,
    ) -> (
        NativeStreamingReleaseOutcome,
        NativeStreamingReleaseCompletion,
    ) {
        self.assert_release_preconditions(resource_id, generation);
        let (outcome, core) = self.release_core_commit(resource_id, generation);
        let completion = NativeStreamingReleaseCompletion::from_tracker(Rc::clone(&core.tracker));
        drop(core);
        (outcome, completion)
    }

    /// Obtain a completion handle for an active or already released exact
    /// `(resource_id, generation)`. A stale generation never observes a newer
    /// allocation reusing the same id.
    pub(crate) fn release_completion(
        &self,
        resource_id: u64,
        generation: u64,
    ) -> Result<NativeStreamingReleaseCompletion, StreamingError> {
        if resource_id == 0 || generation == 0 {
            return Err(StreamingError::InvalidArgument(
                "resource id and generation must be nonzero".to_string(),
            ));
        }
        let inner = self.inner.borrow();
        if let Some(tracker) = inner.released.get(&(resource_id, generation)) {
            return Ok(NativeStreamingReleaseCompletion::from_tracker(Rc::clone(
                tracker,
            )));
        }
        match inner.resources.get(&resource_id) {
            Some(core) => {
                let state = core.state.borrow();
                if state.descriptor.resource_generation != generation {
                    return Err(StreamingError::StaleGeneration);
                }
                drop(state);
                Ok(NativeStreamingReleaseCompletion::from_tracker(Rc::clone(
                    &core.tracker,
                )))
            }
            None => {
                if inner.released.keys().any(|(id, _)| *id == resource_id) {
                    Err(StreamingError::StaleGeneration)
                } else {
                    Err(StreamingError::NotFound(format!(
                        "resource_id {resource_id} generation {generation} is not tracked"
                    )))
                }
            }
        }
    }

    pub(crate) fn released_outcome(
        &self,
        resource_id: u64,
        generation: u64,
    ) -> Option<NativeStreamingReleaseOutcome> {
        let inner = self.inner.borrow();
        let tracker = inner.released.get(&(resource_id, generation))?;
        let state = tracker.borrow();
        Some(NativeStreamingReleaseOutcome {
            resource_id,
            resource_generation: generation,
            binding_generation: state.binding_generation,
            was_bound: state.was_bound,
            deferred: state.was_deferred,
        })
    }

    pub(crate) fn request_shutdown(&self) -> u32 {
        if self.is_quarantined() || safety::process_restart_required() {
            self.sync_quarantine();
            return 0;
        }
        let ids: Vec<(u64, u64)> = {
            let mut inner = self.inner.borrow_mut();
            if inner.shutdown {
                return 0;
            }
            inner.shutdown = true;
            inner
                .resources
                .iter()
                .map(|(id, core)| (*id, core.state.borrow().descriptor.resource_generation))
                .collect()
        };
        let mut released = 0u32;
        for (id, generation) in ids {
            if generation != 0 && self.release(id, generation).is_ok() {
                released += 1;
            }
        }
        let mut inner = self.inner.borrow_mut();
        inner.bindings.clear();
        inner.released.clear();
        let mut metrics = self.metrics.borrow_mut();
        metrics.bound_resources = 0;
        metrics.shutdown = true;
        drop(metrics);
        drop(inner);
        released
    }
}

/// RAII lease for shared-read or exclusive-write access to a resource.
pub struct NativeStreamingLease {
    core: Rc<ResourceCore>,
    resource_id: u64,
    resource_generation: u64,
    mode: NativeStreamingLeaseMode,
    metrics: Rc<RefCell<SharedMetrics>>,
}

impl NativeStreamingLease {
    pub fn resource_id(&self) -> u64 {
        self.resource_id
    }

    pub fn resource_generation(&self) -> u64 {
        self.resource_generation
    }

    pub fn mode(&self) -> NativeStreamingLeaseMode {
        self.mode
    }
}

impl fmt::Debug for NativeStreamingLease {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("NativeStreamingLease")
            .field("resource_id", &self.resource_id)
            .field("resource_generation", &self.resource_generation)
            .field("mode", &self.mode)
            .finish()
    }
}

impl Drop for NativeStreamingLease {
    fn drop(&mut self) {
        if safety::process_restart_required() {
            return;
        }
        {
            let mut tracker = self.core.tracker.borrow_mut();
            match self.mode {
                NativeStreamingLeaseMode::SharedRead => {
                    tracker.outstanding_read_leases =
                        tracker.outstanding_read_leases.saturating_sub(1);
                }
                NativeStreamingLeaseMode::ExclusiveWrite => {
                    tracker.outstanding_write_leases =
                        tracker.outstanding_write_leases.saturating_sub(1);
                }
            }
        }
        let mut state = self.core.state.borrow_mut();
        match self.mode {
            NativeStreamingLeaseMode::SharedRead => {
                state.active_readers = state.active_readers.saturating_sub(1);
            }
            NativeStreamingLeaseMode::ExclusiveWrite => {
                state.active_writers = state.active_writers.saturating_sub(1);
            }
        }
        drop(state);
        let mut metrics = self.metrics.borrow_mut();
        match self.mode {
            NativeStreamingLeaseMode::SharedRead => {
                metrics.active_readers = metrics.active_readers.saturating_sub(1);
            }
            NativeStreamingLeaseMode::ExclusiveWrite => {
                metrics.active_writers = metrics.active_writers.saturating_sub(1);
            }
        }
    }
}

/// RAII in-flight native operation token covering one or more resources.
pub struct NativeStreamingOperationLease {
    cores: Vec<Rc<ResourceCore>>,
    resources: Vec<NativeStreamingResourceRef>,
    metrics: Rc<RefCell<SharedMetrics>>,
    quarantined: Cell<bool>,
    completion_io: RefCell<BTreeMap<usize, (u64, u64)>>,
    completion_recorded: Cell<bool>,
}

impl NativeStreamingOperationLease {
    pub fn resources(&self) -> &[NativeStreamingResourceRef] {
        &self.resources
    }

    /// Attach custom completion-time I/O weights to a resource covered by this
    /// operation lease (used by paged-KV store/attention kernels). The counts
    /// are not applied to observations or aggregate counters until
    /// [`Self::record_completed_consumption`] proves completion. Misuse for a
    /// resource outside the lease is rejected before any accounting mutation.
    pub(crate) fn accumulate_completion_io(
        &self,
        resource_id: u64,
        resource_generation: u64,
        reads: u64,
        writes: u64,
    ) -> Result<(), StreamingError> {
        if reads == 0 && writes == 0 {
            return Ok(());
        }
        let index = self
            .resources
            .iter()
            .position(|reference| {
                reference.resource_id == resource_id
                    && reference.resource_generation == resource_generation
            })
            .ok_or_else(|| {
                StreamingError::InvalidArgument(format!(
                    "completion I/O resource {resource_id} generation {resource_generation} is not covered by operation lease"
                ))
            })?;
        let mut io = self.completion_io.borrow_mut();
        let entry = io.entry(index).or_insert((0, 0));
        entry.0 = entry.0.saturating_add(reads);
        entry.1 = entry.1.saturating_add(writes);
        Ok(())
    }

    /// Account completion-time consumption for every resource covered by this
    /// operation after its completion fence proved the work finished. This is
    /// in-flight-safe and infallible (even after release) because the lease
    /// keeps resource cores alive. Repeated calls are idempotent.
    ///
    /// When weighted paged-KV I/O was attached, those exact read/write counts
    /// are promoted; otherwise one shared-read consumption is recorded per
    /// covered resource (dense/expert kernel contract).
    pub(crate) fn record_completed_consumption(&self) {
        if self.completion_recorded.replace(true) {
            return;
        }
        let weighted = self.completion_io.borrow();
        if weighted.is_empty() {
            let mut accounted = 0u64;
            for core in &self.cores {
                let mut state = core.state.borrow_mut();
                state.consume_count = state.consume_count.saturating_add(1);
                state.read_count = state.read_count.saturating_add(1);
                accounted = accounted.saturating_add(1);
            }
            if accounted > 0 {
                let mut metrics = self.metrics.borrow_mut();
                metrics.total_consumptions = metrics.total_consumptions.saturating_add(accounted);
            }
            return;
        }
        let mut accounted_reads = 0u64;
        for (&index, &(reads, writes)) in weighted.iter() {
            let Some(core) = self.cores.get(index) else {
                continue;
            };
            let mut state = core.state.borrow_mut();
            state.consume_count = state.consume_count.saturating_add(reads);
            state.read_count = state.read_count.saturating_add(reads);
            state.write_count = state.write_count.saturating_add(writes);
            accounted_reads = accounted_reads.saturating_add(reads);
        }
        if accounted_reads > 0 {
            let mut metrics = self.metrics.borrow_mut();
            metrics.total_consumptions = metrics.total_consumptions.saturating_add(accounted_reads);
        }
    }

    pub(crate) fn quarantine(&self, failure: GpuFailure) {
        if self.quarantined.replace(true) {
            return;
        }
        for core in &self.cores {
            core.quarantined.set(true);
        }
        let mut metrics = self.metrics.borrow_mut();
        if metrics.quarantine_failure.is_none() {
            metrics.quarantine_failure = Some(failure);
            metrics.quarantine_failures = metrics.quarantine_failures.saturating_add(1);
            metrics.quarantine_resources = metrics
                .quarantine_resources
                .max(metrics.live_resources as u64);
        }
        metrics.quarantine_operations_retained =
            metrics.quarantine_operations_retained.saturating_add(1);
    }
}

impl fmt::Debug for NativeStreamingOperationLease {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("NativeStreamingOperationLease")
            .field("resources", &self.resources)
            .finish()
    }
}

impl Drop for NativeStreamingOperationLease {
    fn drop(&mut self) {
        if safety::process_restart_required() {
            return;
        }
        for core in &self.cores {
            let mut state = core.state.borrow_mut();
            state.inflight_operations = state.inflight_operations.saturating_sub(1);
            let mut tracker = core.tracker.borrow_mut();
            tracker.outstanding_operations = tracker.outstanding_operations.saturating_sub(1);
        }
        let mut metrics = self.metrics.borrow_mut();
        metrics.inflight_operations = metrics.inflight_operations.saturating_sub(1);
    }
}

impl Drop for NativeStreamingRegistry {
    fn drop(&mut self) {
        let quarantined = self.metrics.borrow().quarantine_failure.is_some()
            || safety::process_restart_required();
        if !quarantined {
            return;
        }
        let mut inner = self.inner.borrow_mut();
        let holds = std::mem::take(&mut inner.quarantined_holds);
        for core in holds {
            std::mem::forget(core);
        }
        let resources = std::mem::take(&mut inner.resources);
        for (_, core) in resources {
            std::mem::forget(core);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    struct DropProbe {
        dropped: Rc<Cell<bool>>,
    }

    impl Drop for DropProbe {
        fn drop(&mut self) {
            self.dropped.set(true);
        }
    }

    fn descriptor(
        kind: StreamingResourceKind,
        id: u64,
        generation: u64,
        immutable: bool,
    ) -> NativeStreamingResourceDescriptor {
        NativeStreamingResourceDescriptor {
            kind,
            resource_id: id,
            resource_generation: generation,
            tensor_name: Some(match kind {
                StreamingResourceKind::Dense => "blk.0.attn_q.weight".to_string(),
                StreamingResourceKind::Expert => "blk.0.ffn_gate_exps.weight".to_string(),
                StreamingResourceKind::PagedKv => "kv-block-7".to_string(),
            }),
            expert: (kind == StreamingResourceKind::Expert).then_some(3),
            layer: Some(0),
            byte_size: 4096,
            alignment: 128,
            placement: NativeStreamingPlacement::ExternalDevice,
            ownership: NativeStreamingOwnership::RuntimeOwned,
            immutable,
            device: Some(GpuDeviceId::new(1)),
        }
    }

    #[test]
    fn shared_registry_covers_dense_expert_and_paged_metadata() {
        let registry = NativeStreamingRegistry::new();
        for (kind, id) in [
            (StreamingResourceKind::Dense, 1),
            (StreamingResourceKind::Expert, 2),
            (StreamingResourceKind::PagedKv, 3),
        ] {
            let core = registry
                .register(
                    descriptor(kind, id, 1, true),
                    Box::new(id),
                    NativeBindingEvidence::default(),
                )
                .unwrap();
            let observation = core.observation();
            assert_eq!(observation.kind, kind);
            assert_eq!(
                observation.placement,
                NativeStreamingPlacement::ExternalDevice
            );
            assert_eq!(
                observation.ownership,
                NativeStreamingOwnership::RuntimeOwned
            );
            assert_eq!(observation.device, Some(GpuDeviceId::new(1)));
            if kind == StreamingResourceKind::PagedKv {
                let err = registry.bind(id, 1, 0).unwrap_err();
                assert!(matches!(err, StreamingError::Unsupported(_)));
            } else {
                let outcome = registry.bind(id, 1, 0).unwrap();
                assert_eq!(outcome.bound_count, 1);
                let obs = registry.observation(id, 1).unwrap();
                assert!(obs.bound);
                assert_eq!(obs.binding_generation, outcome.binding_generation);
            }
            let lease = registry
                .acquire_lease(id, 1, NativeStreamingLeaseMode::SharedRead)
                .unwrap();
            assert_eq!(lease.mode(), NativeStreamingLeaseMode::SharedRead);
            registry.record_consumption(id, 1, true, false).unwrap();
            assert_eq!(registry.observation(id, 1).unwrap().consume_count, 1);
            drop(lease);
            registry.release(id, 1).unwrap();
        }
        let state = registry.state();
        assert_eq!(state.live_resources, 0);
        assert_eq!(state.destroyed_resources, 3);
        assert_eq!(state.total_consumptions, 3);
    }

    #[test]
    fn bind_replacement_generations_and_id_reuse() {
        let registry = NativeStreamingRegistry::new();
        let old = registry
            .register(
                descriptor(StreamingResourceKind::Dense, 7, 1, true),
                Box::new("old"),
                NativeBindingEvidence::default(),
            )
            .unwrap();
        let bind_old = registry.bind(7, 1, 0).unwrap();
        let release_old = registry.release(7, 1).unwrap();
        assert!(release_old.was_bound);
        assert!(release_old.deferred);
        assert_eq!(
            release_old.binding_generation,
            bind_old.binding_generation + 1,
            "releasing a bound resource removes a binding and must advance the generation"
        );
        drop(old);
        // Re-register with a new generation after release; stale generation
        // remains rejected.
        registry
            .register(
                descriptor(StreamingResourceKind::Dense, 7, 2, true),
                Box::new("new"),
                NativeBindingEvidence::default(),
            )
            .unwrap();
        assert!(matches!(
            registry.observation(7, 1),
            Err(StreamingError::StaleGeneration | StreamingError::NotFound(_))
        ));
        assert!(matches!(
            registry.bind(7, 1, release_old.binding_generation),
            Err(StreamingError::StaleGeneration | StreamingError::NotFound(_))
        ));
        let bind_new = registry.bind(7, 2, release_old.binding_generation).unwrap();
        assert_eq!(
            bind_new.binding_generation,
            release_old.binding_generation + 1
        );
        assert!(matches!(
            registry.bind(7, 2, bind_old.binding_generation),
            Err(StreamingError::StaleGeneration)
        ));
        assert!(matches!(
            registry.bind(7, 2, release_old.binding_generation),
            Err(StreamingError::StaleGeneration)
        ));

        // Binding a second resource to the same tensor replaces the first.
        registry
            .register(
                descriptor(StreamingResourceKind::Dense, 8, 1, true),
                Box::new("replacement"),
                NativeBindingEvidence::default(),
            )
            .unwrap();
        let replaced = registry.bind(8, 1, bind_new.binding_generation).unwrap();
        assert_eq!(replaced.replaced_count, 1);
        assert!(!registry.observation(7, 2).unwrap().bound);
        assert!(registry.observation(8, 1).unwrap().bound);
        assert!(matches!(
            registry.unbind(7, 2, 0),
            Err(StreamingError::NotBound(_))
        ));
        registry.unbind(8, 1, replaced.binding_generation).unwrap();
        registry.release(7, 2).unwrap();
        registry.release(8, 1).unwrap();
    }

    #[test]
    fn read_leases_allow_multiple_readers_and_exclude_mutation() {
        let registry = NativeStreamingRegistry::new();
        registry
            .register(
                descriptor(StreamingResourceKind::Dense, 11, 1, false),
                Box::new("mutable"),
                NativeBindingEvidence::default(),
            )
            .unwrap();
        let read1 = registry
            .acquire_lease(11, 1, NativeStreamingLeaseMode::SharedRead)
            .unwrap();
        let read2 = registry
            .acquire_lease(11, 1, NativeStreamingLeaseMode::SharedRead)
            .unwrap();
        assert_eq!(registry.observation(11, 1).unwrap().active_readers, 2);
        assert!(matches!(
            registry.acquire_lease(11, 1, NativeStreamingLeaseMode::ExclusiveWrite),
            Err(StreamingError::Conflict(_))
        ));
        drop(read1);
        drop(read2);
        let write = registry
            .acquire_lease(11, 1, NativeStreamingLeaseMode::ExclusiveWrite)
            .unwrap();
        assert!(matches!(
            registry.acquire_lease(11, 1, NativeStreamingLeaseMode::SharedRead),
            Err(StreamingError::Conflict(_))
        ));
        drop(write);
        registry.release(11, 1).unwrap();
        let immutable = registry
            .register(
                descriptor(StreamingResourceKind::Dense, 12, 1, true),
                Box::new("immutable"),
                NativeBindingEvidence::default(),
            )
            .unwrap();
        let _ = immutable;
        assert!(matches!(
            registry.acquire_lease(12, 1, NativeStreamingLeaseMode::ExclusiveWrite),
            Err(StreamingError::Unsupported(_))
        ));
        registry.release(12, 1).unwrap();
    }

    #[test]
    fn release_while_inflight_defers_destruction_until_lease_drop() {
        let registry = NativeStreamingRegistry::new();
        let dropped = Rc::new(Cell::new(false));
        registry
            .register(
                descriptor(StreamingResourceKind::Dense, 21, 1, true),
                Box::new(DropProbe {
                    dropped: Rc::clone(&dropped),
                }),
                NativeBindingEvidence::default(),
            )
            .unwrap();
        let operation = registry
            .begin_operation(&[NativeStreamingResourceRef::new(21, 1)])
            .unwrap();
        assert_eq!(registry.state().inflight_operations, 1);
        assert_eq!(registry.observation(21, 1).unwrap().inflight_operations, 1);
        let outcome = registry.release(21, 1).unwrap();
        assert!(outcome.deferred);
        assert!(
            !dropped.get(),
            "payload must stay alive while operation is in flight"
        );
        assert_eq!(registry.state().deferred_releases, 1);
        assert_eq!(registry.state().destroyed_resources, 0);
        assert!(matches!(
            registry.observation(21, 1),
            Err(StreamingError::NotFound(_))
        ));
        assert!(matches!(
            registry.begin_operation(&[NativeStreamingResourceRef::new(21, 1)]),
            Err(StreamingError::NotFound(_))
        ));
        drop(operation);
        assert!(dropped.get(), "payload drops after last in-flight lease");
        assert_eq!(registry.state().destroyed_resources, 1);
        assert_eq!(registry.state().inflight_operations, 0);
    }

    #[test]
    fn expert_group_binding_is_atomic_and_per_expert_slot() {
        let registry = NativeStreamingRegistry::new();
        let mut desc_a = descriptor(StreamingResourceKind::Expert, 101, 1, true);
        desc_a.expert = Some(0);
        let mut desc_b = descriptor(StreamingResourceKind::Expert, 102, 1, true);
        desc_b.expert = Some(1);
        registry
            .register(desc_a, Box::new("e0"), NativeBindingEvidence::default())
            .unwrap();
        registry
            .register(desc_b, Box::new("e1"), NativeBindingEvidence::default())
            .unwrap();
        let refs = [
            NativeStreamingResourceRef::new(101, 1),
            NativeStreamingResourceRef::new(102, 1),
        ];
        let outcome = registry.bind_group(&refs, 0).unwrap();
        assert_eq!(outcome.bound_count, 2);
        assert_eq!(outcome.replaced_count, 0);
        assert!(registry.observation(101, 1).unwrap().bound);
        assert!(registry.observation(102, 1).unwrap().bound);
        assert_eq!(registry.state().bound_resources, 2);

        // A failing group must not partially bind a third resource/change the
        // existing group or generation.
        let mut desc_c = descriptor(StreamingResourceKind::Expert, 103, 1, true);
        desc_c.expert = Some(2);
        registry
            .register(desc_c, Box::new("e2"), NativeBindingEvidence::default())
            .unwrap();
        let before_generation = outcome.binding_generation;
        let bad = [
            NativeStreamingResourceRef::new(103, 1),
            NativeStreamingResourceRef::new(999, 1),
        ];
        assert!(registry.bind_group(&bad, before_generation).is_err());
        assert!(!registry.observation(103, 1).unwrap().bound);
        assert_eq!(registry.state().binding_generation, before_generation);
        assert_eq!(registry.state().bound_resources, 2);
        assert!(registry.observation(101, 1).unwrap().bound);
        assert!(registry.observation(102, 1).unwrap().bound);

        // Replace expert 1, add expert 2 and atomically remove the old expert 0
        // through the tensor-scoped replacing group API.
        let mut desc_b2 = descriptor(StreamingResourceKind::Expert, 104, 1, true);
        desc_b2.expert = Some(1);
        registry
            .register(desc_b2, Box::new("e1-v2"), NativeBindingEvidence::default())
            .unwrap();
        let replace = [
            NativeStreamingResourceRef::new(104, 1),
            NativeStreamingResourceRef::new(103, 1),
        ];
        let outcome2 = registry
            .bind_expert_group_replacing("blk.0.ffn_gate_exps.weight", &replace, before_generation)
            .unwrap();
        assert_eq!(outcome2.bound_count, 2);
        assert_eq!(outcome2.replaced_count, 1);
        assert_eq!(outcome2.removed_count, 1);
        assert!(!registry.observation(102, 1).unwrap().bound);
        assert!(!registry.observation(101, 1).unwrap().bound);
        assert!(registry.observation(104, 1).unwrap().bound);
        assert!(registry.observation(103, 1).unwrap().bound);
        assert_eq!(registry.state().bound_resources, 2);

        // Unbind group validation is atomic.
        let bad_unbind = [
            NativeStreamingResourceRef::new(104, 1),
            NativeStreamingResourceRef::new(102, 1),
        ];
        assert!(registry
            .unbind_group(&bad_unbind, outcome2.binding_generation)
            .is_err());
        assert!(registry.observation(104, 1).unwrap().bound);
        let removed = registry
            .unbind_group(&replace, outcome2.binding_generation)
            .unwrap();
        assert_eq!(removed.removed_count, 2);
        assert_eq!(registry.state().bound_resources, 0);
        registry.request_shutdown();
    }

    #[test]
    fn immediate_release_and_shutdown_release_live_resources() {
        let registry = NativeStreamingRegistry::new();
        for id in 31..=33 {
            registry
                .register(
                    descriptor(StreamingResourceKind::Dense, id, 1, true),
                    Box::new(id),
                    NativeBindingEvidence::default(),
                )
                .unwrap();
            registry.bind(id, 1, 0).unwrap();
        }
        let state_before = registry.state();
        assert_eq!(state_before.live_resources, 3);
        assert_eq!(state_before.bound_resources, 1);
        let released = registry.request_shutdown();
        assert_eq!(released, 3);
        let state_after = registry.state();
        assert_eq!(state_after.live_resources, 0);
        assert_eq!(state_after.bound_resources, 0);
        assert_eq!(state_after.immediate_releases, 3);
        assert_eq!(state_after.destroyed_resources, 3);
        assert!(state_after.shutdown);
        assert!(matches!(
            registry.register(
                descriptor(StreamingResourceKind::Dense, 34, 1, true),
                Box::new(34),
                NativeBindingEvidence::default(),
            ),
            Err(StreamingError::Native { .. })
        ));
    }

    #[test]
    fn release_completion_tracks_immediate_deferred_and_repeated_release() {
        let registry = NativeStreamingRegistry::new();
        registry
            .register(
                descriptor(StreamingResourceKind::Dense, 201, 1, true),
                Box::new("immediate"),
                NativeBindingEvidence::default(),
            )
            .unwrap();
        let (outcome, completion) = registry.release_with_completion(201, 1).unwrap();
        assert!(!outcome.deferred);
        let observation = completion.query();
        assert_eq!(observation.state, NativeStreamingReleaseState::Destroyed);
        assert!(observation.release_requested && observation.retired && observation.destroyed);
        assert!(!observation.deferred);
        assert_eq!(
            observation.contract_version,
            NATIVE_STREAMING_RELEASE_COMPLETION_CONTRACT_VERSION
        );
        assert_eq!(completion.resource_id(), 201);
        assert_eq!(completion.resource_generation(), 1);
        completion.wait_timeout(Duration::from_secs(1)).unwrap();
        assert!(completion.is_destroyed());
        // Repeated release/query is deterministic and does not create a new
        // state transition.
        let (again, completion2) = registry.release_with_completion(201, 1).unwrap();
        assert_eq!(again, outcome);
        assert_eq!(completion2.query(), observation);
        let by_handle = registry.release_completion(201, 1).unwrap();
        assert_eq!(by_handle.query(), observation);

        // Outstanding read lease keeps the exact payload retired but alive.
        let state_probe = Rc::new(Cell::new(false));
        struct Probe {
            flag: Rc<Cell<bool>>,
        }
        impl Drop for Probe {
            fn drop(&mut self) {
                self.flag.set(true);
            }
        }
        registry
            .register(
                descriptor(StreamingResourceKind::Dense, 202, 1, true),
                Box::new(Probe {
                    flag: Rc::clone(&state_probe),
                }),
                NativeBindingEvidence::default(),
            )
            .unwrap();
        let lease = registry
            .acquire_lease(202, 1, NativeStreamingLeaseMode::SharedRead)
            .unwrap();
        let (outcome, completion) = registry.release_with_completion(202, 1).unwrap();
        assert!(outcome.deferred);
        let waiting = completion.query();
        assert_eq!(waiting.state, NativeStreamingReleaseState::ReleaseRequested);
        assert!(waiting.release_requested && waiting.retired && !waiting.destroyed);
        assert!(waiting.deferred);
        assert_eq!(waiting.outstanding_read_leases, 1);
        assert!(!state_probe.get());
        assert!(matches!(
            completion.wait_timeout(Duration::from_millis(5)),
            Err(GpuError::NotReady(_))
        ));
        assert_eq!(registry.release_with_completion(202, 1).unwrap().0, outcome);
        drop(lease);
        assert!(state_probe.get());
        let done = completion.wait_timeout(Duration::from_secs(1)).unwrap();
        assert_eq!(done.state, NativeStreamingReleaseState::Destroyed);
        assert_eq!(done.outstanding_read_leases, 0);
    }

    #[test]
    fn deferred_release_wait_timeout_rejects_overflowing_duration() {
        let registry = NativeStreamingRegistry::new();
        registry
            .register(
                descriptor(StreamingResourceKind::Dense, 203, 1, true),
                Box::new("overflow"),
                NativeBindingEvidence::default(),
            )
            .unwrap();
        let (_, completion) = registry.release_with_completion(203, 1).unwrap();
        assert!(completion.is_destroyed());
        assert!(matches!(
            completion.wait_timeout(Duration::MAX),
            Err(GpuError::InvalidArgument(_))
        ));
        assert!(completion.is_destroyed());
    }

    #[test]
    fn release_completion_tracks_operation_leases_and_retained_references() {
        let registry = NativeStreamingRegistry::new();
        registry
            .register(
                descriptor(StreamingResourceKind::PagedKv, 301, 1, true),
                Box::new("paged"),
                NativeBindingEvidence::default(),
            )
            .unwrap();
        let op = registry
            .begin_operation(&[NativeStreamingResourceRef::new(301, 1)])
            .unwrap();
        let retention_a = registry.retention(301, 1).unwrap();
        let retention_b = retention_a.clone();
        let (outcome, completion) = registry.release_with_completion(301, 1).unwrap();
        assert!(outcome.deferred);
        let waiting = completion.query();
        assert_eq!(waiting.state, NativeStreamingReleaseState::ReleaseRequested);
        assert_eq!(waiting.outstanding_operations, 1);
        assert_eq!(waiting.outstanding_retained_references, 2);
        assert_eq!(waiting.outstanding_read_leases, 0);
        assert_eq!(waiting.outstanding_write_leases, 0);
        drop(op);
        assert_eq!(completion.query().outstanding_operations, 0);
        assert_eq!(
            completion.query().state,
            NativeStreamingReleaseState::ReleaseRequested
        );
        drop(retention_a);
        assert_eq!(completion.query().outstanding_retained_references, 1);
        assert!(!completion.is_destroyed());
        drop(retention_b);
        assert!(completion.is_destroyed());
        assert_eq!(completion.query().outstanding_retained_references, 0);
    }

    #[test]
    fn release_completion_exact_generation_and_aba_protection() {
        let registry = NativeStreamingRegistry::new();
        registry
            .register(
                descriptor(StreamingResourceKind::Dense, 401, 1, true),
                Box::new("gen1"),
                NativeBindingEvidence::default(),
            )
            .unwrap();
        let (outcome1, completion1) = registry.release_with_completion(401, 1).unwrap();
        assert!(!outcome1.deferred && completion1.is_destroyed());
        let before = completion1.query();

        // New allocation reuses the id with generation 2.
        registry
            .register(
                descriptor(StreamingResourceKind::Dense, 401, 2, true),
                Box::new("gen2"),
                NativeBindingEvidence::default(),
            )
            .unwrap();
        // Old handle/handle lookup still observe only the exact old generation.
        assert_eq!(completion1.query(), before);
        assert_eq!(registry.release_completion(401, 1).unwrap().query(), before);
        assert!(matches!(
            registry.release_completion(401, 99),
            Err(StreamingError::StaleGeneration)
        ));
        assert_eq!(
            registry.release_with_completion(401, 1).unwrap().0,
            outcome1
        );
        // The newer generation remains active after the repeated old request.
        let obs = registry.observation(401, 2).unwrap();
        assert_eq!(obs.resource_generation, 2);
        assert!(!obs.release_requested);

        let (outcome2, completion2) = registry.release_with_completion(401, 2).unwrap();
        assert!(!outcome2.deferred);
        assert!(completion2.is_destroyed());
        assert_ne!(completion2.query().resource_generation, 1);
        assert_eq!(completion1.query(), before);
    }

    #[test]
    fn register_rejects_reusing_released_same_generation() {
        let registry = NativeStreamingRegistry::new();
        registry
            .register(
                descriptor(StreamingResourceKind::Dense, 451, 1, true),
                Box::new("old"),
                NativeBindingEvidence::default(),
            )
            .unwrap();
        let lease = registry
            .acquire_lease(451, 1, NativeStreamingLeaseMode::SharedRead)
            .unwrap();
        let (_, completion) = registry.release_with_completion(451, 1).unwrap();
        assert!(completion.query().deferred);
        let error = registry
            .register(
                descriptor(StreamingResourceKind::Dense, 451, 1, true),
                Box::new("shadow"),
                NativeBindingEvidence::default(),
            )
            .unwrap_err();
        assert!(matches!(error, StreamingError::Duplicate(_)), "{error:?}");
        drop(lease);
        assert!(completion.is_destroyed());
        // Fresh generation remains accepted, and old completion never observes it.
        registry
            .register(
                descriptor(StreamingResourceKind::Dense, 451, 2, true),
                Box::new("new"),
                NativeBindingEvidence::default(),
            )
            .unwrap();
        assert_eq!(completion.query().resource_generation, 1);
        assert!(completion.is_destroyed());
        assert_eq!(registry.observation(451, 2).unwrap().resource_generation, 2);
    }

    #[test]
    fn operation_lease_quarantine_is_idempotent_and_updates_resource_safety() {
        let registry = NativeStreamingRegistry::new();
        registry
            .register(
                descriptor(StreamingResourceKind::Dense, 501, 1, true),
                Box::new("quarantine probe"),
                NativeBindingEvidence::default(),
            )
            .unwrap();
        let lease = registry
            .begin_operation(&[NativeStreamingResourceRef::new(501, 1)])
            .unwrap();
        let failure = safety::new_failure(
            crate::gpu::safety::GpuFailureCause::Unknown,
            safety::GpuFailureSource::GgmlBackend,
            "operation lease quarantine",
        );
        lease.quarantine(failure.clone());
        lease.quarantine(failure.clone());
        let safety = registry.safety_observation();
        assert_eq!(safety.health, GpuScopeHealth::Quarantined);
        assert_eq!(safety.retained_operations, 1);
        assert_eq!(safety.counters.operations_retained, 1);
        assert_eq!(safety.counters.failures_observed, 1);
        assert!(safety.quarantined_resources >= 1);
        let resource = registry.resource_safety(501, 1).unwrap();
        assert!(resource.quarantined);
        assert_eq!(resource.fault_epoch, failure.fault_epoch);
        assert_eq!(resource.failure.as_ref(), Some(&failure));
    }

    #[test]
    fn process_latch_quarantines_streaming_resource_observation_in_child() {
        if std::env::var_os("FORGE_R15_STREAMING_LATCH_CHILD").is_none() {
            let exe = std::env::current_exe().expect("test exe");
            let status = std::process::Command::new(exe)
                .args([
                    "--exact",
                    "native_streaming::tests::process_latch_quarantines_streaming_resource_observation_in_child",
                    "--nocapture",
                ])
                .env("FORGE_R15_STREAMING_LATCH_CHILD", "1")
                .status()
                .expect("spawn child");
            assert!(
                status.success(),
                "child streaming latch test failed: {status}"
            );
            return;
        }
        let registry = NativeStreamingRegistry::new();
        registry
            .register(
                descriptor(StreamingResourceKind::PagedKv, 502, 1, true),
                Box::new("process latch probe"),
                NativeBindingEvidence::default(),
            )
            .unwrap();
        let failure = safety::new_failure(
            crate::gpu::safety::GpuFailureCause::CudaDriver { code: 700 },
            safety::GpuFailureSource::CudaDriver,
            "process latch streaming resource",
        );
        assert!(safety::latch_process(&failure, 1, 1));
        let resource = registry.resource_safety(502, 1).unwrap();
        assert!(resource.quarantined);
        assert_eq!(resource.fault_epoch, failure.fault_epoch);
        assert_eq!(resource.failure.as_ref(), Some(&failure));
        let safety = registry.safety_observation();
        assert_eq!(safety.health, GpuScopeHealth::Quarantined);
        assert!(safety.quarantined_resources >= 1);
        assert!(!safety.can_accept_work);
        assert!(!safety.can_shutdown);
    }

    #[test]
    fn quarantined_registry_rejects_registration_and_binding_mutations() {
        let registry = NativeStreamingRegistry::new();
        registry
            .register(
                descriptor(StreamingResourceKind::Dense, 601, 1, true),
                Box::new("bound"),
                NativeBindingEvidence::default(),
            )
            .unwrap();
        let bind = registry.bind(601, 1, 0).unwrap();
        let lease = registry
            .begin_operation(&[NativeStreamingResourceRef::new(601, 1)])
            .unwrap();
        let failure = safety::new_failure(
            safety::GpuFailureCause::Unknown,
            safety::GpuFailureSource::Unknown,
            "registry quarantine admission probe",
        );
        lease.quarantine(failure);
        assert_eq!(
            registry.safety_observation().health,
            GpuScopeHealth::Quarantined
        );

        let error = registry
            .register(
                descriptor(StreamingResourceKind::Dense, 602, 1, true),
                Box::new("rejected"),
                NativeBindingEvidence::default(),
            )
            .unwrap_err();
        assert!(matches!(error, StreamingError::Busy), "{error:?}");
        let error = registry.bind(601, 1, bind.binding_generation).unwrap_err();
        assert!(matches!(error, StreamingError::Busy), "{error:?}");
        let error = registry
            .unbind_group(
                &[NativeStreamingResourceRef::new(601, 1)],
                bind.binding_generation,
            )
            .unwrap_err();
        assert!(matches!(error, StreamingError::Busy), "{error:?}");
        assert_eq!(registry.state().live_resources, 1);
        assert_eq!(registry.state().bound_resources, 1);

        // Release remains permitted for retiring already-owned resources.
        let released = registry.release(601, 1).unwrap();
        assert!(released.was_bound);
        assert!(released.deferred);
        drop(lease);
    }

    #[test]
    fn prevalidated_release_commits_fallible_preconditions_without_post_mutation_failure() {
        let registry = NativeStreamingRegistry::new();
        registry
            .register(
                descriptor(StreamingResourceKind::Dense, 611, 1, true),
                Box::new("bound release"),
                NativeBindingEvidence::default(),
            )
            .unwrap();
        let bind = registry.bind(611, 1, 0).unwrap();
        let outcome = registry.release_prevalidated(611, 1);
        assert!(outcome.was_bound);
        assert_eq!(outcome.binding_generation, bind.binding_generation + 1);
        assert_eq!(registry.state().live_resources, 0);
        assert_eq!(
            registry.state().binding_generation,
            bind.binding_generation + 1
        );
        assert!(matches!(
            registry.observation(611, 1),
            Err(StreamingError::NotFound(_))
        ));

        registry
            .register(
                descriptor(StreamingResourceKind::Dense, 612, 1, true),
                Box::new("immediate release"),
                NativeBindingEvidence::default(),
            )
            .unwrap();
        let (outcome, completion) = registry.release_with_completion_prevalidated(612, 1);
        assert!(!outcome.was_bound);
        assert!(!outcome.deferred);
        assert!(completion.is_destroyed());
        assert_eq!(registry.state().live_resources, 0);
    }
}
