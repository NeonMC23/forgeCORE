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

use crate::gpu::GpuDeviceId;
use crate::streaming::{StreamingBindOutcome, StreamingError, StreamingResourceKind};
use std::any::Any;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::fmt;
use std::rc::Rc;

/// Version of the shared native streaming resource lifecycle contract.
pub const NATIVE_STREAMING_RESOURCE_CONTRACT_VERSION: u32 = 1;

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
}

pub(crate) struct ResourceCore {
    state: RefCell<ResourceState>,
    payload: RefCell<Option<Box<dyn Any>>>,
    metrics: Rc<RefCell<SharedMetrics>>,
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
        NativeStreamingRetention {
            _core: Rc::clone(self),
        }
    }
}

impl Drop for ResourceCore {
    fn drop(&mut self) {
        // Drop the domain payload before accounting for destroyed resources.
        self.payload.borrow_mut().take();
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
#[derive(Debug, Clone)]
pub(crate) struct NativeStreamingRetention {
    _core: Rc<ResourceCore>,
}

type StreamingBindingKey = (StreamingResourceKindKey, String, Option<u32>);
type StreamingBindingRef = (u64, u64);

struct RegistryInner {
    resources: BTreeMap<u64, Rc<ResourceCore>>,
    bindings: BTreeMap<StreamingBindingKey, StreamingBindingRef>,
    binding_generation: u64,
    shutdown: bool,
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
                binding_generation: 0,
                shutdown: false,
            }),
            metrics: Rc::new(RefCell::new(SharedMetrics::default())),
        }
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

    pub(crate) fn register(
        &self,
        descriptor: NativeStreamingResourceDescriptor,
        payload: Box<dyn Any>,
        evidence: NativeBindingEvidence,
    ) -> Result<Rc<ResourceCore>, StreamingError> {
        Self::validate_descriptor(&descriptor)?;
        let mut inner = self.inner.borrow_mut();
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
        let resource_id = descriptor.resource_id;
        let core = Rc::new(ResourceCore {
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
        });
        inner.resources.insert(resource_id, Rc::clone(&core));
        self.metrics.borrow_mut().live_resources += 1;
        Ok(core)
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
        let mut seen_experts = BTreeMap::new();
        let mut prepared = Vec::with_capacity(resources.len());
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
            prepared.push((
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
        let new_generation = inner.binding_generation.saturating_add(1);
        let mut replaced_count = 0u64;
        let mut removed_count = 0u64;
        let mut new_bound = 0u32;
        for (key, (old_id, old_gen)) in &existing {
            let same = prepared.iter().any(|(new_key, new_id, new_gen, _)| {
                new_key == key && new_id == old_id && new_gen == old_gen
            });
            if same {
                continue;
            }
            let same_expert_replacement = prepared.iter().any(|(new_key, _, _, _)| new_key == key);
            if let Some(old_core) = inner.resources.get(old_id) {
                let mut old_state = old_core.state.borrow_mut();
                if old_state.descriptor.resource_generation == *old_gen && old_state.bound {
                    old_state.bound = false;
                }
            }
            if same_expert_replacement {
                replaced_count += 1;
            } else {
                removed_count += 1;
            }
        }
        for (key, resource_id, generation, core) in &prepared {
            let previous = inner.bindings.get(key).copied();
            let same = previous
                .is_some_and(|(old_id, old_gen)| old_id == *resource_id && old_gen == *generation);
            {
                let mut state = core.state.borrow_mut();
                state.bound = true;
                state.binding_generation = new_generation;
            }
            if !same {
                new_bound += 1;
            }
            inner
                .bindings
                .insert(key.clone(), (*resource_id, *generation));
        }
        let new_keys: BTreeMap<_, _> = prepared
            .iter()
            .map(|(key, _, _, _)| (key.clone(), ()))
            .collect();
        for (key, _) in &existing {
            if !new_keys.contains_key(key) {
                inner.bindings.remove(key);
            }
        }
        inner.binding_generation = new_generation;
        {
            let mut metrics = self.metrics.borrow_mut();
            metrics.binding_generation = new_generation;
            metrics.bound_resources = metrics
                .bound_resources
                .saturating_sub(replaced_count as u32)
                .saturating_sub(removed_count as u32)
                .saturating_add(new_bound);
        }
        Ok(StreamingBindOutcome {
            binding_generation: new_generation,
            bound_count: prepared.len() as u64,
            replaced_count,
            removed_count,
            copied_bytes: 0,
            released_bytes: 0,
        })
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

    /// Atomically validate and unbind a group of resources. Previous binding
    /// state is untouched if any member is stale or not bound.
    pub(crate) fn unbind_group(
        &self,
        resources: &[NativeStreamingResourceRef],
        expected_binding_generation: u64,
    ) -> Result<StreamingBindOutcome, StreamingError> {
        if resources.is_empty() {
            return Err(StreamingError::InvalidArgument(
                "unbind group must not be empty".to_string(),
            ));
        }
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
            prepared.push((key, core));
        }
        let new_generation = inner.binding_generation.saturating_add(1);
        for (key, core) in &prepared {
            inner.bindings.remove(key);
            core.state.borrow_mut().bound = false;
        }
        inner.binding_generation = new_generation;
        {
            let mut metrics = self.metrics.borrow_mut();
            metrics.binding_generation = new_generation;
            metrics.bound_resources = metrics
                .bound_resources
                .saturating_sub(prepared.len() as u32);
        }
        Ok(StreamingBindOutcome {
            binding_generation: new_generation,
            bound_count: 0,
            replaced_count: 0,
            removed_count: prepared.len() as u64,
            copied_bytes: 0,
            released_bytes: 0,
        })
    }

    pub(crate) fn acquire_lease(
        &self,
        resource_id: u64,
        generation: u64,
        mode: NativeStreamingLeaseMode,
    ) -> Result<NativeStreamingLease, StreamingError> {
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
        }
        self.metrics.borrow_mut().inflight_operations += 1;
        Ok(NativeStreamingOperationLease {
            cores,
            resources: resources.to_vec(),
            metrics: Rc::clone(&self.metrics),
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

    /// Add native paged-KV I/O counts. `reads` increments both `read_count`
    /// and the aggregate consumption count; `writes` increments `write_count`.
    pub(crate) fn record_io(
        &self,
        resource_id: u64,
        generation: u64,
        reads: u64,
        writes: u64,
    ) -> Result<(), StreamingError> {
        if reads == 0 && writes == 0 {
            return Ok(());
        }
        let inner = self.inner.borrow();
        let core = Self::find_locked(&inner, resource_id, generation)?;
        {
            let mut state = core.state.borrow_mut();
            state.consume_count += reads;
            state.read_count += reads;
            state.write_count += writes;
        }
        self.metrics.borrow_mut().total_consumptions += reads;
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

    fn release_core(
        &self,
        resource_id: u64,
        generation: u64,
    ) -> Result<(NativeStreamingReleaseOutcome, Rc<ResourceCore>), StreamingError> {
        let mut inner = self.inner.borrow_mut();
        {
            let core = Self::find_locked(&inner, resource_id, generation)?;
            let async_ready = core.state.borrow().inflight_operations == 0;
            let _ = async_ready;
        }
        let Some(core) = inner.resources.remove(&resource_id) else {
            return Err(StreamingError::NotFound(format!(
                "resource_id {resource_id}"
            )));
        };
        if core.state.borrow().descriptor.resource_generation != generation {
            // Restore is impossible if generation mismatched; validate before
            // removal to keep lookup failures side-effect free.
            inner.resources.insert(resource_id, Rc::clone(&core));
            return Err(StreamingError::StaleGeneration);
        }
        let kind = core.state.borrow().descriptor.kind;
        let tensor_name = core.state.borrow().descriptor.tensor_name.clone();
        let expert = core.state.borrow().descriptor.expert;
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
        if was_bound {
            let mut metrics = self.metrics.borrow_mut();
            metrics.bound_resources = metrics.bound_resources.saturating_sub(1);
        }
        let binding_generation = inner.binding_generation;
        let deferred = Rc::strong_count(&core) > 1;
        {
            let mut metrics = self.metrics.borrow_mut();
            if deferred {
                metrics.deferred_releases += 1;
            } else {
                metrics.immediate_releases += 1;
            }
        }
        Ok((
            NativeStreamingReleaseOutcome {
                resource_id,
                resource_generation: generation,
                binding_generation,
                was_bound,
                deferred,
            },
            core,
        ))
    }

    pub(crate) fn release(
        &self,
        resource_id: u64,
        generation: u64,
    ) -> Result<NativeStreamingReleaseOutcome, StreamingError> {
        let (outcome, core) = self.release_core(resource_id, generation)?;
        drop(core);
        Ok(outcome)
    }

    pub(crate) fn request_shutdown(&self) -> u32 {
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
}

impl NativeStreamingOperationLease {
    pub fn resources(&self) -> &[NativeStreamingResourceRef] {
        &self.resources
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
        for core in &self.cores {
            let mut state = core.state.borrow_mut();
            state.inflight_operations = state.inflight_operations.saturating_sub(1);
        }
        let mut metrics = self.metrics.borrow_mut();
        metrics.inflight_operations = metrics.inflight_operations.saturating_sub(1);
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
            registry.bind(7, 1, bind_old.binding_generation),
            Err(StreamingError::StaleGeneration | StreamingError::NotFound(_))
        ));
        let bind_new = registry.bind(7, 2, bind_old.binding_generation).unwrap();
        assert_eq!(bind_new.binding_generation, bind_old.binding_generation + 1);
        assert!(matches!(
            registry.bind(7, 2, bind_old.binding_generation),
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
}
