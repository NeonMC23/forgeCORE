//! Raw C ABI bridge to the provider-neutral GPU runtime in `native/gpu_runtime`.
//!
//! This is the low-level FFI layer used by `forge-core::gpu`. Handles are
//! runtime-minted opaque `u64` identifiers; no CUDA types or symbols cross
//! this boundary. The safe Rust API lives in `forge-core`.

#![allow(non_camel_case_types)]

use std::os::raw::{c_char, c_int, c_void};

pub const FGPU_RUNTIME_CONTRACT_VERSION: u32 = 1;

// Status codes.
pub const FGPU_OK: c_int = 0;
pub const FGPU_PENDING: c_int = 1;
pub const FGPU_INVALID_ARGUMENT: c_int = -1;
pub const FGPU_NOT_FOUND: c_int = -2;
pub const FGPU_STALE_GENERATION: c_int = -3;
pub const FGPU_UNSUPPORTED: c_int = -4;
pub const FGPU_DEVICE_UNAVAILABLE: c_int = -5;
pub const FGPU_DEVICE_NOT_INITIALIZED: c_int = -6;
pub const FGPU_OUT_OF_MEMORY: c_int = -7;
pub const FGPU_BUSY: c_int = -8;
pub const FGPU_NOT_HOST_ACCESSIBLE: c_int = -9;
pub const FGPU_NOT_DEVICE_ACCESSIBLE: c_int = -10;
pub const FGPU_MISALIGNED: c_int = -11;
pub const FGPU_SIZE_MISMATCH: c_int = -12;
pub const FGPU_CUDA_ERROR: c_int = -13;
pub const FGPU_INTERNAL: c_int = -14;
pub const FGPU_NOT_READY: c_int = -15;
pub const FGPU_CANCELLATION_UNSUPPORTED: c_int = -16;
pub const FGPU_ALREADY_RELEASED: c_int = -17;
pub const FGPU_INVALID_STATE: c_int = -18;

// Backends.
pub const FGPU_BACKEND_CPU: u32 = 0;
pub const FGPU_BACKEND_CUDA: u32 = 1;

// Device kinds.
pub const FGPU_DEVICE_CPU: u32 = 1;
pub const FGPU_DEVICE_GPU: u32 = 2;
pub const FGPU_DEVICE_IGPU: u32 = 3;
pub const FGPU_DEVICE_ACCELERATOR: u32 = 4;

// Device states.
pub const FGPU_DEVICE_STATE_DISCOVERED: u32 = 1;
pub const FGPU_DEVICE_STATE_INITIALIZED: u32 = 2;
pub const FGPU_DEVICE_STATE_AVAILABLE: u32 = 3;
pub const FGPU_DEVICE_STATE_UNAVAILABLE: u32 = 4;
pub const FGPU_DEVICE_STATE_FAULTED: u32 = 5;

// Memory kinds.
pub const FGPU_MEMORY_HOST_PAGEABLE: u32 = 1;
pub const FGPU_MEMORY_HOST_PINNED: u32 = 2;
pub const FGPU_MEMORY_DEVICE_LOCAL: u32 = 3;
pub const FGPU_MEMORY_PEER_DEVICE: u32 = 4;

// Access modes.
pub const FGPU_ACCESS_READ_ONLY: u32 = 1;
pub const FGPU_ACCESS_READ_WRITE: u32 = 2;

// Ownership.
pub const FGPU_OWNED: u32 = 1;
pub const FGPU_EXTERNAL_REGISTERED: u32 = 2;

// Stream kinds and states.
pub const FGPU_STREAM_DEFAULT: u32 = 0;
pub const FGPU_STREAM_COMPUTE: u32 = 1;
pub const FGPU_STREAM_TRANSFER: u32 = 2;
pub const FGPU_STREAM_LIVE: u32 = 1;
pub const FGPU_STREAM_RELEASING: u32 = 2;
pub const FGPU_STREAM_RELEASED: u32 = 3;

// Transfer directions.
pub const FGPU_DIRECTION_H2D: u32 = 1;
pub const FGPU_DIRECTION_D2H: u32 = 2;
pub const FGPU_DIRECTION_D2D: u32 = 3;
pub const FGPU_DIRECTION_H2H: u32 = 4;

// Lease modes.
pub const FGPU_LEASE_SHARED_READ: u32 = 1;
pub const FGPU_LEASE_EXCLUSIVE_WRITE: u32 = 2;

// Event states.
pub const FGPU_EVENT_NEVER_RECORDED: u32 = 0;
pub const FGPU_EVENT_PENDING: u32 = 1;
pub const FGPU_EVENT_COMPLETE: u32 = 2;

// Streaming resource kinds.
pub const FGPU_RESOURCE_DENSE: u32 = 1;
pub const FGPU_RESOURCE_EXPERT: u32 = 2;
pub const FGPU_RESOURCE_PAGED_KV: u32 = 3;
pub const FGPU_RESOURCE_STAGING: u32 = 4;

// Capability bits.
pub const FGPU_CAP_HOST_PAGEABLE: u64 = 1 << 0;
pub const FGPU_CAP_HOST_PINNED: u64 = 1 << 1;
pub const FGPU_CAP_DEVICE_MEMORY: u64 = 1 << 2;
pub const FGPU_CAP_ASYNC_TRANSFERS: u64 = 1 << 3;
pub const FGPU_CAP_DEVICE_TO_DEVICE: u64 = 1 << 4;
pub const FGPU_CAP_STREAMS: u64 = 1 << 5;
pub const FGPU_CAP_EVENTS: u64 = 1 << 6;
pub const FGPU_CAP_HOST_REGISTRATION: u64 = 1 << 7;
pub const FGPU_CAP_DEVICE_REGISTRATION: u64 = 1 << 8;
pub const FGPU_CAP_PEER_TO_PEER: u64 = 1 << 9;
pub const FGPU_CAP_UNIFIED_MEMORY: u64 = 1 << 10;
pub const FGPU_CAP_HOST_TO_HOST: u64 = 1 << 11;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FgpuDeviceInfo {
    pub backend: u32,
    pub ordinal: u32,
    pub kind: u32,
    pub state: u32,
    pub initialized: u32,
    pub available: u32,
    pub healthy: u32,
    pub reserved: u32,
    pub total_bytes: u64,
    pub free_bytes: u64,
    pub capabilities: u64,
    pub compute_major: u32,
    pub compute_minor: u32,
    pub driver_version: i32,
    pub device_index: u32,
    pub backend_name: [c_char; 32],
    pub name: [c_char; 128],
    pub description: [c_char; 160],
    pub uuid: [c_char; 64],
    pub last_error: [c_char; 256],
}

impl Default for FgpuDeviceInfo {
    fn default() -> Self {
        Self {
            backend: 0,
            ordinal: 0,
            kind: 0,
            state: 0,
            initialized: 0,
            available: 0,
            healthy: 0,
            reserved: 0,
            total_bytes: 0,
            free_bytes: 0,
            capabilities: 0,
            compute_major: 0,
            compute_minor: 0,
            driver_version: 0,
            device_index: 0,
            backend_name: [0; 32],
            name: [0; 128],
            description: [0; 160],
            uuid: [0; 64],
            last_error: [0; 256],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct FgpuRuntimeStats {
    pub allocation_requests: u64,
    pub allocation_successes: u64,
    pub allocation_failures: u64,
    pub releases: u64,
    pub current_owned_bytes: u64,
    pub high_water_owned_bytes: u64,
    pub current_registered_bytes: u64,
    pub high_water_registered_bytes: u64,
    pub current_device_bytes: u64,
    pub current_pinned_bytes: u64,
    pub current_pageable_bytes: u64,
    pub registration_requests: u64,
    pub registration_successes: u64,
    pub registration_failures: u64,
    pub transfer_requests: u64,
    pub transfer_completed: u64,
    pub transfer_failed: u64,
    pub transfer_bytes: u64,
    pub h2d_requests: u64,
    pub h2d_bytes: u64,
    pub d2h_requests: u64,
    pub d2h_bytes: u64,
    pub d2d_requests: u64,
    pub d2d_bytes: u64,
    pub h2h_requests: u64,
    pub h2h_bytes: u64,
    pub async_transfer_requests: u64,
    pub sync_transfer_requests: u64,
    pub lease_acquires: u64,
    pub lease_releases: u64,
    pub active_leases: u64,
    pub bindings_created: u64,
    pub bindings_released: u64,
    pub active_bindings: u64,
    pub streams_created: u64,
    pub streams_destroyed: u64,
    pub events_created: u64,
    pub events_destroyed: u64,
    pub inflight_operations: u64,
    pub host_write_bytes: u64,
    pub host_read_bytes: u64,
    pub driver_version: i32,
    pub driver_available: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct FgpuBufferInfo {
    pub resource_id: u64,
    pub generation: u64,
    pub device_index: u32,
    pub memory_kind: u32,
    pub access: u32,
    pub ownership: u32,
    pub byte_length: u64,
    pub alignment: u64,
    pub host_accessible: u32,
    pub device_accessible: u32,
    pub registered_host: u32,
    pub release_deferred: u32,
    pub active_readers: u32,
    pub active_writers: u32,
    pub pending_operations: u32,
    pub release_eligible: u32,
    pub view_count: u32,
    pub reserved: u32,
    pub underlying_resource_id: u64,
    pub underlying_generation: u64,
    pub backend_allocation_id: u64,
    pub backend_allocation_generation: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct FgpuTransferReport {
    pub operation_id: u64,
    pub source_resource_id: u64,
    pub source_generation: u64,
    pub destination_resource_id: u64,
    pub destination_generation: u64,
    pub byte_length: u64,
    pub stream_id: u64,
    pub submit_ns: u64,
    pub wait_ns: u64,
    pub duration_ns: u64,
    pub direction: u32,
    pub asynchronous: u32,
    pub pinned_host: u32,
    pub completed: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct FgpuStreamInfo {
    pub stream_id: u64,
    pub generation: u64,
    pub device_index: u32,
    pub kind: u32,
    pub is_default: u32,
    pub state: u32,
    pub pending_operations: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct FgpuEventInfo {
    pub event_id: u64,
    pub device_index: u32,
    pub recorded: u32,
    pub completed: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct FgpuBindingInfo {
    pub binding_id: u64,
    pub binding_generation: u64,
    pub resource_id: u64,
    pub resource_generation: u64,
    pub kind: u32,
    pub device_index: u32,
    pub active_leases: u32,
    pub pending_operations: u32,
    pub state: u32,
    pub release_deferred: u32,
}

pub const FGPU_SAFETY_CONTRACT_VERSION: u32 = 1;
pub const FGPU_FAILURE_MESSAGE_MAX_BYTES: usize = 256;

pub const FGPU_SCOPE_HEALTHY: u32 = 0;
pub const FGPU_SCOPE_QUARANTINED: u32 = 1;
pub const FGPU_SCOPE_SHUTDOWN: u32 = 2;

pub const FGPU_FAILURE_UNKNOWN: u32 = 0;
pub const FGPU_FAILURE_EVENT_NOT_RECORDED: u32 = 1;
pub const FGPU_FAILURE_CUDA_DRIVER: u32 = 2;
pub const FGPU_FAILURE_DEVICE_UNAVAILABLE: u32 = 3;
pub const FGPU_FAILURE_CONTEXT_UNAVAILABLE: u32 = 4;
pub const FGPU_FAILURE_NATIVE_STATUS: u32 = 5;

pub const FGPU_FAILURE_SOURCE_UNKNOWN: u32 = 0;
pub const FGPU_FAILURE_SOURCE_STAGING_RUNTIME: u32 = 1;
pub const FGPU_FAILURE_SOURCE_CUDA_DRIVER: u32 = 2;
pub const FGPU_FAILURE_SOURCE_GGML_BACKEND: u32 = 3;
pub const FGPU_FAILURE_SOURCE_CONTEXT_GRAPH: u32 = 4;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FgpuFailureInfo {
    pub contract_version: u32,
    pub cause: u32,
    pub source: u32,
    pub status: i32,
    pub fault_epoch: u64,
    pub observed_ns: u64,
    pub message: [c_char; FGPU_FAILURE_MESSAGE_MAX_BYTES],
}

impl Default for FgpuFailureInfo {
    fn default() -> Self {
        Self {
            contract_version: 0,
            cause: 0,
            source: 0,
            status: 0,
            fault_epoch: 0,
            observed_ns: 0,
            message: [0; FGPU_FAILURE_MESSAGE_MAX_BYTES],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FgpuRuntimeSafetyInfo {
    pub contract_version: u32,
    pub health: u32,
    pub can_accept_work: u32,
    pub can_shutdown: u32,
    pub active_operations: u32,
    pub quarantined_operations: u32,
    pub quarantined_resources: u32,
    pub reserved: u32,
    pub fault_epoch: u64,
    pub failures_observed: u64,
    pub operations_retained: u64,
    pub resources_quarantined: u64,
    pub failure: FgpuFailureInfo,
}

impl Default for FgpuRuntimeSafetyInfo {
    fn default() -> Self {
        Self {
            contract_version: 0,
            health: 0,
            can_accept_work: 0,
            can_shutdown: 0,
            active_operations: 0,
            quarantined_operations: 0,
            quarantined_resources: 0,
            reserved: 0,
            fault_epoch: 0,
            failures_observed: 0,
            operations_retained: 0,
            resources_quarantined: 0,
            failure: FgpuFailureInfo::default(),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FgpuDeviceSafetyInfo {
    pub contract_version: u32,
    pub device_index: u32,
    pub health: u32,
    pub can_accept_work: u32,
    pub can_shutdown: u32,
    pub active_operations: u32,
    pub quarantined_operations: u32,
    pub quarantined_resources: u32,
    pub fault_epoch: u64,
    pub failures_observed: u64,
    pub operations_retained: u64,
    pub resources_quarantined: u64,
    pub failure: FgpuFailureInfo,
}

impl Default for FgpuDeviceSafetyInfo {
    fn default() -> Self {
        Self {
            contract_version: 0,
            device_index: 0,
            health: 0,
            can_accept_work: 0,
            can_shutdown: 0,
            active_operations: 0,
            quarantined_operations: 0,
            quarantined_resources: 0,
            fault_epoch: 0,
            failures_observed: 0,
            operations_retained: 0,
            resources_quarantined: 0,
            failure: FgpuFailureInfo::default(),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FgpuResourceSafetyInfo {
    pub contract_version: u32,
    pub quarantined: u32,
    pub device_index: u32,
    pub reserved: u32,
    pub resource_id: u64,
    pub generation: u64,
    pub fault_epoch: u64,
    pub failure: FgpuFailureInfo,
}

impl Default for FgpuResourceSafetyInfo {
    fn default() -> Self {
        Self {
            contract_version: 0,
            quarantined: 0,
            device_index: 0,
            reserved: 0,
            resource_id: 0,
            generation: 0,
            fault_epoch: 0,
            failure: FgpuFailureInfo::default(),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FgpuOperationSafetyInfo {
    pub contract_version: u32,
    pub state: u32,
    pub device_index: u32,
    pub reserved: u32,
    pub operation_id: u64,
    pub stream_id: u64,
    pub fault_epoch: u64,
    pub failure: FgpuFailureInfo,
}

impl Default for FgpuOperationSafetyInfo {
    fn default() -> Self {
        Self {
            contract_version: 0,
            state: 0,
            device_index: 0,
            reserved: 0,
            operation_id: 0,
            stream_id: 0,
            fault_epoch: 0,
            failure: FgpuFailureInfo::default(),
        }
    }
}

extern "C" {
    pub fn fgpu_runtime_contract_version() -> u32;
    pub fn fgpu_runtime_create(out_runtime: *mut u64) -> c_int;
    pub fn fgpu_runtime_destroy(runtime: u64) -> c_int;
    pub fn fgpu_runtime_driver_info(
        runtime: u64,
        out_available: *mut i32,
        out_version: *mut i32,
    ) -> c_int;
    pub fn fgpu_runtime_device_count(runtime: u64, out_count: *mut u32) -> c_int;
    pub fn fgpu_runtime_device_info(runtime: u64, index: u32, out: *mut FgpuDeviceInfo) -> c_int;
    pub fn fgpu_device_pci_bus_id(runtime: u64, index: u32, out: *mut c_char, size: u64) -> c_int;
    pub fn fgpu_runtime_initialize_device(
        runtime: u64,
        index: u32,
        out: *mut FgpuDeviceInfo,
    ) -> c_int;
    pub fn fgpu_runtime_device_memory(
        runtime: u64,
        index: u32,
        out_free: *mut u64,
        out_total: *mut u64,
    ) -> c_int;
    pub fn fgpu_runtime_can_access_peer(runtime: u64, a: u32, b: u32, out: *mut u32) -> c_int;
    pub fn fgpu_runtime_get_stats(runtime: u64, out: *mut FgpuRuntimeStats) -> c_int;

    pub fn fgpu_runtime_resource_count(runtime: u64, out_count: *mut u32) -> c_int;
    pub fn fgpu_runtime_resource_at(
        runtime: u64,
        index: u32,
        out_id: *mut u64,
        out_generation: *mut u64,
    ) -> c_int;
    pub fn fgpu_buffer_allocate(
        runtime: u64,
        device_index: u32,
        memory_kind: u32,
        bytes: u64,
        alignment: u64,
        access: u32,
        out_id: *mut u64,
        out_generation: *mut u64,
    ) -> c_int;
    pub fn fgpu_buffer_register_host(
        runtime: u64,
        device_index: u32,
        ptr: *const c_void,
        bytes: u64,
        access: u32,
        out_id: *mut u64,
        out_generation: *mut u64,
    ) -> c_int;
    pub fn fgpu_buffer_register_device_view(
        runtime: u64,
        owner_id: u64,
        owner_generation: u64,
        offset: u64,
        bytes: u64,
        access: u32,
        out_id: *mut u64,
        out_generation: *mut u64,
    ) -> c_int;
    pub fn fgpu_buffer_get_info(
        runtime: u64,
        id: u64,
        generation: u64,
        out: *mut FgpuBufferInfo,
    ) -> c_int;
    pub fn fgpu_buffer_host_ptr(
        runtime: u64,
        id: u64,
        generation: u64,
        out_ptr: *mut u64,
        out_bytes: *mut u64,
    ) -> c_int;
    pub fn fgpu_buffer_device_ptr(
        runtime: u64,
        id: u64,
        generation: u64,
        out_ptr: *mut u64,
        out_bytes: *mut u64,
        out_device_index: *mut u32,
    ) -> c_int;
    pub fn fgpu_buffer_write_host(
        runtime: u64,
        id: u64,
        generation: u64,
        offset: u64,
        data: *const c_void,
        bytes: u64,
    ) -> c_int;
    pub fn fgpu_buffer_read_host(
        runtime: u64,
        id: u64,
        generation: u64,
        offset: u64,
        out: *mut c_void,
        bytes: u64,
    ) -> c_int;
    pub fn fgpu_buffer_release(runtime: u64, id: u64, generation: u64) -> c_int;
    pub fn fgpu_buffer_drop(runtime: u64, id: u64, generation: u64) -> c_int;

    pub fn fgpu_stream_create(
        runtime: u64,
        device_index: u32,
        kind: u32,
        out_stream: *mut u64,
    ) -> c_int;
    pub fn fgpu_runtime_default_stream(
        runtime: u64,
        device_index: u32,
        out_stream: *mut u64,
    ) -> c_int;
    pub fn fgpu_stream_get_info(runtime: u64, stream: u64, out: *mut FgpuStreamInfo) -> c_int;
    pub fn fgpu_stream_synchronize(
        runtime: u64,
        stream: u64,
        out_completed: *mut u64,
        out_wait_ns: *mut u64,
    ) -> c_int;
    pub fn fgpu_stream_release(runtime: u64, stream: u64) -> c_int;
    pub fn fgpu_runtime_stream_count(runtime: u64, out_count: *mut u32) -> c_int;
    pub fn fgpu_runtime_stream_at(runtime: u64, index: u32, out_stream: *mut u64) -> c_int;

    pub fn fgpu_event_create(runtime: u64, device_index: u32, out_event: *mut u64) -> c_int;
    pub fn fgpu_event_record(runtime: u64, event: u64, stream: u64) -> c_int;
    pub fn fgpu_event_stream_wait(runtime: u64, event: u64, stream: u64) -> c_int;
    pub fn fgpu_event_query(runtime: u64, event: u64, out_state: *mut u32) -> c_int;
    pub fn fgpu_event_synchronize(runtime: u64, event: u64, out_wait_ns: *mut u64) -> c_int;
    pub fn fgpu_event_elapsed_ms(runtime: u64, start: u64, end: u64, out_ms: *mut f64) -> c_int;
    pub fn fgpu_event_get_info(runtime: u64, event: u64, out: *mut FgpuEventInfo) -> c_int;
    pub fn fgpu_event_destroy(runtime: u64, event: u64) -> c_int;
    pub fn fgpu_event_handle(runtime: u64, event: u64, out_handle: *mut u64) -> c_int;
    pub fn fgpu_event_mark_externally_recorded(runtime: u64, event: u64) -> c_int;

    pub fn fgpu_transfer_submit(
        runtime: u64,
        source_id: u64,
        source_generation: u64,
        source_offset: u64,
        destination_id: u64,
        destination_generation: u64,
        destination_offset: u64,
        bytes: u64,
        stream: u64,
        out_operation: *mut u64,
        out_completed: *mut u32,
        out_report: *mut FgpuTransferReport,
    ) -> c_int;
    pub fn fgpu_transfer_query(
        runtime: u64,
        operation: u64,
        out_report: *mut FgpuTransferReport,
    ) -> c_int;
    pub fn fgpu_transfer_wait(
        runtime: u64,
        operation: u64,
        out_report: *mut FgpuTransferReport,
    ) -> c_int;
    pub fn fgpu_transfer_cancel(
        runtime: u64,
        operation: u64,
        out_report: *mut FgpuTransferReport,
    ) -> c_int;

    pub fn fgpu_lease_acquire(
        runtime: u64,
        resource_id: u64,
        generation: u64,
        mode: u32,
        out_lease: *mut u64,
    ) -> c_int;
    pub fn fgpu_lease_release(runtime: u64, lease: u64) -> c_int;

    pub fn fgpu_binding_create(
        runtime: u64,
        resource_id: u64,
        generation: u64,
        kind: u32,
        device_index: u32,
        out_binding: *mut u64,
        out_binding_generation: *mut u64,
    ) -> c_int;
    pub fn fgpu_binding_get_info(
        runtime: u64,
        binding: u64,
        generation: u64,
        out: *mut FgpuBindingInfo,
    ) -> c_int;
    pub fn fgpu_binding_lease_acquire(
        runtime: u64,
        binding: u64,
        generation: u64,
        mode: u32,
        out_lease: *mut u64,
    ) -> c_int;
    pub fn fgpu_binding_release(runtime: u64, binding: u64, generation: u64) -> c_int;
    pub fn fgpu_binding_drop(runtime: u64, binding: u64, generation: u64) -> c_int;
    pub fn fgpu_runtime_binding_count(runtime: u64, out_count: *mut u32) -> c_int;
    pub fn fgpu_runtime_binding_at(
        runtime: u64,
        index: u32,
        out_binding: *mut u64,
        out_generation: *mut u64,
    ) -> c_int;

    pub fn fgpu_last_error(out: *mut c_char, size: u64) -> c_int;
    pub fn fgpu_runtime_safety_contract_version() -> u32;
    pub fn fgpu_last_cuda_result() -> i32;
    pub fn fgpu_runtime_safety_get(runtime: u64, out: *mut FgpuRuntimeSafetyInfo) -> c_int;
    pub fn fgpu_device_safety_get(
        runtime: u64,
        index: u32,
        out: *mut FgpuDeviceSafetyInfo,
    ) -> c_int;
    pub fn fgpu_resource_safety_get(
        runtime: u64,
        id: u64,
        generation: u64,
        out: *mut FgpuResourceSafetyInfo,
    ) -> c_int;
    pub fn fgpu_operation_safety_get(
        runtime: u64,
        operation: u64,
        out: *mut FgpuOperationSafetyInfo,
    ) -> c_int;
    #[doc(hidden)]
    pub fn fgpu_test_force_device_quarantine(runtime: u64, index: u32) -> c_int;
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    #[test]
    fn ffi_layout_matches_native_header() {
        assert_eq!(size_of::<FgpuDeviceInfo>(), 712);
        assert_eq!(offset_of!(FgpuDeviceInfo, total_bytes), 32);
        assert_eq!(offset_of!(FgpuDeviceInfo, capabilities), 48);
        assert_eq!(offset_of!(FgpuDeviceInfo, driver_version), 64);
        assert_eq!(offset_of!(FgpuDeviceInfo, device_index), 68);
        assert_eq!(offset_of!(FgpuDeviceInfo, backend_name), 72);
        assert_eq!(offset_of!(FgpuDeviceInfo, name), 104);
        assert_eq!(offset_of!(FgpuDeviceInfo, description), 232);
        assert_eq!(offset_of!(FgpuDeviceInfo, uuid), 392);
        assert_eq!(offset_of!(FgpuDeviceInfo, last_error), 456);

        assert_eq!(size_of::<FgpuRuntimeStats>(), 336);
        assert_eq!(offset_of!(FgpuRuntimeStats, transfer_requests), 112);
        assert_eq!(offset_of!(FgpuRuntimeStats, current_registered_bytes), 48);
        assert_eq!(offset_of!(FgpuRuntimeStats, host_read_bytes), 320);
        assert_eq!(offset_of!(FgpuRuntimeStats, driver_version), 328);
        assert_eq!(offset_of!(FgpuRuntimeStats, driver_available), 332);

        assert_eq!(size_of::<FgpuBufferInfo>(), 120);
        assert_eq!(offset_of!(FgpuBufferInfo, byte_length), 32);
        assert_eq!(offset_of!(FgpuBufferInfo, alignment), 40);
        assert_eq!(offset_of!(FgpuBufferInfo, host_accessible), 48);
        assert_eq!(offset_of!(FgpuBufferInfo, view_count), 80);
        assert_eq!(offset_of!(FgpuBufferInfo, underlying_resource_id), 88);
        assert_eq!(offset_of!(FgpuBufferInfo, backend_allocation_id), 104);

        assert_eq!(size_of::<FgpuTransferReport>(), 96);
        assert_eq!(offset_of!(FgpuTransferReport, operation_id), 0);
        assert_eq!(offset_of!(FgpuTransferReport, byte_length), 40);
        assert_eq!(offset_of!(FgpuTransferReport, stream_id), 48);
        assert_eq!(offset_of!(FgpuTransferReport, submit_ns), 56);
        assert_eq!(offset_of!(FgpuTransferReport, wait_ns), 64);
        assert_eq!(offset_of!(FgpuTransferReport, duration_ns), 72);
        assert_eq!(offset_of!(FgpuTransferReport, direction), 80);
        assert_eq!(offset_of!(FgpuTransferReport, completed), 92);

        assert_eq!(size_of::<FgpuStreamInfo>(), 40);
        assert_eq!(offset_of!(FgpuStreamInfo, stream_id), 0);
        assert_eq!(offset_of!(FgpuStreamInfo, generation), 8);
        assert_eq!(offset_of!(FgpuStreamInfo, device_index), 16);
        assert_eq!(offset_of!(FgpuStreamInfo, pending_operations), 32);

        assert_eq!(size_of::<FgpuEventInfo>(), 24);
        assert_eq!(offset_of!(FgpuEventInfo, event_id), 0);
        assert_eq!(offset_of!(FgpuEventInfo, device_index), 8);
        assert_eq!(offset_of!(FgpuEventInfo, reserved), 20);

        assert_eq!(size_of::<FgpuBindingInfo>(), 56);
        assert_eq!(offset_of!(FgpuBindingInfo, binding_id), 0);
        assert_eq!(offset_of!(FgpuBindingInfo, binding_generation), 8);
        assert_eq!(offset_of!(FgpuBindingInfo, resource_id), 16);
        assert_eq!(offset_of!(FgpuBindingInfo, resource_generation), 24);
        assert_eq!(offset_of!(FgpuBindingInfo, kind), 32);
        assert_eq!(offset_of!(FgpuBindingInfo, active_leases), 40);
        assert_eq!(offset_of!(FgpuBindingInfo, pending_operations), 44);
        assert_eq!(offset_of!(FgpuBindingInfo, state), 48);
        assert_eq!(offset_of!(FgpuBindingInfo, release_deferred), 52);

        assert_eq!(size_of::<FgpuFailureInfo>(), 288);
        assert_eq!(offset_of!(FgpuFailureInfo, fault_epoch), 16);
        assert_eq!(offset_of!(FgpuFailureInfo, observed_ns), 24);
        assert_eq!(offset_of!(FgpuFailureInfo, message), 32);
        assert_eq!(size_of::<FgpuRuntimeSafetyInfo>(), 352);
        assert_eq!(offset_of!(FgpuRuntimeSafetyInfo, fault_epoch), 32);
        assert_eq!(offset_of!(FgpuRuntimeSafetyInfo, failure), 64);
        assert_eq!(size_of::<FgpuDeviceSafetyInfo>(), 352);
        assert_eq!(offset_of!(FgpuDeviceSafetyInfo, fault_epoch), 32);
        assert_eq!(offset_of!(FgpuDeviceSafetyInfo, failure), 64);
        assert_eq!(size_of::<FgpuResourceSafetyInfo>(), 328);
        assert_eq!(offset_of!(FgpuResourceSafetyInfo, generation), 24);
        assert_eq!(offset_of!(FgpuResourceSafetyInfo, failure), 40);
        assert_eq!(size_of::<FgpuOperationSafetyInfo>(), 328);
        assert_eq!(offset_of!(FgpuOperationSafetyInfo, operation_id), 16);
        assert_eq!(offset_of!(FgpuOperationSafetyInfo, failure), 40);
    }

    #[test]
    fn contract_version_is_available_from_cpu_only_runtime() {
        assert_eq!(unsafe { fgpu_runtime_contract_version() }, 1);
        assert_eq!(unsafe { fgpu_runtime_safety_contract_version() }, 1);
        assert_eq!(unsafe { fgpu_last_cuda_result() }, 0);
    }
}
