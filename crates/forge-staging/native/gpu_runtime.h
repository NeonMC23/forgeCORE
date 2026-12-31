#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FGPU_API __attribute__((visibility("default")))
#define FGPU_RUNTIME_CONTRACT_VERSION 1

typedef enum fgpu_status {
    FGPU_OK = 0,
    FGPU_PENDING = 1,
    FGPU_INVALID_ARGUMENT = -1,
    FGPU_NOT_FOUND = -2,
    FGPU_STALE_GENERATION = -3,
    FGPU_UNSUPPORTED = -4,
    FGPU_DEVICE_UNAVAILABLE = -5,
    FGPU_DEVICE_NOT_INITIALIZED = -6,
    FGPU_OUT_OF_MEMORY = -7,
    FGPU_BUSY = -8,
    FGPU_NOT_HOST_ACCESSIBLE = -9,
    FGPU_NOT_DEVICE_ACCESSIBLE = -10,
    FGPU_MISALIGNED = -11,
    FGPU_SIZE_MISMATCH = -12,
    FGPU_CUDA_ERROR = -13,
    FGPU_INTERNAL = -14,
    FGPU_NOT_READY = -15,
    FGPU_CANCELLATION_UNSUPPORTED = -16,
    FGPU_ALREADY_RELEASED = -17,
    FGPU_INVALID_STATE = -18,
} fgpu_status;

typedef enum fgpu_backend {
    FGPU_BACKEND_CPU = 0,
    FGPU_BACKEND_CUDA = 1,
} fgpu_backend;

typedef enum fgpu_device_kind {
    FGPU_DEVICE_CPU = 1,
    FGPU_DEVICE_GPU = 2,
    FGPU_DEVICE_IGPU = 3,
    FGPU_DEVICE_ACCELERATOR = 4,
} fgpu_device_kind;

typedef enum fgpu_device_state {
    FGPU_DEVICE_STATE_DISCOVERED = 1,
    FGPU_DEVICE_STATE_INITIALIZED = 2,
    FGPU_DEVICE_STATE_AVAILABLE = 3,
    FGPU_DEVICE_STATE_UNAVAILABLE = 4,
    FGPU_DEVICE_STATE_FAULTED = 5,
} fgpu_device_state;

typedef enum fgpu_memory_kind {
    FGPU_MEMORY_HOST_PAGEABLE = 1,
    FGPU_MEMORY_HOST_PINNED = 2,
    FGPU_MEMORY_DEVICE_LOCAL = 3,
    FGPU_MEMORY_PEER_DEVICE = 4,
} fgpu_memory_kind;

typedef enum fgpu_memory_access {
    FGPU_ACCESS_READ_ONLY = 1,
    FGPU_ACCESS_READ_WRITE = 2,
} fgpu_memory_access;

typedef enum fgpu_ownership {
    FGPU_OWNED = 1,
    FGPU_EXTERNAL_REGISTERED = 2,
} fgpu_ownership;

typedef enum fgpu_stream_kind {
    FGPU_STREAM_DEFAULT = 0,
    FGPU_STREAM_COMPUTE = 1,
    FGPU_STREAM_TRANSFER = 2,
} fgpu_stream_kind;

typedef enum fgpu_stream_state {
    FGPU_STREAM_LIVE = 1,
    FGPU_STREAM_RELEASING = 2,
    FGPU_STREAM_RELEASED = 3,
} fgpu_stream_state;

typedef enum fgpu_direction {
    FGPU_DIRECTION_H2D = 1,
    FGPU_DIRECTION_D2H = 2,
    FGPU_DIRECTION_D2D = 3,
    FGPU_DIRECTION_H2H = 4,
} fgpu_direction;

typedef enum fgpu_lease_mode {
    FGPU_LEASE_SHARED_READ = 1,
    FGPU_LEASE_EXCLUSIVE_WRITE = 2,
} fgpu_lease_mode;

typedef enum fgpu_event_state {
    FGPU_EVENT_NEVER_RECORDED = 0,
    FGPU_EVENT_PENDING = 1,
    FGPU_EVENT_COMPLETE = 2,
} fgpu_event_state;

typedef enum fgpu_resource_kind {
    FGPU_RESOURCE_DENSE = 1,
    FGPU_RESOURCE_EXPERT = 2,
    FGPU_RESOURCE_PAGED_KV = 3,
    FGPU_RESOURCE_STAGING = 4,
} fgpu_resource_kind;

#define FGPU_CAP_HOST_PAGEABLE (1ULL << 0)
#define FGPU_CAP_HOST_PINNED (1ULL << 1)
#define FGPU_CAP_DEVICE_MEMORY (1ULL << 2)
#define FGPU_CAP_ASYNC_TRANSFERS (1ULL << 3)
#define FGPU_CAP_DEVICE_TO_DEVICE (1ULL << 4)
#define FGPU_CAP_STREAMS (1ULL << 5)
#define FGPU_CAP_EVENTS (1ULL << 6)
#define FGPU_CAP_HOST_REGISTRATION (1ULL << 7)
#define FGPU_CAP_DEVICE_REGISTRATION (1ULL << 8)
#define FGPU_CAP_PEER_TO_PEER (1ULL << 9)
#define FGPU_CAP_UNIFIED_MEMORY (1ULL << 10)
#define FGPU_CAP_HOST_TO_HOST (1ULL << 11)

typedef struct fgpu_device_info {
    uint32_t backend;
    uint32_t ordinal;
    uint32_t kind;
    uint32_t state;
    uint32_t initialized;
    uint32_t available;
    uint32_t healthy;
    uint32_t reserved;
    uint64_t total_bytes;
    uint64_t free_bytes;
    uint64_t capabilities;
    uint32_t compute_major;
    uint32_t compute_minor;
    int32_t driver_version;
    uint32_t device_index;
    char backend_name[32];
    char name[128];
    char description[160];
    char uuid[64];
    char last_error[256];
} fgpu_device_info;

typedef struct fgpu_runtime_stats {
    uint64_t allocation_requests;
    uint64_t allocation_successes;
    uint64_t allocation_failures;
    uint64_t releases;
    uint64_t current_owned_bytes;
    uint64_t high_water_owned_bytes;
    uint64_t current_registered_bytes;
    uint64_t high_water_registered_bytes;
    uint64_t current_device_bytes;
    uint64_t current_pinned_bytes;
    uint64_t current_pageable_bytes;
    uint64_t registration_requests;
    uint64_t registration_successes;
    uint64_t registration_failures;
    uint64_t transfer_requests;
    uint64_t transfer_completed;
    uint64_t transfer_failed;
    uint64_t transfer_bytes;
    uint64_t h2d_requests;
    uint64_t h2d_bytes;
    uint64_t d2h_requests;
    uint64_t d2h_bytes;
    uint64_t d2d_requests;
    uint64_t d2d_bytes;
    uint64_t h2h_requests;
    uint64_t h2h_bytes;
    uint64_t async_transfer_requests;
    uint64_t sync_transfer_requests;
    uint64_t lease_acquires;
    uint64_t lease_releases;
    uint64_t active_leases;
    uint64_t bindings_created;
    uint64_t bindings_released;
    uint64_t active_bindings;
    uint64_t streams_created;
    uint64_t streams_destroyed;
    uint64_t events_created;
    uint64_t events_destroyed;
    uint64_t inflight_operations;
    uint64_t host_write_bytes;
    uint64_t host_read_bytes;
    int32_t driver_version;
    uint32_t driver_available;
} fgpu_runtime_stats;

typedef struct fgpu_buffer_info {
    uint64_t resource_id;
    uint64_t generation;
    uint32_t device_index;
    uint32_t memory_kind;
    uint32_t access;
    uint32_t ownership;
    uint64_t byte_length;
    uint64_t alignment;
    uint32_t host_accessible;
    uint32_t device_accessible;
    uint32_t registered_host;
    uint32_t release_deferred;
    uint32_t active_readers;
    uint32_t active_writers;
    uint32_t pending_operations;
    uint32_t release_eligible;
    uint32_t view_count;
    uint32_t reserved;
    uint64_t underlying_resource_id;
    uint64_t underlying_generation;
    uint64_t backend_allocation_id;
    uint64_t backend_allocation_generation;
} fgpu_buffer_info;

typedef struct fgpu_transfer_report {
    uint64_t operation_id;
    uint64_t source_resource_id;
    uint64_t source_generation;
    uint64_t destination_resource_id;
    uint64_t destination_generation;
    uint64_t byte_length;
    uint64_t stream_id;
    uint64_t submit_ns;
    uint64_t wait_ns;
    uint64_t duration_ns;
    uint32_t direction;
    uint32_t asynchronous;
    uint32_t pinned_host;
    uint32_t completed;
} fgpu_transfer_report;

// Additive completion-time transfer accounting. Submission counters in
// fgpu_runtime_stats remain request accounting; bytes in this record move from
// submitted to completed/failed only after native completion/failure proof.
typedef struct fgpu_transfer_accounting {
    uint64_t submitted_operations;
    uint64_t submitted_bytes;
    uint64_t completed_operations;
    uint64_t completed_bytes;
    uint64_t failed_operations;
    uint64_t failed_bytes;
    uint64_t unknown_bytes;
    uint64_t inflight_operations;
    uint64_t quarantined_operations;
} fgpu_transfer_accounting;

typedef struct fgpu_stream_info {
    uint64_t stream_id;
    uint64_t generation;
    uint32_t device_index;
    uint32_t kind;
    uint32_t is_default;
    uint32_t state;
    uint32_t pending_operations;
    uint32_t reserved;
} fgpu_stream_info;

typedef struct fgpu_event_info {
    uint64_t event_id;
    uint32_t device_index;
    uint32_t recorded;
    uint32_t completed;
    uint32_t reserved;
} fgpu_event_info;

typedef struct fgpu_binding_info {
    uint64_t binding_id;
    uint64_t binding_generation;
    uint64_t resource_id;
    uint64_t resource_generation;
    uint32_t kind;
    uint32_t device_index;
    uint32_t active_leases;
    uint32_t pending_operations;
    uint32_t state;
    uint32_t release_deferred;
} fgpu_binding_info;

FGPU_API uint32_t fgpu_runtime_contract_version(void);
FGPU_API int32_t fgpu_runtime_create(uint64_t * out_runtime);
FGPU_API int32_t fgpu_runtime_destroy(uint64_t runtime);
FGPU_API int32_t fgpu_runtime_driver_info(uint64_t runtime, int32_t * out_available, int32_t * out_version);
FGPU_API int32_t fgpu_runtime_device_count(uint64_t runtime, uint32_t * out_count);
FGPU_API int32_t fgpu_runtime_device_info(uint64_t runtime, uint32_t index, fgpu_device_info * out);
FGPU_API int32_t fgpu_device_pci_bus_id(uint64_t runtime, uint32_t index, char * out, uint64_t size);
FGPU_API int32_t fgpu_runtime_initialize_device(uint64_t runtime, uint32_t index, fgpu_device_info * out);
FGPU_API int32_t fgpu_runtime_device_memory(uint64_t runtime, uint32_t index, uint64_t * out_free, uint64_t * out_total);
FGPU_API int32_t fgpu_runtime_can_access_peer(uint64_t runtime, uint32_t a, uint32_t b, uint32_t * out);
FGPU_API int32_t fgpu_runtime_get_stats(uint64_t runtime, fgpu_runtime_stats * out);
FGPU_API int32_t fgpu_runtime_get_transfer_accounting(uint64_t runtime,
        fgpu_transfer_accounting * out);
FGPU_API int32_t fgpu_runtime_operation_count(uint64_t runtime, uint32_t * out_count);

FGPU_API int32_t fgpu_runtime_resource_count(uint64_t runtime, uint32_t * out_count);
FGPU_API int32_t fgpu_runtime_resource_at(uint64_t runtime, uint32_t index, uint64_t * out_id, uint64_t * out_generation);
FGPU_API int32_t fgpu_buffer_allocate(uint64_t runtime, uint32_t device_index,
        uint32_t memory_kind, uint64_t bytes, uint64_t alignment, uint32_t access,
        uint64_t * out_id, uint64_t * out_generation);
FGPU_API int32_t fgpu_buffer_register_host(uint64_t runtime, uint32_t device_index,
        const void * ptr, uint64_t bytes, uint32_t access,
        uint64_t * out_id, uint64_t * out_generation);
FGPU_API int32_t fgpu_buffer_register_device_view(uint64_t runtime,
        uint64_t owner_id, uint64_t owner_generation, uint64_t offset, uint64_t bytes,
        uint32_t access, uint64_t * out_id, uint64_t * out_generation);
FGPU_API int32_t fgpu_buffer_get_info(uint64_t runtime, uint64_t id, uint64_t generation, fgpu_buffer_info * out);
FGPU_API int32_t fgpu_buffer_host_ptr(uint64_t runtime, uint64_t id, uint64_t generation,
        uint64_t * out_ptr, uint64_t * out_bytes);
// Returns the effective non-owning device pointer/size for a live device-local
// buffer or device view. This is an internal FFI for native engines (for
// example wrapping the allocation in a ggml CUDA buffer); safe Rust handles do
// not expose the raw pointer.
FGPU_API int32_t fgpu_buffer_device_ptr(uint64_t runtime, uint64_t id, uint64_t generation,
        uint64_t * out_ptr, uint64_t * out_bytes, uint32_t * out_device_index);
FGPU_API int32_t fgpu_buffer_write_host(uint64_t runtime, uint64_t id, uint64_t generation,
        uint64_t offset, const void * data, uint64_t bytes);
FGPU_API int32_t fgpu_buffer_read_host(uint64_t runtime, uint64_t id, uint64_t generation,
        uint64_t offset, void * out, uint64_t bytes);
FGPU_API int32_t fgpu_buffer_release(uint64_t runtime, uint64_t id, uint64_t generation);
FGPU_API int32_t fgpu_buffer_drop(uint64_t runtime, uint64_t id, uint64_t generation);
// Additive handle retention: each live resource starts with one handle
// reference. Retain increments it for an explicit provider-owned retention
// (for example an async transfer job); drop decrements and defers native
// release until the final handle reference drops.
FGPU_API int32_t fgpu_buffer_retain(uint64_t runtime, uint64_t id, uint64_t generation);
// Release one exclusive provider-job reservation/handle. Caller handles keep
// using fgpu_buffer_drop; this preserves reservation state when either side
// drops first and frees only after both are gone.
FGPU_API int32_t fgpu_buffer_release_retained(uint64_t runtime, uint64_t id, uint64_t generation);

FGPU_API int32_t fgpu_stream_create(uint64_t runtime, uint32_t device_index, uint32_t kind, uint64_t * out_stream);
FGPU_API int32_t fgpu_runtime_default_stream(uint64_t runtime, uint32_t device_index, uint64_t * out_stream);
FGPU_API int32_t fgpu_stream_get_info(uint64_t runtime, uint64_t stream, fgpu_stream_info * out);
FGPU_API int32_t fgpu_stream_synchronize(uint64_t runtime, uint64_t stream, uint64_t * out_completed, uint64_t * out_wait_ns);
FGPU_API int32_t fgpu_stream_release(uint64_t runtime, uint64_t stream);
FGPU_API int32_t fgpu_runtime_stream_count(uint64_t runtime, uint32_t * out_count);
FGPU_API int32_t fgpu_runtime_stream_at(uint64_t runtime, uint32_t index, uint64_t * out_stream);

FGPU_API int32_t fgpu_event_create(uint64_t runtime, uint32_t device_index, uint64_t * out_event);
FGPU_API int32_t fgpu_event_record(uint64_t runtime, uint64_t event, uint64_t stream);
FGPU_API int32_t fgpu_event_stream_wait(uint64_t runtime, uint64_t event, uint64_t stream);
FGPU_API int32_t fgpu_event_query(uint64_t runtime, uint64_t event, uint32_t * out_state);
FGPU_API int32_t fgpu_event_synchronize(uint64_t runtime, uint64_t event, uint64_t * out_wait_ns);
FGPU_API int32_t fgpu_event_elapsed_ms(uint64_t runtime, uint64_t start, uint64_t end, double * out_ms);
FGPU_API int32_t fgpu_event_get_info(uint64_t runtime, uint64_t event, fgpu_event_info * out);
FGPU_API int32_t fgpu_event_destroy(uint64_t runtime, uint64_t event);
FGPU_API int32_t fgpu_event_handle(uint64_t runtime, uint64_t event, uint64_t * out_handle);
FGPU_API int32_t fgpu_event_mark_externally_recorded(uint64_t runtime, uint64_t event);

FGPU_API int32_t fgpu_transfer_submit(uint64_t runtime,
        uint64_t source_id, uint64_t source_generation, uint64_t source_offset,
        uint64_t destination_id, uint64_t destination_generation, uint64_t destination_offset,
        uint64_t bytes, uint64_t stream,
        uint64_t * out_operation, uint32_t * out_completed, fgpu_transfer_report * out_report);
// Internal FC-ASYNC-01 path for a job's own transfer submission; ordinary
// public submissions use fgpu_transfer_submit and are rejected while either
// endpoint is exclusively reserved by a job.
FGPU_API int32_t fgpu_transfer_submit_reserved(uint64_t runtime,
        uint64_t source_id, uint64_t source_generation, uint64_t source_offset,
        uint64_t destination_id, uint64_t destination_generation, uint64_t destination_offset,
        uint64_t bytes, uint64_t stream,
        uint64_t * out_operation, uint32_t * out_completed, fgpu_transfer_report * out_report);
FGPU_API int32_t fgpu_transfer_query(uint64_t runtime, uint64_t operation, fgpu_transfer_report * out_report);
FGPU_API int32_t fgpu_transfer_wait(uint64_t runtime, uint64_t operation, fgpu_transfer_report * out_report);
FGPU_API int32_t fgpu_transfer_cancel(uint64_t runtime, uint64_t operation, fgpu_transfer_report * out_report);
// Release one Rust-side operation handle. Pending operations remain tracked
// until completion; terminal, non-quarantined operations are pruned so native
// operation history stays bounded. Failed/quarantined operations are retained.
FGPU_API int32_t fgpu_transfer_release(uint64_t runtime, uint64_t operation);

FGPU_API int32_t fgpu_lease_acquire(uint64_t runtime, uint64_t resource_id, uint64_t generation,
        uint32_t mode, uint64_t * out_lease);
FGPU_API int32_t fgpu_lease_release(uint64_t runtime, uint64_t lease);

FGPU_API int32_t fgpu_binding_create(uint64_t runtime, uint64_t resource_id, uint64_t generation,
        uint32_t kind, uint32_t device_index, uint64_t * out_binding, uint64_t * out_binding_generation);
FGPU_API int32_t fgpu_binding_get_info(uint64_t runtime, uint64_t binding, uint64_t generation, fgpu_binding_info * out);
FGPU_API int32_t fgpu_binding_lease_acquire(uint64_t runtime, uint64_t binding, uint64_t generation,
        uint32_t mode, uint64_t * out_lease);
FGPU_API int32_t fgpu_binding_release(uint64_t runtime, uint64_t binding, uint64_t generation);
FGPU_API int32_t fgpu_binding_drop(uint64_t runtime, uint64_t binding, uint64_t generation);
FGPU_API int32_t fgpu_runtime_binding_count(uint64_t runtime, uint32_t * out_count);
FGPU_API int32_t fgpu_runtime_binding_at(uint64_t runtime, uint32_t index, uint64_t * out_binding, uint64_t * out_generation);

FGPU_API int32_t fgpu_last_error(char * out, uint64_t size);

#define FGPU_SAFETY_CONTRACT_VERSION 1
#define FGPU_FAILURE_MESSAGE_MAX_BYTES 256

typedef enum fgpu_scope_health {
    FGPU_SCOPE_HEALTHY = 0,
    FGPU_SCOPE_QUARANTINED = 1,
    FGPU_SCOPE_SHUTDOWN = 2,
} fgpu_scope_health;

typedef enum fgpu_failure_cause {
    FGPU_FAILURE_EVENT_NOT_RECORDED = 1,
    FGPU_FAILURE_CUDA_DRIVER = 2,
    FGPU_FAILURE_DEVICE_UNAVAILABLE = 3,
    FGPU_FAILURE_CONTEXT_UNAVAILABLE = 4,
    FGPU_FAILURE_NATIVE_STATUS = 5,
    FGPU_FAILURE_UNKNOWN = 0,
} fgpu_failure_cause;

typedef enum fgpu_failure_source {
    FGPU_FAILURE_SOURCE_UNKNOWN = 0,
    FGPU_FAILURE_SOURCE_STAGING_RUNTIME = 1,
    FGPU_FAILURE_SOURCE_CUDA_DRIVER = 2,
    FGPU_FAILURE_SOURCE_GGML_BACKEND = 3,
    FGPU_FAILURE_SOURCE_CONTEXT_GRAPH = 4,
} fgpu_failure_source;

typedef struct fgpu_failure_info {
    uint32_t contract_version;
    uint32_t cause;
    uint32_t source;
    int32_t status;
    uint64_t fault_epoch;
    uint64_t observed_ns;
    char message[FGPU_FAILURE_MESSAGE_MAX_BYTES];
} fgpu_failure_info;

typedef struct fgpu_runtime_safety_info {
    uint32_t contract_version;
    uint32_t health;
    uint32_t can_accept_work;
    uint32_t can_shutdown;
    uint32_t active_operations;
    uint32_t quarantined_operations;
    uint32_t quarantined_resources;
    uint32_t reserved;
    uint64_t fault_epoch;
    uint64_t failures_observed;
    uint64_t operations_retained;
    uint64_t resources_quarantined;
    fgpu_failure_info failure;
} fgpu_runtime_safety_info;

typedef struct fgpu_device_safety_info {
    uint32_t contract_version;
    uint32_t device_index;
    uint32_t health;
    uint32_t can_accept_work;
    uint32_t can_shutdown;
    uint32_t active_operations;
    uint32_t quarantined_operations;
    uint32_t quarantined_resources;
    uint64_t fault_epoch;
    uint64_t failures_observed;
    uint64_t operations_retained;
    uint64_t resources_quarantined;
    fgpu_failure_info failure;
} fgpu_device_safety_info;

typedef struct fgpu_resource_safety_info {
    uint32_t contract_version;
    uint32_t quarantined;
    uint32_t device_index;
    uint32_t reserved;
    uint64_t resource_id;
    uint64_t generation;
    uint64_t fault_epoch;
    fgpu_failure_info failure;
} fgpu_resource_safety_info;

typedef struct fgpu_operation_safety_info {
    uint32_t contract_version;
    uint32_t state;
    uint32_t device_index;
    uint32_t reserved;
    uint64_t operation_id;
    uint64_t stream_id;
    uint64_t fault_epoch;
    fgpu_failure_info failure;
} fgpu_operation_safety_info;

FGPU_API uint32_t fgpu_runtime_safety_contract_version(void);
FGPU_API int32_t fgpu_last_cuda_result(void);
FGPU_API int32_t fgpu_runtime_safety_get(uint64_t runtime, fgpu_runtime_safety_info * out);
FGPU_API int32_t fgpu_device_safety_get(uint64_t runtime, uint32_t index, fgpu_device_safety_info * out);
FGPU_API int32_t fgpu_resource_safety_get(uint64_t runtime, uint64_t id, uint64_t generation, fgpu_resource_safety_info * out);
FGPU_API int32_t fgpu_operation_safety_get(uint64_t runtime, uint64_t operation, fgpu_operation_safety_info * out);
// Internal test seam: forces only native per-device quarantine state; not exposed through forge-core safe APIs.
FGPU_API int32_t fgpu_test_force_device_quarantine(uint64_t runtime, uint32_t index);

#ifdef __cplusplus
}
#endif
